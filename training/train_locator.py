"""Train the ball and player locator on prepared simulated matches.

python -m training.train_locator PREPARED OUT.pt --minutes 60 --weights backbone.pt
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from onball.heatmaps import focal, targets
from onball.nets import Locator
from onball.schema import FRAME_H, FRAME_W
from training.augment import Look, zoom_flip
from training.clips import CHECKS, HELD_OUT

WINDOW = (320, 192)


HARD = 0.35                # share of windows around places that the network took for the ball


def window(img, ball, boxes, rng, spot=None):
    """A part of the picture: around the spot if given, else three times in four around the ball.

    Most of a picture is empty grass.
    """
    size, room = np.array(WINDOW), np.array([img.shape[1], img.shape[0]]) - WINDOW
    at = rng.integers(0, room + 1)
    aim = spot if spot is not None else ball if rng.random() < 0.75 else None
    if aim is not None:
        at = np.clip(aim - rng.uniform(0.05, 0.95, 2) * size, 0, room).astype(int)
    if ball is not None:
        ball = ball - at
        if (ball < 0).any() or (ball >= size).any():
            ball = None
    return img[at[1]:at[1] + size[1], at[0]:at[0] + size[0]], ball, boxes - np.r_[at, at]


def false_alarms(heat, ball, sure=0.25, away=25):
    """Places (x, y) that look like a ball to the network but are not the ball."""
    r, c = np.nonzero((heat >= sure) & (heat >= cv2.dilate(heat, np.ones((3, 3), np.uint8))))
    spots = [(int(x) * 4 + 2, int(y) * 4 + 2) for y, x in zip(r, c)]
    return [s for s in spots if np.hypot(s[0] - ball[0], s[1] - ball[1]) > away]


def known(z):
    """(2,): whether the ball and whether the players are marked in the pictures of a match."""
    return np.array(z["loc_known"] if "loc_known" in z else (1, 1), np.float32)


class Pictures(IterableDataset):
    """hard is a file with places to look at again, rows of (match, picture, x, y). It may change at any time."""

    def __init__(self, folder, train, seed=0, hard=None):
        self.folder, self.train, self.seed, self.hard = Path(folder), train, seed, hard

    def load(self, f):
        z = np.load(f)
        blob, ends = f.with_suffix(".loc").read_bytes(), z["loc_ends"]
        starts = np.r_[0, ends[:-1]]
        for k, i in enumerate(z["loc_at"]):
            yield blob[starts[k]:ends[k]], (z["xy"][i] if z["seen"][i] else None), z["loc_boxes"][k], known(z)

    def files(self):
        return [f for f in sorted(self.folder.glob("*.npz"))
                if (int(f.stem) not in HELD_OUT if self.train else int(f.stem) in CHECKS)]

    def one(self, name, k):
        """Picture k of a match, as load() gives it."""
        f = self.folder / f"{name:04d}.npz"
        z = np.load(f)
        ends, i = z["loc_ends"], z["loc_at"][k]
        raw = np.memmap(f.with_suffix(".loc"), np.uint8, "r")[ends[k - 1] if k else 0:ends[k]].tobytes()
        return raw, (z["xy"][i] if z["seen"][i] else None), z["loc_boxes"][k], known(z)

    def picks(self, rng):
        """Endless (picture, spot or None) for training."""
        while True:
            files = self.files()            # matches keep arriving while training runs
            pool = [x for f in rng.choice(files, min(6, len(files)), replace=False) for x in self.load(f)]
            hard = np.load(self.hard) if self.hard and Path(self.hard).exists() else []
            for k in rng.permutation(len(pool)):
                if len(hard) and rng.random() < HARD:
                    name, picture, x, y = hard[rng.integers(len(hard))]
                    yield self.one(name, picture), np.array([x, y])
                else:
                    yield pool[k], None

    def item(self, raw, ball, boxes, marked, rng, spot=None):
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
        boxes = boxes[np.isfinite(boxes).all(1)]
        if self.train:
            img, m = zoom_flip(img, rng)
            a, b = boxes[:, :2] @ m[:, :2].T + m[:, 2], boxes[:, 2:] @ m[:, :2].T + m[:, 2]
            boxes = np.c_[np.minimum(a, b), np.maximum(a, b)]
            ball = None if ball is None else m[:, :2] @ ball + m[:, 2]
            spot = None if spot is None else m[:, :2] @ spot + m[:, 2]
        if ball is not None and not (0 <= ball[0] < FRAME_W and 0 <= ball[1] < FRAME_H):
            ball = None
        if self.train:
            img, ball, boxes = window(img, ball, boxes, rng, spot)
            img = Look(rng)(img, rng)
        return (img[..., ::-1].transpose(2, 0, 1).copy(), *targets(ball, boxes, img.shape[1::-1]),
                np.array(ball if ball is not None else (-1, -1), np.float32), marked)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        cv2.setNumThreads(1)
        rng = np.random.default_rng(self.seed + (info.id if info else 0))
        if not self.train:
            for f in self.files():
                for k, x in enumerate(self.load(f)):
                    if k % 8 == 0:
                        yield self.item(*x, rng)
            return
        for picture, spot in self.picks(rng):
            yield self.item(*picture, rng, spot)


@torch.no_grad()
def mine(net, pictures, rng, count):
    """Look at random whole pictures and return the false alarms as rows for Pictures(hard=...)."""
    rows, files = [], pictures.files()
    net.eval()
    for _ in range(count // 8):
        f = files[rng.integers(len(files))]
        ks = rng.integers(len(np.load(f)["loc_at"]), size=8)
        shown = [pictures.one(int(f.stem), int(k)) for k in ks]
        images = np.stack([cv2.imdecode(np.frombuffer(raw, np.uint8), 1)[..., ::-1] for raw, *_ in shown])
        heat = net(torch.from_numpy(images.transpose(0, 3, 1, 2).copy()).float() / 255)[0][:, 0].numpy()
        rows += [(int(f.stem), int(k), x, y) for k, (_, ball, *_), h in zip(ks, shown, heat) if ball is not None
                 for x, y in false_alarms(h, ball)]
    net.train()
    return rows


def loss_fn(net, batch):
    img, b, p, box, on, _, marked = batch
    ball, players = marked.view(-1, 2, 1, 1, 1).unbind(1)
    lb, lp, lbox = net.raw(img.float() / 255)
    l1 = ((lbox - box).abs() * torch.tensor([1, 1, .1, .1]).view(1, 4, 1, 1) * on * players).sum() / on.sum().clamp(min=1)
    return focal(lb, b, ball), focal(lp, p, players), l1


@torch.no_grad()
def check(net, loader):
    net.eval()
    ball_ok = ball_n = tp = fp = fn = 0
    for img, _, p, _, _, xy, marked in loader:
        b, player, _ = net(img.float() / 255)
        at = b.flatten(1).argmax(1)
        guess = torch.stack([at % 160 * 4 + 2, at // 160 * 4 + 2], 1).float()
        seen = xy[:, 0] >= 0
        ball_ok += int(((guess - xy).norm(dim=1)[seen] < 10).sum())
        ball_n += int(seen.sum())
        player, p = player[marked[:, 1] > 0], p[marked[:, 1] > 0]
        peak = (player == F.max_pool2d(player, 3, 1, 1)) & (player > 0.35)
        near = F.max_pool2d((p > 0.999).float(), 3, 1, 1) > 0
        tp += int((peak & near).sum())
        fp += int((peak & ~near).sum())
        fn += int(((p > 0.999) & ~(F.max_pool2d(peak.float(), 3, 1, 1) > 0)).sum())
    net.train()
    return dict(ball_within_10px=ball_ok / max(ball_n, 1), player_precision=tp / max(tp + fp, 1),
                player_recall=1 - fn / max(tp + fn, 1), images=ball_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prepared")
    ap.add_argument("out", type=Path)
    ap.add_argument("--weights")
    ap.add_argument("--start", type=Path, help="continue from this checkpoint")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    net = Locator(weights=a.weights).to(memory_format=torch.channels_last)
    if a.start:
        net.load_state_dict(torch.load(a.start, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-3)
    hard, rows, rng = a.out.with_suffix(".hard.npy"), [], np.random.default_rng(int(time.time()))
    pictures = Pictures(a.prepared, True, int(time.time()), hard)
    if a.start:
        rows = mine(net, pictures, rng, 400)
        np.save(hard, rows)
    data = DataLoader(pictures, a.batch, num_workers=a.workers)
    held = DataLoader(Pictures(a.prepared, False), 8)
    begin, last, step, seen = time.time(), time.time(), 0, np.zeros(3)
    for batch in data:
        done = (time.time() - begin) / (a.minutes * 60)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / 50) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(done, 1))))
        parts = loss_fn(net, batch)
        opt.zero_grad()
        sum(parts).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        step += 1
        seen += [float(x) for x in torch.stack(parts).detach()]
        if step % 50 == 0:
            print(f"{done:5.0%} step {step} ball {seen[0] / 50:.3f} player {seen[1] / 50:.3f} box {seen[2] / 50:.3f} "
                  f"{50 * a.batch / (time.time() - last):.1f} img/s", flush=True)
            seen[:], last = 0, time.time()
            if step >= 300:
                rows = (rows + mine(net, pictures, rng, 32))[-3000:]
                np.save(hard.with_suffix(".tmp.npy"), rows)
                hard.with_suffix(".tmp.npy").replace(hard)
        if done >= 1 or step % 300 == 0:
            print("check", {k: round(v, 4) for k, v in check(net, held).items()}, flush=True)
            torch.save(net.state_dict(), a.out)
            last = time.time()
        if done >= 1:
            return


if __name__ == "__main__":
    main()
