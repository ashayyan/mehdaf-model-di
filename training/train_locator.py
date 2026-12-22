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

from onball.nets import Locator
from onball.schema import FRAME_H, FRAME_W
from training.augment import Look, zoom_flip

HOLD_OUT = range(800, 1000)
WINDOW = (320, 192)


def _splat(grid, x, y, sigma):
    h, w = grid.shape
    x0, x1, y0, y1 = max(int(x) - 4, 0), min(int(x) + 5, w), max(int(y) - 4, 0), min(int(y) + 5, h)
    if x1 > x0 and y1 > y0:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        np.maximum(grid[y0:y1, x0:x1], np.exp(-((xx - int(x)) ** 2 + (yy - int(y)) ** 2) / (2 * sigma ** 2)),
                   out=grid[y0:y1, x0:x1])


def window(img, ball, boxes, rng):
    """A part of the picture, three times in four around the ball: most of a picture is empty grass."""
    size, room = np.array(WINDOW), np.array([img.shape[1], img.shape[0]]) - WINDOW
    at = rng.integers(0, room + 1)
    if ball is not None and rng.random() < 0.75:
        at = np.clip(ball - rng.uniform(0.05, 0.95, 2) * size, 0, room).astype(int)
    if ball is not None:
        ball = ball - at
        if (ball < 0).any() or (ball >= size).any():
            ball = None
    return img[at[1]:at[1] + size[1], at[0]:at[0] + size[0]], ball, boxes - np.r_[at, at]


def targets(ball, boxes, size=(FRAME_W, FRAME_H)):
    """Heat maps for one image. ball is (x, y) or None, boxes is (k, 4) in pixels."""
    w, h = size[0] // 8, size[1] // 8
    b, p, box, on = (np.zeros(s, np.float32) for s in ((h * 2, w * 2), (h, w), (4, h, w), (h, w)))
    if ball is not None:
        _splat(b, ball[0] / 4, ball[1] / 4, 1.0)
    for x0, y0, x1, y1 in boxes:
        cx, cy = (x0 + x1) / 16, (y0 + y1) / 16
        if 0 <= cx < w and 0 <= cy < h and y1 - y0 > 5:
            _splat(p, cx, cy, 0.8)
            i, j = int(cy), int(cx)
            box[:, i, j], on[i, j] = (cx - j, cy - i, x1 - x0, y1 - y0), 1
    return b[None], p[None], box, on[None]


class Pictures(IterableDataset):
    def __init__(self, folder, train, seed=0):
        self.folder, self.train, self.seed = Path(folder), train, seed

    def load(self, f):
        z = np.load(f)
        blob, ends = f.with_suffix(".loc").read_bytes(), z["loc_ends"]
        starts = np.r_[0, ends[:-1]]
        for k, i in enumerate(z["loc_at"]):
            yield blob[starts[k]:ends[k]], (z["xy"][i] if z["seen"][i] else None), z["loc_boxes"][k]

    def files(self):
        return [f for f in sorted(self.folder.glob("*.npz")) if (int(f.stem) in HOLD_OUT) != self.train]

    def item(self, raw, ball, boxes, rng):
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
        boxes = boxes[np.isfinite(boxes).all(1)]
        if self.train:
            img, m = zoom_flip(img, rng)
            a, b = boxes[:, :2] @ m[:, :2].T + m[:, 2], boxes[:, 2:] @ m[:, :2].T + m[:, 2]
            boxes = np.c_[np.minimum(a, b), np.maximum(a, b)]
            ball = None if ball is None else m[:, :2] @ ball + m[:, 2]
        if ball is not None and not (0 <= ball[0] < FRAME_W and 0 <= ball[1] < FRAME_H):
            ball = None
        if self.train:
            img, ball, boxes = window(img, ball, boxes, rng)
            img = Look(rng)(img, rng)
        return (img[..., ::-1].transpose(2, 0, 1).copy(), *targets(ball, boxes, img.shape[1::-1]),
                np.array(ball if ball is not None else (-1, -1), np.float32))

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
        while True:
            files = self.files()            # matches keep arriving while training runs
            pool = [x for f in rng.choice(files, min(6, len(files)), replace=False) for x in self.load(f)]
            for k in rng.permutation(len(pool)):
                yield self.item(*pool[k], rng)


def focal(logit, target):
    p, hit = logit.sigmoid(), (target > 0.999).float()
    pos = -F.logsigmoid(logit) * (1 - p) ** 2 * hit
    neg = -F.logsigmoid(-logit) * p ** 2 * (1 - target) ** 4 * (1 - hit)
    return (pos.sum() + neg.sum()) / hit.sum().clamp(min=1)


def loss_fn(net, batch):
    img, b, p, box, on, _ = batch
    lb, lp, lbox = net.raw(img.float() / 255)
    l1 = ((lbox - box).abs() * torch.tensor([1, 1, .1, .1]).view(1, 4, 1, 1) * on).sum() / on.sum().clamp(min=1)
    return focal(lb, b), focal(lp, p), l1


@torch.no_grad()
def check(net, loader):
    net.eval()
    ball_ok = ball_n = tp = fp = fn = 0
    for img, _, p, _, _, xy in loader:
        b, player, _ = net(img.float() / 255)
        at = b.flatten(1).argmax(1)
        guess = torch.stack([at % 160 * 4 + 2, at // 160 * 4 + 2], 1).float()
        seen = xy[:, 0] >= 0
        ball_ok += int(((guess - xy).norm(dim=1)[seen] < 10).sum())
        ball_n += int(seen.sum())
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
    data = DataLoader(Pictures(a.prepared, True, int(time.time())), a.batch, num_workers=a.workers)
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
        if done >= 1 or step % 300 == 0:
            print("check", {k: round(v, 4) for k, v in check(net, held).items()}, flush=True)
            torch.save(net.state_dict(), a.out)
            last = time.time()
        if done >= 1:
            return


if __name__ == "__main__":
    main()
