"""Teach the finder where the points of the pitch are. The finder itself does not change.

Only for the small finder; a big one learns the pitch with training.train_both.

python -m training.train_pitch look FINDER.pt FOLDER --data ST2 --sim SIM       pictures -> what the finder sees in them
python -m training.train_pitch train FOLDER HEAD.pt --minutes 30 --grounds PAINTED --finder FINDER.pt    only the new head learns
python -m training.train_pitch join FINDER.pt HEAD.pt OUT.onnx                  the finder with its new answer
python -m training.train_pitch measure OUT.onnx --data ST2 --halves 850 851     metres off on real matches
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from onball.engine import look_around, resized
from onball.nets import Locator, PitchHead, finder
from onball.onnx_export import export
from onball.pitch import FLIP, POINTS, STRIDE, PitchPath, marks, points
from onball.runtime import load
from onball.schema import FRAME_H, FRAME_W
from training.augment import Look
from training.scene import SIM_ARC, scene

ROWS, COLS = FRAME_H // STRIDE, FRAME_W // STRIDE
WIDTH = 1.0                                        # spread of a mark, in cells
LAYERS = {"s8": (24, 45, 80), "s16": (48, 23, 40), "s32": (576, 12, 20)}
REAL = [n for n in range(1002, 1012)]              # 1000 and 1001 have a wrong camera
SIM = list(range(100, 134))
CHECK = list(range(850, 854))
MOST = 300, 50                                     # pictures of a real and of a simulated match
TIMES = 3                                          # how often each real picture is used, each time varied anew


# ---- pictures

def shown(folder, name):
    """Pictures of a prepared match with their image numbers."""
    z = np.load(folder / f"{name:04d}.npz")
    blob, ends = np.memmap(folder / f"{name:04d}.loc", np.uint8, "r"), z["loc_ends"]
    for a, b, i in zip(np.r_[0, ends[:-1]], ends, z["loc_at"]):
        yield int(i), np.array(blob[a:b])


def places(s, i):
    """Pixels of every marked point in image i of a scene; NaN for those outside."""
    at = s.image(i, points(s.size, SIM_ARC if int(s.half[:4]) < 800 else 11.0))
    return inside(at)


def inside(at):
    ok = (at > -0.5).all(1) & (at < [FRAME_W - 0.5, FRAME_H - 0.5]).all(1)
    return np.where(ok[:, None], at, np.nan)


def shown_with_points(data, sim, name):
    """The pictures of a prepared match, each as its jpeg and the pixels of the marked points."""
    s, folder = scene(data, data / "real", sim / "set", name), data / "real/prepared" if name >= 800 else sim / "prep"
    return [(raw, places(s, i)) for i, raw in shown(folder, name)]


def keep(file, pictures, at):
    """Store pictures (jpeg bytes) of a ground whose camera is known, with the pixels of the marked points (n, POINTS, 2)."""
    np.savez(file, seen=np.concatenate([np.ravel(x) for x in pictures]), ends=np.cumsum([np.size(x) for x in pictures]), at=np.float32(at))


def kept(folder):
    """The pictures of all files that keep() wrote into a folder, like shown_with_points()."""
    out = []
    for f in sorted(Path(folder).glob("*.npz")):
        z = np.load(f)
        out += zip(np.split(z["seen"], z["ends"][:-1]), z["at"].astype(float))
    return out


def another(rng):
    """Another zoom, side and camera angle: the 3x3 matrix that moves the picture, and whether it mirrors it.

    One in three keeps its size and angle. One in five leans, as views do that are cut out of a wide one. One in fifteen is
    a close-up, with little or nothing to see of the pitch.
    """
    size = np.array([FRAME_W, FRAME_H])
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * size
    kind = rng.random()
    zoom = 1 if kind < 1 / 3 else rng.uniform(3, 7) if kind > 14 / 15 else np.exp(rng.uniform(np.log(0.8), np.log(2.8)))
    part = size / zoom
    corner = rng.uniform(np.minimum(0, size - part), np.maximum(0, size - part))
    source = corner + corners / zoom
    if zoom != 1 and rng.random() < 0.6:
        lean = np.radians(rng.normal(0, 3) if rng.random() < 0.5 else rng.uniform(-28, 28))
        turn = np.array([[np.cos(lean), np.sin(lean)], [-np.sin(lean), np.cos(lean)]])
        middle = source.mean(0)
        source = (source - middle) @ turn + middle + rng.uniform(-0.12, 0.12, (4, 2)) * part
    mirror = rng.random() < 0.5
    if mirror:
        corners = corners * [-1, 1] + [FRAME_W - 1, 0]
    return cv2.getPerspectiveTransform(source.astype(np.float32), corners.astype(np.float32)), mirror


def vary(img, at, rng):
    """A picture and its points from another angle and with another look."""
    m, mirror = another(rng)
    img = cv2.warpPerspective(img, m, (FRAME_W, FRAME_H), borderValue=[int(rng.integers(0, 60))] * 3)
    moved = np.c_[at, np.ones(len(at))] @ m.T
    with np.errstate(invalid="ignore"):
        at = np.where(moved[:, 2:] > 0, moved[:, :2] / moved[:, 2:], np.nan)
    return Look(rng)(img, rng), inside(at[FLIP] if mirror else at)


@torch.no_grad()
def look(net, folder, job, jobs):
    """Store what the finder's body sees in `jobs`, a list of (match, picture bytes, points, seed or None)."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {k: np.lib.format.open_memmap(folder / f"{job}.{k}.npy", "w+", np.float16, (len(jobs), *s))
           for k, s in LAYERS.items()}
    at = np.zeros((len(jobs), POINTS, 2), np.float32)
    for a in range(0, len(jobs), 8):
        images = []
        for k, (_, raw, spots, seed) in enumerate(jobs[a:a + 8], a):
            img = cv2.imdecode(raw, 1)
            if seed is not None:
                img, spots = vary(img, spots, np.random.default_rng(seed))
            at[k] = spots
            images.append(img[..., ::-1].transpose(2, 0, 1))
        layers = net.body(net.norm(torch.from_numpy(np.stack(images)).float() / 255))
        for name, x in zip(LAYERS, layers[2:]):
            out[name][a:a + 8] = x.numpy()
        if a % 400 == 0:
            print(job, a, "of", len(jobs), flush=True)
    np.savez(folder / f"{job}.npz", at=at, match=np.array([j[0] for j in jobs]))


# ---- learning

def target(at):
    """Shares (N, POINTS, cells + 1) for points at these pixels (N, POINTS, 2)."""
    cell = (at - (STRIDE - 1) / 2) / STRIDE
    gone = torch.isnan(cell).any(-1, keepdim=True)
    cell = torch.nan_to_num(cell)
    x = torch.exp(-((torch.arange(COLS, device=at.device) - cell[..., :1]) / WIDTH) ** 2 / 2)
    y = torch.exp(-((torch.arange(ROWS, device=at.device) - cell[..., 1:]) / WIDTH) ** 2 / 2)
    share = (y / y.sum(-1, keepdim=True))[..., None] * (x / x.sum(-1, keepdim=True))[..., None, :]
    return torch.cat([share.flatten(-2) * ~gone, gone.float()], -1)


def loss(logits, at):
    return -(target(at) * logits.log_softmax(2)).sum(2).mean()


class Seen:
    """What look() stored; too much to be held in memory."""

    def __init__(self, folder, job):
        self.layers = [np.load(folder / f"{job}.{k}.npy", mmap_mode="r") for k in LAYERS]
        z = np.load(folder / f"{job}.npz")
        self.at, self.match = z["at"], z["match"]

    def batch(self, which):
        which = np.sort(which)
        return [torch.from_numpy(x[which].astype(np.float32)) for x in self.layers], torch.from_numpy(self.at[which])


class Grounds:
    """Pictures painted by training.grounds, seen through the finder's body while training runs: too many to store that."""

    def __init__(self, folder, net):
        self.files, self.net = [np.load(f) for f in sorted(Path(folder).glob("*[0-9].npz"))], net
        self.files = [{k: z[k] for k in ("blob", "ends", "at")} for z in self.files]

    def one(self, rng):
        """A picture (BGR) and its points; half of them mirrored."""
        z = self.files[rng.integers(len(self.files))]
        k = rng.integers(len(z["ends"]))
        img, at = cv2.imdecode(z["blob"][z["ends"][k - 1] if k else 0:z["ends"][k]], 1), z["at"][k]
        if rng.random() < 0.5:
            img, at = img[:, ::-1], at[FLIP] * [-1, 1] + [FRAME_W - 1, 0]
        return img, at

    @torch.no_grad()
    def batch(self, many, rng):
        images, places = [], []
        for _ in range(many):
            img, at = self.one(rng)
            images.append(img[..., ::-1].transpose(2, 0, 1))
            places.append(at)
        layers = self.net.body(self.net.norm(torch.from_numpy(np.stack(images)).float() / 255))
        return list(layers[2:]), torch.from_numpy(np.float32(places))


@torch.no_grad()
def check(head, seen, which):
    """How many of the visible points are found, how many found ones are more than 12 pixels off, and the usual miss."""
    head.eval()
    miss, found, there = [], 0, 0
    for a in range(0, len(which), 16):
        parts, at = seen.batch(which[a:a + 16])
        for heat, truth in zip(head(*parts).cpu().numpy(), at.numpy()):
            k, xy, *_ = marks(heat)
            miss.append(np.nan_to_num(np.linalg.norm(xy - truth[k], axis=1), nan=999))
            found, there = found + np.isfinite(truth[k, 0]).sum(), there + np.isfinite(truth[:, 0]).sum()
    head.train()
    miss = np.concatenate(miss)
    return dict(found=found / there, wrong=float((miss > 12).mean()), pixels=float(np.median(miss)), marks=len(miss))


def train(folder, out, minutes, batch, lr, matches=None, start=None, grounds=None):
    seen, held = Seen(folder, "train"), Seen(folder, "check")
    pool = np.flatnonzero(np.isin(seen.match, matches)) if matches else np.arange(len(seen.match))
    torch.manual_seed(0)
    head, rng = PitchHead(), np.random.default_rng(0)
    if start:
        head.load_state_dict(torch.load(start, weights_only=True))
    opt = torch.optim.AdamW(head.parameters(), lr, weight_decay=1e-2)
    begin, step, total = time.process_time(), 0, 0.0
    while (done := (time.process_time() - begin) / minutes / 60) < 1:
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (step + 1) / 50) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * done)))
        parts, at = seen.batch(rng.choice(pool, batch // 2 if grounds else batch, replace=False))
        if grounds:
            painted, there = grounds.batch(batch - batch // 2, rng)
            parts, at = [torch.cat(x) for x in zip(parts, painted)], torch.cat([at, there])
        wrong = loss(head.raw(*parts), at)
        opt.zero_grad()
        wrong.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5)
        opt.step()
        step, total = step + 1, total + float(wrong.detach())
        if step % 100 == 0:
            print(f"{done:5.0%} step {step} loss {total / 100:.4f}", flush=True)
            total = 0.0
        if step % 500 == 0:
            print("check", check(head, held, np.arange(0, len(held.match), 4)), flush=True)
            torch.save(head.state_dict(), out)
    print("last check", check(head, held, np.arange(len(held.match))), flush=True)
    torch.save(head.state_dict(), out)


def join(eyes, head):
    """The finder with its new answer, from two files of weights."""
    return finder(torch.load(eyes, weights_only=True) |
                  {f"pitch.{k}": v for k, v in torch.load(head, weights_only=True).items()}).eval()


# ---- how good it is

def compare(camera, s, i):
    """Metres between where the camera has the visible players and lines of image i of a scene, and where they are."""
    metres, feet = s.standing(i)[:2]
    line = np.concatenate(s.lines(2.0))
    out = []
    for true, at in ((metres, feet), (line, s.image(i, line))):
        ok = np.isfinite(inside(at)).all(1)
        out.append(np.nan_to_num(np.linalg.norm(camera.to_metres(at[ok]) - true[ok], axis=1), nan=99))
    return out


def measure(net, video, s, runs=8, length=48):
    """Learn the ground of a video, then follow a few runs of its images, as the engine would.

    Returns metres off for players and lines, and the numbers of images with an answer and of all.
    """
    cap, off, said, path = cv2.VideoCapture(str(video)), [], 0, PitchPath(look_around(video, net))
    for start in (np.arange(runs) + 0.5) / runs * len(s.window):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        cameras = []
        for a in range(0, length, 8):
            images = [cap.read()[1][..., ::-1].copy() for _ in range(8)]
            heats = net({"image": np.stack([resized(i, net.picture) for i in images]).transpose(0, 3, 1, 2).astype(np.float32) / 255})[3]
            cameras += path.add(heats, images, [a + k == 0 for k in range(8)])
        cameras += path.finish()
        off += [compare(c, s, i) for i, c in enumerate(cameras, int(start)) if c]
        said += sum(c is not None for c in cameras)
    return *(np.concatenate(x) for x in zip(*off)), said, runs * length


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    one = sub.add_parser("look")
    one.add_argument("finder", type=Path)
    one.add_argument("folder", type=Path)
    one.add_argument("--data", type=Path, required=True)
    one.add_argument("--sim", type=Path, required=True)
    two = sub.add_parser("train")
    two.add_argument("folder", type=Path)
    two.add_argument("out", type=Path)
    two.add_argument("--minutes", type=float, default=30, help="of computing")
    two.add_argument("--batch", type=int, default=32)
    two.add_argument("--lr", type=float, default=4e-3)
    two.add_argument("--start", type=Path, help="continue from this head")
    two.add_argument("--grounds", type=Path, help="painted pictures of training.grounds: half of every batch")
    two.add_argument("--finder", type=Path, help="the finder.pt to see them with, the one `look` was run with")
    two.add_argument("--threads", type=int, default=1)
    two.add_argument("--matches", type=int, nargs="+", help="learn from these matches only")
    three = sub.add_parser("join")
    for name in ("finder", "head", "out"):
        three.add_argument(name, type=Path)
    five = sub.add_parser("export")
    five.add_argument("weights", type=Path, help="of training.train_both")
    five.add_argument("out", type=Path)
    four = sub.add_parser("measure")
    four.add_argument("net", type=Path)
    four.add_argument("--data", type=Path, required=True)
    four.add_argument("--halves", type=int, nargs="+", default=CHECK)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if a.what == "train":
        torch.set_num_threads(a.threads)
        grounds = None
        if a.grounds:
            net = Locator().eval()
            net.load_state_dict(torch.load(a.finder, weights_only=True))
            grounds = Grounds(a.grounds, net)
        return train(a.folder, a.out, a.minutes, a.batch, a.lr, a.matches, a.start, grounds)
    if a.what == "join":
        return export(join(a.finder, a.head), a.out)
    if a.what == "export":
        return export(finder(torch.load(a.weights, weights_only=True)).eval(), a.out)
    if a.what == "measure":
        net = load(a.net, "cpu", 1)
        for name in a.halves:
            players, on_lines, said, seen = measure(net, a.data / f"real/rendered/match_{name:04d}.mp4",
                                                    scene(a.data, a.data / "real", None, name))
            print(f"{name}: answer for {said} of {seen} images; metres off (half, 90%): players {np.median(players):.2f} "
                  f"{np.percentile(players, 90):.2f}, lines {np.median(on_lines):.2f} {np.percentile(on_lines, 90):.2f}", flush=True)
        return
    net, rng = Locator().eval(), np.random.default_rng(0)
    net.load_state_dict(torch.load(a.finder, weights_only=True))
    for job, names in (("check", CHECK), ("train", REAL + SIM)):
        jobs = []
        for name in names:
            pictures = [(name, *p, None) for p in shown_with_points(a.data, a.sim, name)]
            if job == "check":
                jobs += pictures[::4]
                continue
            most, again = (MOST[0], TIMES) if name >= 800 else (MOST[1], 1)
            for k in rng.permutation(len(pictures))[:most]:
                jobs += [(*pictures[k][:3], int(rng.integers(1 << 31))) for _ in range(again)]
        look(net, a.folder, job, jobs)


if __name__ == "__main__":
    main()
