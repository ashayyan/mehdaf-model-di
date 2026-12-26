"""Measure the finder on real matches: one box for every player, and the ball followed through whole stretches of video.

python -m training.finder_exam DATA OUT --locator locator.onnx --keep FOLDER --halves 117093_1st ...

DATA and OUT as for training.soccertrack. The answers of the network are slow to get and are kept in FOLDER, so that a
change in onball/locate.py is measured again within seconds.
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from onball.schema import FRAME_H, FRAME_W

STRETCHES, LONG = 5, 750               # pieces of a half that are looked at, images in each
BREAK = 0.5                            # with a smaller share of the listed players in sight there is a break in play
LOW = 0.03, 0.1                        # cells of the ball and of the player map below this are not kept
POST, BEND = (1.0, 0.55), (2.0, 0.5)  # metres around a goalpost or a tight bend of a line, and how sure a person there is


# ---- the answers of the network

def cells(ball, player, box, first=0):
    """The outputs for some images as two lists of cells: image, row, column, heat, and for players dx, dy, width, height."""
    i, r, c = np.nonzero(ball[:, 0] >= LOW[0])
    j, y, x = np.nonzero(player[:, 0] >= LOW[1])
    return (np.float32(np.c_[i + first, r, c, ball[i, 0, r, c]]),
            np.float32(np.c_[j + first, y, x, player[j, 0, y, x], box[j, :, y, x]]))


def maps(balls, players, size=(FRAME_W, FRAME_H)):
    """cells() of one image back to the outputs of a network that reads pictures of this size."""
    fine, coarse = ((-(-size[1] // n), -(-size[0] // n)) for n in (4, 8))
    ball, player, box = (np.zeros((1, *s), np.float32) for s in ((1, *fine), (1, *coarse), (4, *coarse)))
    r, c = balls[:, 1:3].astype(int).T
    ball[0, 0, r, c] = balls[:, 3]
    r, c = players[:, 1:3].astype(int).T
    player[0, 0, r, c], box[0, :, r, c] = players[:, 3], players[:, 4:]
    return ball, player, box


def stretches(n):
    """Numbers of the images that are looked at, one row for each stretch."""
    starts = np.arange(STRETCHES) * (n // STRETCHES) + (n // STRETCHES - LONG) // 2
    return starts[:, None] + np.arange(LONG)


def look(locator, video, which, store):
    """Run the finder over these images of a video and keep its answers."""
    from onball import runtime
    from onball.engine import BATCH, _tensor, resized
    from training.scene import pictures
    net, out, batch = runtime.load(locator, "cpu", threads=1), [], []

    def run():
        images = [resized(p, net.picture)[..., ::-1] for _, p in batch]
        got = cells(*(o[:len(batch)] for o in net({"image": _tensor(images + images[:1] * (BATCH - len(batch)))})[:3]))
        for rows in got:
            rows[:, 0] = np.array([i for i, _ in batch])[rows[:, 0].astype(int)]
        out.append(got)
        batch.clear()
    for i, image in zip(np.sort(which), pictures(video, which)):
        batch.append((i, image))
        if len(batch) == BATCH:
            run()
    if batch:
        run()
    part = store.with_suffix(".part.npz")
    np.savez(part, ball=np.concatenate([b for b, _ in out]), player=np.concatenate([p for _, p in out]), size=net.picture)
    part.replace(store)


def folder(keep, locator):
    """Where the answers of this finder are kept: what one finder said is nothing to another."""
    return keep / hashlib.sha1(locator.read_bytes()).hexdigest()[:10]


def answers(store):
    """image number -> the outputs of the network for it."""
    z = np.load(store)
    ball, player, size = z["ball"], z["player"], tuple(z["size"].tolist()) if "size" in z else (FRAME_W, FRAME_H)

    def at(i):
        return maps(*(rows[slice(*np.searchsorted(rows[:, 0], [i, i + 1]))] for rows in (ball, player)), size)
    return at


# ---- people

class Shown:
    """The true pitch of one image as the engine would know it: some way off."""

    def __init__(self, scene, i, off=(0, 0)):
        self.scene, self.i, self.off, self.size, self.sure = scene, i, np.asarray(off, float), scene.size, 0.8

    def to_metres(self, xy):
        return self.scene.metres(self.i, xy) + self.off


def drift(n, metres, rng):
    """(n, 2): the error of a pitch that wanders slowly, and trembles a little."""
    slow = cv2.GaussianBlur(rng.normal(size=(n, 2)).astype(np.float32), (1, 151), sigmaX=1, sigmaY=25)
    return metres * (slow / slow.std() + rng.normal(0, 0.2, (n, 2))) if metres else np.zeros((n, 2))


def tall(scene, i, metres):
    """How many pixels a person of 1.8 m has at these places. The more the camera looks down at him, the fewer."""
    if not len(metres):
        return np.zeros(0)
    step = np.stack([scene.image(i, metres + d) - scene.image(i, metres - d) for d in np.eye(2) / 2], 2)
    across, along = np.linalg.svd(step, compute_uv=False).T      # pixels for a metre of ground, across and along the view
    return 1.8 * np.sqrt(across ** 2 - along ** 2)


def things(boxes, pitch):
    """(K,): True for a box that is rather a goalpost or the bend of a line than a person. pitch may be None."""
    boxes = np.asarray(boxes, float)
    if pitch is None or not len(boxes):
        return np.zeros(len(boxes), bool)
    long, out = pitch.size[0] / 2, np.zeros(len(boxes), bool)
    for spots, parts, (near, sure) in (([(long, 3.66), (long, -3.66)], (0.7, 0.8, 0.9, 1, 1.1), POST),
                                       ([(9.15, 0), (long - 20.15, 0)], (0.3, 0.4, 0.5, 0.6, 0.7), BEND)):
        # a post has its foot where a person's feet are, a bend is in the middle of the box
        at = np.stack([np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1] + p * (boxes[:, 3] - boxes[:, 1])], 1)
                       for p in parts], 1)
        off = np.abs(pitch.to_metres(at.reshape(-1, 2)).reshape(*at.shape[:2], 1, 2)) - np.abs(spots)
        out |= (np.linalg.norm(off, axis=3) < near).any((1, 2)) & (boxes[:, 4] < sure)
    return out


def pairs(boxes, scene, i):
    """Boxes and true players that belong together (rows of each, players in the picture (22,)).

    The true places are good to about a metre, so the feet may be a little more than half a person away.
    """
    from scipy.optimize import linear_sum_assignment
    metres, feet, *_ = scene.standing(i)
    high = tall(scene, i, metres)
    shown = (feet[:, 0] > 3) & (feet[:, 0] < FRAME_W - 3) & (feet[:, 1] < FRAME_H - 3) & (feet[:, 1] > high / 2)
    away = np.linalg.norm(_feet(boxes)[:, None] - feet, axis=2) / np.maximum(high, 1)
    a, b = linear_sum_assignment(np.nan_to_num(np.minimum(away, 3), nan=3))
    ok = away[a, b] < 1.2
    return a[ok], b[ok], shown


def _feet(boxes):
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1).astype(float)


def people(at, scene, which, off):
    """Shares and counts per image over these images, with and without what things() takes for a post or a bend.

    An extra box on the pitch is one that is no true player: the referee, who is in nobody's list, or a mistake. sure ones
    have a heat of 0.5 or more. doubled: an extra box that overlaps the box of a player. In a break, when the players drink
    at the line, the list still has them on the pitch: an image in which most of them are missing does not count.
    """
    from onball.locate import _iou, decode
    rows = {k: [] for k in ("all", "without things")}
    for i, o in zip(which, off):
        every = decode(*at(i))[0]["players"]
        _, b, shown = pairs(every, scene, i)
        if shown[b].sum() < BREAK * shown.sum():
            continue
        for name, boxes in (("all", every), ("without things", every[~things(every, Shown(scene, i, o))])):
            a, b, shown = pairs(boxes, scene, i)
            left = np.setdiff1d(np.arange(len(boxes)), a)
            on = (np.abs(scene.metres(i, _feet(boxes[left]))) < np.array(scene.size) / 2 + (1, -1)).all(1)
            doubled = [max((_iou(boxes[k], boxes[j]) for j in a), default=0) > 0.2 for k in left]
            rows[name].append((shown[b].sum(), shown.sum(), len(boxes), on.sum(), (on & (boxes[left, 4] >= 0.5)).sum(),
                               np.sum(doubled)))
    names = "players found", "", "boxes", "extra on the pitch", "of these sure", "doubled"
    out = {}
    for k, v in rows.items():
        v = np.array(v, float).sum(0)
        out[k] = {n: v[j] / (v[1] if j == 0 else len(rows[k])) for j, n in enumerate(names) if n}
        out[k] |= {"players": int(v[1]), "images": len(rows[k])}
    return out


# ---- the ball

def labels(out, name):
    """Where the ball is in each image of the small video, (n, 2), and which of these places are sure.

    The places come from an older finder that looked twice, near the rough ball track of the data set. Sure ones were found
    clearly in both looks. Even so some are wrong, mostly in breaks, so look at pictures too.
    """
    from training.soccertrack import CLEAR, LOOKS, follow, not_the_ball
    z = dict(np.load(out / f"found/{name}.npz"))
    hint, high, path = z["hint"], z["tall"], z["path"]
    places = not_the_ball([np.split(z[f"places{k}"], np.cumsum(z[f"count{k}"])[:-1]) for k in range(len(LOOKS))], hint)
    ball, sure = follow([np.concatenate(p) for p in zip(*places)], hint, high), np.ones(len(hint), bool)
    for look in places:
        alone = follow(look, hint, high)
        heat = [max(p[(p[:, :2] == xy).all(1), 2], default=0) for p, xy in zip(look, alone)]
        sure &= (np.linalg.norm(alone - ball, axis=1) < 0.25 * high) & (np.array(heat) >= CLEAR)
    return (ball - path[:, :2]) * (FRAME_W / path[:, 2:]), sure


def ball(at, scene, looked, off, xy, sure):
    """Shares of images with the ball within 10 pixels of the label, somewhere else, or lost; without and with the pitch."""
    from onball.locate import decode, smooth_ball
    out = {}
    found = [[{"ball": decode(*at(i))[0]["ball"]} for i in row] for row in looked]
    for name in ("without pitch", "with pitch"):
        path = np.concatenate([smooth_ball(f, [Shown(scene, i, off[i]) for i in row] if name == "with pitch" else None)
                               for f, row in zip(found, looked)])
        which = looked.ravel()
        near, has = np.linalg.norm(path[:, :2] - xy[which], axis=1) < 10, path[:, 3] > 0
        out[name] = {"images": len(which)}
        for kind, k in (("sure", sure[which]), ("labelled", np.isfinite(xy[which]).all(1))):
            out[name] |= {kind: int(k.sum()), "right": (near & has)[k].mean(), "wrong": (~near & has)[k].mean()}
            out[name] = {f"{kind} {key}" if key in ("right", "wrong") else key: v for key, v in out[name].items()}
    return out


def main():
    from training.scene import scene
    from training.soccertrack import number
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--locator", type=Path, default=Path("models/locator.onnx"))
    ap.add_argument("--keep", type=Path, required=True)
    ap.add_argument("--noise", type=float, default=1.0, help="metres by which the pitch is off, as the engine's will be")
    ap.add_argument("--halves", nargs="+", default=["117093_1st", "117093_2nd", "132877_1st", "132877_2nd"])
    a = ap.parse_args()
    cv2.setNumThreads(1)
    keep = folder(a.keep, a.locator)
    keep.mkdir(parents=True, exist_ok=True)
    for half in a.halves:
        name = f"{number(half):04d}"
        n = len(np.load(a.out / f"found/{name}.npz")["path"])
        store = keep / f"{name}.npz"
        if not store.exists():
            look(a.locator, a.out / f"rendered/match_{name}.mp4", stretches(n).ravel(), store)
        at, where, looked = answers(store), scene(a.data, a.out, None, number(half)), stretches(n)
        some = looked[:, ::25].ravel()
        for kind, row in people(at, where, some, drift(n, a.noise, np.random.default_rng(0))[some]).items():
            print(f"{half} people, {kind:14s}", "  ".join(f"{k} {v:.3f}".replace(".000", "") for k, v in row.items()), flush=True)
        for kind, row in ball(at, where, looked, drift(n, a.noise, np.random.default_rng(0)), *labels(a.out, name)).items():
            print(f"{half} ball, {kind:14s}", "  ".join(f"{k} {v:.3f}".replace(".000", "") for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()
