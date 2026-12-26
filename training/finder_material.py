"""Whole real pictures that teach the finder where a person stands and where nobody does.

python -m training.finder_material DATA OUT INTO --locator locator.onnx --halves 118575_1st ...

DATA and OUT as for training.soccertrack. INTO gets NUMBER.npz and NUMBER.loc, which take the place of the files of the same
name in the folder that training.train_locator reads.

The published places of the 22 players are good to about a metre: enough to say who is there, not enough to draw a box. So
the box is the finder's own, made whole for big players. On the pitch, away from every player, a mark of the finder is wrong
if it lies on a goalpost or the bend of a line. Anything else there may be the referee, whom no list names, so that place is
left open, as is all that lies beyond the lines.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from onball.locate import decode
from onball.schema import FRAME_H, FRAME_W
from training.finder_exam import Shown, pairs, tall, things
from training.soccertrack import number

CELL = 8
EVERY = 45                 # one image in this many is taken even if its ball is not known
PEOPLE = 30                # room for boxes in one picture
SUSPECT = 0.15             # heat from which a place looks a little like a person
PLAYING = 0.6              # with a smaller share of the players in sight the list does not fit: a break in play
BIG = 40                   # height in pixels from which a box is checked against the picture
RIGHT = 0.87, 1.2          # height of a whole box over that of a person who stands there
FARTHER = 0.22, 0.4        # so many heights sideways, up or down may a whole box reach beyond the finder's, no neighbour


def on_the_pitch(scene, i):
    """Cells (rows, columns) that are the middle of a person who stands on the pitch, a metre or more inside the lines."""
    long, wide = np.array(scene.size) / 2 - 1
    along, across = np.arange(-1, 1.01, 0.05), np.arange(-1, 1.01, 0.05)
    edge = np.concatenate([np.c_[along, 0 * along - 1], np.c_[0 * across + 1, across], np.c_[along[::-1], 0 * along + 1],
                           np.c_[0 * across - 1, across[::-1]]]) * (long, wide)
    middle = scene.image(i, edge) - np.c_[np.zeros(len(edge)), tall(scene, i, edge) / 2]
    cells = np.zeros((FRAME_H // CELL, FRAME_W // CELL), np.uint8)
    cv2.fillPoly(cells, [np.round(np.clip(middle / CELL - 0.5, -2000, 2000)).astype(np.int32)], 1)
    return cells > 0


def whole(image, box, high):
    """The box around all of a big player, or None if it cannot be told. high is how tall a person is there in pixels.

    What is not grass is found by the mix of its colours, not by its light, so that most of a shadow counts as grass.
    The rest of the shadow and the lines are thin from top to bottom, unlike a body, and are taken away.
    """
    x0, y0, x1, y1 = box[:4]
    left, top = max(int(x0 - 0.4 * high), 0), max(int(min(y0, y1 - high) - 0.2 * high), 0)
    part = image[top:int(max(y1, y0 + high) + 0.2 * high), left:int(x1 + 0.4 * high)]
    mix = cv2.GaussianBlur(part, (3, 3), 0) + 5.0
    mix = (mix / mix.sum(2, keepdims=True))[..., :2] - 1 / 3                       # 0, 0 is grey
    grass = np.median(np.concatenate([mix[:, :4].reshape(-1, 2), mix[:, -4:].reshape(-1, 2)]), 0)
    other = (np.linalg.norm(mix - grass, axis=2) > 0.45 * np.linalg.norm(grass)).astype(np.uint8)
    other = cv2.morphologyEx(other, cv2.MORPH_OPEN, np.ones((int(0.12 * high) | 1, 1), np.uint8))
    _, names, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(other, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    inside = names[max(int(y0) - top, 0):int(y1) - top, max(int(x0) - left, 0):int(x1) - left]
    sizes = np.bincount(inside[inside > 0], minlength=2)
    x, y, w, h, _ = stats[sizes.argmax()]
    new = np.array([left + x, top + y, left + x + w, top + y + h], float)
    beyond = np.maximum(box[:2] - new[:2], new[2:] - box[2:4]) / high
    if sizes.any() and RIGHT[0] <= h / high <= RIGHT[1] and (beyond < FARTHER).all():
        return new
    return np.asarray(box[:4], float) if RIGHT[0] <= (y1 - y0) / high <= RIGHT[1] else None


def _suspects(player, box):
    """Every place that looks at least a little like a person: x0, y0, x1, y1, heat."""
    r, c = np.nonzero((player >= SUSPECT) & (player >= cv2.dilate(player, np.ones((3, 3), np.uint8))))
    dx, dy, w, h = box[:, r, c]
    larger = player.shape[1] * CELL / FRAME_W                     # as in decode(): the usual pixels for every size of picture
    x, y, w, h = (v / larger for v in ((c + dx) * CELL, (r + dy) * CELL, w, h))
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2, player[r, c]], 1).astype(float)


def _cells(box, grow=1.0):
    """The part of the map that a box covers, or this many times as much."""
    middle, half = (box[:2] + box[2:4]) / 2, (box[2:4] - box[:2]) / 2 * grow
    (a, b), (c, d) = np.maximum(np.floor((middle - half) / CELL), 0).astype(int), np.ceil((middle + half) / CELL).astype(int)
    return slice(b, max(d, 0)), slice(a, max(c, 0))


def teach(found, scene, i, image):
    """What is known about one picture: boxes (k, 4), and care, the cells where every other person would be a mistake.

    found: the finder's outputs for this image. None if the list of players does not fit the picture.
    """
    boxes = decode(*found)[0]["players"].astype(float)
    a, b, shown = pairs(boxes, scene, i)
    if not shown.any() or shown[b].sum() < PLAYING * shown.sum():
        return None
    metres, feet, *_ = scene.standing(i)
    high, sure, care = tall(scene, i, metres), [], on_the_pitch(scene, i)
    open_ = np.zeros_like(care)
    for k, who in zip(a, b):
        box = whole(image, boxes[k], high[who]) if max(high[who], boxes[k, 3] - boxes[k, 1]) >= BIG else boxes[k, :4]
        if box is None:
            open_[_cells(boxes[k], 1.5)] = True
        else:
            sure.append(box)
    for who in np.setdiff1d(np.arange(len(feet)), b):             # he is somewhere here, but nobody saw where
        reach = np.array([0.7, 0.8]) * high[who]
        middle = feet[who] - (0, high[who] / 2)
        if (np.abs(middle) < 5000).all():
            open_[_cells(np.r_[middle - reach, middle + reach])] = True
    suspects = _suspects(found[1][0, 0], found[2][0])
    middles = (suspects[:, :2] + suspects[:, 2:4]) / 2
    wrong = things(suspects, Shown(scene, i))
    for box, middle, thing in zip(suspects, middles, wrong):
        if any((s[:2] <= middle).all() and (middle <= s[2:]).all() for s in sure):
            continue                                              # a second mark on a player who has his box
        at = np.array([middle[0], box[3]])
        if thing and (np.linalg.norm(feet - at, axis=1) > 1.4 * high).all():
            care[_cells(box)] = True                              # posts stand on the line, where nothing else is known
        else:
            open_[_cells(box, 1.4)] = True
    return np.reshape(sure, (-1, 4)), care & ~open_


def make(data, out, into, half, locator):
    """Write the pictures of one half. Returns how many there are, how many show the ball, and how many boxes."""
    from onball import runtime
    from onball.engine import BATCH, _tensor, resized
    from training.scene import Scene, pictures
    name, net = f"{number(half):04d}", runtime.load(locator, "cpu", threads=1)
    scene, old = Scene(data, out, half), np.load(out / f"prepared/{name}.npz")
    n = len(scene.window)
    which = np.union1d(old["loc_at"], np.arange(EVERY // 2, n, EVERY))
    blobs, at, boxes, cares = [], [], [], []
    video = zip(which, pictures(out / f"rendered/match_{name}.mp4", which))
    while batch := [x for _, x in zip(range(BATCH), video)]:
        images = [resized(image, net.picture)[..., ::-1] for _, image in batch]
        outputs = net({"image": _tensor(images + images[:1] * (BATCH - len(images)))})
        for k, (i, image) in enumerate(batch):
            known = teach([o[k:k + 1] for o in outputs], scene, i, image)
            if known is None:
                continue
            blobs.append(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes())
            at.append(i)
            boxes.append(np.concatenate([known[0], np.full((PEOPLE, 4), np.nan)])[:PEOPLE])
            cares.append(known[1])
    into.mkdir(parents=True, exist_ok=True)
    (into / f"{name}.loc").write_bytes(b"".join(blobs))
    ball = np.isin(at, old["loc_at"])
    np.savez(into / f"{name}.npz", loc_ends=np.cumsum([len(b) for b in blobs]), loc_at=np.array(at), loc_boxes=np.float32(boxes),
             loc_known=np.c_[ball, np.ones(len(at), bool)], loc_care=np.array(cares), xy=old["xy"], seen=old["seen"])
    return len(at), int(ball.sum()), int(np.isfinite(boxes)[..., 0].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("into", type=Path)
    ap.add_argument("--locator", type=Path, default=Path("models/locator.onnx"))
    ap.add_argument("--halves", nargs="+", required=True)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    for half in a.halves:
        print(half, "pictures, with the ball, boxes:", *make(a.data, a.out, a.into, half, a.locator), flush=True)


if __name__ == "__main__":
    main()
