"""Label people and ball in still pictures with a strong open detector, for training the small finder.

    python -m training.teacher WEIGHTS PICTURES OUT.npz [--far ROW] [--threads 1]

WEIGHTS is a folder with a D-FINE model trained on COCO (Apache-2.0, e.g. ustc-community/dfine-xlarge-obj2coco: config.json
and model.safetensors); it needs the package transformers. PICTURES is a folder of NNN.jpg, all of one size.
OUT.npz: boxes (N, 40, 4) and ball (N, 2) in pixels of the 640x360 picture, NaN where there is none; ball_known (N,);
open (N, 45, 80), the cells where nobody can say. Everything here is only what the detector says: look at it, and put
corrections made by eye on top with correct(). The ball stays unknown wherever the detector is not very sure.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from onball.schema import FRAME_H, FRAME_W

PERSON, BALL = 0, 32                  # COCO classes in the order of the network
KEEP = {PERSON: 0.1, BALL: 0.03}      # raw places kept; choose() is stricter
# How the picture is looked at: width and height of a tile, its overlap, how much it is enlarged, rows it covers (0 to 1).
PASSES = ((1920, 1088, 0, 0.5, (0, 1)),            # the whole picture made small: big people near the camera
          (960, 544, 160, 1.0, (0.497, 1)),        # the lower half as it is
          (720, 368, 110, 1.5, (0.055, 0.634)))    # the upper half enlarged: far players and linesmen; no sky
EDGE = 3                              # pixels: a box so near to an inner side of its tile is a cut person
SAME, INSIDE = 0.55, 0.8              # overlap (IoU), or part of the smaller box, that means one person seen twice
PERSON_MIN = 0.35
BALL_MIN = 0.6
MOST, CELL = 40, 8                    # boxes per picture, pixels per cell of the map "open"


def starts(length, tile, overlap):
    """Where tiles begin that cover a length with at least this overlap, evenly spread."""
    if length <= tile:
        return [0]
    n = int(np.ceil((length - tile) / (tile - overlap))) + 1
    return [int(round(x)) for x in np.linspace(0, length - tile, n)]


def tiles(width, height, passes=PASSES):
    """[(x, y, w, h, scale)] in pixels of the picture."""
    out = []
    for w, h, overlap, scale, (top, bottom) in passes:
        y0, y1 = int(top * height), int(bottom * height)
        out += [(x, y0 + y, min(w, width), min(h, y1 - y0), scale)
                for y in starts(y1 - y0, h, overlap) for x in starts(width, w, overlap)]
    return out


def uncut(boxes, tile, width, height):
    """Which boxes are not cut by a side of their tile that lies inside the picture."""
    x, y, w, h = tile[:4]
    return (((boxes[:, 0] > x + EDGE) | (x == 0)) & ((boxes[:, 1] > y + EDGE) | (y == 0))
            & ((boxes[:, 2] < x + w - EDGE) | (x + w >= width)) & ((boxes[:, 3] < y + h - EDGE) | (y + h >= height)))


def overlaps(a, b):
    """IoU and the shared part of the smaller box, both (len(a), len(b))."""
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    side = np.minimum(a[..., 2:4], b[..., 2:4]) - np.maximum(a[..., :2], b[..., :2])
    both = np.clip(side, 0, None).prod(-1)
    one, other = (a[..., 2:4] - a[..., :2]).prod(-1), (b[..., 2:4] - b[..., :2]).prod(-1)
    return both / np.maximum(one + other - both, 1e-9), both / np.maximum(np.minimum(one, other), 1e-9)


def merge(found, same=SAME, inside=INSIDE):
    """Rows x0 y0 x1 y1 score from all tiles -> one row per thing, the surest first.

    A box that lies inside another is part of the same person only when it is much smaller than it or nearly the same:
    two people behind each other have boxes of about the same height with their feet at different heights.
    """
    found = found[np.argsort(-found[:, 4], kind="stable"), :5]
    kept = []
    for row in found:
        if kept:
            iou, part = overlaps(row[None], np.array(kept))
            tall = np.minimum(row[3] - row[1], np.array(kept)[:, 3] - np.array(kept)[:, 1])
            tall = tall / np.maximum(row[3] - row[1], np.array(kept)[:, 3] - np.array(kept)[:, 1])
            if ((iou[0] >= same) | ((part[0] >= inside) & (tall < 0.75))).any():
                continue
        kept.append(row)
    return np.array(kept, np.float32).reshape(-1, 5)


class Teacher:
    """The detector. look(picture) -> {PERSON: rows, BALL: rows}, rows x0 y0 x1 y1 score tile, in its pixels, not merged."""

    def __init__(self, weights, threads=1):
        import torch
        from transformers import DFineForObjectDetection
        torch.set_num_threads(threads)
        self.torch = torch
        net = DFineForObjectDetection.from_pretrained(str(weights), use_safetensors=True, local_files_only=True).eval()
        self.net = net.to(memory_format=torch.channels_last)          # twice as fast on a processor

    def look(self, picture, passes=PASSES):
        height, width = picture.shape[:2]
        out = {kind: [np.zeros((0, 6), np.float32)] for kind in KEEP}
        for k, tile in enumerate(tiles(width, height, passes)):
            x, y, w, h, scale = tile
            part = picture[y:y + h, x:x + w, ::-1]
            size = [max(32, int(round(s * scale / 32)) * 32) for s in (w, h)]     # the network wants multiples of 32
            how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            part = cv2.resize(part, size, interpolation=how)
            image = self.torch.from_numpy(part.transpose(2, 0, 1).copy()).float()[None] / 255
            image = image.contiguous(memory_format=self.torch.channels_last)
            with self.torch.inference_mode(), self.torch.autocast("cpu", self.torch.bfloat16):
                said = self.net(image)
            sure, box = said.logits[0].float().sigmoid().numpy(), said.pred_boxes[0].float().numpy()
            box = np.concatenate([box[:, :2] - box[:, 2:] / 2, box[:, :2] + box[:, 2:] / 2], 1) * [w, h, w, h] + [x, y, x, y]
            for kind, least in KEEP.items():
                good = (sure[:, kind] >= least) & uncut(box, tile, width, height)
                out[kind].append(np.column_stack([box[good], sure[good, kind], np.full(good.sum(), k)]).astype(np.float32))
        return {kind: np.concatenate(rows) for kind, rows in out.items()}


def small(places, size=(1920, 1080)):
    """Pixels of the large picture -> pixels of the 640x360 picture (pixel centres). places (..., 2 or 4): x y (x y)."""
    places = np.asarray(places, float)
    scale = np.tile([FRAME_W / size[0], FRAME_H / size[1]], places.shape[-1] // 2)
    return (places + 0.5) * scale - 0.5


def choose(rows, inside, person_min=PERSON_MIN, maybe_min=0.2):
    """Merged rows of people -> boxes to teach, and boxes where nobody can say.

    inside(rows) -> bool per row: stands on the pitch or near its lines. People elsewhere are not to be taught, neither as
    people nor as background; a faint sight near the pitch the same, unless it is a part of a sure person.
    """
    near = np.asarray(inside(rows), bool)
    sure = rows[near & (rows[:, 4] >= person_min)]
    faint = rows[near & (rows[:, 4] < person_min) & (rows[:, 4] >= maybe_min)]
    if len(sure) and len(faint):
        faint = faint[overlaps(faint, sure)[1].max(1) < 0.5]
    return sure, np.concatenate([faint, rows[~near & (rows[:, 4] >= person_min)]])


def open_cells(maybe, sure, shape=(FRAME_H // CELL, FRAME_W // CELL)):
    """The cells touched by the first boxes (640x360 pixels) and not by the middle of a sure box."""
    out = np.zeros(shape, bool)
    for x0, y0, x1, y1 in np.asarray(maybe, float).reshape(-1, 4):
        r0, r1 = np.clip([np.floor((y0 + .5) / CELL), np.ceil((y1 + .5) / CELL)], 0, shape[0]).astype(int)
        c0, c1 = np.clip([np.floor((x0 + .5) / CELL), np.ceil((x1 + .5) / CELL)], 0, shape[1]).astype(int)
        out[r0:r1, c0:c1] = True
    for x0, y0, x1, y1 in np.asarray(sure, float).reshape(-1, 4):
        r, c = int(((y0 + y1) / 2 + .5) // CELL), int(((x0 + x1) / 2 + .5) // CELL)
        if 0 <= r < shape[0] and 0 <= c < shape[1]:
            out[r, c] = False
    return out


def correct(boxes, away=(), more=()):
    """Corrections made by eye: takes out the box that holds each place of away (x y; of several the one whose middle is
    nearest) and puts the boxes of more in."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    for x, y in away:
        held = (boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y) & (y <= boxes[:, 3])
        if not held.any():
            raise ValueError(f"no box at {x}, {y}")
        far = np.hypot((boxes[:, 0] + boxes[:, 2]) / 2 - x, (boxes[:, 1] + boxes[:, 3]) / 2 - y)
        boxes = np.delete(boxes, np.where(held, far, np.inf).argmin(), 0)
    return np.concatenate([boxes, np.asarray(more, np.float32).reshape(-1, 4)])


def pack(people, balls, known, opened):
    """The arrays of a clip. people: a list of (K, 4); balls (N, 2) with NaN; known (N,); opened (N, 45, 80)."""
    boxes = np.full((len(people), MOST, 4), np.nan, np.float32)
    for row, b in zip(boxes, people):
        if len(b) > MOST:
            raise ValueError(f"{len(b)} people in one picture, there is room for {MOST}")
        row[:len(b)] = b
    return dict(boxes=boxes, ball=np.asarray(balls, np.float32), ball_known=np.asarray(known, bool), open=np.asarray(opened, bool))


def label(rows, balls, size, far=0):
    """The rows of one picture -> its people, ball, ball_known and open cells. People whose feet are above the row far
    (pixels) stand outside the ground. When there is no room for all, the least sure ones are left open."""
    sure, maybe = choose(merge(rows), lambda r: r[:, 3] > far)
    sure, maybe = sure[:MOST], np.concatenate([maybe, sure[MOST:]])
    people = small(sure[:, :4], size)
    balls = merge(balls)
    good = len(balls) > 0 and balls[0, 4] >= BALL_MIN
    ball = small((balls[0, :2] + balls[0, 2:4]) / 2, size) if good else (np.nan, np.nan)
    return people, ball, good, open_cells(small(maybe[:, :4], size), people)


def main(argv=None):
    ask = argparse.ArgumentParser(description="Label people and ball in still pictures with a strong open detector")
    ask.add_argument("weights")
    ask.add_argument("pictures")
    ask.add_argument("out")
    ask.add_argument("--far", type=float, default=0, help="people with their feet above this pixel row are outside")
    ask.add_argument("--threads", type=int, default=1)
    given = ask.parse_args(argv)
    files = sorted(f for f in Path(given.pictures).glob("*.jpg") if f.stem.isdigit())
    if not files:
        ask.error(f"no NNN.jpg in {given.pictures}")
    cv2.setNumThreads(given.threads)
    teacher = Teacher(given.weights, given.threads)
    said = []
    for file in files:
        picture = cv2.imread(str(file))
        found = teacher.look(picture)
        said.append(label(found[PERSON], found[BALL], picture.shape[1::-1], given.far))
        print(file.stem, len(said[-1][0]), "people", "ball" if said[-1][2] else "", flush=True)
    np.savez_compressed(given.out, **pack(*zip(*said)))


if __name__ == "__main__":
    main()
