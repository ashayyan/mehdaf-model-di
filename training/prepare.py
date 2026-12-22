"""Turn rendered matches into training material: small JPEGs and exact targets.

python -m training.prepare RENDERED_FOLDER OUT_FOLDER [--watch N]   # --watch: keep going until N matches are done
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from onball.schema import ACTIONS, FPS, FRAME_H, FRAME_W, LENGTHS, OVER_H, OVER_W, RESTARTS
from sim.camera import player_boxes, project
from sim.events import derive_events

STORE = 192            # stored crop, larger than the network's so training can shift it
LOCATOR_EVERY = 15     # one image in this many is kept for the locator
RARE = ("shot", "save", "block", "clearance", "interception", "tackle", "pass", "carry")


def event_targets(events, n):
    """Per-image answers. action 0 = nothing; -1 anywhere else = do not train on this."""
    t = dict(action=np.zeros(n, np.int8), offset=np.zeros(n, np.float32),
             **{k: np.full(n, -1, np.int8) for k in ("length", "success", "on_target", "restart")})

    def put(at, e, centre):
        t["action"][at], t["offset"][at] = 1 + ACTIONS.index(e["type"]), (centre - at) / FPS
        t["length"][at] = -1 if e["length"] is None else LENGTHS.index(e["length"])
        t["success"][at] = -1 if e["success"] is None or e["type"] not in ("pass", "carry", "tackle") else e["success"]
        t["on_target"][at] = -1 if e["on_target"] is None else e["on_target"]
        if e["type"] in ("pass", "shot"):
            t["restart"][at] = 0 if e["setpiece"] is None else 1 + RESTARTS.index(e["setpiece"])

    events = sorted((e for e in events if 0 <= e["frame"] < n), key=lambda e: RARE.index(e["type"]))
    for e in events:            # own image first, or the nearest free one when two actions share it
        for at in (e["frame"], e["frame"] + 1, e["frame"] - 1):
            if 0 <= at < n and t["action"][at] == 0:
                put(at, e, e["frame"])
                break
    for e in events:
        for at in (e["frame"] - 1, e["frame"] + 1):
            if 0 <= at < n and t["action"][at] == 0:
                put(at, e, e["frame"])
    return t


def frame_targets(ball, players, kits):
    """(n, 10): ball x, y, height, speed; distance, shirt colour (3) and keeper flag of the nearest player; control."""
    n = len(ball)
    flat = players.reshape(n, 22, 2)
    d = np.linalg.norm(flat - ball[:, None, :2], axis=2)
    who = d.argmin(1)
    dist = d[np.arange(n), who]
    keeper = who % 11 == 0
    colour = np.array(kits["bgr"], float)[np.where(keeper, 2 + who // 11, who // 11)] / 255
    speed = np.linalg.norm(np.gradient(ball, axis=0), axis=1) * FPS
    return np.column_stack([ball[:, 0] / 55, ball[:, 1] / 36, np.clip(ball[:, 2] / 3, 0, 2), np.clip(speed / 30, 0, 1.5),
                            np.clip(dist / 5, 0, 1), colour, keeper, (dist < 1.5) & (ball[:, 2] < 2)]).astype(np.float32)


def _jpeg(img, q):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def window(xy, size):
    """Centre of a size x size window as near to xy as fits inside the picture."""
    half = size // 2
    return np.clip(np.round(xy), half, [FRAME_W - half, FRAME_H - half]).astype(int)


def _cut(img, at, size):
    x, y = at - size // 2
    return img[y:y + size, x:x + size]


def prepare(base, out):
    base, out = Path(base), Path(out)
    rec, meta = dict(np.load(base.with_suffix(".npz"))), json.loads(base.with_suffix(".json").read_text())
    n, seed = meta["frames"], meta["seed"]
    rng = np.random.default_rng(seed)
    xy = np.array([project(rec["camera"][i], rec["ball"][i:i + 1], FRAME_W, FRAME_H)[0] for i in range(n)])
    seen = np.isfinite(xy).all(1) & (xy >= 0).all(1) & (xy[:, 0] < FRAME_W) & (xy[:, 1] < FRAME_H)
    centre = np.clip(np.nan_to_num(xy, nan=0.0), 0, [FRAME_W - 1, FRAME_H - 1])
    at = window(centre, STORE)
    blobs, ends, loc_blobs, loc_ends, loc_at = [], [], [], [], []
    cap, start = cv2.VideoCapture(str(base.with_suffix(".mp4"))), int(rng.integers(LOCATOR_EVERY))
    for i in range(n):
        ok, img = cap.read()
        if not ok:
            raise ValueError(f"{base}: only {i} of {n} images")
        for b in (_jpeg(_cut(img, at[i], STORE), 92),
                  _jpeg(cv2.resize(img, (OVER_W, OVER_H), interpolation=cv2.INTER_AREA), 90)):
            blobs.append(b)
            ends.append(len(b))
        if i % LOCATOR_EVERY == start:
            loc_blobs.append(_jpeg(img, 93))
            loc_ends.append(len(loc_blobs[-1]))
            loc_at.append(i)
    events = [e for e in derive_events(rec, FPS) if seen[e["frame"]]]
    boxes = np.array([np.concatenate([player_boxes(rec["camera"][i], rec["players"][i, t], FRAME_W, FRAME_H)
                                      for t in (0, 1)]) for i in loc_at], np.float32)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{seed:04d}.img").write_bytes(b"".join(blobs))
    (out / f"{seed:04d}.loc").write_bytes(b"".join(loc_blobs))
    with open(out / f"{seed:04d}.events.json", "w") as f:
        json.dump(events, f, default=float)
    np.savez(out / f"{seed:04d}.npz", ends=np.cumsum(ends), loc_ends=np.cumsum(loc_ends), loc_at=np.array(loc_at),
             loc_boxes=boxes, xy=centre.astype(np.float32), at=at, seen=seen, facts=frame_targets(rec["ball"], rec["players"],
                                                                                         meta["kits"]),
             **event_targets(events, n))
    return n, len(events)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rendered", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--watch", type=int, default=0)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    while True:
        for meta in sorted(a.rendered.glob("match_*.json")):
            if not (a.out / f"{meta.stem[6:]}.npz").exists():
                print(meta.stem, *prepare(meta.with_suffix(""), a.out), flush=True)
        if len(list(a.out.glob("*.npz"))) >= a.watch:
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
