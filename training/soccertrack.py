"""Turn SoccerTrack v2 (real matches filmed by a camera that sees the whole pitch) into training material.

python -m training.soccertrack DATA OUT --minutes 25 --halves 118576_1st 118576_2nd ...

DATA has the folders of https://huggingface.co/datasets/atomscott/soccertrack-v2 (CC BY 4.0): bas, ball, raw and videos,
and gsr with the player boxes as NUMBER_HALF.npz. OUT gets rendered/match_NUMBER.mp4 and prepared/NUMBER.* as the
simulator's matches have them.

On a picture of the whole pitch a player is too small for the networks, so a window follows the play as a cameraman
would. The ball of the data set is a rough track on the ground. It is only a hint: the finder looks around it at full
sharpness, and the likeliest path near the hint is taken.
"""
import argparse
import csv
import io
import json
import pickle
import zipfile
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from onball.schema import FPS, FRAME_H, FRAME_W, OVER_H, OVER_W, length_label, new_event
from onball.targets import event_targets
from training.prepare import LOCATOR_EVERY, STORE, _cut, _jpeg, window

# the data set's own split; numbers as in training.clips: 800-899 for checks, 900-999 for the final exam
NUMBERS = {m: n for n, m in ((850, "117093"), (852, "132877"), (950, "128057"), (952, "132831"),
                             *((1000 + 2 * i, m) for i, m in enumerate(("117092", "118575", "118576", "118577", "118578",
                                                                        "128058"))))}
SOURCE_FPS, EVERY = 25, 2
KICKS = {"PASS", "HIGH PASS", "CROSS", "THROW IN", "FREE KICK", "HEADER"}
CARRY_M = 5.0
SAME_MS = 600                 # an entry of the raw export this near to an action of the same player is about that action
SAVE_S = 3.0                  # a save comes this soon after a shot
LOOKS = (640, 960)            # widths of the windows in which the finder looks for the ball


# ---- what happened

def number(half):
    return NUMBERS[half[:6]] + half.endswith("2nd")


def _kinds(entry):
    return set(entry["event_types"].split())


def _any(kinds, *starts):
    return any(k.startswith(starts) for k in kinds)


def _shift(actions, entries):
    """The clock of the raw export minus the clock of the video, in ms."""
    gaps = [int(e["event_time"]) - int(a["position"]) for a in actions if a["label"] in ("PASS", "HIGH PASS")
            for e in entries if e["player_id"] == str(a.get("player_id")) and _any(_kinds(e), "passSucceeded", "passFailed")]
    values, counts = np.unique(np.round(np.array(gaps) / 80), return_counts=True)
    best = values[counts.argmax()] * 80
    return float(np.median([g for g in gaps if abs(g - best) < 400]))


def _metres(entry):
    try:
        return float(np.hypot((float(entry["relative_x"]) - float(entry["x"])) * 105,
                              (float(entry["relative_y"]) - float(entry["y"])) * 68))
    except ValueError:
        return None


def _restart(kinds):
    for start, name in (("cornerKick", "corner"), ("goalKick", "goal_kick"), ("throwIn", "throw_in"),
                        ("penaltyKick", "penalty"), ("freeKick", "free_kick")):
        if _any(kinds, start):
            return name
    return None


def read_events(actions, entries, ball):
    """Actions of one half -> (events, unclear). actions and entries are rows of the two files, ball is (n, 2) metres.

    unclear are runs too short to be a carry: neither right nor wrong. Teams are 0 for left and 1 for right.
    """
    actions = sorted(actions, key=lambda a: int(a["position"]))
    shift = _shift(actions, entries)
    entries = [dict(e, ms=int(e["event_time"]) - shift, kinds=_kinds(e)) for e in entries if e["player_id"]]
    side = {}
    for a in actions:
        side.setdefault(str(a.get("player_id")), []).append(a["team"] == "right")
    side = {p: int(np.mean(v) > 0.5) for p, v in side.items()}
    events, unclear, used = [], [], set()

    def add(kind, ms, player, team, **more):
        if team is None or any(e["type"] == kind and e["player"] == player and abs(e["time_s"] - ms / 1000) < 0.4
                               for e in events):
            return
        events.append(dict(new_event(kind, ms / 1000, player=player, source="user", **more), team=team,
                           frame=int(round(ms / 1000 * FPS))))

    def won(kinds, ms, player, team):
        if _any(kinds, "intercept", "cutoff"):
            add("interception", ms, player, team, success=True)

    kickoff = True
    for i, a in enumerate(actions):
        ms, player, team, label = int(a["position"]), str(a.get("player_id")), int(a["team"] == "right"), a["label"]
        near = [(abs(e["ms"] - ms), k) for k, e in enumerate(entries) if e["player_id"] == player
                and abs(e["ms"] - ms) <= SAME_MS]
        entry = entries[min(near)[1]] if near else None
        kinds = entry["kinds"] if entry else set()
        after = actions[i + 1] if i + 1 < len(actions) else None
        if entry and label != "OUT":
            used.add(min(near)[1])
            won(kinds, ms, player, team)
        if label in ("SHOT", "GOAL"):
            add("shot", ms, player, team, setpiece=_restart(kinds),
                on_target=True if label == "GOAL" or _any(kinds, "shotOnTarget", "goal") else False if entry else None)
        elif label in KICKS and _any(kinds, "clearance", "aerialClearance"):
            metres = _metres(entry)
            add("clearance", ms, player, team, length=None if metres is None else length_label(metres))
        elif label in KICKS and not (label == "HEADER" and not _any(kinds, "pass")):
            metres = _metres(entry) if entry else None
            restart = {"THROW IN": "throw_in"}.get(label) or _restart(kinds) or ("free_kick" if label == "FREE KICK" else None)
            won_through = _any(kinds, "passSucceeded", "crossSucceeded", "goalKickSucceeded")
            lost = _any(kinds, "passFailed", "crossFailed", "goalKickFailed")
            add("pass", ms, player, team, setpiece="kickoff" if kickoff and restart is None else restart,
                length=None if metres is None else length_label(metres), success=True if won_through else False if lost else None)
        elif label == "DRIVE":
            here = min(int(ms / 1000 * SOURCE_FPS), len(ball) - 1)
            there = min(int(int(after["position"]) / 1000 * SOURCE_FPS), len(ball) - 1) if after else here
            if np.linalg.norm(ball[there] - ball[here]) >= CARRY_M:
                add("carry", ms, player, team, success=after["team"] == a["team"])
            else:
                unclear.append(dict(type="carry", time_s=ms / 1000, frame=int(round(ms / 1000 * FPS))))
        elif label == "PLAYER SUCCESSFUL TACKLE":
            add("tackle", ms, player, team, success=True)
        elif label == "BALL PLAYER BLOCK":
            add("block", ms, player, team, success=True)
        if label not in ("OUT",):
            kickoff = label == "GOAL"
    shots = [e for e in events if e["type"] == "shot"]
    for k, e in enumerate(entries):
        ms, player, team, kinds = e["ms"], e["player_id"], side.get(e["player_id"]), e["kinds"]
        if ms < 0 or ms / 1000 * SOURCE_FPS >= len(ball):
            continue
        if _any(kinds, "save") and any(0 <= ms / 1000 - s["time_s"] < SAVE_S and s["team"] != team for s in shots):
            add("save", ms, player, team, success=True)
        if k in used:
            continue
        won(kinds, ms, player, team)
        if _any(kinds, "tackleSucceeded", "tackleFailed"):
            add("tackle", ms, player, team, success=_any(kinds, "tackleSucceeded"))
        if _any(kinds, "clearance", "aerialClearanceSucceeded"):
            add("clearance", ms, player, team)
        if _any(kinds, "block"):
            add("block", ms, player, team, success=True)
    return sorted(events, key=lambda e: e["frame"]), unclear


# ---- where the ball is

class _OnlyNumbers(pickle.Unpickler):
    """A pickle can run any program. This reader takes numpy arrays and nothing else."""

    def find_class(self, module, name):
        if (module.replace("_core", "core"), name) not in {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
                                                            ("numpy", "dtype"), ("numpy.core.multiarray", "scalar")}:
            raise ValueError(f"not a table of numbers: {module}.{name}")
        return super().find_class(module, name)


def read_table(path):
    """An .npz that may hold arrays of objects."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            f = io.BytesIO(z.read(name))
            version = np.lib.format.read_magic(f)
            read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            if read(f)[2].hasobject:
                out[name[:-4]] = _OnlyNumbers(f).load()
            else:
                f.seek(0)
                out[name[:-4]] = np.lib.format.read_array(f, allow_pickle=False)
    return out


def to_picture(camera, metres):
    """Places on the pitch, from its middle, to pixels of the panorama."""
    points = np.c_[metres[:, 0] + 52.5, metres[:, 1] + 34, np.zeros(len(metres))].reshape(-1, 1, 3).astype(float)
    turn, move = (np.array(camera[k].ravel().tolist(), float).ravel()[:3] for k in ("rvecs", "tvecs"))
    return cv2.fisheye.projectPoints(points, turn, move, camera["K"].astype(float), camera["D"].astype(float))[0].reshape(-1, 2)


def fill(track):
    """Bridge unknown rows."""
    at, ok = np.arange(len(track)), np.isfinite(track).all(1)
    if not ok.any():
        raise ValueError("the track is empty")
    return np.stack([np.interp(at, at[ok], track[ok, k]) for k in range(track.shape[1])], 1)


def smooth(track, images):
    return cv2.GaussianBlur(np.float32(track), (1, 2 * int(3 * images) + 1), sigmaX=1, sigmaY=images,
                            borderType=cv2.BORDER_REPLICATE).reshape(len(track), -1)


def follow(places, hint, tall):
    """The likeliest path through places (k, 3: x, y, confidence) near the hint. Rows are x, y or NaN.

    tall is the height of a player in pixels at that spot, the measure for all distances.
    """
    miss, before, back, out = 2.2, None, [], []
    for found, h, t in zip(places, hint, tall):
        k = len(found)
        cost = np.r_[-np.log(np.clip(found[:, 2], 1e-3, 1)) + 0.5 * (np.linalg.norm(found[:, :2] - h, axis=1) / (1.2 * t)) ** 2,
                     miss]
        if before is not None:
            xy, sums = before
            step = np.zeros((k + 1, len(sums)))
            step[:k, :-1] = np.minimum(np.linalg.norm(found[:, None, :2] - xy, axis=2) / (0.8 * t), 3)
            step[:k, -1] = step[-1, :-1] = 0.5
            step += sums
            back.append(step.argmin(1))
            cost = cost + step.min(1)
        before = found[:, :2], cost
    at = int(before[1].argmin()) if before else 0
    for i in range(len(places) - 1, -1, -1):
        out.append(places[i][at, :2] if at < len(places[i]) else (np.nan, np.nan))
        at = int(back[i - 1][at]) if i else 0
    return np.array(out[::-1], float).reshape(-1, 2)


def camera_path(ball, crowd, tall, size, rng):
    """(n, 3): left, top and width of a 16:9 window that follows the play, not quite steady.

    It is closer in where the players are small, so that they are about as tall in every picture.
    """
    n = len(ball)
    slow = lambda: smooth(rng.normal(size=(n, 1)), 60)[:, 0] * np.sqrt(2 * np.sqrt(np.pi) * 60)     # about -2 to 2
    wide = np.clip(smooth(tall[:, None], 25)[:, 0] * (rng.uniform(21, 26) + 1.5 * slow()), 640, 1600)
    high = wide * FRAME_H / FRAME_W
    middle = smooth(0.65 * ball + 0.35 * crowd, 15) + np.stack([0.04 * wide * slow(), 0.04 * high * slow()], 1)
    half = np.stack([wide, high], 1) / 2
    middle = np.clip(middle, ball - 0.88 * half, ball + 0.88 * half)          # the ball stays in the picture
    left = np.clip(middle - half, 0, np.maximum(np.array(size) - 2 * half, 0))
    return np.c_[left, wide]


# ---- the pictures

def _look(net, pictures, hints, width):
    """The finder's places for the ball in windows of this width around the hints, in pixels of the panorama."""
    from onball.engine import BATCH, _tensor
    from onball.locate import decode
    high, cuts, corners = width * 9 // 16, [], []
    for img, h in zip(pictures, hints):
        x, y = np.clip(h - [width / 2, high / 2], 0, [img.shape[1] - width, img.shape[0] - high]).astype(int)
        cut = img[y:y + high, x:x + width]
        cuts.append(cut if width == FRAME_W else cv2.resize(cut, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA))
        corners.append((x, y))
    found = decode(*net({"image": _tensor(cuts + [cuts[-1]] * (BATCH - len(cuts)))}))
    return [np.c_[f["ball"][:, :2] * width / FRAME_W + c, f["ball"][:, 2]] for f, c in zip(found, corners)]


def film(video, out, hint, path, locator):
    """Write what the window sees as a small video and return the places for the ball, one list for each look."""
    import av

    from onball.engine import BATCH
    cap, places = cv2.VideoCapture(str(video)), [[] for _ in LOOKS]
    part = out.with_suffix(".part.mp4")
    with av.open(str(part), "w") as box:
        stream = box.add_stream("libx264", rate=25, options={"crf": "20", "preset": "veryfast", "threads": "1"})
        stream.codec_context.width, stream.codec_context.height = FRAME_W, FRAME_H
        stream.codec_context.pix_fmt = "yuv420p"
        for start in range(0, len(hint), BATCH):
            pictures = []
            for i in range(start, min(start + BATCH, len(hint))):
                ok, img = cap.read()
                if not ok:
                    break
                cap.grab()
                pictures.append(img)
                x, y, w = np.round(path[i]).astype(int)
                cut = img[y:y + round(w * FRAME_H / FRAME_W), x:x + w]
                frame = av.VideoFrame.from_ndarray(cv2.resize(cut, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA), "bgr24")
                frame.pts, frame.time_base = EVERY * i, Fraction(1, SOURCE_FPS)
                box.mux(stream.encode(frame))
            for look, width in zip(places, LOOKS):
                if pictures:
                    look += _look(locator, pictures, hint[start:start + len(pictures)], width)
            if len(pictures) < BATCH:
                break
        box.mux(stream.encode())
    part.replace(out)
    return places


def convert(data, out, half, minutes, locator_file):
    """One half of a match. Returns (images, events, share of images with the ball)."""
    from onball import runtime
    cv2.setNumThreads(1)
    match, name, rng = half[:6], f"{number(half):04d}", np.random.default_rng(number(half))
    track = np.load(data / f"ball/{half}_ball.npz")
    people = dict(np.load(data / f"gsr/{half}.npz"))
    video = next((data / "videos").glob(f"**/{match}_panorama_{half[7:]}_half.mp4"))
    cap = cv2.VideoCapture(str(video))
    size, frames = (int(cap.get(3)), int(cap.get(4))), min(int(cap.get(7)), len(track["x"]), int(minutes * 60 * SOURCE_FPS))
    cap.release()
    metres = np.c_[track["x"], track["y"]].astype(float)
    camera = read_table(data / f"raw/{match}/{match}_camera_intrinsics.npz")
    hint = smooth(fill(to_picture(camera, fill(metres))), 3)[:frames:EVERY].astype(float)
    hint = np.clip(hint, 0, np.array(size) - 1)
    n = len(hint)
    middle = people["box"][:, :2] + people["box"][:, 2:] / 2
    crowd, tall = np.full((n, 2), np.nan), np.full(n, np.nan)
    order = np.argsort(people["frame"], kind="stable")
    starts = np.searchsorted(people["frame"][order], np.arange(n) * EVERY + 1)
    ends = np.searchsorted(people["frame"][order], np.arange(n) * EVERY + 1, "right")
    for i, (a, b) in enumerate(zip(starts, ends)):
        if b - a >= 12:
            who = order[a:b]
            crowd[i] = np.median(middle[who], 0)
            near = np.argsort(np.abs(middle[who, 1] - hint[i, 1]))[:3]
            tall[i] = np.median(people["box"][who[near], 3])
    crowd, tall = fill(crowd), np.clip(fill(tall[:, None])[:, 0], 28, 160)
    path = camera_path(hint, crowd, tall, size, rng)

    for f in ("rendered", "prepared"):
        (out / f).mkdir(parents=True, exist_ok=True)
    small = out / f"rendered/match_{name}.mp4"
    places = film(video, small, hint, path, runtime.load(locator_file, "cpu", threads=1))
    n = len(places[0])
    ball = follow([np.concatenate(p) for p in zip(*places)], hint[:n], tall[:n])
    alone = [follow(p, hint[:n], tall[:n]) for p in places]
    apart = [np.linalg.norm(a - ball, axis=1) for a in alone]
    sure = np.all([d < 0.25 * tall[:n] for d in apart], 0)          # both looks say the same

    actions = json.loads((data / f"bas/{match}/{match}_12_class_events.json").read_text())["actions"]
    with open(data / f"raw/{match}/{match}_player_nodes.csv", encoding="utf8") as f:
        entries = list(csv.DictReader(f))
    first = half.endswith("1st")
    events, unclear = read_events([a for a in actions if a["gameTime"][0] == ("1" if first else "2")],
                                  [e for e in entries if e["event_period"] == ("FIRST_HALF" if first else "SECOND_HALF")],
                                  fill(metres))
    events, unclear = ([e for e in x if e["frame"] < n] for x in (events, unclear))
    scale = FRAME_W / path[:n, 2:]
    seen = np.isfinite(ball).all(1)
    xy = (np.where(seen[:, None], ball, hint[:n]) - path[:n, :2]) * scale
    seen &= (xy >= 0).all(1) & (xy[:, 0] < FRAME_W) & (xy[:, 1] < FRAME_H)
    _store(small, out / f"prepared/{name}", np.clip(xy, 0, [FRAME_W - 1, FRAME_H - 1]), seen, sure & seen, events, unclear, rng)
    return n, len(events), round(float(seen.mean()), 3), round(float((sure & seen).mean()), 3)


def answers(events, unclear, n):
    """Targets for each image. An action of -1 means that nobody can say: do not train on it."""
    t = event_targets(events, n)
    for e in unclear:
        spot = slice(max(e["frame"] - 1, 0), e["frame"] + 2)
        t["action"][spot] = np.where(t["action"][spot] == 0, -1, t["action"][spot])
    return t


def _store(video, base, xy, seen, sure, events, unclear, rng):
    """The files that training.prepare makes for a simulated match."""
    n, at = len(xy), window(xy, STORE)
    cap, start = cv2.VideoCapture(str(video)), int(rng.integers(LOCATOR_EVERY))
    blobs, ends, loc_blobs, loc_ends, loc_at = [], [], [], [], []
    for i in range(n):
        ok, img = cap.read()
        if not ok:
            raise ValueError(f"{video}: only {i} of {n} images")
        for b in (_jpeg(_cut(img, at[i], STORE), 86), _jpeg(cv2.resize(img, (OVER_W, OVER_H), interpolation=cv2.INTER_AREA), 82)):
            blobs.append(b)
            ends.append(len(b))
        if i % LOCATOR_EVERY == start and sure[i]:
            loc_blobs.append(_jpeg(img, 93))
            loc_ends.append(len(loc_blobs[-1]))
            loc_at.append(i)
    base.with_suffix(".img").write_bytes(b"".join(blobs))
    base.with_suffix(".loc").write_bytes(b"".join(loc_blobs))
    base.with_suffix(".events.json").write_text(json.dumps(events + [dict(e, unclear=True) for e in unclear], default=float))
    np.savez(base.with_suffix(".npz"), ends=np.cumsum(ends), loc_ends=np.cumsum(loc_ends), loc_at=np.array(loc_at, int),
             loc_boxes=np.full((len(loc_at), 1, 4), np.nan, np.float32), loc_known=np.array([True, False]),
             xy=xy.astype(np.float32), at=at, seen=seen, facts=np.full((n, 10), np.nan, np.float32),
             **answers(events, unclear, n))


def convert_clip(data, out, match):
    """A four-minute clip with exact player boxes, for the finder only. Its ball is not known."""
    cv2.setNumThreads(1)
    name = NUMBERS[match] + (10 if NUMBERS[match] < 1000 else 100)
    rng, table = np.random.default_rng(name), np.loadtxt(data / f"mot/{match}.txt", delimiter=",", usecols=range(6))
    cap, blobs, ends, shown = cv2.VideoCapture(str(data / f"open/videos/{match}.mp4")), [], [], []
    size, start = np.array([cap.get(3), cap.get(4)]), int(rng.integers(LOCATOR_EVERY))
    for i in range(int(cap.get(7))):
        if not cap.grab():
            break
        box = table[table[:, 0] == i][:, 2:] if i % LOCATOR_EVERY == start else ()
        if not len(box):
            continue
        middle, tall = box[:, :2] + box[:, 2:] / 2, np.median(box[:, 3])
        wide = np.clip(tall * rng.uniform(18, 32), 640, 1600)
        window_size = np.array([wide, wide * FRAME_H / FRAME_W])
        aim = middle[rng.integers(len(middle))] if rng.random() < 0.5 else np.median(middle, 0)
        x, y = np.round(np.clip(aim - rng.uniform(0.3, 0.7, 2) * window_size, 0, size - window_size)).astype(int)
        w, h = np.round(window_size).astype(int)
        img = cap.retrieve()[1][y:y + h, x:x + w]
        blobs.append(_jpeg(cv2.resize(img, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA), 93))
        ends.append(len(blobs[-1]))
        box = (np.c_[box[:, :2], box[:, :2] + box[:, 2:]] - [x, y, x, y]) * FRAME_W / w
        centre = (box[:, :2] + box[:, 2:]) / 2
        box[(centre < 0).any(1) | (centre >= [FRAME_W, FRAME_H]).any(1)] = np.nan
        shown.append(np.concatenate([box, np.full((30 - len(box), 4), np.nan)]))
    folder, n = out / "players", len(blobs)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name:04d}.loc").write_bytes(b"".join(blobs))
    np.savez(folder / f"{name:04d}.npz", loc_ends=np.cumsum(ends), loc_at=np.arange(n), loc_boxes=np.float32(shown),
             loc_known=np.array([False, True]), xy=np.zeros((n, 2), np.float32), seen=np.zeros(n, bool))
    return name, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--halves", nargs="+", default=[])
    ap.add_argument("--clips", nargs="+", default=[], help="matches whose short clip with player boxes to convert")
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--locator", type=Path, default=Path("models/locator.onnx"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for done in pool.map(convert_clip, *zip(*((a.data, a.out, m) for m in a.clips))) if a.clips else ():
            print("clip", *done, flush=True)
        jobs = {h: pool.submit(convert, a.data, a.out, h, a.minutes, a.locator) for h in a.halves}
        for h, job in jobs.items():
            print(h, "images, events, ball found, ball sure:", *job.result(), flush=True)


if __name__ == "__main__":
    main()
