"""Video in, events out."""
import json
import os
import time
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .locate import BallPath, crops, decode
from .runtime import available, best, load
from .schema import (CROP, FPS, FRAME_H, FRAME_W, HAS_LENGTH, HAS_RESTART, HAS_SUCCESS, HAS_TARGET, LENGTHS,
                     OVER_H, OVER_W, RESTARTS, new_event)
from .spot import pick
from .teams import TeamModel
from .tracks import Tracker, is_cut, small
from .video import VideoReader

BATCH = 8                      # images through the image networks at once
WINDOW, CONTEXT = 256, 64      # images per run of the temporal network; the outer ones only give context
REACH = 1.0                    # largest distance from ball to feet, in body heights; enough for a header
KICK, CARRY, WIN = (-1, -2, -3, 0), (2, 0, 1, 3, 4), (0, 1, 2)
# Images around the contact that show who acts, clearest first. A kicked ball has often left the foot by the contact.
AT_BALL = {"pass": KICK, "shot": KICK, "clearance": KICK, "carry": CARRY}
AGREE = 0.7                    # share of those images, times the sureness of the shirt, needed to name a team
SAMPLE_EVERY = 5               # images between looks at all shirts for the team colours


@dataclass
class Analysis:
    events: list = field(default_factory=list)
    done_s: float = 0.0        # how far the video was analysed
    error: str | None = None   # what went wrong, such as a video that breaks off
    device: str | None = None  # what the ball finder ran on
    seconds: float = 0.0       # time it took
    devices: dict = field(default_factory=dict)    # what each network ran on: locator, encoder, temporal


def analyse(path, models_dir, device="auto", on_progress=None, cancelled=None, cache=None):
    """Find the events of a video.

    device is a name, or a dict such as Analysis.devices with one for each network.
    on_progress(done_s, duration_s) is called often. When cancelled() turns true, or the video breaks off, the events
    up to there are returned. cache is the .npz file to write for training: features, ball, version. A run that
    was cancelled or broke off does not replace a cache that reaches further.
    """
    began, models = time.perf_counter(), Path(models_dir)
    meta = json.loads((models / "meta.json").read_text(encoding="utf-8"))
    devices = device if isinstance(device, dict) else dict.fromkeys(("locator", "encoder", "temporal"), device)
    with VideoReader(path) as video:
        locator = _load(models / "locator.onnx", devices["locator"], image=(BATCH, 3, FRAME_H, FRAME_W))
        encoder = _load(models / "encoder.onnx", devices["encoder"], crop=(BATCH, 3, CROP, CROP),
                        overview=(BATCH, 3, OVER_H, OVER_W))
        temporal = _load(models / "temporal.onnx", devices["temporal"],
                         sequence=(1, WINDOW, meta["feature_dim"] + 4))
        scan, pictures, stopped = _Scan(locator, encoder, meta["feature_dim"]), video.frames(), False
        while True:
            stopped = bool(cancelled and cancelled())
            if stopped:
                break
            images = [image for _, image in islice(pictures, BATCH)]
            if not images:
                break
            scan.add(images)
            if on_progress:
                on_progress(scan.seen / FPS, video.duration_s)
        pictures.close()
        scan.finish()
        result = Analysis(done_s=scan.seen / FPS, error=video.error, device=locator.device,
                          devices={"locator": locator.device, "encoder": encoder.device, "temporal": temporal.device})
    if scan.seen:
        result.events = _events(_answers(temporal, scan.features, scan.ball, meta["temperature"]), scan, meta)
    before = _length(Path(cache)) if cache else 0
    # a file that always breaks off at the same place must still get a cache from a new version
    if cache and not (stopped and scan.seen <= before or result.error and scan.seen < before):
        try:
            _save(Path(cache), features=scan.features, ball=scan.ball.astype(np.float32), version=str(meta["version"]))
        except OSError as e:       # full disk, or the file is in use: no reason to lose the events
            problem = f"cannot write {cache}: {e.strerror or e}"
            result.error = f"{result.error}; {problem}" if result.error else problem
    result.seconds = time.perf_counter() - began
    return result


def _load(path, device, **shapes):
    if device == "auto":
        if len(available()) == 1:
            device = available()[0]
        else:
            rng = np.random.default_rng(0)
            device = best(path, {k: rng.random(shape, np.float32) for k, shape in shapes.items()})
    return load(path, device)


def _tensor(images):
    """(N, 3, H, W) in 0..1. Written channel by channel: twice as fast as transposing the whole batch."""
    out = np.empty((len(images), 3, *images[0].shape[:2]), np.float32)
    for planes, image in zip(out, images):
        for c in range(3):
            np.multiply(image[..., c], np.float32(1 / 255), out=planes[c])
    return out


class _Scan:
    """First pass over the images. Keeps a short window of images and a few numbers for each one already read."""

    def __init__(self, locator, encoder, dim):
        self.locator, self.encoder, self.tracker = locator, encoder, Tracker()
        self.seen = 0
        self.last = None                               # small copy of the image before this one
        self.waiting = []                              # (image, boxes, ids, colours) whose ball place is not final
        self.path = BallPath()
        self.features = [np.zeros((0, dim), np.float16)]
        self.ball = [np.zeros((0, 4))]
        self.holder, self.holder_colour = [], []       # per image: the track at the ball or -1, and its shirt
        self.shirts = [np.zeros((0, 3))]

    def add(self, images):
        found = decode(*self.locator({"image": _tensor(images)}))
        for image, f in zip(images, found):
            view = small(image)
            if is_cut(self.last, view):
                self.tracker.reset()
            self.last = view
            ids = self.tracker.update(f["players"], image)
            self.waiting.append((image, f["players"], ids, self.tracker.colours))
            if self.seen % SAMPLE_EVERY == 0:
                self.shirts.append(self.tracker.colours)
            self.seen += 1
        self._settle(self.path.add(found))

    def finish(self):
        self._settle(self.path.finish())
        for name in ("features", "ball", "shirts"):
            setattr(self, name, np.concatenate(getattr(self, name)))

    def _settle(self, path):
        """The places of the ball in the oldest waiting images are final: encode these images and let them go."""
        count = len(path)
        cut = [crops(image, xy) for (image, *_), xy in zip(self.waiting, path)]
        for i in range(0, count, BATCH):
            crop, over = zip(*cut[i:i + BATCH])
            self.features.append(self.encoder({"crop": _tensor(crop), "overview": _tensor(over)})[0].astype(np.float16))
        for (_, boxes, ids, colours), (x, y, _, valid) in zip(self.waiting, path):
            i = holder((x, y), boxes) if valid else None
            self.holder.append(-1 if i is None else int(ids[i]))
            self.holder_colour.append(np.full(3, np.nan) if i is None else colours[i])
        self.ball.append(path)
        del self.waiting[:count]


def holder(ball, boxes):
    """Index of the box whose feet area is nearest to the ball, or None if nobody is near."""
    if not len(boxes):
        return None
    x0, y0, x1, y1 = np.asarray(boxes, float)[:, :4].T
    height = np.maximum(y1 - y0, 1)
    dx = np.maximum(np.maximum(x0 - ball[0], ball[0] - x1), 0)
    dy = np.maximum(np.maximum(y1 - height / 3 - ball[1], ball[1] - y1), 0)
    away = np.hypot(dx, dy) / height
    nearest = int((away + 0.1 * np.abs((x0 + x1) / 2 - ball[0]) / height).argmin())      # in two boxes: the central one
    return nearest if away[nearest] <= REACH else None


def sequence(features, ball):
    """Input of the temporal network (T, D + 4): features, ball x / width, y / height, confidence, valid."""
    return np.concatenate([features, ball / (FRAME_W, FRAME_H, 1, 1)], 1, dtype=np.float32, casting="unsafe")


def _answers(net, features, ball, temperature):
    """Run the temporal network over overlapping windows. Returns probabilities, and the offset in seconds."""
    parts = []
    for start in range(-CONTEXT, max(len(features) - CONTEXT, 1 - CONTEXT), WINDOW - 2 * CONTEXT):
        real = slice(max(start, 0), start + WINDOW)
        window = np.zeros((1, WINDOW, features.shape[1] + 4), np.float32)       # zero, so not valid, outside the video
        piece = sequence(features[real], ball[real])
        window[0, real.start - start:real.start - start + len(piece)] = piece
        parts.append([o[0, CONTEXT:-CONTEXT] for o in net({"sequence": window})])
    action, offset, length, success, on_target, restart = (np.concatenate(p)[:len(features)] for p in zip(*parts))

    def options(logits, name):
        z = logits / temperature.get(name, 1)
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def yes(logits, name):
        return 1 / (1 + np.exp(-np.clip(logits / temperature.get(name, 1), -50, 50)))
    return {"action": options(action, "action"), "offset": offset, "length": options(length, "length"),
            "success": yes(success, "success"), "on_target": yes(on_target, "on_target"),
            "restart": options(restart, "restart")}


def _events(answers, scan, meta):
    """Events with their answers. An answer less likely than `unsure` stays None; its probability is kept in probs.

    A restart of None with a high probability means open play.
    """
    teams, numbers, events = TeamModel().fit(scan.shirts), {}, []
    for track in scan.holder:      # numbered by who comes to the ball first, so that another action model, or a run
        if track >= 0:             # that goes further, gives everybody the same name again
            numbers.setdefault(track, len(numbers) + 1)
    for frame, time_s, action, prob in pick(answers["action"], answers["offset"], meta["thresholds"]):
        found, probs = {}, {"type": prob}

        def answer(name, options, p):
            best_option = int(np.argmax(p))
            probs[name] = float(p[best_option])
            found[name] = options[best_option] if probs[name] >= meta["unsure"] else None
        if action in HAS_LENGTH:
            answer("length", LENGTHS, answers["length"][frame])
        if action in HAS_SUCCESS:
            answer("success", (False, True), (1 - answers["success"][frame], answers["success"][frame]))
        if action in HAS_TARGET:
            answer("on_target", (False, True), (1 - answers["on_target"][frame], answers["on_target"][frame]))
        if action in HAS_RESTART:
            answer("setpiece", (None, *RESTARTS), answers["restart"][frame])
        time_s = min(time_s, (scan.seen - 1) / FPS)
        contact = round(time_s * FPS)
        found["team"], found["player"], probs["team"] = _who(scan, action, contact, teams, numbers)
        if scan.ball[contact, 3]:
            found["x"], found["y"] = (round(float(v), 1) for v in scan.ball[contact, :2])
        events.append(new_event(action, time_s, probs=probs, source="model", **found))
    return events


def _who(scan, action, contact, teams, numbers):
    """(team, player, confidence) of the player at the ball. A player without a sure team is not named."""
    track, share = _at_ball(scan, contact, AT_BALL.get(action, WIN))
    team, conf = _team(scan, track, contact, teams)
    conf *= share
    if action == "tackle":         # the ball must come from an opponent; in a scramble nobody can tell
        loser, _ = _team(scan, _at_ball(scan, contact, (-2, -3, -4))[0], contact, teams)
        if loser in (None, team):
            return None, None, conf
    if team is None or conf < AGREE:
        return None, None, conf
    return team, f"{team}-{numbers[track]}", conf


def _at_ball(scan, contact, steps):
    """The track most often at the ball in the images contact + steps, and its share of those with anyone there."""
    seen = [scan.holder[t] for t in (contact + s for s in steps) if 0 <= t < scan.seen and scan.holder[t] >= 0]
    if not seen:
        return None, 0.0
    track = max(seen, key=seen.count)      # the first of equals
    return track, seen.count(track) / len(seen)


def _team(scan, track, contact, teams):
    """Team of a track from its shirt within a second of the contact."""
    near = range(max(contact - 12, 0), min(contact + 13, scan.seen))
    colours = np.array([scan.holder_colour[t] for t in near if track is not None and scan.holder[t] == track])
    colours = colours[np.isfinite(colours).all(1)] if len(colours) else colours
    return teams.predict(np.median(colours, 0) if len(colours) else None)


def _length(path):
    """Images in a cache file; 0 if there is none or it cannot be read."""
    try:
        with np.load(path) as z:
            return len(z["ball"])
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return 0


def _save(path, **arrays):
    """Write next to the target first, so that a crash cannot leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        np.savez(f, **arrays)
    os.replace(part, path)
