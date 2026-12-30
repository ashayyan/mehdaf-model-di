"""Video in, events out."""
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

from .closer import LOOK_EVERY, CloserLook, size_for
from .follow import follow
from .ground import LOOKS, learn
from .locate import BallPath, crops, decode
from .names import name
from .people import Known, people
from .pitch import PitchPath
from .running import running
from .runtime import available, best, load, picture_size
from .schema import (CROP, FPS, FRAME_H, FRAME_W, HAS_LENGTH, HAS_RESTART, HAS_SUCCESS, HAS_TARGET, LENGTHS,
                     OVER_H, OVER_W, RESTARTS, new_event)
from .shown import PLACE_SURE, Shown, on_pitch, write_whole
from .spot import pick
from .squad import Squad
from .teams import SURE, TeamModel, distinct, shirts_of
from .tracks import Tracker, is_cut, small
from .video import VideoReader
from .who import FAR, RULES, distances, near_ball, who_acts

APP_MODELS = Path(__file__).resolve().parents[1] / "models"      # those that come with the app
BATCH = 8                      # images through the image networks at once
WINDOW, CONTEXT = 256, 64      # images per run of the temporal network; the outer ones only give context
REACH = 1.0                    # largest distance from ball to feet, in body heights; enough for a header
SAMPLE_EVERY = 5               # images between looks at all shirts for the team colours
APART = 2.0                    # seconds between two looks for the ground, at least
NEVER_ACT = ("referee", "outside", "nobody")


@dataclass
class Analysis:
    events: list = field(default_factory=list)
    done_s: float = 0.0        # how far the video was analysed
    error: str | None = None   # what went wrong, such as a video that breaks off
    device: str | None = None  # what the ball finder ran on
    seconds: float = 0.0       # time it took
    devices: dict = field(default_factory=dict)    # what each network ran on: locator, encoder, temporal
    pitch: tuple | None = None # length and width in metres, None if it was never seen
    running: dict = field(default_factory=dict)    # what each team ran, as from running.running()
    shown: Shown | None = None # everybody in every image, None if the finder does not see the pitch
    squad: Squad | None = None # the players by name and what each of them ran; as `shown`
    shirts: dict = field(default_factory=dict)     # Lab colour of the shirts of each team whose players were seen clearly


def analyse(path, models_dir, device="auto", on_progress=None, cancelled=None, cache=None):
    """Find the events of a video.

    device is a name, or a dict such as Analysis.devices with one for each network.
    on_progress(done_s, duration_s) is called often, with the same number twice when all is read. When cancelled() turns true, or the video breaks off, the events
    up to there are returned. cache is the .npz file to write for training: features, ball, version. A run that
    was cancelled or broke off does not replace a cache that reaches further.
    """
    began, models = time.perf_counter(), Path(models_dir)
    meta = json.loads((models / "meta.json").read_text(encoding="utf-8"))
    devices = device if isinstance(device, dict) else dict.fromkeys(("locator", "encoder", "temporal"), device)
    with VideoReader(path) as video:
        width, height = picture_size(models / "locator.onnx")
        locator = _load(models / "locator.onnx", devices["locator"], image=(BATCH, 3, height, width))
        encoder = _load(models / "encoder.onnx", devices["encoder"], crop=(BATCH, 3, CROP, CROP),
                        overview=(BATCH, 3, OVER_H, OVER_W))
        temporal = _load(models / "temporal.onnx", devices["temporal"],
                         sequence=(1, WINDOW, meta["feature_dim"] + 4))
        closer = closer_file(models)                   # always on the processor: few and small
        closer = CloserLook(load(closer, "cpu")) if closer else None
        ground = look_around(path, locator, cancelled)
        scan, stopped = _Scan(locator, encoder, meta["feature_dim"], ground, closer), False
        more = {"closer": (LOOK_EVERY, size_for)} if closer else {}
        pictures = video.frames(size=(width, height), **more)
        while True:
            stopped = bool(cancelled and cancelled())
            if stopped:
                break
            images = list(islice(pictures, BATCH))
            if not images:
                break
            scan.add(*map(list, zip(*(more for _, *more in images))))
            if on_progress:
                on_progress(scan.seen / FPS, video.duration_s)
        pictures.close()
        if on_progress:                            # everything is read; what comes now takes a few minutes for a whole match
            on_progress(scan.seen / FPS, scan.seen / FPS)
        scan.finish()
        result = Analysis(done_s=scan.seen / FPS, error=video.error, device=locator.device,
                          devices={"locator": locator.device, "encoder": encoder.device, "temporal": temporal.device})
    if scan.seen:
        result.events = _events(_answers(temporal, scan.features, scan.ball, meta["temperature"]), scan, meta)
        sizes = [c.size for c in scan.cameras if c is not None and c.sure >= PLACE_SURE]
        result.pitch = tuple(np.median(sizes, 0).round(1).tolist()) if sizes else None
        result.running, result.shown, result.squad, result.shirts = scan.running, scan.shown, scan.squad, scan.wear
    before = _length(Path(cache)) if cache else 0
    # a file that always breaks off at the same place must still get a cache from a new version
    if cache and not (stopped and scan.seen <= before or result.error and scan.seen < before):
        try:
            write_whole(cache, np.savez, features=scan.features, ball=scan.ball.astype(np.float32), version=str(meta["version"]))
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


def look_around(path, locator, cancelled=None):
    """The ground of a video, learned from pictures all over it, or None: see onball.ground."""
    looks = []
    with VideoReader(path) as video:
        count = min(LOOKS, int(video.duration_s / APART))
        for k in range(count):
            if cancelled and cancelled():
                return None
            for _, image in video.strip((k + 0.5) / count * video.duration_s, 1, size=locator.picture):
                _, _, _, *heats = locator({"image": _tensor([image])})
                if not heats:
                    return None                        # this finder does not see the pitch
                looks.append((heats[0][0], resized(image)))
    return learn(looks)


def resized(image, size=(FRAME_W, FRAME_H)):
    """A picture in this size, or else in the one in which everybody but the finder works."""
    return image if image.shape[1::-1] == size else cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _tensor(images):
    """(N, 3, H, W) in 0..1. Written channel by channel: twice as fast as transposing the whole batch."""
    out = np.empty((len(images), 3, *images[0].shape[:2]), np.float32)
    for planes, image in zip(out, images):
        for c in range(3):
            np.multiply(image[..., c], np.float32(1 / 255), out=planes[c])
    return out


def closer_file(models):
    """The network for the closer look. A folder that somebody trained with an earlier version has none: then it is that of the app."""
    for folder in (Path(models), APP_MODELS):
        if (folder / "closer.onnx").is_file():
            return folder / "closer.onnx"
    return None


class _Scan:
    """First pass over the images. Keeps a short window of images and a few numbers for each one already read.

    A finder may also see the pitch. Then the ball path uses it, and everybody gets a role: referees, people beside the
    pitch and boxes with nobody in them are not among those who may act.
    """

    def __init__(self, locator, encoder, dim, ground=None, closer=None):
        self.ground = ground                           # as from look_around()
        self.closer = closer                           # a CloserLook, or None
        self.locator, self.encoder, self.tracker = locator, encoder, Tracker()
        self.sure = {}                                 # of everybody by number: how clearly his last usual box was seen
        self.seen = 0
        self.last = None                               # small copy of the image before this one
        self.found = []                                # results of decode() for images whose camera is not final
        self.waiting = []                              # images whose ball place is not final
        self.pitch, self.path = None, BallPath()       # the first one stays None if the finder does not see the pitch
        self.features = [np.zeros((0, dim), np.float16)]
        self.ball = [np.zeros((0, 4))]
        self.cameras = []                              # per image: what turns pixels into metres, or None
        self.boxes = []                                # per image: ids, boxes, colours or, with a pitch, looks, and kinds if seen,
                                                       # then with a CloserLook what that saw, NaN where it did not look
        self.holder, self.near = [], []                # per image: the track at the ball or -1, and who is near it
        self.feet, self.keepers = [], []               # per image: lowest pixel of the one at the ball, tracks of keepers
        self.numbers = {}                              # track -> number of the player, used if the pitch is not seen
        self.called = []                               # per image, if there are names: {track: label of the player}
        self.running = {}                              # what each team ran, if the pitch is seen
        self.shown = self.squad = None                 # everybody in every image, and the players, if the pitch is seen
        self.wear = {}                                 # what each team wears, as from teams.shirts_of()
        self.shirts = [np.zeros((0, 3))]               # None if `near` has the chances of both teams, not shirt colours

    def add(self, images, large=None):
        """images: the next ones, in the size that the finder reads. large: for each the same picture for a closer look, or None."""
        ball, player, box, *heats = self.locator({"image": _tensor(images)})
        images = [resized(image) for image in images]
        found, cuts = decode(ball, player, box, *heats, whole=bool(heats), second=bool(heats)), []
        for image, big, f in zip(images, large or [None] * len(images), found):
            view = small(image)
            cuts.append(is_cut(self.last, view))
            if cuts[-1]:
                self.tracker.reset()
            self.last = view
            ids = self.tracker.update(f["players"], image, f.get("second"))
            seen, colours = self.tracker.looks.astype(np.float32) if heats else self.tracker.colours, self.tracker.colours
            real = ids >= 0                            # the others are second boxes of somebody who was not followed
            boxes = f["players"].copy()
            for i in np.flatnonzero(real):             # a second box does not say how clearly he is seen: his last usual one does
                if "second" in f and f["second"][i]:
                    boxes[i, 4] = self.sure[ids[i]]
                self.sure[ids[i]] = boxes[i, 4]
            self.boxes.append(tuple(x[real] for x in (ids, boxes, seen, *([f["kinds"]] if "kinds" in f else []))))
            if self.closer and "kinds" in f:
                n = int(real.sum())
                self.boxes[-1] += (np.full((n, 4), np.nan, np.float32) if big is None else self.closer(big, boxes[real]),)
            if self.seen % SAMPLE_EVERY == 0:
                self.shirts.append(colours[real])
            self.seen += 1
        self.waiting += images
        self.found += found
        if heats:
            self.pitch = self.pitch or PitchPath(self.ground)
        self._follow(self.pitch.add(heats[0], images, cuts) if heats else [None] * len(images))

    def finish(self):
        if self.pitch:
            self._follow(self.pitch.finish())
        self._settle(self.path.finish())
        for name in ("features", "ball", "shirts"):
            setattr(self, name, np.concatenate(getattr(self, name)))
        self._meet()

    def _follow(self, cameras):
        """The cameras of the oldest images without one are final: the ball path can go on that far."""
        done, self.found = self.found[:len(cameras)], self.found[len(cameras):]
        self.cameras += cameras
        self._settle(self.path.add(done, cameras))

    def _settle(self, path):
        """The places of the ball in the oldest waiting images are final: encode these images and let them go."""
        cut = [crops(image, xy) for image, xy in zip(self.waiting, path)]
        for i in range(0, len(path), BATCH):
            crop, over = zip(*cut[i:i + BATCH])
            self.features.append(self.encoder({"crop": _tensor(crop), "overview": _tensor(over)})[0].astype(np.float16))
        self.ball.append(path)
        del self.waiting[:len(path)]

    def _meet(self):
        """Who is at the ball in every image, and who is near it.

        With a pitch everybody is followed once more, now that all is known; that tells better who is who, and what each one ran.
        Who acts was learned with the numbers of the first time, so there these stay."""
        who = [None] * self.seen
        if self.pitch:
            again = [(ids, *rest) for ids, (_, *rest) in zip(follow(self.boxes, self.cameras), self.boxes)]
            who = people(again, self.cameras)
        for (ids, boxes, colours, *_), known, (x, y, _, valid) in zip(self.boxes, who, self.ball):
            if valid and len(boxes):                   # numbered by who comes to the ball first, whoever it is, so that another
                away = distances((x, y), boxes)[0]     # action model, or a run that goes further, gives the same names
                for i in np.argsort(away, kind="stable")[:(away < FAR).sum()]:
                    self.numbers.setdefault(int(ids[i]), len(self.numbers) + 1)
            if known:
                roles, _, colours = known
                self.keepers.append(set(ids[roles == "keeper"].tolist()))
                act = ~np.isin(roles, NEVER_ACT)
                ids, boxes, colours = ids[act], boxes[act], colours[act]
            else:
                self.keepers.append(set())
            i = holder((x, y), boxes) if valid else None
            self.holder.append(-1 if i is None else int(ids[i]))
            self.feet.append(None if i is None else float(boxes[i][3]))
            self.near.append(near_ball((x, y) if valid else None, boxes, ids, colours))
        if self.pitch:
            self.shirts = None
            colours = np.concatenate([distinct(looks)[:, :3] for _, _, looks, *_ in self.boxes[::SAMPLE_EVERY]])
            teams = np.concatenate([np.where(roles == "player", teams, -1) for roles, teams, _ in who[::SAMPLE_EVERY]])
            self.running = running(again, self.cameras, who)
            names, men = name(again, self.cameras, who)
            self.shown = Shown.of(again, who, self.cameras, names)
            self.squad = Squad.of(self.shown, men)
            if men:                                    # else no pitch was recognised, and the numbers are all there is
                self.called = [dict(zip(ids.tolist(), self.squad.labels(i, called)))
                               for i, ((ids, *_), called) in enumerate(zip(self.boxes, names))]
        else:
            colours, chances = self.shirts, TeamModel().fit(self.shirts).all_chances(self.shirts)
            teams = np.where(chances.max(1) > SURE, chances.argmax(1), -1)
        self.wear = shirts_of(colours, teams)


def holder(ball, boxes):
    """Index of the box whose feet area is nearest to the ball, or None if nobody is near."""
    if not len(boxes):
        return None
    away, off = distances(ball, boxes)
    nearest = int((away + 0.1 * off).argmin())         # in two boxes: the central one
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
    events = []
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
        if scan.ball[contact, 3]:
            found["x"], found["y"] = (round(float(v), 1) for v in scan.ball[contact, :2])
        events.append(new_event(action, time_s, probs=probs, source="model", **found, **_place(scan, contact)))
    events.sort(key=lambda e: e["time_s"])
    rules = meta.get("who", RULES)
    acts = [dict(type=e["type"], contact=round(e["time_s"] * FPS), success=e["success"]) for e in events]
    for e, (team, track, sure) in zip(events, who_acts(acts, scan.near, team_model(scan.shirts), rules)):
        e["team"], e["probs"]["team"] = team, sure
        if track is not None:
            contact = round(e["time_s"] * FPS)
            e["player"] = _player(scan, team, track, contact)
            if any(track in k for k in scan.keepers[max(contact - 2, 0):contact + 3]):
                e["role"] = "keeper"
    return events


def _player(scan, team, track, contact):
    """What the player with this track is called around the contact. None if he has no name, or one of the other team."""
    if not scan.called:
        return f"{team}-{scan.numbers[track]}"
    found = Counter(now.get(track, "") for now in scan.called[max(contact - 6, 0):contact + 7])
    found = {label: n for label, n in found.items() if label.startswith(f"{team}-")}
    return max(found, key=found.get) if found else None


def team_model(shirts):
    """What tells the team of what near_ball() kept: shirt colours, or without `shirts` the chances themselves."""
    return Known() if shirts is None else TeamModel().fit(shirts)


def _place(scan, i):
    """The event fields for the place on the pitch at image i; none if it is not known.

    A ball at somebody is over his feet, however high it is.
    """
    camera, (x, y, _, valid) = scan.cameras[i], scan.ball[i]
    if camera is None or not valid:
        return {}
    along, across = on_pitch(camera, [(x, y if scan.feet[i] is None else scan.feet[i])])[0]
    if np.isnan(along):
        return {}
    return dict(x_m=round(float(along), 1) + 0.0, y_m=round(float(across), 1) + 0.0)          # never -0.0


def _length(path):
    """Images in a cache file; 0 if there is none or it cannot be read."""
    try:
        with np.load(path) as z:
            return len(z["ball"])
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return 0
