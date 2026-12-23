"""Turn SoccerTrack v2 (real matches filmed by a camera that sees the whole pitch) into training material.

python -m training.soccertrack DATA OUT --minutes 25 --halves 118576_1st 118576_2nd ...

DATA has the folders of https://huggingface.co/datasets/atomscott/soccertrack-v2 (CC BY 4.0): bas, ball, raw and videos,
and gsr with the player boxes as NUMBER_HALF.npz. OUT gets rendered/match_NUMBER.mp4 and prepared/NUMBER.* as the
simulator's matches have them.

On a picture of the whole pitch a player is too small for the networks, so a window follows the play as a cameraman
would. The ball of the data set is a rough track on the ground. It is only a hint: the finder looks around it at full
sharpness, and the likeliest path near the hint is taken.

--rebuild makes the material again from the window's video and the places found in it, without the large video.
"""
import argparse
import csv
import io
import json
import pickle
import zipfile
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from onball.locate import BRIDGE, CENTRE
from onball.schema import FPS, FRAME_H, FRAME_W, OVER_H, OVER_W, length_label, new_event
from onball.targets import event_targets
from training.prepare import LOCATOR_EVERY, STORE, _cut, _jpeg, window

# the data set's own split; numbers as in training.clips: 800-899 for checks, 900-999 for the final exam
NUMBERS = {m: n for n, m in ((850, "117093"), (852, "132877"), (950, "128057"), (952, "132831"),
                             *((1000 + 2 * i, m) for i, m in enumerate(("117092", "118575", "118576", "118577", "118578",
                                                                        "128058"))))}
SOURCE_FPS, EVERY = 25, 2
PITCH = np.array([105.0, 68.0])
KICKS = {"PASS", "HIGH PASS", "CROSS", "THROW IN", "FREE KICK", "HEADER"}
CARRY_M = 5.0
SAME_MS = 600                 # an entry of the raw export this near to an action of the same player is about that action
OTHER_MS = 60                 # rows of two players this near are about the same touch
RUN_S = 8.0                   # the longest time between winning the ball and the next touch in one run
LENGTH_S = 5.0                # a clearance that is picked up later than this has no clear length
SAVE_S = 3.0                  # a save comes this soon after a shot
CENTRE_M = 5.0                # a kick-off is this near to the centre spot
STRAIGHT_M, BENT_M = 2.0, 2.5  # usual distance of the ball from the player who has it; a track further off is corrected, or refused
CELL, OFTEN = 8, 0.12          # a spot of so many pixels where the finder fires in more images than this is no ball
CLEAR = 0.4                   # confidence from which a ball may teach the finder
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


def _metres(entry, team, bend):
    """How far a kick went. In the export x runs across the pitch and y along it, as the kicking team sees it."""
    try:
        spots = np.array([[float(entry["y"]), float(entry["x"])], [float(entry["relative_y"]), float(entry["relative_x"])]])
    except ValueError:
        return None
    start, end = bend((spots - 0.5) * PITCH * (-1 if team else 1))
    return float(np.linalg.norm(end - start))


def _restart(kinds):
    for start, name in (("cornerKick", "corner"), ("goalKick", "goal_kick"), ("throwIn", "throw_in"),
                        ("penaltyKick", "penalty"), ("freeKick", "free_kick")):
        if _any(kinds, start):
            return name
    return None


def _is_kick(kinds):
    return _any(kinds, "passSucceeded", "passFailed", "crossSucceeded", "crossFailed", "cornerKick", "goalKick", "throwIn",
                "freeKick", "penaltyKick")


def _is_clearance(kinds):
    return _any(kinds, "clearance", "aerialClearanceSucceeded") and not _any(kinds, "aerialClearanceSucceededByCatch")


def _is_shot(kinds):
    return bool(kinds & {"shot", "goal", "penaltyKick"}) or _any(kinds, "shotOnTarget", "shotBlocked", "shotMissed")


def _is_save(kinds):
    return _any(kinds, "save", "shotSave")


def _has_ball(kinds):
    """The player has the ball after this touch, it was not only played on."""
    return (bool(kinds & {"possession", "intercept", "tackleSucceeded"}) or _any(kinds, "passReceived", "dribble")) \
        and not _plays_on(kinds)


def _plays_on(kinds):
    return _is_kick(kinds) or _is_clearance(kinds) or _is_shot(kinds)


def _touches(kinds):
    return _has_ball(kinds) or _plays_on(kinds) or _is_save(kinds) or _any(kinds, "cutoff", "ballMissed", "block", "deflection")


def _lost_duel(kinds):
    return _any(kinds, "aerialDuelFailed", "groundDuelFailed", "looseBallDuelFailed", "duelFailed", "tackleFailed", "offside",
                "setPieceShotConceded")


def _not_his(label, kinds):
    """The action list repeats some actions for the opponent who lost the duel. The raw export tells who did what."""
    if not kinds:
        return False
    if label in ("SHOT", "GOAL"):
        return not _is_shot(kinds)
    if label == "PLAYER SUCCESSFUL TACKLE":
        return "groundDuelFailed" in kinds
    return label in KICKS and _lost_duel(kinds) and not _is_kick(kinds) and not _is_clearance(kinds)


def read_events(actions, entries, ball, bend=lambda metres: metres, where=lambda player, ms: None):
    """Actions of one half -> (events, unclear). actions and entries are rows of the two files, ball is (n, 2) metres.
    bend corrects places of the export like those of the ball track, see straighten().
    where gives the place of a player in metres, or None.

    unclear is what nobody can call right or wrong: runs too short to be a carry, balls picked up after a clearance, and
    balls that came loose from a player who had them.
    Teams are 0 for left and 1 for right.
    """
    shift = _shift(actions, entries)
    entries = sorted((dict(e, ms=int(e["event_time"]) - shift, kinds=_kinds(e)) for e in entries if e["player_id"]),
                     key=lambda e: e["ms"])
    side = {}
    for a in actions:
        if a.get("player_id"):
            side.setdefault(str(a["player_id"]), []).append(a["team"] == "right")
    side = {p: int(np.mean(v) > 0.5) for p, v in side.items()}
    acts, open_acts, taken = [], [], set()
    for a in sorted(actions, key=lambda a: int(a["position"])):
        ms, player = int(a["position"]), str(a["player_id"]) if a.get("player_id") else None
        near = [(abs(e["ms"] - ms), k) for k, e in enumerate(entries) if e["player_id"] == player
                and abs(e["ms"] - ms) <= SAME_MS]
        k = min(near)[1] if near and a["label"] != "OUT" else None
        kinds = set() if k is None else entries[k]["kinds"]
        act = dict(label=a["label"], ms=ms, player=player, team=int(a["team"] == "right"), entry=k, kinds=kinds)
        if _not_his(a["label"], kinds):
            open_acts.append(act)
        elif player is None and a["label"] not in ("OUT", "BALL PLAYER BLOCK"):
            open_acts.append(act)
        else:
            acts.append(act)
            taken.add(k)
    for a in open_acts:                 # the list names nobody or the wrong player: the raw export knows who it was
        near = [k for k, e in enumerate(entries) if abs(e["ms"] - a["ms"]) <= OTHER_MS and side.get(e["player_id"]) is not None
                and (_touches(e["kinds"]) if a["player"] is None else e["player_id"] != a["player"] and _plays_on(e["kinds"])
                     and a["label"] != "PLAYER SUCCESSFUL TACKLE")]
        free = sorted((k for k in near if k not in taken), key=lambda k: not _plays_on(entries[k]["kinds"]))
        if free:
            e = entries[free[0]]
            label = "SHOT" if _is_shot(e["kinds"]) and a["label"] != "GOAL" else a["label"]
            acts.append(dict(label=label, ms=e["ms"], player=e["player_id"], team=side[e["player_id"]], entry=free[0],
                             kinds=e["kinds"]))
            taken.add(free[0])
        elif a["player"] is None and not near:
            acts.append(a)
    acts = _runs(sorted(acts, key=lambda a: a["ms"]), entries, side)
    events, unclear, used = [], [], set()

    def add(kind, ms, player, team, **more):
        if team is None or any(e["type"] == kind and e["player"] == player and abs(e["time_s"] - ms / 1000) < 0.4
                               for e in events):
            return
        events.append(dict(new_event(kind, ms / 1000, player=player, source="user", **more), team=team,
                           frame=int(round(ms / 1000 * FPS))))

    def leave_open(kind, ms):
        unclear.append(dict(type=kind, time_s=ms / 1000, frame=int(round(ms / 1000 * FPS))))

    def place(ms):
        return ball[min(int(ms / 1000 * SOURCE_FPS), len(ball) - 1)]

    def had(ms, team):
        """Whether the last touch before was by a player of this team who then had the ball."""
        last = [e for e in touches if e["ms"] < ms]
        return bool(last) and not any(last[-1]["ms"] < o < ms for o in outs) \
            and any(_has_ball(e["kinds"]) and side.get(e["player_id"]) == team for e in last if e["ms"] == last[-1]["ms"])

    def ran(a, after):
        """Metres of a run. If somebody else has the next touch, the ball may have rolled on alone: the player must have run."""
        ball_m = np.linalg.norm(place(after["ms"]) - place(a["ms"]))
        spots = [where(a["player"], ms) for ms in (a["ms"], after["ms"])] if a["player"] else [None]
        if any(s is None for s in spots):
            return ball_m
        player_m = np.linalg.norm(spots[1] - spots[0])
        return (ball_m + player_m) / 2 if after["player"] == a["player"] else min(ball_m, player_m)

    def won(kinds, ms, player, team):
        """A pass that was caught, or the ball taken from an opponent who had it."""
        if _any(kinds, "intercept", "aerialClearanceSucceededByCatch"):
            add("interception", ms, player, team, success=True)
        elif "cutoff" in kinds:
            before = [a for a in acts if a["ms"] < ms and a["label"] != "OUT"][-1:]
            theirs = "groundDuelSucceeded" in kinds or had(ms, 1 - team) \
                or any(a["label"] == "DRIVE" and a["team"] != team for a in before)
            add("tackle" if theirs else "interception", ms, player, team, success=True)

    touches = [e for e in entries if _touches(e["kinds"])]
    outs = [a["ms"] for a in acts if a["label"] == "OUT"]
    blocks = [e for e in entries if _any(e["kinds"], "block")]
    kickoff = True
    for i, a in enumerate(acts):
        label, ms, player, team, kinds = (a[k] for k in ("label", "ms", "player", "team", "kinds"))
        entry = None if a["entry"] is None else entries[a["entry"]]
        after = acts[i + 1] if i + 1 < len(acts) else None
        if entry:
            used.add(a["entry"])
            if label != "PLAYER SUCCESSFUL TACKLE":
                won(kinds, ms, player, team)
        metres = _metres(entry, team, bend) if entry else None
        length = None if metres is None else length_label(metres)
        if label in ("SHOT", "GOAL"):
            add("shot", ms, player, team, setpiece=_restart(kinds),
                on_target=True if label == "GOAL" or "goal" in kinds or _any(kinds, "shotOnTarget") else False if entry else None)
        elif label in KICKS and _is_clearance(kinds):
            add("clearance", ms, player, team, length=length)
        elif label in KICKS and (label != "HEADER" or _is_kick(kinds)):
            restart = {"THROW IN": "throw_in"}.get(label) or _restart(kinds) or ("free_kick" if label == "FREE KICK" else None)
            if kickoff and restart is None and np.linalg.norm(place(ms)) < CENTRE_M:
                restart = "kickoff"
            worked = _any(kinds, "passSucceeded", "crossSucceeded", "goalKickSucceeded")
            lost = _any(kinds, "passFailed", "crossFailed", "goalKickFailed")
            add("pass", ms, player, team, setpiece=restart, length=length, success=True if worked else False if lost else None)
        elif label == "DRIVE":
            if after and ran(a, after) >= CARRY_M:
                own = after["team"] == team
                # over the line is lost; when the opponent put it there, the list does not say who had it
                add("carry", ms, player, team, success=own if after["label"] != "OUT" else False if own else None)
            else:
                leave_open("carry", ms)
        elif label == "PLAYER SUCCESSFUL TACKLE":
            add("tackle", ms, player, team, success=True)
        elif label == "BALL PLAYER BLOCK":
            if _any(kinds, "block"):
                add("block", ms, player, team, success=True)
            elif not any(abs(e["ms"] - ms) <= SAME_MS for e in blocks):      # it names the player who kicked
                add("block", ms, None, 1 - team, success=True)
        if label != "OUT":
            kickoff = label == "GOAL"
    shots = [e for e in events if e["type"] == "shot"]
    for k, e in enumerate(entries):
        ms, player, team, kinds = e["ms"], e["player_id"], side.get(e["player_id"]), e["kinds"]
        if ms < 0 or ms / 1000 * SOURCE_FPS >= len(ball):
            continue
        if _is_save(kinds) and any(0 <= ms / 1000 - s["time_s"] < SAVE_S and s["team"] != team for s in shots):
            add("save", ms, player, team, success=True)
        if k in used:
            continue
        won(kinds, ms, player, team)
        if "possession" in kinds and team is not None and not kinds & {"cutoff", "intercept"} and had(ms, 1 - team):
            leave_open("tackle", ms)
        if _any(kinds, "tackleSucceeded", "tackleFailed"):
            add("tackle", ms, player, team, success=_any(kinds, "tackleSucceeded"))
        if _is_clearance(kinds):
            add("clearance", ms, player, team)
        if _any(kinds, "block"):
            add("block", ms, player, team, success=True)

    # The list is silent about many balls that simply came to an opponent. The first touch after a lost pass is an
    # interception; after a clearance nobody can say.
    play = [a for a in acts if a["label"] != "BALL PLAYER BLOCK"]
    for e in [e for e in events if e["type"] in ("pass", "clearance") and not e["success"]]:
        ms = e["time_s"] * 1000
        after = next((a for a in play if a["ms"] > ms), None)
        if e["type"] == "clearance" and after and after["label"] != "OUT" and after["ms"] - ms <= LENGTH_S * 1000:
            e["length"] = length_label(float(np.linalg.norm(place(after["ms"]) - place(ms))))
        touch = next((n for n in touches if n["ms"] > ms), None)
        if touch and "possession" in touch["kinds"] and side.get(touch["player_id"]) == 1 - e["team"] \
                and not any(ms < o < touch["ms"] for o in outs):
            after = dict(label="DRIVE", ms=touch["ms"], player=touch["player_id"], team=1 - e["team"], kinds=set())
        if after is None or after["label"] in ("OUT", "THROW IN", "FREE KICK") or after["team"] == e["team"] \
                or _restart(after["kinds"]):
            continue
        until = after["ms"] / 1000 + 0.2
        if any(o["type"] in ("interception", "tackle", "block", "save", "clearance") and o["team"] != e["team"]
               and e["time_s"] <= o["time_s"] <= until for o in events):
            continue
        first = next((n for n in entries if ms < n["ms"] <= after["ms"] and side.get(n["player_id"]) == after["team"]
                      and not _lost_duel(n["kinds"]) and not _any(n["kinds"], "foul", "change", "goalAgainst")),
                     dict(ms=after["ms"], player_id=after["player"]))
        if e["type"] == "pass":
            add("interception", first["ms"], first["player_id"], after["team"], success=True)
        else:
            leave_open("interception", first["ms"])
    return sorted(events, key=lambda e: e["frame"]), unclear


def _runs(acts, entries, side):
    """The list has no DRIVE where a player won the ball or picked it up, and two where he pushed it on. Make it one per run."""
    touches = [e for e in entries if _touches(e["kinds"])]
    more = []
    for i, e in enumerate(touches):
        after = next((n for n in touches[i + 1:] if n["ms"] > e["ms"]), None)
        if (e["kinds"] & {"possession", "tackleSucceeded", "intercept", "cutoff"}) and not _plays_on(e["kinds"]) \
                and side.get(e["player_id"]) is not None and after and after["player_id"] == e["player_id"] \
                and after["ms"] - e["ms"] <= RUN_S * 1000 \
                and not any(a["label"] == "DRIVE" and a["player"] == e["player_id"] and abs(a["ms"] - e["ms"]) <= SAME_MS
                            or a["label"] == "OUT" and e["ms"] <= a["ms"] <= after["ms"] for a in acts):
            more.append(dict(label="DRIVE", ms=e["ms"], player=e["player_id"], team=side[e["player_id"]], entry=None, kinds=set()))
    out = []
    for a in sorted(acts + more, key=lambda a: a["ms"]):
        if a["label"] == "DRIVE" and a["player"] and out and out[-1]["label"] == "DRIVE" and out[-1]["player"] == a["player"] \
                and not any(out[-1]["ms"] < t["ms"] < a["ms"] and t["player_id"] != a["player"] for t in touches):
            continue
        out.append(a)
    return out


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


def straighten(metres, at, player):
    """How to lay a bent ball track over the players who had the ball, who stood at player (k, 2) at the rows `at`.

    Returns a function from places to places. It leaves those of a good track as they are.
    """
    known = np.isfinite(player).all(1)
    at, player = np.asarray(at)[known], player[known]
    if np.median(np.linalg.norm(metres[at] - player, axis=1)) <= STRAIGHT_M:
        return lambda xy: xy

    def terms(xy):
        x, y = (xy / PITCH * 2).T
        return np.stack([np.ones(len(x)), x, y, x * x, x * y, y * y], 1)
    a, weight = terms(metres[at]), np.ones(len(at))
    for _ in range(50):                       # players far away count little: the list may name the wrong one
        bend = np.linalg.lstsq(a * weight[:, None], player * weight[:, None], rcond=None)[0]
        weight = 1 / np.sqrt(1 + ((a @ bend - player) ** 2).sum(1))
    off = np.median(np.linalg.norm(a @ bend - player, axis=1))
    if off > BENT_M:
        raise ValueError(f"the ball is {off:.1f} m away from the players who have it")
    return lambda xy: np.clip(terms(xy) @ bend, -PITCH / 2 - 2, PITCH / 2 + 2)


def nudge(hint, image, placed, feet):
    """Correct places in the picture by how far the camera's numbers put the nearest players beside their feet.

    image is the sorted image number of each player, placed where the numbers put them and feet where they are.
    """
    off = np.full_like(hint, np.nan)
    starts, ends = (np.searchsorted(image, np.arange(len(hint)), s) for s in ("left", "right"))
    for i, (a, b) in enumerate(zip(starts, ends)):
        if b - a >= 5:
            near = a + np.argsort(np.linalg.norm(placed[a:b] - hint[i], axis=1))[:5]
            off[i] = np.median(feet[near] - placed[near], 0)
    return hint + smooth(fill(off), 6)


def as_engine(xy):
    """(places, seen) as the engine's BallPath gives them: a short gap is a straight line, in a long one the ball stays."""
    out, seen, last = np.tile(np.float64(CENTRE), (len(xy), 1)), np.zeros(len(xy), bool), None
    for i in np.flatnonzero(np.isfinite(xy).all(1)):
        if last is not None:
            gap = i - last
            between = np.arange(1, gap)
            short = gap - 1 <= BRIDGE
            out[last + 1:i] = xy[last] + between[:, None] / gap * (xy[i] - xy[last]) if short else xy[last]
            seen[last + 1:i] = short
        out[i], seen[i], last = xy[i], True, i
    if last is not None:
        out[last:] = xy[last]
    return out, seen


def smooth(track, images):
    return cv2.GaussianBlur(np.float32(track), (1, 2 * int(3 * images) + 1), sigmaX=1, sigmaY=images,
                            borderType=cv2.BORDER_REPLICATE).reshape(len(track), -1)


def not_the_ball(places, hint):
    """Leave out the spots of the panorama where the finder fires all through the half: a line, a board, a goal corner.

    places are lists of (k, 3) for each look, hint is the middle of the windows. The share counts only images that show the spot.
    """
    high = max([hint.max()] + [f[:, :2].max() for p in places for f in p if len(f)]) + 1
    n = int(high // CELL) + 2
    fired, shown = np.zeros((n, n)), np.zeros((n, n))
    half = np.array([LOOKS[-1], LOOKS[-1] * 9 / 16]) / 2
    for i, h in enumerate(hint):
        a, b = (np.maximum(c // CELL, 0).astype(int) for c in (h - half, h + half))
        shown[a[0]:b[0] + 1, a[1]:b[1] + 1] += 1
        cells = np.unique(np.concatenate([p[i][:, :2] for p in places]) // CELL, axis=0).astype(int)
        fired[cells[:, 0], cells[:, 1]] += 1
    bad = (fired > OFTEN * shown) & (fired >= 10 * FPS)
    out = []
    for p in places:
        cells = [(f[:, :2] // CELL).astype(int) for f in p]
        out.append([f[~bad[c[:, 0], c[:, 1]]] for f, c in zip(p, cells)])
    return out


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
    found = decode(*net({"image": _tensor([c[..., ::-1] for c in cuts + [cuts[-1]] * (BATCH - len(cuts))])}))
    return [np.c_[f["ball"][:, :2] * width / FRAME_W + c, f["ball"][:, 2]] for f, c in zip(found, corners)]


def film(video, out, hint, path, locator):
    """Write what the window sees as a small video and return the places for the ball, one list for each look.

    Without a locator nobody looks for the ball. An exam needs only the video and the events.
    """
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
                if locator is None:
                    look += [np.zeros((0, 3))] * len(pictures)
                elif pictures:
                    look += _look(locator, pictures, hint[start:start + len(pictures)], width)
            if len(pictures) < BATCH:
                break
        box.mux(stream.encode())
    part.replace(out)
    return places


def same_people(events, near):
    """Some files call a player by a team-mate's number for a part of the half: {number in the events: number in the tracks}.

    events are the players of the actions in order, near the players whose track was nearest to the ball then. Returns
    (k, before, after): the numbers to use for the first k actions and for the others. Only a clear exchange counts.
    """
    events, near = np.asarray(events), np.asarray(near)

    def exchange(events, near):
        other = {}
        for p in set(events.tolist()):
            c = Counter(near[events == p].tolist())
            best, n = c.most_common(1)[0]
            if best != p and n >= 5 and n >= 2 * c[p]:
                other[p] = best
        while set(other) != set(other.values()):
            other = {p: q for p, q in other.items() if q in other and p in other.values()}
        right = sum(other.get(e, e) == n for e, n in zip(events.tolist(), near.tolist()))
        return right, other
    plain, best = int((events == near).sum()), (0, 0, {}, {})
    for k in range(0, len(events), 5):
        (a, before), (b, after) = exchange(events[:k], near[:k]), exchange(events[k:], near[k:])
        best = max(best, (a + b - plain, k, before, after), key=lambda x: x[0])
    return best[1:] if best[0] >= 15 else (0, {}, {})


def _ball(data, half, people):
    """(ball track in metres, laid over the players if it is bent, the function that did it, where(player, ms))."""
    track = np.load(data / f"ball/{half}_ball.npz")
    metres, at, player = fill(np.c_[track["x"], track["y"]].astype(float)), [], []
    rows = {k: i for i, k in enumerate(zip(people["frame"].tolist(), people["player"].tolist()))}
    acts = [(a["frame"], int(a["player_id"])) for a in _actions(data, half)
            if a["label"] in ("PASS", "HIGH PASS", "DRIVE") and a.get("player_id") and a["frame"] <= len(metres)]
    acts = [a for a in acts if a in rows]
    for frame, p in acts:
        at.append(frame - 1)
        player.append(people["pitch"][rows[frame, p]])
    bend = straighten(metres, at, np.array(player, float))

    order = np.argsort(people["frame"], kind="stable")
    team, frames, near = dict(zip(people["player"].tolist(), people["team"].tolist())), people["frame"][order], []
    for frame, p in acts:
        k = order[slice(*np.searchsorted(frames, [frame, frame + 1]))]
        k = k[people["team"][k] == team[p]]
        off = np.linalg.norm(people["pitch"][k] - bend(metres[frame - 1:frame]), axis=1)
        near.append(int(people["player"][k[np.nanargmin(off)]]))
    k, before, after = same_people([p for _, p in acts], near)
    until = acts[k][0] if k else 0

    def row(p, frame):
        return rows.get((frame, (before if frame < until else after).get(p, p)))
    if before or after:
        print(f"{half}: exchanged numbers {before} until {until / SOURCE_FPS / 60:.1f} min, then {after}", flush=True)
        player = [people["pitch"][row(p, f)] if row(p, f) is not None else (np.nan, np.nan) for f, p in acts]
        bend = straighten(metres, at, np.array(player, float))

    def where(p, ms):
        at = row(int(p), int(ms / 1000 * SOURCE_FPS) + 1)
        spot = None if at is None else people["pitch"][at].astype(float)
        return spot if spot is not None and np.isfinite(spot).all() else None
    return bend(metres), bend, where


def _actions(data, half):
    rows = json.loads((data / f"bas/{half[:6]}/{half[:6]}_12_class_events.json").read_text())["actions"]
    return [a for a in rows if a["gameTime"][0] == half[7]]


def _entries(data, half):
    with open(data / f"raw/{half[:6]}/{half[:6]}_player_nodes.csv", encoding="utf8") as f:
        return [e for e in csv.DictReader(f) if e["event_period"] == ("FIRST_HALF" if half[7] == "1" else "SECOND_HALF")]


def shoot(data, out, half, minutes, locator_file):
    """The slow part, which needs the large video: film the window and look for the ball."""
    from onball import runtime
    cv2.setNumThreads(1)
    match, name, rng = half[:6], f"{number(half):04d}", np.random.default_rng(number(half))
    people = dict(np.load(data / f"gsr/{half}.npz"))
    metres = _ball(data, half, people)[0]
    video = next((data / "videos").glob(f"**/{match}_panorama_{half[7:]}_half.mp4"))
    cap = cv2.VideoCapture(str(video))
    size, frames = (int(cap.get(3)), int(cap.get(4))), min(int(cap.get(7)), len(metres), int(minutes * 60 * SOURCE_FPS))
    cap.release()
    camera = read_table(data / f"raw/{match}/{match}_camera_intrinsics.npz")
    n = len(range(0, frames, EVERY))
    keep = np.flatnonzero((people["frame"] % EVERY == 1) & (people["frame"] <= frames) & np.isfinite(people["pitch"]).all(1))
    keep = keep[np.argsort(people["frame"][keep], kind="stable")]
    image, box = people["frame"][keep] // EVERY, people["box"][keep].astype(float)
    feet = box[:, :2] + box[:, 2:] * [0.5, 1]
    hint = smooth(fill(to_picture(camera, metres)), 3)[:frames:EVERY].astype(float)
    hint = np.clip(nudge(hint, image, to_picture(camera, people["pitch"][keep].astype(float)), feet), 0, np.array(size) - 1)
    crowd, tall = np.full((n, 2), np.nan), np.full(n, np.nan)
    starts, ends = (np.searchsorted(image, np.arange(n), s) for s in ("left", "right"))
    for i, (a, b) in enumerate(zip(starts, ends)):
        if b - a >= 12:
            crowd[i] = np.median(box[a:b, :2] + box[a:b, 2:] / 2, 0)
            near = a + np.argsort(np.abs(feet[a:b, 1] - hint[i, 1]))[:3]
            tall[i] = np.median(box[near, 3])
    crowd, tall = fill(crowd), np.clip(fill(tall[:, None])[:, 0], 28, 160)
    path = camera_path(hint, crowd, tall, size, rng)
    for f in ("rendered", "found"):
        (out / f).mkdir(parents=True, exist_ok=True)
    places = film(video, out / f"rendered/match_{name}.mp4", hint, path,
                  runtime.load(locator_file, "cpu", threads=1) if locator_file else None)
    n = len(places[0])
    np.savez(out / f"found/{name}.npz", hint=hint[:n], tall=tall[:n], path=path[:n],
             **{f"places{k}": np.concatenate(p) for k, p in enumerate(places)},
             **{f"count{k}": [len(x) for x in p] for k, p in enumerate(places)})


def build(data, out, half):
    """The quick part: events, answers and small pictures. Returns (images, events, share with the ball, share of sure ones)."""
    cv2.setNumThreads(1)
    name, rng = f"{number(half):04d}", np.random.default_rng(number(half))
    z = dict(np.load(out / f"found/{name}.npz"))
    hint, tall, path, n = z["hint"], z["tall"], z["path"], len(z["hint"])
    places = [np.split(z[f"places{k}"], np.cumsum(z[f"count{k}"])[:-1]) for k in range(len(LOOKS))]
    places = not_the_ball(places, hint)
    ball = follow([np.concatenate(p) for p in zip(*places)], hint, tall)
    each = [follow(p, hint, tall) for p in places]
    apart = [np.linalg.norm(e - ball, axis=1) for e in each]
    clear = np.all([[(np.r_[f[(f[:, :2] == xy).all(1), 2], 0].max()) >= CLEAR for f, xy in zip(p, e)]
                    for p, e in zip(places, each)], 0)              # good enough to teach the finder
    sure = np.all([d < 0.25 * tall for d in apart], 0)              # both looks say the same
    xy = (ball - path[:, :2]) * (FRAME_W / path[:, 2:])
    outside = ~((xy >= 0) & (xy < [FRAME_W, FRAME_H])).all(1)       # also true where it was not found
    xy[outside] = np.nan
    xy, seen = as_engine(xy)
    events, unclear = read_events(_actions(data, half), _entries(data, half),
                                  *_ball(data, half, dict(np.load(data / f"gsr/{half}.npz"))))
    events, unclear = ([e for e in x if e["frame"] < n] for x in (events, unclear))
    (out / "prepared").mkdir(parents=True, exist_ok=True)
    _store(out / f"rendered/match_{name}.mp4", out / f"prepared/{name}", xy, seen, sure & clear & ~outside, events, unclear, rng)
    return n, len(events), round(float(seen.mean()), 3), round(float((sure & clear & ~outside).mean()), 3)


def convert(data, out, half, minutes, locator_file, rebuild):
    if not rebuild:
        shoot(data, out, half, minutes, locator_file)
    return build(data, out, half)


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
    for kind, parts in ((".img", blobs), (".loc", loc_blobs)):       # a training that reads the old file keeps it
        new = base.with_suffix(kind + ".new")
        new.write_bytes(b"".join(parts))
        new.replace(base.with_suffix(kind))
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
    ap.add_argument("--no-ball", action="store_true", help="for the exam: do not look for the ball")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--rebuild", action="store_true", help="only make the material again from what was found before")
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for done in pool.map(convert_clip, *zip(*((a.data, a.out, m) for m in a.clips))) if a.clips else ():
            print("clip", *done, flush=True)
        jobs = {h: pool.submit(convert, a.data, a.out, h, a.minutes, None if a.no_ball else a.locator,
                               a.rebuild) for h in a.halves}
        for h, job in jobs.items():
            print(h, "images, events, ball found, ball sure:", *job.result(), flush=True)


if __name__ == "__main__":
    main()
