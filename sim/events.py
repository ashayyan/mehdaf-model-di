"""Turn the simulator's raw ball touches into football events.

Units are metres. Team 0 attacks +x, team 1 attacks -x.
"""
import numpy as np

from onball.schema import MEDIUM_M, length_label

CONTROL, TRAP, SHORT, LONG, HIGH, HEADER, SHOT, DEFLECT, CATCH, INTERFERE, TRIP, SLIDE = range(2, 14)
PASSES = {SHORT, LONG, HIGH}
SETPIECES = {1: "kickoff", 2: "goal_kick", 3: "free_kick", 4: "corner", 5: "throw_in", 6: "penalty"}

HALF_X, HALF_Y = 55.0, 36.0
POST_Y, BAR_Z = 3.66, 2.44
CARRY_M = 5.0
PRESSURE_M = 4.0
SMOTHER_M, SMOTHER_S = 2.0, 0.25  # a kick stopped this close and this soon is a duel, not a pass
KEEPER = 0


def _merge(touches):
    """Drop repeats of the same contact, which the simulator logs on every physics step."""
    out = []
    for f, team, player, fn, _ in touches:
        if out:
            p = out[-1]
            same = (p["team"], p["player"]) == (team, player)
            if same and f - p["last"] <= 3 and (fn == p["fn"] or fn not in PASSES | {SHOT}):
                p["last"] = f
                continue
        out.append(dict(frame=int(f), last=int(f), team=int(team), player=int(player), fn=int(fn)))
    return out


def _first_out(ball, a, b):
    """First frame in (a, b] with the ball outside the pitch, or None."""
    seg = ball[a + 1:b + 1]
    out = (np.abs(seg[:, 0]) > HALF_X) | (np.abs(seg[:, 1]) > HALF_Y)
    return a + 1 + int(out.argmax()) if out.any() else None


def _on_frame(ball, shot, stop, side):
    """Would the ball, on its path just before `stop`, cross the goal line inside the goal?"""
    a = max(shot, stop - 4)
    b = stop - 1 if stop - 1 > a else stop
    v = (ball[b] - ball[a]) / max(b - a, 1)
    if v[0] * side <= 1e-6:
        return False
    t = (HALF_X * side - ball[b, 0]) / v[0]
    y, z = ball[b, 1] + v[1] * t, ball[b, 2] + v[2] * t
    return bool(abs(y) < POST_Y and z < BAR_Z)


def _setpiece(mode, frame):
    recent = mode[max(0, frame - 5):frame + 1]
    hit = recent[recent > 0]
    return SETPIECES.get(int(hit[-1])) if len(hit) else None


def _pressed(players, frame, team, spot):
    return bool(np.linalg.norm(players[frame, 1 - team] - spot[:2], axis=1).min() < PRESSURE_M)


def _smothered(ball, a, b, fps):
    return a["fn"] in PASSES and b is not None and a["team"] != b["team"] \
        and b["frame"] - a["frame"] <= SMOTHER_S * fps \
        and np.linalg.norm(ball[b["frame"], :2] - ball[a["frame"], :2]) < SMOTHER_M


def _through_keeper(ball, shot, keeper, after, side):
    """Frame at which a shot goes in although the keeper touched it, or None. after is the next touch, if any."""
    if keeper is None or keeper["team"] == shot["team"] or keeper["player"] != KEEPER:
        return None
    out = _first_out(ball, keeper["frame"], after["frame"] if after else len(ball) - 1)
    if out is None or ball[out, 0] * side <= HALF_X or not _on_frame(ball, keeper["frame"], out, side):
        return None
    return out


def derive_events(rec, fps):
    ball, players, mode = np.asarray(rec["ball"], float), rec["players"], rec["mode"]
    touches = _merge(rec["touches"])
    for t in touches:       # the simulator's shot kick, used by a defender to get rid of the ball
        if t["fn"] == SHOT and ball[t["frame"], 0] * (1 if t["team"] == 0 else -1) < 0:
            t["fn"] = HIGH
    last = len(ball) - 1
    events, consumed = [], -1

    def add(kind, t, end, **extra):
        e = dict(type=kind, frame=t["frame"], end_frame=int(end), team=t["team"], player=t["player"], length=None,
                 length_m=None, success=None, outcome=None, on_target=None,
                 setpiece=_setpiece(mode, t["frame"]) if kind in ("pass", "shot") else None)
        e.update(extra)
        events.append(e)

    for i, t in enumerate(touches):
        side = 1 if t["team"] == 0 else -1
        nxt = touches[i + 1] if i + 1 < len(touches) else None
        prev = touches[i - 1] if i else None
        end = nxt["frame"] if nxt else last
        out = _first_out(ball, t["frame"], end)
        stop = out if out is not None else end

        # How did this player come to touch the ball?
        if prev and prev["team"] != t["team"] and _first_out(ball, prev["frame"], t["frame"]) is None \
                and _setpiece(mode, t["frame"]) is None:
            if prev["fn"] == SHOT:
                keeper = t["player"] == KEEPER
                if keeper and _through_keeper(ball, prev, t, nxt, -side) is None and _on_frame(ball, prev["frame"], t["frame"], -side):
                    add("save", t, t["frame"], success=True)
                elif not keeper:
                    add("block", t, t["frame"], success=True)
            elif prev["fn"] in PASSES and not _smothered(ball, prev, t, fps):
                add("interception", t, t["frame"], success=True)
            elif prev["fn"] in PASSES | {CONTROL, TRAP}:
                add("tackle", t, t["frame"], success=nxt is None or nxt["team"] == t["team"])

        # What did the player then do with it?
        if t["fn"] == SHOT:
            goal = out is not None and ball[out, 0] * side > HALF_X and _on_frame(ball, t["frame"], out, side)
            late = None if out is not None else _through_keeper(ball, t, nxt, touches[i + 2] if i + 2 < len(touches)
                                                                else None, side)
            if late is not None:
                goal, stop = True, late
            if goal:
                outcome = "goal"
            elif out is not None or nxt is None:
                outcome = "off_target"
            elif nxt["team"] != t["team"] and nxt["player"] == KEEPER:
                outcome = "saved" if _on_frame(ball, t["frame"], stop, side) else "off_target"
            else:
                outcome = "blocked"
            add("shot", t, stop, outcome=outcome, on_target=outcome in ("goal", "saved"), success=outcome == "goal")
        elif _smothered(ball, t, nxt, fps):
            continue
        elif t["fn"] in PASSES:
            metres = float(np.linalg.norm(ball[stop, :2] - ball[t["frame"], :2]))
            reached = bool(nxt and out is None and nxt["team"] == t["team"] and nxt["player"] != t["player"])
            own_third = ball[t["frame"], 0] * side < -HALF_X / 3
            hoof = t["fn"] in (HIGH, LONG) and own_third and not reached and metres >= MEDIUM_M \
                and _setpiece(mode, t["frame"]) is None and _pressed(players, t["frame"], t["team"], ball[t["frame"]])
            add("clearance" if hoof else "pass", t, stop, length=length_label(metres), length_m=metres, success=reached)
        elif i > consumed and t["fn"] in (CONTROL, TRAP):
            j = i
            while j + 1 < len(touches) and touches[j]["fn"] in (CONTROL, TRAP) \
                    and (touches[j + 1]["team"], touches[j + 1]["player"]) == (t["team"], t["player"]) \
                    and _first_out(ball, touches[j]["frame"], touches[j + 1]["frame"]) is None:
                j += 1
            consumed = j
            done = touches[j]["frame"]
            if np.linalg.norm(ball[done, :2] - ball[t["frame"], :2]) >= CARRY_M:
                after = touches[j + 1] if j + 1 < len(touches) else None
                kept = touches[j]["fn"] in PASSES | {SHOT} or after is None or after["team"] == t["team"]
                add("carry", t, done, success=bool(kept),
                    length_m=float(np.linalg.norm(ball[done, :2] - ball[t["frame"], :2])))
    kicks = [e for e in sorted(events, key=lambda e: e["frame"]) if e["type"] in ("pass", "shot")]
    for restart in (0, *np.flatnonzero(np.diff(rec["score"], axis=0).any(1)) + 1):
        first = next((e for e in kicks if e["frame"] >= restart), None)
        if first:       # the simulator starts play with a run, not with a kick-off: nobody can say what this kick is
            first["probs"] = {"setpiece": 0.0}
    order = {"interception": 0, "tackle": 0, "block": 0, "save": 0}
    return sorted(events, key=lambda e: (e["frame"], order.get(e["type"], 1)))
