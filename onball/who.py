"""Who makes an action: everybody near the ball around the contact is weighed, and so are the actions before and after.

The numbers in `rules` are learned by training/train_who.py and are part of meta.json.
"""
import numpy as np

from .schema import FPS

STEPS = range(-6, 7)           # images around the contact that are looked at
FAR = 2.0                      # body heights from the ball at which a player no longer counts
SURE = 0.6                     # a team less likely than this is unknown
NOBODY = 0.25                  # score of "somebody who is not seen", so that a player far away is not taken for sure
NAMED = 0.55                   # so is a player with less than this share among all who may have acted for the team
GAP = round(8 * FPS)           # images between two actions that still tell something about each other
RULES = {"who": {"kick": [[2 * (-3 <= s <= 0), 0] for s in STEPS],                    # until something is learned
                 "carry": [[2 * (0 <= s <= 4), 0] for s in STEPS],
                 "win": [[2 * (0 <= s <= 2), 0] for s in STEPS]}, "next": {}}
RULE = {"pass": "kick", "shot": "kick", "clearance": "kick", "carry": "carry"}         # the others win the ball


def distances(ball, boxes):
    """How far each player's feet are from the ball, and the middle of the player sideways, in body heights."""
    x0, y0, x1, y1 = np.asarray(boxes, float).reshape(len(boxes), -1)[:, :4].T
    height = np.maximum(y1 - y0, 1)
    dx = np.maximum(np.maximum(x0 - ball[0], ball[0] - x1), 0)
    dy = np.maximum(np.maximum(y1 - height / 3 - ball[1], ball[1] - y1), 0)
    return np.hypot(dx, dy) / height, np.abs((x0 + x1) / 2 - ball[0]) / height


def near_ball(ball, boxes, ids, colours):
    """The players near the ball in one image: (ids, closeness (K, 2), colours). ball is None if it is not seen."""
    if ball is None or not len(boxes):
        return np.zeros(0, np.int64), np.zeros((0, 2), np.float32), np.zeros((0, 3), np.float32)
    away, off = distances(ball, boxes)
    near, close = away < FAR, 1 - away / FAR
    both = np.stack([close, close * np.maximum(1 - off, 0)], 1)
    return np.asarray(ids)[near], both[near].astype(np.float32), np.asarray(colours, np.float32)[near]


def candidates(near, contact):
    """(ids, how close each was in every image of STEPS (K, steps, 2), shirt colours or None)."""
    close, shirts = {}, {}
    for k, step in enumerate(STEPS):
        if 0 <= contact + step < len(near):
            for i, c, _ in zip(*near[contact + step]):
                close.setdefault(int(i), np.zeros((len(STEPS), 2)))[k] = c
    close = {i: c for i, c in close.items() if c[abs(np.array(STEPS)) <= 3].any()}      # was there at about the contact
    for ids, _, colours in near[max(contact - 12, 0):contact + 13]:
        for i, colour in zip(ids, colours):
            if int(i) in close and np.isfinite(colour).all():
                shirts.setdefault(int(i), []).append(colour)
    ids = list(close)
    return ids, np.array([close[i] for i in ids]).reshape(-1, len(STEPS), 2), \
        [np.median(shirts[i], 0) if i in shirts else None for i in ids]


def link(a, b):
    """Name of the rule that says how likely two actions in a row are by the same team."""
    how = {True: "ok", False: "lost", None: "unknown"}[a["success"]] if a["type"] in ("pass", "carry", "tackle") else "-"
    return f"{a['type']} {how} {b['type'] if b['type'] in ('tackle', 'interception') else 'other'}"


def _with_neighbours(events, alone, rules):
    """Chances of both teams for each action, given all actions of the match (forward and backward pass)."""
    same = [rules.get(link(a, b), 0.5) if b["contact"] - a["contact"] <= GAP else 0.5
            for a, b in zip(events, events[1:])]
    step = [np.array([[s, 1 - s], [1 - s, s]]) for s in same]
    alone = np.maximum(alone, 0.02)
    before, after = np.ones((2, *alone.shape))
    for i in range(1, len(events)):
        seen = before[i - 1] * alone[i - 1]
        before[i] = seen / seen.sum() @ step[i - 1]
    for i in range(len(events) - 2, -1, -1):
        seen = after[i + 1] * alone[i + 1]
        after[i] = step[i] @ (seen / seen.sum())
    all_ = before * alone * after
    return all_ / all_.sum(1, keepdims=True)


def who_acts(events, near, teams, rules):
    """[(team, player id, chance of the team)] of events in time order, each with type, contact (image) and success.

    near holds near_ball() of every image. A team or player that is not likely enough is None.
    """
    alone, found = np.full((len(events), 2), 0.5), []
    for i, e in enumerate(events):
        ids, close, shirts = candidates(near, e["contact"])
        parts = np.zeros((len(ids), 2))
        if ids:
            score = (close * np.array(rules["who"][RULE.get(e["type"], "win")])).sum((1, 2))
            share = np.exp(score - score.max())
            share /= share.sum() + np.exp(NOBODY - score.max())
            parts = share[:, None] * [teams.chances(c) for c in shirts]
            alone[i] = parts.sum(0) + (1 - parts.sum()) / 2        # somebody else, such as a keeper: either team
        found.append((ids, parts))
    out = []
    for (ids, parts), chance in zip(found, _with_neighbours(events, alone, rules["next"])):
        t = int(chance.argmax())
        team = "AB"[t] if chance[t] >= SURE else None
        all_ = parts[:, t].sum() + (1 - parts.sum()) / 2           # with the strangers, half of them for each team
        best = int(parts[:, t].argmax()) if ids else None
        named = team and ids and parts[best, t] >= max(NAMED * all_, parts[best, 1 - t])
        out.append((team, ids[best] if named else None, float(chance[t])))
    return out
