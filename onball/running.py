"""How far and how fast the players run, from the places of their feet in every image.

The numbers of this file were chosen on other matches, then compared once with GPS watches and once with the cameras of
another company. Distance and fast runs came out well, sprints too few: when several men sprint side by side, their
numbers are often mixed up, and what jumps is not measured.
"""
from dataclasses import dataclass

import numpy as np

from .schema import FPS, FRAME_H

SURE = 0.4                      # a camera less sure than this gives no places
SMOOTH_S = 0.4                  # the boxes shake: a straight line is fitted to the places around each moment, this wide
GAP, LEAST = 5, 8               # images: steps inside one stretch at most, and a stretch at least
HARD, FASTEST = 8.0, 10.5       # m/s2 and m/s that nobody reaches: the number went over to somebody else
AROUND = 5                      # images on both sides of such a moment that are not measured either
PIECE = 12                      # images between two such moments, at least; about a second
BESIDE = 1.5                    # metres outside the lines at which a player still takes part
EASY, FAST, SPRINT = 15, 20, 25 # km/h
RUN_S, FAST_S, SPRINT_S = 2.0, 0.8, 1.0      # a run is so long over EASY; a fast one so long over FAST, a sprint over SPRINT
ENOUGH = 10                     # minutes of all players of a team together, for a distance in 90 minutes
TEAMS = "AB"


@dataclass
class Stretch:
    """Somebody followed without a break: every image from `first` on has a place."""
    rows: np.ndarray            # which of the given places it was made from
    first: int
    places: np.ndarray          # (n, 2) metres
    speed: np.ndarray           # (n,) m/s
    real: np.ndarray            # (n,) False where he moves as nobody can


def smooth(places):
    """Places (n, 2), one for each image, without the shaking of the boxes, and the speed in m/s."""
    places, reach = np.asarray(places, float), int(3 * SMOOTH_S * FPS) + 1
    t = np.arange(-reach, reach + 1) / FPS
    weight = np.exp(-t ** 2 / 2 / SMOOTH_S ** 2)

    def around(values, power):
        return np.convolve(values, (weight * t ** power)[::-1], "full")[reach:reach + len(values)]
    n0, n1, n2 = (around(np.ones(len(places)), k) for k in range(3))
    s0, s1 = (np.stack([around(x, k) for x in places.T], 1) for k in range(2))
    n0, n1, n2, whole = (x[:, None] for x in (n0, n1, n2, n0 * n2 - n1 ** 2))
    return (n2 * s0 - n1 * s1) / whole, np.hypot(*((n0 * s1 - n1 * s0) / whole).T)


def stretches(ids, image, places):
    """Everybody's places (k, 2), all of them known, cut where he is not seen for more than a few images."""
    ids, image, places = np.asarray(ids), np.asarray(image), np.asarray(places, float)
    order, out = np.lexsort((image, ids)), []
    for rows in np.split(order, np.flatnonzero(np.diff(ids[order]) | (np.diff(image[order]) > GAP)) + 1):
        when = image[rows]
        if not len(rows) or when[-1] - when[0] + 1 < LEAST:
            continue
        every = np.arange(when[0], when[-1] + 1)
        smoothed, speed = smooth(np.stack([np.interp(every, when, x) for x in places[rows].T], 1))
        pull = np.hypot(*(np.gradient(np.gradient(smoothed, axis=0), axis=0) * FPS ** 2).T)
        wrong = np.flatnonzero((pull > HARD) | (speed > FASTEST))
        real = np.ones(len(every), bool)
        for i in wrong:
            real[max(i - AROUND, 0):i + AROUND + 1] = False
        out.append(Stretch(rows, int(when[0]), smoothed, speed, real))
    return out


def _spells(on):
    """(start, end) of each time that `on` is true without a break."""
    change = np.flatnonzero(np.diff(np.r_[False, on, False]))
    return list(zip(change[::2], change[1::2]))


def running(images, cameras, said):
    """What each team ran while it was seen.

    images: (ids, boxes, ...) of each image. cameras: for each image an object with to_metres(pixels), sure and size, or
    None. said: for each image (roles, teams, ...) as from people(); only who has a team counts.
    Returns {"A": numbers, "B": numbers}, without a team of which nothing was measured. The numbers are
        minutes: all its players together were measured for so long; metres: what they ran in that time
        seen: how many of them were measured at a time, on average over the whole film
        top_speed: the highest one that somebody kept up for a second, in km/h; single moments are mostly errors
        fast_runs, and the sprints among them.
    """
    known = [i for i, c in enumerate(cameras) if c is not None and c.sure >= SURE]
    ids, image, places, teams = [], [], [], []
    for i in known:
        boxes = np.asarray(images[i][1], float)
        if len(boxes):
            ids.append(images[i][0])
            image.append(np.full(len(boxes), i))
            feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
            feet[feet[:, 1] > FRAME_H - 4] = np.nan            # they are below the picture
            places.append(cameras[i].to_metres(feet))
            teams.append(said[i][1])
    if not ids:
        return {}
    ids, image, places, teams = (np.concatenate(x) for x in (ids, image, places, teams))
    there = np.isfinite(places).all(1)
    ids, image, places, teams = ids[there], image[there], places[there], teams[there]
    half = np.median([cameras[i].size for i in known], 0) / 2 + BESIDE
    out = {}
    for s in stretches(ids, image, places):
        called = teams[s.rows][np.searchsorted(image[s.rows], s.first + np.arange(len(s.speed)))]
        for a, b in _spells(s.real):
            team = np.bincount(called[a:b] + 1, minlength=3).argmax() - 1
            if b - a < PIECE or team < 0 or (np.abs(s.places[a:b]) < half).all(1).mean() < 0.5:
                continue
            row = out.setdefault(TEAMS[team], dict(minutes=0.0, metres=0.0, seen=0.0, top_speed=0.0, fast_runs=0, sprints=0))
            _count(row, s.speed[a:b])
    for row in out.values():
        row["seen"] = row["minutes"] * 60 * FPS / len(images)
    return dict(sorted(out.items()))


def _count(row, speed):
    row["minutes"] += len(speed) / FPS / 60
    row["metres"] += float(speed.sum() / FPS)
    kmh = speed * 3.6
    row["top_speed"] = max(row["top_speed"], float(np.lib.stride_tricks.sliding_window_view(kmh, PIECE).min(1).max()))
    for a, b in _spells(kmh > EASY):
        if b - a >= RUN_S * FPS and (kmh[a:b] > FAST).sum() >= FAST_S * FPS:
            row["fast_runs"] += 1
            row["sprints"] += int((kmh[a:b] > SPRINT).sum() >= SPRINT_S * FPS)


def shown(row):
    """[(text, value)] of what running() says of a team, as people read it. None: too little was seen to say it."""
    km = round(row["metres"] / row["minutes"] * 90 / 1000, 1) if row["minutes"] >= ENOUGH else None
    return [("km per player in 90 minutes", km),
            ("top km/h held for a second", round(row["top_speed"], 1)), ("fast runs seen", row["fast_runs"]),
            ("sprints seen", row["sprints"]), ("players followed at a time", round(row["seen"], 1))]
