"""How far and how fast the players run, from the places of their feet in every image.

The numbers of this file were chosen on other matches, then compared once with GPS watches and once with the cameras of
another company. Distance and fast runs came out well, sprints too few: when several men sprint side by side, their
numbers are often mixed up, and what jumps is not measured.

running() tells what a whole team ran while it was seen. each() tells it of every single player, if somebody else has found out
which boxes are his in the whole film. A camera that follows the ball does not see him all the time, so each() also estimates
what he ran out of the picture. That was learned on four halves of which every place of every player is known.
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

# The shaking of the boxes that is still in the speed after smooth() has fitted its line. It makes every way longer, most of all
# that of who stands or walks.
SHAKE = 1.9                     # (m/s)2 of it for each m2 that the line leaves over; learned from GPS watches
LEVEL_S, OVER_S = 4.0, 1.0      # how wide what is left over, and the speed, are averaged
JUMP = 20                       # what is left over counts as so many times its middle value at most: more is no shaking
WALK = 10                       # km/h up to which all of it is taken out; less and less up to EASY, and nothing from there on, so
                                # that fast runs, sprints and top speeds are what they are without all this
STANDS = 0.8                    # who stands is as fast as the shaking makes him: so much of it is taken out at least

# When the game is on
FEW, WINDOW_S = 0.25, 60        # the game is on while more than this part of the usual number of players is followed, for most
                                # of so many seconds
HOLE_S = 180                    # and in a hole that is shorter than this

# What he ran out of the picture. The numbers of UNSEEN were fitted together on the four practice halves
CALM_S = 4.0                    # the pace of the men in the picture is averaged so wide
THREE = 3                       # and must come from so many
TRUST_S = 60                    # his own pace counts as if the usual pace had been seen of him for so long as well
NEAR_S, EDGE = 1.5, 6           # how long his speed at the edge of a gap goes on, and the images it is measured in
FADE_S = 10.0                   # in a gap much longer than this the straight way between its ends says little
UNSEEN = 0.87, 0.54, 0.50       # parts that count: pace of the others, his own speed at the edges, straight way
KEEPER, KEEPER_S = 0.43, 600    # a keeper has this part of the pace of a field man, believed like so many seconds of his own
KEEPER_UNSEEN = 0.92            # and out of the picture he is a little slower than in it

# How far off his metres may be: a part of those that were measured, and metres for each minute that was not, of a field man and
# of a keeper. 9 of 10 players of the four practice halves together are inside. In one match most men are off to the same side:
# what was learned on the two halves with the smaller errors held for only 7 of 10 men of the other two
OFF, OFF_UNSEEN, OFF_KEEPER = 0.055, 17.0, 12.0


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
    places = np.asarray(places, float)
    smoothed, velocity = _line(places)
    speed = np.hypot(*velocity.T)
    noise = SHAKE * _shaking(places)
    energy = _mean(velocity ** 2, OVER_S)
    whole = np.maximum(energy.sum(1), 1e-9)
    aside = (noise * energy[:, ::-1]).sum(1) / whole                   # shaking makes a way longer where it goes across it
    still = np.clip(noise.sum(1) / whole, 0, 1)                        # 1: there is nothing but shaking
    extra = aside + still * np.maximum(STANDS * noise.sum(1) - aside, 0)
    extra *= np.clip((EASY - speed * 3.6) / (EASY - WALK), 0, 1)
    return smoothed, speed * np.sqrt(np.clip(1 - extra / whole, 0, 1))


def _around(values, weight):
    """For each moment the sum of the values (n,) around it times the weights, of which there is an odd number."""
    reach = len(weight) // 2
    return np.convolve(values, weight[::-1], "full")[reach:reach + len(values)]


def _line(places):
    """Place and velocity (n, 2) at each moment, of a straight line that is fitted to the places around it."""
    reach = int(3 * SMOOTH_S * FPS) + 1
    t = np.arange(-reach, reach + 1) / FPS
    weight = np.exp(-t ** 2 / 2 / SMOOTH_S ** 2)
    n0, n1, n2 = (_around(np.ones(len(places)), weight * t ** k)[:, None] for k in range(3))
    s0, s1 = (np.stack([_around(x, weight * t ** k) for x in places.T], 1) for k in range(2))
    whole = n0 * n2 - n1 ** 2
    return (n2 * s0 - n1 * s1) / whole, (n0 * s1 - n1 * s0) / whole


def _mean(values, wide_s):
    """Average (n, 2) around each moment, weighted by a bell so wide."""
    reach = int(2.5 * wide_s * FPS)
    weight = np.exp(-(np.arange(-reach, reach + 1) / FPS / wide_s) ** 2 / 2)
    return np.stack([_around(x, weight) for x in values.T], 1) / _around(np.ones(len(values)), weight)[:, None]


def _shaking(places):
    """How much the box shakes around each moment, along and across the pitch (n, 2): m2 that the line leaves over.

    A line is fitted twice, so that starting and stopping do not count."""
    left = places - _line(places)[0]
    left = (left - _line(left)[0]) ** 2
    return _mean(np.minimum(left, JUMP * np.median(left, 0)), LEVEL_S)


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


def _is_sure(camera):
    return camera is not None and camera.sure >= SURE


def _places(images, cameras):
    """The image (k,) of every box of the film, and where on the pitch (k, 2) he stands: NaN where that is not known."""
    image, places = [], []
    for i, (camera, (_, boxes, *_)) in enumerate(zip(cameras, images)):
        boxes = np.asarray(boxes, float)
        image.append(np.full(len(boxes), i))
        places.append(np.full((len(boxes), 2), np.nan))
        if len(boxes) and _is_sure(camera):
            feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
            feet[feet[:, 1] > FRAME_H - 4] = np.nan            # they are below the picture
            places[-1] = camera.to_metres(feet)
    return np.concatenate(image), np.concatenate(places)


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
    if not len(images):
        return {}
    image, places = _places(images, cameras)
    there = np.isfinite(places).all(1)
    if not there.any():
        return {}
    ids, teams = (np.concatenate(x)[there] for x in ([i[0] for i in images], [i[1] for i in said]))
    image, places = image[there], places[there]
    half = np.median([c.size for c in cameras if _is_sure(c)], 0) / 2 + BESIDE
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
    _count_runs(row, speed)


def _count_runs(row, speed):
    kmh = speed * 3.6
    row["top_speed"] = max(row["top_speed"], float(np.lib.stride_tricks.sliding_window_view(kmh, PIECE).min(1).max()))
    for a, b in _spells(kmh > EASY):
        if b - a >= RUN_S * FPS and (kmh[a:b] > FAST).sum() >= FAST_S * FPS:
            row["fast_runs"] += 1
            row["sprints"] += int((kmh[a:b] > SPRINT).sum() >= SPRINT_S * FPS)


def each(who, men):
    """What every single player ran, for {name: what names.name() says of him} and who = the shown.Shown with these names.

    Returns {name: numbers}, without those who were never seen in their time. The numbers are
        minutes: he took part for so long, without the pause; seen: for so many of them he was measured
        metres: what he ran in all his minutes; what he ran out of the picture is estimated
        metres_seen: the part of it that was measured
        off: metres may be so many too high or too low. It was enough for 9 of 10 players in the matches it was learned on
        top_speed, fast_runs and sprints as in running(), only those that were seen: there were more.
    """
    image = np.repeat(np.arange(len(who)), who.count)
    names = np.array(sorted(men), int)
    his = np.flatnonzero(np.isin(who.name, names))
    if not len(his):
        return {}
    game = in_play(np.bincount(image[who.team >= 0], minlength=len(who)))
    on = np.zeros((len(names), len(who)), bool)
    for i, name in enumerate(names.tolist()):
        first, end = men[name]["there"]
        on[i, first:end] = game[first:end]
    man, places = np.searchsorted(names, who.name[his]), who.metres(his)
    use = on[man, image[his]] & np.isfinite(places).all(1)
    speed, place = np.full(on.shape, np.nan), np.full((*on.shape, 2), np.nan)
    for s in stretches(man[use], image[his][use], places[use]):
        i, there = man[use][s.rows[0]], slice(s.first, s.first + len(s.speed))
        speed[i, there], place[i, there] = np.where(s.real, s.speed, np.nan), s.places
    seen = np.isfinite(speed).any(1)
    if not seen.any():
        return {}
    keeper = np.array([men[name]["keeper"] for name in names.tolist()])
    guess = _out_of_the_picture(speed, place, on, keeper, who.pitch)
    return {name: _numbers(keeper[i], on[i], speed[i], guess[i]) for i, name in enumerate(names.tolist()) if seen[i]}


def _numbers(keeper, on, speed, guess):
    measured = np.isfinite(speed)
    metres = float(speed[measured].sum() / FPS)
    unseen = float((on.sum() - measured.sum()) / FPS / 60)
    row = dict(minutes=float(on.sum() / FPS / 60), seen=float(measured.sum() / FPS / 60),
               metres=metres + float(guess), metres_seen=metres,
               off=OFF * metres + (OFF_KEEPER if keeper else OFF_UNSEEN) * unseen, top_speed=0.0, fast_runs=0, sprints=0)
    for a, b in _spells(measured):
        if b - a >= PIECE:
            _count_runs(row, speed[a:b])
    return row


def in_play(followed):
    """True for the images (n,) in which the game is on. followed: how many players are followed in each."""
    followed = np.asarray(followed)
    if not followed.any():
        return np.zeros(len(followed), bool)
    enough = followed > FEW * np.median(followed[followed > 0])
    window = np.ones(2 * int(WINDOW_S * FPS / 2) + 1)
    game = _around(enough.astype(float), window) > _around(np.ones(len(enough)), window) / 2
    for a, b in _spells(~game):
        if a > 0 and b < len(game) and b - a < HOLE_S * FPS:
            game[a:b] = True
    return game


def _pace_of_the_others(speed):
    """The average speed of the men (men, images) who are in the picture at each moment (images,)."""
    n = speed.shape[1]
    measured = np.isfinite(speed)
    many = measured.sum(0)
    enough = many >= THREE
    mean = np.where(enough, np.where(measured, speed, 0).sum(0) / np.maximum(many, 1), 0)
    window = np.ones(2 * int(CALM_S * FPS / 2) + 1)
    images = _around(enough.astype(float), window)
    known = np.flatnonzero(images > 0.5)
    if not len(known):
        return np.full(n, speed[measured].mean())
    return np.interp(np.arange(n), known, _around(mean, window)[known] / images[known])


def _out_of_the_picture(speed, place, on, keeper, known):
    """Metres (men,) that each one ran while he took part and was not measured.

    speed (men, images) and place (men, images, 2) are NaN there. known (images,): where the pitch was found; if it was not, he may
    have been in the picture. All follow the ball, so he runs as those in the picture do at
    that moment, times how much he runs compared with them while he is seen. At both ends of a gap his own speed counts more, and
    in a short gap the straight way from one end to the other. A keeper does not run with the others: he keeps his own pace.
    """
    n = speed.shape[1]
    others = speed[~keeper] if np.isfinite(speed[~keeper]).any() else speed
    usual, group = np.nanmean(others), _pace_of_the_others(others)
    out = np.zeros(len(speed))
    for i, own in enumerate(speed):
        measured = np.isfinite(own)
        missing = on[i] & ~measured
        if keeper[i]:
            pace = (own[measured].sum() + KEEPER_S * FPS * KEEPER * usual) / (measured.sum() + KEEPER_S * FPS)
            out[i] = pace * np.where(known[missing], KEEPER_UNSEEN, 1).sum() / FPS
            continue
        trust = TRUST_S * FPS * usual
        pace = group * (own[measured].sum() + trust) / (group[measured].sum() + trust)
        edges, way = np.zeros(n), np.zeros(n)
        for a, b in _spells(~measured):
            into = np.arange(1, b - a + 1)                             # images since he was last seen
            for images, speeds in ((into, own[max(a - EDGE, 0):a]), (into[::-1], own[b:b + EDGE])):
                if np.isfinite(speeds).any():
                    edges[a:b] += np.exp(-images / FPS / NEAR_S) * (np.nanmean(speeds) - pace[a:b])
            if a > 0 and b < n:
                straight = np.hypot(*(place[i, b] - place[i, a - 1])) / (b - a + 1) * FPS
                way[a:b] = np.exp(-(b - a) / FPS / FADE_S) * (straight - pace[a:b])
        parts = np.where(known[missing], UNSEEN[0], 1), *UNSEEN[1:]
        out[i] = max(sum((part * x[missing]).sum() for part, x in zip(parts, (pace, edges, way))), 0) / FPS
    return out


def shown(row):
    """[(text, value)] of what running() says of a team, as people read it. None: too little was seen to say it."""
    km = round(row["metres"] / row["minutes"] * 90 / 1000, 1) if row["minutes"] >= ENOUGH else None
    return [("km per player in 90 minutes", km),
            ("top km/h held for a second", round(row["top_speed"], 1)), ("fast runs seen", row["fast_runs"]),
            ("sprints seen", row["sprints"]), ("players followed at a time", round(row["seen"], 1))]
