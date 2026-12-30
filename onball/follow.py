"""Follow everybody through a whole film: one number for each person, for as long as he can be told from the others.

onball/tracks.py numbers people image by image while the film is read, and where players cross, the number often leaves with
the other one. This is done again here when the film is over, from the boxes alone, and with what came after in view:

1. Boxes of images that follow each other are linked, but only where every other way to link them is clearly worse. That
   gives thousands of short pieces with hardly a mistake in them.
2. A piece is cut where it changes from the clothes of one team to those of the other.
3. Pieces are joined, first over gaps of a few images, at last over a minute. All ends and starts are paired at once in the
   best way, and again a pair counts only if every other way is clearly worse. For a pair speak the place and the speed on
   the pitch, the clothes, how tall he is, and where in his team he plays; against it, that he should have been seen meanwhile.

Whoever cannot be told from another gets a new number: a missing link costs little, a wrong one mixes up two players.
The numbers in this file were chosen on two matches of which it is known who is where.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve

from .pitch import UNIT, Camera
from .schema import FPS, FRAME_H, FRAME_W
from .teams import FLOOR, TeamModel, distinct, how_well

# places
BRIDGE = 12                    # images without a camera that lie between two others: if they are few, so do their cameras,
SAME_VIEW = 15.0               # if what is in the picture moved less than so many metres. If more, there was a cut
LOW = np.array([(160, 240), (480, 240)])                   # two pixels where this is looked at
FEWEST = 0.05                  # with fewer cameras than this part of the images, the places are those in the picture
MAN = 1.8                      # metres: then the usual box is so high,
DEEPER = 3                     # and a pixel down is so many times as far on the ground as one aside
SHAKE = 1.2, 1.4               # pixels by which feet are off, aside and down,
HIDDEN = 3.0                   # down more by so many times the part of him that somebody else covers,
LEAST_OFF = 0.05, 0.10         # but in metres never less than this, along and across the pitch

# step 1: links from image to image
ASIDE, DOWN = (0.8, 0.045), (0.6, 0.035)   # pixels that he is usually off the expected place: at least, and more for each pixel
                               # of the height of his box
GROWS = 0.08                   # the same for the logarithm of the height of his box
MOST = 12.0                    # what a link costs at most; staying alone costs as much
CUT, FEW = 6.0, 4              # Where the pitch is not known, links that cost more than this in the middle, if there are so many,
                               # show a cut. Where it is known, places tell who is who after a cut too
CLEARLY = 5.0                  # so much more the next best way must cost
CLEARLY_BLIND = 3.0            # as long as the teams are not known
ONE_LOOK = 0.7                 # weight of the clothes in a single image
STEP, NEWEST = 0.8, 0.25       # metres in an image at most, and how fast the speed that is expected follows the real one

# step 2: clothes that change
CHANGE, BELIEF = 7.0, 0.3      # what a change costs, and the weight of one look at the clothes,
MUCH, COVERED = 0.3, 0.2       # which counts only so much if more than this part of him is covered

# step 3: joining. Of each of these levels: the longest gap in seconds, by how much every other way must be worse, and how many
# images a piece must have to take part. Crumbs stand in the way of the others.
LEVELS = ((0.17, 8, 1), (0.4, 8, 1), (0.4, 6, 5), (0.4, 5, 1), (1, 6, 5), (1, 5, 1), (2, 6, 5), (2, 5, 5), (4, 6, 5), (4, 5, 5),
          (8, 6, 8), (8, 5, 8), (16, 6, 25), (16, 5, 25), (30, 6, 25), (30, 5, 25), (60, 6, 25), (60, 5, 25))
FIT = 15                       # images at each end of a piece from which its place and speed are taken
PUSH, FORGET = 2.0, 3.0        # how hard people change their speed (m2/s3), and after how many seconds little is left of it
USUAL_SPEED = 3.0              # m/s
LONG = 1.0                     # seconds: after longer gaps the table below tells better where he may be
# So many seconds after he was last seen he has gone on by TWO_SPEEDS times (speed when last seen + when seen again) + SHARED
# times what all the others moved meanwhile. What is left has the spread LEFT, in metres.
AFTER = np.array([0, 1, 2, 4, 8, 15, 30, 60])
TWO_SPEEDS = np.array([0, 0.5, 1, 1.43, 1, 0.5, 0.18, 0])
SHARED = np.array([0, 0, 0.06, 0.38, 0.79, 0.92, 0.95, 0.95])
LEFT = np.array([0.05, 0.25, 0.85, 2.6, 5.3, 7.3, 8.9, 9.5])
OTHERS = 0.01                  # men on a square metre who could be there in his place,
OTHER_SPEEDS = 6.0, 4.0        # and the variance of their speed, short and long after (m2/s2)
TAIL = 12.0                    # surprises happen: degrees of freedom of a Student distribution
JOINS = 8.0                    # what speaks for a join at once: nearly every end goes on somewhere
MISSED, MISSED_LATER = 3.0, 1.0            # what speaks against it for each second in which he should have been seen: in the
LATER = 5.0                                # first one, and in so many after it
LOOKS_ALIKE = 0.6              # weight of the shade of the clothes and of the height
VIEWS = 6.0                    # many looks at one piece tell no more about the team than so many
OPEN = 0.2                     # shade and height are taken from boxes that are covered less than this
SHADE = 0.55, 0.95, 0.8        # variance of the shade: of one man in two pieces, of two men of a team, and of one look
TALLNESS = 0.00012, 0.00023, 0.0001        # the same for the height, as a part of that of the camera

# where in his team somebody plays
EVERY = 12                     # images: about one place in a second is used
FROM_HOME, STAYS = 6.0, 5.0    # metres that he is away from his place in the team, and seconds until he is away in another way
IN_TEAM, DRIFT = 15.0, 1.0     # metres: how far places in the team are from its middle, how far that goes in a second by itself
KNOWS_TEAM = 2.0               # seconds: over longer gaps this place counts,
ALL_TOLD = 15.0                # over so long ones fully

# at last
CRUMB, HOLE = 5, int(3 * FPS)  # pieces of so few images may belong to somebody who has no box for at most so many,
FITS_IN, ALONE = 3.0, 1.5      # if they are this near to his way, in units of the usual error, and all others so much farther

PART = 20000                   # pieces that are worked on at once, to need less memory


@dataclass
class _Film:
    """Everybody in all images, one row for each box."""
    image: np.ndarray          # (N,)
    first: np.ndarray          # (images + 1,) the first row of each image
    feet: np.ndarray           # (N, 2) pixels
    height: np.ndarray         # (N,) pixels
    places: np.ndarray         # (N, 2) metres, NaN if not known
    pixel: np.ndarray          # (N, 2, 2) metres that a pixel aside and one down are there
    tall: np.ndarray           # (N,) height as a part of that of the camera, NaN if not known
    pitch: bool                # False: there are no cameras, and the places are those in the picture
    scene: np.ndarray          # (images,) places can be compared inside one scene only: without the pitch a cut begins a new one
    planes: np.ndarray         # (images, 3, 3) places / UNIT -> the picture, NaN without a camera
    covered: np.ndarray        # (N,) part of the lower half of the box that is behind a nearer one

    @property
    def shake(self):
        """How many metres the places are off (N, 2)."""
        down = SHAKE[1] * (1 + HIDDEN * self.covered)
        off = [np.hypot(self.pixel[:, k, 0] * SHAKE[0], self.pixel[:, k, 1] * down) for k in (0, 1)]
        return np.stack([np.hypot(x, least) for x, least in zip(off, LEAST_OFF)], 1)


def follow(images, cameras=None):
    """A new number for every box: a list with an array for each image, numbers from 0 on, by who comes first.

    images: (ids, boxes (K, 4 or more), looks (K, WHOLE), ...) of each image, as the engine keeps them; the ids are not used.
    cameras: an onball.pitch.Camera for each image, or None where the pitch is not known.
    """
    count = [len(boxes) for _, boxes, *_ in images]
    if not sum(count):
        return [np.zeros(0, int) for _ in images]
    film = _film(images, cameras or [None] * len(images))
    looks = np.concatenate([looks for _, boxes, looks, *_ in images if len(boxes)]).astype(float)
    names, cuts = _link(film, CLEARLY_BLIND)
    if not film.pitch:
        film.scene = np.searchsorted(cuts, np.arange(len(images)), "right")
    kinds, share, shade = _clothes(film, looks, names)
    names, _ = _link(film, CLEARLY, kinds, share)
    names = _cut_where_clothes_change(film, names, kinds)
    shake, stream = film.shake, _stream(film, names)
    for reach, clearly, least in LEVELS:
        names = _join(film, names, (kinds, share, shade), shake, stream, reach, clearly, least)
    names = _cut_where_clothes_change(film, names, kinds)
    names = _fill(film, names, shake)
    _, begins, names = np.unique(names, return_index=True, return_inverse=True)
    names = np.argsort(np.argsort(begins))[names]                      # rows are in the order of time
    return np.split(names, film.first[1:-1])


# ---- what is known of each box

def _film(images, cameras):
    count = np.array([len(boxes) for _, boxes, *_ in images])
    first = np.r_[0, np.cumsum(count)]
    boxes = np.concatenate([np.asarray(b, float)[:, :4] for _, b, *_ in images if len(b)])
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    n, cameras = len(boxes), _bridged(cameras)
    film = _Film(np.repeat(np.arange(len(images)), count), first, feet, np.maximum(boxes[:, 3] - boxes[:, 1], 4),
                 np.full((n, 2), np.nan), np.full((n, 2, 2), np.nan), np.full(n, np.nan),
                 np.mean([c is not None for c in cameras]) >= FEWEST, np.zeros(len(images), int),
                 np.full((len(images), 3, 3), np.nan), _covered(boxes, first))
    if not film.pitch:
        _places_in_the_picture(film)
        return film
    for i, camera in enumerate(cameras):
        if camera is None or not count[i]:
            continue
        rows = slice(first[i], first[i + 1])
        at = feet[rows]
        here, aside, up = camera.to_metres(np.r_[at, at + [1, 0], at - [0, 1]]).reshape(3, -1, 2)
        film.places[rows], film.pixel[rows] = here, np.stack([aside - here, here - up], 2)
        film.tall[rows], film.planes[i] = camera.heights(boxes[rows]), camera._to
    unknown = ~np.isfinite(film.pixel).all((1, 2))
    film.places[unknown] = film.pixel[unknown] = np.nan
    return film


def _bridged(cameras):
    """The cameras of a few images without one lie between their neighbours, if there was no cut."""
    out, known = list(cameras), [i for i, c in enumerate(cameras) if c is not None]
    for a, b in zip(known[:-1], known[1:]):
        if 1 < b - a <= BRIDGE + 1:
            old, new = cameras[a], cameras[b]
            if np.linalg.norm(new.to_metres(LOW) - old.to_metres(LOW), axis=1).max() < SAME_VIEW:
                for i in range(a + 1, b):
                    out[i] = Camera(old.x + (i - a) / (b - a) * (new.x - old.x), min(old.sure, new.sure))
    return out


def _covered(boxes, first):
    """The part of the lower half of each box that a nearer one covers. Nearer is whose feet are lower in the picture."""
    out = np.zeros(len(boxes))
    middle = (boxes[:, 1] + boxes[:, 3]) / 2
    for a, b in zip(first[:-1], first[1:]):
        if b - a < 2:
            continue
        x0, _, x1, y1 = boxes[a:b].T
        top = middle[a:b]
        wide = np.minimum(x1[:, None], x1) - np.maximum(x0[:, None], x0)
        high = np.minimum(y1[:, None], y1) - np.maximum(top[:, None], boxes[a:b, 1])
        part = np.maximum(wide, 0) * np.maximum(high, 0) / np.maximum((x1 - x0) * (y1 - top), 1)[:, None]
        part[y1[:, None] >= y1] = 0
        out[a:b] = part.max(1)
    return out


def _places_in_the_picture(film):
    """No cameras: metres are taken from the height of the boxes, and what the camera turns from what all boxes move."""
    across = MAN / np.median(film.height)
    metres = np.array([across, DEEPER * across])
    turned, last = np.zeros((len(film.planes), 2)), np.zeros(2)
    for i in range(1, len(turned)):
        a, b, c = film.first[i - 1:i + 2]
        turned[i] = turned[i - 1]
        if min(b - a, c - b) < 3:
            continue
        for reach in (40, 12):                             # pixels: first with who is about there, then with the nearest
            away = np.linalg.norm(film.feet[a:b, None] - last - film.feet[None, b:c], axis=2)
            to = away.argmin(1)
            both = np.flatnonzero((away.min(1) < reach) & (away.argmin(0)[to] == np.arange(b - a)))
            if len(both) > 2:
                last = np.median(film.feet[a:b][both] - film.feet[b:c][to[both]], 0)
        turned[i] += last
    film.places[:] = (film.feet + turned[film.image]) * metres
    film.pixel[:] = np.diag(metres)
    half = FRAME_W / 2
    film.planes[:] = np.diag([UNIT / metres[0] / half, UNIT / metres[1] / half, 1])
    film.planes[:, :2, 2] = -(turned + [(FRAME_W - 1) / 2, (FRAME_H - 1) / 2]) / half


def _clothes(film, looks, names):
    """The two teams of this film, found from the clothes of short pieces. For each box how well A, B and neither fit
    (logarithms, 0 for the best, NaN if the clothes are not seen); the shares of the three; the clothes, all in the same light."""
    looks = distinct(looks)
    ok = np.isfinite(looks).all(1) & np.isfinite(film.places).all(1)
    model = TeamModel().fit(looks[ok], film.places[ok], names[ok], film.image[ok])
    fits = np.full((len(looks), 3), np.nan)
    if model.centres is None:
        return np.zeros_like(fits), np.ones(3) / 3, np.full((len(looks), 6), np.nan)
    shade = model.still(looks, np.nan_to_num(film.places))
    seen = np.isfinite(shade).all(1)
    roots, share, even = model.rest
    found = [how_well(shade[seen], centre, root) for centre, root in zip(model.centres, roots)]
    found = np.stack([*found, np.full(seen.sum(), even)], 1)
    found = np.logaddexp(found, found[:, 2:] - FLOOR)
    fits[seen] = found - found.max(1, keepdims=True)
    return fits, share, shade


def _one_kind(one, other, share):
    """Logarithm of how much likelier these clothes (..., 3) are if both are of one team, or both of neither."""
    def total(fits):
        return np.logaddexp.reduce(fits + np.log(share), -1)
    return total(one + other) - total(one) - total(other)


# ---- step 1

def _link(film, clearly, kinds=None, share=None):
    """Names for the pieces of images that follow each other, linked where every other way costs more by `clearly`; and the
    images that begin after a cut."""
    feet, height, places = film.feet, film.height, film.places
    n = len(feet)
    to, speed, cuts = np.full(n, -1), np.zeros((n, 2)), []
    seen = np.isfinite(places[:, 0])
    to_pixels = np.linalg.inv(np.where(np.isfinite(film.pixel), film.pixel, np.eye(2)))
    looks = None if kinds is None else np.nan_to_num(kinds) * ONE_LOOK
    for image, (a, b, c) in enumerate(zip(film.first[:-2], film.first[1:-1], film.first[2:]), 1):
        if a == b or b == c:
            continue
        off = np.einsum("jkl,ijl->ijk", to_pixels[b:c], (places[a:b] + speed[a:b])[:, None] - places[None, b:c])
        off = np.where(np.isfinite(off), off, feet[a:b, None] - feet[None, b:c])
        high = (height[a:b, None] + height[None, b:c]) / 2
        away = ((off[..., 0] / (ASIDE[0] + ASIDE[1] * high)) ** 2 + (off[..., 1] / (DOWN[0] + DOWN[1] * high)) ** 2
                + (np.log(height[a:b, None] / height[None, b:c]) / GROWS) ** 2)
        cost = 2.5 * np.log1p(away / 4)                                # Student distribution, 4 degrees of freedom
        if looks is not None:
            cost -= np.minimum(_one_kind(looks[a:b, None], looks[None, b:c], share), 1)
        i, j, more = _best_links(cost)
        if not (film.pitch and seen[a:b].any() and seen[b:c].any()) and _is_cut(cost, i, j):
            cuts.append(image)
            continue
        sure = more > clearly
        i, j = a + i[sure], b + j[sure]
        to[i] = j
        step = np.clip(places[j] - places[i], -STEP, STEP)
        speed[j] = np.where(np.isfinite(step), speed[i] + NEWEST * (step - speed[i]), 0)
    linked = np.flatnonzero(to >= 0)
    return _groups(linked, to[linked], n), cuts


def _best_links(cost):
    """The cheapest links between rows and columns, and how much more the next best way costs that does without each link:
    he stays alone, he takes the place of somebody who is alone, or two change places."""
    i, j = linear_sum_assignment(np.minimum(cost, MOST))
    ok = cost[i, j] < MOST
    i, j = i[ok], j[ok]
    if not len(i):
        return i, j, np.zeros(0)
    own = cost[i, j]
    from_all, to_all = cost[:, j], cost[i]
    changed = from_all[i] + to_all[:, j].T - own[:, None] - own
    np.fill_diagonal(changed, np.inf)
    more = np.minimum(changed.min(0), MOST - own)
    alone = np.ones(cost.shape[0], bool)
    alone[i] = False
    if alone.any():
        more = np.minimum(more, from_all[alone].min(0) - own)
    alone = np.ones(cost.shape[1], bool)
    alone[j] = False
    if alone.any():
        more = np.minimum(more, to_all[:, alone].min(1) - own)
    return i, j, more


def _is_cut(cost, i, j):
    """Do most people of one image have nobody in the next one, although there are some? i, j: the best links."""
    most = min(cost.shape)
    return most >= FEW and np.median(np.r_[cost[i, j], np.full(most - len(i), MOST)]) > CUT


def _groups(i, j, n):
    """A number (n,) for each group of things that hang together through the pairs i, j."""
    return connected_components(coo_matrix((np.ones(len(i)), (i, j)), (n, n)), directed=False)[1]


# ---- step 2

def _cut_where_clothes_change(film, names, kinds):
    """Pieces that go over from one of the kinds (A, B, neither) to another for good become two.

    Along each piece the likeliest kinds are looked for, where every change costs CHANGE."""
    order = np.lexsort((film.image, names))
    looks = np.nan_to_num(kinds[order]) * BELIEF
    looks[film.covered[order] > MUCH] *= COVERED
    names = names[order]
    starts = np.r_[True, names[1:] != names[:-1]]
    came_from, best = [], None                             # for each box: the kind of the one before, if this is of kind 0, 1, 2
    kind = np.zeros(len(names), int)
    lasts = np.r_[starts[1:], True].tolist()
    for row, (look, start) in enumerate(zip(looks.tolist(), starts.tolist())):       # lists are much faster than arrays here
        if start:
            best = look
            came_from.append((0, 1, 2))
        else:
            top = best.index(max(best))
            changed = best[top] - CHANGE
            came_from.append(tuple(top if best[k] < changed else k for k in (0, 1, 2)))
            best = [max(best[k], changed) + look[k] for k in (0, 1, 2)]
        if lasts[row]:
            kind[row] = best.index(max(best))
    for row in range(len(names) - 1, 0, -1):
        if not starts[row]:
            kind[row - 1] = came_from[row][kind[row]]
    out = np.empty(len(names), int)
    out[order] = np.cumsum(starts | np.r_[False, kind[1:] != kind[:-1]])
    return out


# ---- step 3

@dataclass
class _Ends:
    """The first and the last moment of each piece that has a place, and what is seen of him in all of it."""
    name: np.ndarray           # (P,)
    images: np.ndarray         # (P,) how many of its images have a place
    first: np.ndarray          # (P,) image of the first place
    last: np.ndarray           # (P,) and of the last
    begins: np.ndarray         # (P,) image of the first box, with or without a place
    over: np.ndarray           # (P,) and of the last one
    start: np.ndarray          # (P, 2, 2) place and speed at the start, along and across the pitch
    start_off: np.ndarray      # (P, 2, 2, 2) their covariance
    end: np.ndarray
    end_off: np.ndarray


def _ends(film, names, shake):
    known = np.flatnonzero(np.isfinite(film.places[:, 0]))
    order = known[np.lexsort((film.image[known], names[known]))]
    name = names[order]
    change = np.r_[True, name[1:] != name[:-1]] if len(name) else np.zeros(0, bool)
    a = np.flatnonzero(change)
    b = np.r_[a[1:], len(order)][:len(a)]
    over, begins = np.zeros(names.max() + 1, int), np.full(names.max() + 1, film.image.max(initial=0) + 1)
    np.maximum.at(over, names, film.image)
    np.minimum.at(begins, names, film.image)
    start, start_off = _moving(film, order, a, b, shake, 1)
    end, end_off = _moving(film, order, a, b, shake, -1)
    return _Ends(name[a], b - a, film.image[order[a]], film.image[order[b - 1]], begins[name[a]], over[name[a]],
                 start, start_off, end, end_off)


def _moving(film, order, a, b, shake, way):
    """Place and speed at the start (way 1) or the end (way -1) of the pieces order[a:b], and their covariance.

    A straight line is fitted to the places of a second. The farther a place is in time the less it counts, as people change
    their speed; and places that do not fit count less."""
    state, off = np.zeros((len(a), 2, 2)), np.zeros((len(a), 2, 2, 2))
    for part in range(0, len(a), PART):
        some = slice(part, part + PART)
        rows = (a[some] if way > 0 else b[some] - 1)[:, None] + way * np.arange(FIT)
        there = (rows >= a[some, None]) & (rows < b[some, None])
        rows = order[np.clip(rows, 0, len(order) - 1)]
        age = np.abs(film.image[rows] - film.image[rows[:, :1]]) / FPS
        there &= age <= FIT / FPS * 1.3
        less, more = np.minimum(age[:, None], age[:, :, None]), np.maximum(age[:, None], age[:, :, None])
        pushed = PUSH * less ** 2 * (3 * more - less) / 6                        # covariance of a speed that changes at random
        both = there[:, None] & there[:, :, None]
        line = np.stack([np.ones_like(age), way * age], 2) * there[..., None]
        for axis in (0, 1):
            at = np.where(there, film.places[rows, axis], 0)
            usual = shake[rows, axis]
            doubt = usual
            for turn in range(3):
                spread = np.where(both, pushed, 0)
                spread[:, np.arange(FIT), np.arange(FIT)] += np.where(there, doubt ** 2, 1e6)
                solved = np.linalg.solve(spread, np.concatenate([line, at[..., None]], 2))
                normal = line.transpose(0, 2, 1) @ solved
                square = normal[:, :, :2]
                square[:, 1, 1] += 1 / USUAL_SPEED ** 2
                square = np.linalg.inv(square)
                found = square @ normal[:, :, 2:]
                miss = np.abs(at - (line @ found)[..., 0])
                doubt = usual * np.maximum(miss / (2.5 * np.hypot(usual, 0.15 * age + 0.1)), 1) ** 1.5
            state[some, axis], off[some, axis] = found[..., 0], square
    return state, off


@dataclass
class _Worn:
    """What each piece looks like."""
    kinds: np.ndarray          # (P, 3) how well A, B and neither fit, all looks together
    share: np.ndarray          # (3,)
    shade: np.ndarray          # (P, 6) how the clothes differ from the usual ones of the kind, on average; NaN if not seen
    shade_looks: np.ndarray    # (P,) and in how many looks
    tall: np.ndarray           # (P, 1)
    tall_looks: np.ndarray


def _worn(film, names, pieces, clothes):
    kinds, share, shade = clothes
    n = names.max() + 1
    seen = np.isfinite(kinds[:, 0])
    looks = np.bincount(names[seen], minlength=n)
    fits = np.stack([np.bincount(names[seen], x, n) for x in kinds[seen].T], 1)
    fits *= (np.minimum(looks, VIEWS) / np.maximum(looks, 1))[:, None]
    clear = seen & (film.covered < OPEN) & np.isfinite(shade).all(1)
    kind = fits.argmax(1)[names]
    usual = np.zeros((3, shade.shape[1]))
    for k in range(3):
        if (clear & (kind == k)).any():
            usual[k] = np.median(shade[clear & (kind == k)], 0)

    def mean(values, rows):
        count = np.bincount(names[rows], minlength=n)
        total = np.stack([np.bincount(names[rows], x, n) for x in values[rows].T], 1)
        return np.where(count > 0, 1, np.nan)[pieces, None] * (total / np.maximum(count, 1)[:, None])[pieces], count[pieces]
    tall = np.isfinite(film.tall) & (film.covered < OPEN)
    return _Worn(fits[pieces], share, *mean(shade - usual[kind], clear), *mean(film.tall[:, None], tall))


def _alike(values, looks, i, j, variances):
    """Logarithm of how much likelier pieces i and j differ so little (or so much) if they are one man than if they are two."""
    one, two, noise = variances
    noise = noise / np.clip(looks[i], 0.1, 25)[:, None] + noise / np.clip(looks[j], 0.1, 25)[:, None]
    same, other = 2 * one + noise, 2 * two + noise
    away = (values[i] - values[j]) ** 2
    out = -(away / same - away / other) / 2 - np.log(same / other) / 2
    return np.maximum(np.nan_to_num(out).sum(1), -4)


def _stream(film, names):
    """How far all people together have moved since the first image (images, 2). When play goes to the other end, all go."""
    order = np.lexsort((film.image, names))
    a, b = order[:-6], order[6:]
    row = (names[a] == names[b]) & (film.image[b] - film.image[a] == 6)
    speed = (film.places[b[row]] - film.places[a[row]]) / 6
    at = film.image[a[row]] + 3
    known = np.isfinite(speed).all(1)
    speed, at = speed[known], at[known]
    order = np.argsort(at, kind="stable")
    speed, first = speed[order], np.searchsorted(at[order], np.arange(len(film.first)))
    out = np.zeros((len(film.first) - 1, 2))
    for i, (a, b) in enumerate(zip(first[:-1], first[1:])):
        if b - a > 3:
            out[i] = np.median(speed[a:b], 0)
    return np.cumsum(out, 0)


def _join(film, names, clothes, shake, stream, reach, clearly, least):
    """Join the pieces with gaps of at most `reach` seconds between them, and return the new names."""
    names = np.unique(names, return_inverse=True)[1]
    ends = _ends(film, names, shake)
    worn = _worn(film, names, ends.name, clothes)
    i, j = _candidates(film, ends, reach, least)
    if not len(i):
        return names
    home = _homes(film, names, worn.kinds, ends.name, stream) if reach > KNOWS_TEAM else None
    good = _score(film, ends, worn, home, stream, i, j)
    i, j, good = i[good > 0], j[good > 0], good[good > 0]
    n = len(ends.name)
    group = _groups(i, j + n, 2 * n)[i]                    # which ends and starts have to do with each other
    order = np.argsort(group, kind="stable")
    i, j, good = i[order], j[order], good[order]
    one, other = [], []
    for rows in np.split(np.arange(len(i)), np.flatnonzero(np.diff(group[order])) + 1):
        if len(rows) == 1:
            sure = rows[good[rows] > clearly]
            one.append(i[sure])
            other.append(j[sure])
        elif len(rows):
            a, row = np.unique(i[rows], return_inverse=True)
            b, column = np.unique(j[rows], return_inverse=True)
            table = np.zeros((len(a), len(b)))
            table[row, column] = good[rows]
            row, column, more = _best_pairs(table, clearly)
            one.append(a[row[more > clearly]])
            other.append(b[column[more > clearly]])
    one, other = (ends.name[np.concatenate([np.zeros(0, int), *x])] for x in (one, other))
    return _groups(one, other, names.max() + 1)[names]


def _candidates(film, ends, reach, least):
    """All pairs (i, j) of pieces of which j starts within `reach` seconds after the end of i, not farther than one can get."""
    big = np.flatnonzero(ends.images >= least)
    order = big[np.argsort(ends.first[big])]
    first = ends.first[order]
    a = np.searchsorted(first, ends.over[big], "right")
    b = np.maximum(np.searchsorted(first, ends.last[big] + reach * FPS + 0.5, "right"), a)
    count = b - a
    i = np.repeat(big, count)
    j = order[np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + np.repeat(a, count)]
    gap = (ends.first[j] - ends.last[i]) / FPS
    far = np.linalg.norm(ends.start[j, :, 0] - ends.end[i, :, 0], axis=1)
    near = far < 4 + 8 * np.minimum(gap, LONG + 0.4 * (gap - LONG))
    near &= film.scene[ends.first[j]] == film.scene[ends.last[i]]
    near &= ends.begins[j] > ends.over[i]                              # he is not beside himself while the pitch is not known
    return i[near], j[near]


def _score(film, ends, worn, home, stream, i, j):
    """Logarithm of how much likelier piece j is piece i going on than one of the others around. Below 0 it is another."""
    gap = (ends.first[j] - ends.last[i]) / FPS
    long = gap > LONG
    near, away = _soon(ends, i, j, gap)
    near[long], away[long] = _later(ends, stream, i[long], j[long], gap[long])
    place = near - np.log(OTHERS) - (TAIL + 4) / 2 * np.log1p(away / TAIL)
    in_view = np.ones(len(i))
    in_view[long] = _in_view(film, ends, i[long], j[long])
    missed = in_view * (MISSED * np.minimum(gap, 1) + MISSED_LATER * np.clip(gap - 1, 0, LATER))
    alike = _alike(worn.shade, worn.shade_looks, i, j, SHADE) + _alike(worn.tall, worn.tall_looks, i, j, TALLNESS)
    out = JOINS + place + _one_kind(worn.kinds[i], worn.kinds[j], worn.share) - missed + LOOKS_ALIKE * alike
    return out if home is None else out + _same_home(home, i, j, gap)


def _soon(ends, i, j, gap):
    """Of place and speed after a short gap: the logarithm of their density where they are expected, against that of the speed
    of anybody; and how far they are from there, squared, in units of the spread.

    Speed changes at random and is slowly forgotten (Ornstein-Uhlenbeck process)."""
    keeps = np.exp(-gap / FORGET)
    goes = FORGET * (1 - keeps)
    push = PUSH * FORGET
    var_place = push * FORGET * (gap - 2 * goes + FORGET / 2 * (1 - keeps ** 2))
    var_both = push * FORGET / 2 * (1 - keeps) ** 2
    var_speed = push / 2 * (1 - keeps ** 2)
    near, away = np.zeros(len(i)), np.zeros(len(i))
    for axis in (0, 1):
        old, new, u, v = ends.end[i, axis], ends.start[j, axis], ends.end_off[i, axis], ends.start_off[j, axis]
        place, speed = new[:, 0] - old[:, 0] - goes * old[:, 1], new[:, 1] - keeps * old[:, 1]
        a = u[:, 0, 0] + 2 * goes * u[:, 0, 1] + goes ** 2 * u[:, 1, 1] + var_place + v[:, 0, 0]
        b = keeps * (u[:, 0, 1] + goes * u[:, 1, 1]) + var_both + v[:, 0, 1]
        c = keeps ** 2 * u[:, 1, 1] + var_speed + v[:, 1, 1]
        det = a * c - b ** 2
        away += (c * place ** 2 - 2 * b * place * speed + a * speed ** 2) / det
        near -= np.log(det) / 2 + np.log(2 * np.pi)
        near -= _density(new[:, 1], OTHER_SPEEDS[0] + v[:, 1, 1])
    return near, away


def _later(ends, stream, i, j, gap):
    """The same after a long gap, from the table at the top; here `away` is that of the place alone."""
    share, along, left = (np.interp(gap, AFTER, x) for x in (TWO_SPEEDS, SHARED, LEFT))
    keeps = np.exp(-gap / 2.5)
    near, away = np.zeros(len(i)), np.zeros(len(i))
    for axis in (0, 1):
        old, new, u, v = ends.end[i, axis], ends.start[j, axis], ends.end_off[i, axis], ends.start_off[j, axis]
        others = stream[ends.first[j], axis] - stream[ends.last[i], axis]
        place = new[:, 0] - old[:, 0] - share * (old[:, 1] + new[:, 1]) - along * others
        spread = (left ** 2 + u[:, 0, 0] + v[:, 0, 0] + 2 * share * (u[:, 0, 1] - v[:, 0, 1])
                  + share ** 2 * (u[:, 1, 1] + v[:, 1, 1]))
        near -= np.log(2 * np.pi * spread) / 2
        away += place ** 2 / spread
        usual = OTHER_SPEEDS[1]
        near += _density(new[:, 1] - keeps * old[:, 1], usual * (1 - keeps ** 2) + v[:, 1, 1] + keeps ** 2 * u[:, 1, 1])
        near -= _density(new[:, 1], usual + v[:, 1, 1])
    return near, away


def _density(off, variance):
    """Logarithm of the density of a normal distribution."""
    return -(off ** 2 / variance + np.log(2 * np.pi * variance)) / 2


def _in_view(film, ends, i, j, edge=8, parts=5):
    """The part of the way from the end of i to the start of j that lies in the picture: there he should have had a box."""
    out = np.zeros(len(i))
    old, new = ends.end[i, :, 0], ends.start[j, :, 0]
    for k in range(parts):
        gone = (k + 0.5) / parts
        image = np.round(ends.last[i] + gone * (ends.first[j] - ends.last[i])).astype(int)
        at = np.einsum("ijk,ik->ij", film.planes[image], np.c_[(old + gone * (new - old)) / UNIT, np.ones(len(i))])
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = np.abs(at[:, :2] / at[:, 2:]).T * FRAME_W / 2                 # from the middle; the bend of the lens is small
        out += (at[:, 2] > 1e-3) & (x < FRAME_W / 2 - edge) & (y < FRAME_H / 2 - edge)
    return out / parts


def _homes(film, names, kinds, pieces, stream):
    """Where in his team each piece plays: (P, 2) metres from its middle, for how many seconds that was seen, and the team.

    A place on the pitch is the middle of his team at that second plus his place in the team. Both are not known, all are
    found at once by least squares, and the middle of the team is expected to go where everybody goes."""
    n = names.max() + 1
    kind = np.zeros(n, int)
    kind[pieces] = kinds.argmax(1)
    home, seconds = np.full((n, 2), np.nan), np.zeros(n)
    flow = stream[np.minimum(np.arange(0, len(stream) + EVERY, EVERY), len(stream) - 1)]
    for team in (0, 1):
        rows = np.isfinite(film.places[:, 0]) & (kind[names] == team)
        if not rows.any():
            continue
        seen, at, count = np.unique(names[rows] * len(flow) + film.image[rows] // EVERY, return_inverse=True, return_counts=True)
        place = np.stack([np.bincount(at, x) / count for x in film.places[rows].T], 1)
        man, second = np.divmod(seen, len(flow))
        men, man = np.unique(man, return_inverse=True)
        home[men] = _least_squares(place, man, second, flow)
        seconds[men] = np.bincount(man)
    return home[pieces], seconds[pieces], kind[pieces]


def _least_squares(place, man, second, flow):
    """The place in the team of each man, from place = middle[second] + home[man]."""
    men, seconds = man.max() + 1, second.max() + 1
    n = men + seconds
    seen, steady = 1 / (FROM_HOME ** 2 * STAYS), 1 / DRIFT ** 2
    middle = men + second
    diagonal = np.bincount(np.r_[man, middle], minlength=n) * seen
    diagonal[:men] += 1 / IN_TEAM ** 2
    diagonal[men:] += 1e-6
    diagonal[men:-1] += steady
    diagonal[men + 1:] += steady
    every, chain = np.arange(n), np.arange(men, n - 1)
    row = np.r_[every, man, middle, chain, chain + 1]
    column = np.r_[every, middle, man, chain + 1, chain]
    value = np.r_[diagonal, np.full(2 * len(man), seen), np.full(2 * len(chain), -steady)]
    right = np.stack([np.bincount(np.r_[man, middle], np.r_[x, x], n) for x in place.T], 1) * seen
    goes = np.diff(flow[:seconds], axis=0) * steady
    right[men + 1:] += goes
    right[men:-1] -= goes
    return spsolve(coo_matrix((value, (row, column)), (n, n)).tocsc(), right)[:men]


def _same_home(home, i, j, gap):
    """Logarithm of how much likelier one man plays at both places in the team than two of them. After a short gap the last place
    on the pitch tells it already."""
    at, seconds, team = home
    unsure = 12 + 250 / (seconds + 2)                      # m2, of what is seen of a man in so many seconds
    unsure = unsure[i] + unsure[j]
    away, out = (at[i] - at[j]) ** 2, np.zeros(len(i))
    for axis, wider, apart in ((0, 1.0, 140.0), (1, 1.3, 270.0)):                # apart: m2, between two men of a team
        one = unsure * wider
        two = one + apart
        out += -(away[:, axis] * (1 / one - 1 / two) + np.log(one / two)) / 2
    ok = (team[i] == team[j]) & (team[i] < 2) & np.isfinite(out)
    return np.where(ok, np.maximum(np.nan_to_num(out), -6), 0) * np.clip((gap - KNOWS_TEAM) / (ALL_TOLD - KNOWS_TEAM), 0, 1)


def _best_pairs(good, most):
    """The best way to pair rows with columns, where whoever stays alone counts 0: rows, columns, and by how much every way
    without that pair is worse, as far as that is not more than `most`.

    Another way is a round of changes: he takes the partner of a second one, who takes that of a third, and so on until
    somebody takes the one that is left, or some stay alone. The cheapest round through each pair is a shortest way in a
    graph of the pairs; all who are alone are one more point in it."""
    good = np.maximum(good, 0)
    i, j = linear_sum_assignment(-good)
    ok = good[i, j] > 0
    i, j = i[ok], j[ok]
    n, own = len(i), good[i, j]
    free_rows, free_columns = np.ones(good.shape[0], bool), np.ones(good.shape[1], bool)
    free_rows[i] = free_columns[j] = False
    cost = np.full((n + 1, n + 1), np.inf)                 # from a to b: a gives up his partner and takes that of b
    cost[:n, :n] = own[:, None] - np.where(good[np.ix_(i, j)] > 0, good[np.ix_(i, j)], -np.inf)
    cost[:n, n] = own - good[np.ix_(i, free_columns)].max(1, initial=0)
    cost[n, :n] = -good[np.ix_(free_rows, j)].max(0, initial=0)
    np.fill_diagonal(cost, np.inf)
    height = np.zeros(n + 1)                               # with these heights added no step costs less than nothing
    for _ in range(n + 1):
        lower = np.minimum(height, (height[:, None] + cost).min(0))
        if (lower > height - 1e-9).all():
            break
        height = lower
    a, b = np.nonzero(np.isfinite(cost))
    steps = np.maximum(cost[a, b] + height[a] - height[b], 0) + 1e-9             # a sparse 0 would be no step at all
    way = dijkstra(csr_matrix((steps, (a, b)), cost.shape), limit=most + 0.1)
    way += height - height[:, None]
    return i, j, (cost[:n] + way[:, :n].T).min(1)


# ---- at last

def _fill(film, names, shake):
    """Crumbs go to the one whose way passes there and who has no box just then."""
    names = np.unique(names, return_inverse=True)[1]
    image, places, size = film.image, film.places, np.bincount(names)
    known = np.isfinite(places[:, 0])
    rows = np.flatnonzero(known & (size[names] > CRUMB))
    rows = rows[np.lexsort((image[rows], names[rows]))]
    a, b = rows[:-1], rows[1:]
    hidden = (names[a] == names[b]) & (image[b] - image[a] > 1) & (image[b] - image[a] <= HOLE)
    a, b = a[hidden], b[hidden]
    order = np.argsort(image[a], kind="stable")
    a, b = a[order], b[order]
    leaves, back = image[a], image[b]
    found = {}                                             # for each crumb: (whose way passes there, row) of its boxes
    for row in np.flatnonzero(known & (size[names] <= CRUMB)):
        now = image[row]
        some = np.arange(np.searchsorted(leaves, now - HOLE), np.searchsorted(leaves, now))
        some = some[back[some] > now]
        if not len(some):
            continue
        i, j = a[some], b[some]
        gone = ((now - leaves[some]) / (back[some] - leaves[some]))[:, None]
        far = np.minimum(now - leaves[some], back[some] - now)[:, None] / FPS
        off = places[i] + gone * (places[j] - places[i]) - places[row]
        away = np.sqrt((off ** 2 / (2 * shake[row] ** 2 + (0.1 + 1.2 * far) ** 2)).sum(1))
        order = np.argsort(away)
        if away[order[0]] < FITS_IN and (len(order) == 1 or away[order[1]] > away[order[0]] + ALONE):
            found.setdefault(names[row], []).append((names[i[order[0]]], row))
    out, taken = names.copy(), set(zip(names.tolist(), image.tolist()))
    for crumb, boxes in found.items():
        name = boxes[0][0]
        rows = [row for _, row in boxes]
        if len(rows) == size[crumb] and all(x == name for x, _ in boxes) and not any((name, image[r]) in taken for r in rows):
            out[rows] = name
            taken.update((name, image[r]) for r in rows)
    return out
