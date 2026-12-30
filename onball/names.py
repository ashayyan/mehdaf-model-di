"""One name for every player through a whole match, although the camera follows the ball and nobody is in view all the time.

onball/follow.py numbers people for as long as they can be told from the others. That leaves hundreds of numbers for the same
man. Here they are cut into pieces, and those are handed out to eleven names for each team, so that all that is known fits best:

- Everybody has his place in the formation. It moves with the ball, and so with where the camera looks, and with the whole
  team; around it he wanders, and after some ten seconds little of that is left.
- Everybody has his shade of the clothes and his height. The light and the zoom change them for all of a team at once, so he is
  compared with the team mates who are seen at the same moment.
- After a gap he can only be as far away as people get in that time.
- A piece may also be nobody of the team: a second box on somebody, a man of the bench.

What is known of the names and which piece has which name depend on each other, so both are found in turns, from many starts at
once. In each turn the pieces are handed out in the order of time, and many ways to do so are followed side by side. The best
start wins.

Who comes in for another takes over his name: nobody can see that reliably, but a user knows it. went_off() ends a name there and
begins a new one.

Each half has names of its own. Many men change places at half-time and some do not come back: tied by place, clothes and height
only 4 to 7 of 10 men got their name back.

How good it is, on two matches with 25 minutes of each half. The numbers of names.json were learned on the other match, but the
limits below were chosen on both. If each man is given one name, 77, 85 and 81 % of the boxes in three halves have it (idf1), and
55 % in one with ten changes at once; 63 % there with went_off(), and 88 in place of 85 % in the one with two changes.
"""
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import gammaln

from .people import TURN
from .pitch import SIZE
from .schema import FPS, FRAME_H, FRAME_W
from .teams import WIDE, distinct

ELEVEN = 11                    # names of a team
TEAMS = "AB"
MIDDLE = np.array([[FRAME_W / 2, FRAME_H / 2 + 20]])         # the pixel that tells where the camera looks,
FARTHEST = 55.0, 36.0          # metres from the middle of the pitch, not farther than this

# the pieces that are handed out
STEP = 6                       # images: about one place in half a second is used
GAP = 13                       # images: a number that is away for longer begins a new piece
FEWEST = 4                     # boxes that a piece must have
ROUND = 7                      # images over which places are averaged
INSIDE_S = 2.0                 # seconds between the places that tell how well a piece fits a name
TOP_SPEED = 8.0                # m/s

# clothes and height
LOOKS = 7                      # six numbers of the clothes and the height
PACE = 8                       # images over which the speed is taken that changes how somebody looks
LEARNS = 1000                  # boxes of a team that it takes to learn what place, size and speed do to the looks
HOLDS = 0.02                   # how much that is held back
BLOCK = 50                     # images: the light and the zoom are the same for a whole team for about so long
FEW = 5                        # boxes: the looks of a piece with fewer are not known
USUAL_LIGHT = 100.0            # the usual light counts like so many boxes
TRUST = np.array([0.8] * 6 + [1.0])        # how much of the looks to believe
TAILS = 4.0                    # surprises happen: degrees of freedom of a Student distribution
ONE_TEAM = 8.0                 # how much looks differ in a team is learned from it, and what is usual counts like so many names

# places
FORGET_S = 11.0                # seconds after which little is left of the way somebody has wandered off
SHAKE = 0.3                    # m2 that a place is off in any case
PULL_OFF = 0.3                 # how much the pull of the camera differs from man to man
SWAY = 12.0                    # how far a man wanders: what is usual counts like so many times FORGET_S
NEIGHBOURS = 0.8               # the shift of the team is held back like by so many more men
SHIFTS = 5                     # half seconds over which it is averaged
STRAY = 25.0                   # metres from his place that count at most for it
EDGES = np.array([-1e9, 0.02, 0.1, 0.2, 0.4, 0.6, 1, 1.5, 2, 3, 5, 8, 13, 20, 40])     # seconds: classes of gaps for the rules.
                               # The first: the new piece begins before the last one ends
LONG = 9                       # from this class on, who wanders more is held less tightly
AWAY = 60 * FPS                # images: who is away for longer may be anywhere
OVERLAP, TWICE = 25, -3.0      # a name may go on in a piece that begins so many images before the last one ends, at this price
ANYWHERE = -10.0               # logarithm: how likely it is to find somebody who does not belong to the team at a place

# the search. First many starts with few ways each, then the best of them with more
STARTS, KEPT = 16, 5
STAGES = (6, 20, 16), (4, 60, 20)          # turns, ways that are followed side by side, ways drawn from them to learn from
CUT = 25.0                     # ways so much less likely than the best are dropped (logarithm)
AGREE = 0.4, 0.6, 0.75, 0.85, 0.93, 0.98   # if the other starts give a name so much of the same boxes as the best one does,
SURE = 0.47, 0.55, 0.65, 0.75, 0.81, 0.86  # so many of its boxes were of one man in the matches it was learned on

# the halves
BIN_S = 5.0                    # seconds: how exactly a change of ends is found


@dataclass
class _Boxes:
    """The boxes of players and keepers in one half, one row for each, in the order of the images."""
    row: np.ndarray            # (N,) which box of the film it is
    image: np.ndarray          # (N,) counted from the start of the half
    number: np.ndarray         # (N,) the one of follow()
    team: np.ndarray           # (N,) 0 or 1
    keeper: np.ndarray         # (N,)
    box: np.ndarray            # (N, 5) pixels, and how sure the finder is
    place: np.ndarray          # (N, 2) metres, NaN if not known
    looks: np.ndarray          # (N, WHOLE) as from teams.look()
    tall: np.ndarray           # (N,) height as a part of that of the camera, NaN if not known

    def part(self, rows):
        return _Boxes(*(getattr(self, f.name)[rows] for f in fields(self)))


@dataclass
class _Men:
    """What is known of the names of one team, for each start. S starts, K names."""
    home: np.ndarray           # (S, K, 2) place while the camera looks at the middle
    pull: np.ndarray           # (S, K, 2) metres that he goes with each metre of the camera
    sway: np.ndarray           # (S, K, 2) m2 that he is away from there
    look: np.ndarray           # (S, K, LOOKS) against the usual of the team
    unsure: np.ndarray         # (S, K, LOOKS) variance of that
    differ: np.ndarray         # (S, LOOKS) variance of the looks in the team

    def some(self, starts):
        return _Men(*(getattr(self, f.name)[starts] for f in fields(self)))


@dataclass
class _Fit:
    """How well each piece fits each name. N pieces; the arrays that begin or end a piece have one more, for "none before"."""
    off_start: np.ndarray      # (S, N, K, 2) metres from the place of the name when the piece begins
    off_end: np.ndarray        # (S, N + 1, K, 2) and when it ends
    at_start: np.ndarray       # (S, N, K, 2) the place of the name at these moments
    at_end: np.ndarray         # (S, N + 1, K, 2)
    own: np.ndarray            # (S, N, K) logarithm: the way inside the piece, and the looks
    nobody: np.ndarray         # (S, N) the same if it is nobody of the team


def rules():
    """The learned numbers, as arrays."""
    known = json.loads(Path(__file__).with_name("names.json").read_text(encoding="utf-8"))
    return {k: np.array(v, float) for k, v in known.items()}


def name(images, cameras, said, seed=0):
    """Name every player of both teams.

    images: (ids, boxes (K, 5), looks (K, WHOLE), ...) of each image, the ids from follow(). cameras: an onball.pitch.Camera
        for each image, or None where the pitch is not known. said: (roles, teams, ...) of each image, from people().
    Returns for each image one whole number per box, -1 for who has no name; and {name: what is known of him}:
        team ("A" or "B") and keeper (True or False)
        half: 1 for the first one. Each half has names of its own
        there: (first, end) the images between which he takes part, the end not included
        sure: the part of his boxes that is probably of one man, 0.47 to 0.86, learned from how well several starts agree
    A team has eleven names in a half. Without a pitch nobody has a name.
    """
    count = [len(boxes) for _, boxes, *_ in images]
    names = np.full(sum(count), -1)
    boxes, aim = _boxes(images, cameras, said, count)
    if not len(boxes.row) or not np.isfinite(aim).any() or not np.isfinite(boxes.place).any():
        return _for_each_image(names, count), {}
    known, men = rules(), {}
    ends = _changes_of_ends(boxes, len(images))
    for half, (a, b) in enumerate(zip([0, *ends], [*ends, len(images)])):
        mine = np.flatnonzero((boxes.image >= a) & (boxes.image < b))
        part = boxes.part(mine)
        part.image = part.image - a
        for t, (found, sure) in _name_half(part, _filled(aim[a:b]), known, seed).items():
            for q in range(ELEVEN):
                his = np.flatnonzero(found == q)
                if len(his):
                    names[part.row[his]] = len(men)
                    men[len(men)] = dict(team=TEAMS[t], keeper=bool(part.keeper[his].mean() > 0.5), half=half + 1,
                                         there=(int(a), int(b)), sure=float(sure[q]))
    return _for_each_image(names, count), men


def went_off(names, image, men, name, moment):
    """The man with this name went off at that image, and somebody came in for him: from there on it is another name.

    names (N,) and image (N,) of each box, and men as from name(). Returns the same, names and men, with the change."""
    first, end = men[name]["there"]
    if not first < moment < end:
        raise ValueError("he does not play then")
    new = max(men) + 1
    names = np.where((names == name) & (image >= moment), new, names)
    return names, {**men, name: dict(men[name], there=(first, moment)), new: dict(men[name], there=(moment, end))}


def _for_each_image(names, count):
    return np.split(names, np.cumsum(count)[:-1]) if len(count) else []


# ---- what is known of each box

def _boxes(images, cameras, said, count):
    """The boxes of all who may get a name, and where on the pitch the camera looks in each image (images, 2), NaN if unknown."""
    aim, places, tall = np.full((len(images), 2), np.nan), [], []
    for i, ((_, boxes, *_), camera) in enumerate(zip(images, cameras)):
        places.append(np.full((len(boxes), 2), np.nan))
        tall.append(np.full(len(boxes), np.nan))
        if camera is None:
            continue
        aim[i] = camera.to_metres(MIDDLE)[0]
        if len(boxes):
            feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]].astype(float)
            places[i] = camera.to_metres(feet)
            places[i][feet[:, 1] > FRAME_H - 4] = np.nan                # they are below the picture
            tall[i] = camera.heights(boxes)
    if not sum(count):
        nothing = np.zeros(0, int)
        return _Boxes(*[nothing] * 5, np.zeros((0, 5)), np.zeros((0, 2)), np.zeros((0, WIDE)), np.zeros(0)), aim
    full = [i for i, k in enumerate(count) if k]
    roles, teams = (np.concatenate([said[i][k] for i in full]) for k in (0, 1))
    numbers, boxes, looks = (np.concatenate([images[i][k] for i in full]) for k in (0, 1, 2))
    row = np.flatnonzero((numbers >= 0) & (teams >= 0) & np.isin(roles, ["player", "keeper"]))
    image = np.repeat(np.arange(len(images)), count)
    return _Boxes(row, image[row], numbers[row], teams[row], roles[row] == "keeper", boxes[row].astype(float),
                  np.concatenate(places)[row], looks[row].astype(float), np.concatenate(tall)[row]), aim


def _filled(aim):
    """Where the camera looks, also in the images in which that is not known. Across the pitch it is counted from where it looks
    most, which is different on every ground, so that the place of a man is where he is then."""
    known = np.flatnonzero(np.isfinite(aim).all(1))
    if not len(known):
        return np.zeros_like(aim)
    aim = np.stack([np.interp(np.arange(len(aim)), known, aim[known, k]) for k in (0, 1)], 1)
    aim = np.clip(aim, np.negative(FARTHEST), FARTHEST)
    return aim - [0, np.median(aim[:, 1])]


def _starts(*columns):
    """Where in sorted columns another value begins: the first rows, and how many rows each value has."""
    new = np.zeros(len(columns[0]), bool)
    new[:1] = True
    for x in columns:
        new[1:] |= x[1:] != x[:-1]
    first = np.flatnonzero(new)
    return first, np.diff(np.r_[first, len(new)])


def _cut_into_pieces(boxes):
    """The number of the piece (N,) of each box, -1 if that is too short. It is cut where somebody is away for a second,
    or changes the team."""
    order = np.lexsort((boxes.image, boxes.number))
    number, image, team = boxes.number[order], boxes.image[order], boxes.team[order]
    new = np.r_[True, (np.diff(number) != 0) | (np.diff(image) > GAP) | (np.diff(team) != 0)]
    piece = np.cumsum(new) - 1
    piece[np.bincount(piece)[piece] < FEWEST] = -1
    out = np.empty(len(order), int)
    out[order] = piece
    return out


def _velocity(boxes, piece):
    """Metres per second (N, 2) of each box, from the places PACE images apart."""
    order = np.lexsort((boxes.image, piece))
    image, place, piece = boxes.image[order], boxes.place[order], piece[order]
    out = np.zeros((len(order), 2))
    if len(order) > PACE:
        images = image[PACE:] - image[:-PACE]
        same = (piece[PACE:] == piece[:-PACE]) & (piece[PACE:] >= 0) & (images <= 1.5 * PACE)
        step = (place[PACE:] - place[:-PACE]) / (np.maximum(images, 1) / FPS)[:, None]
        out[order[PACE // 2:-(PACE // 2)]] = np.where(same[:, None], step, 0)
    return np.clip(np.nan_to_num(out), -TOP_SPEED, TOP_SPEED)


def _looks(boxes, piece):
    """Clothes and height (N, LOOKS) against the usual of the team, NaN if not seen.

    What the ground, the size, the place and the pace do to them is taken out. It is learned team by team from how the same
    piece changes, so that it does not count who stands where."""
    with np.errstate(invalid="ignore", divide="ignore"):
        looks = np.c_[distinct(boxes.looks)[:, :6], 100 * np.log(np.where(boxes.tall > 0, boxes.tall, np.nan))]
    ground = boxes.looks[:, 6:WIDE]
    seen = np.isfinite(ground).all(1)
    if seen.any():
        ground = np.nan_to_num((ground - ground[seen].mean(0)) / (ground[seen].std(0) + 1e-6))
    ground = np.nan_to_num(ground)
    place, speed = np.nan_to_num(boxes.place) / 30, _velocity(boxes, piece) / 4
    causes = np.c_[ground, ground ** 2, place, place ** 2, place[:, 0] * place[:, 1], speed, np.abs(speed), np.hypot(*speed.T),
                   speed * place[:, :1]]
    causes = np.clip(causes, -6, 6)
    out = np.full(looks.shape, np.nan)
    for team in (0, 1):
        for k in range(LOOKS):
            rows = np.flatnonzero((boxes.team == team) & (piece >= 0) & np.isfinite(looks[:, k]))
            if not len(rows):
                continue
            value = looks[rows, k]
            if len(rows) >= LEARNS:
                many = np.maximum(np.bincount(piece[rows]), 1)

                def changes(x):
                    return x - (np.bincount(piece[rows], x) / many)[piece[rows]]
                cause = np.stack([changes(x) for x in causes[rows].T], 1)
                square = cause.T @ cause + np.eye(cause.shape[1]) * len(rows) * HOLDS
                value = value - causes[rows] @ np.linalg.solve(square, cause.T @ changes(value))
            out[rows, k] = value - np.median(value)
    return out


def _oddness(boxes, piece):
    """What tells a man of the team from a second box on somebody, or a man of the bench (N, 4): how sure the finder was, how much
    of the smaller one another box of the team covers, metres to the next one of the team (10 at most), metres off the pitch."""
    box, place = boxes.box, boxes.place
    over, near = np.zeros(len(box)), np.full(len(box), 10.0)
    good = np.flatnonzero(piece >= 0)
    for rows in np.split(good, np.flatnonzero(np.diff(boxes.image[good])) + 1):
        if len(rows) < 2:
            continue
        b = box[rows]
        sides = np.minimum(b[:, None, 2:4], b[None, :, 2:4]) - np.maximum(b[:, None, :2], b[None, :, :2])
        both, area = np.prod(np.maximum(sides, 0), 2), np.prod(b[:, 2:4] - b[:, :2], 1)
        both /= np.maximum(np.minimum(area[:, None], area[None]), 1)
        away = np.hypot(*(place[rows][:, None] - place[rows][None]).transpose(2, 0, 1))
        others = (boxes.team[rows][:, None] == boxes.team[rows][None]) & ~np.eye(len(rows), dtype=bool)
        over[rows] = np.where(others, both, 0).max(1)
        near[rows] = np.where(others & (away < 10), away, 10).min(1)
    outside = np.nan_to_num(np.maximum((np.abs(place) - np.array(SIZE) / 2).max(1), 0))
    return np.c_[box[:, 4], over, near, np.minimum(outside, 5)]


class _Team:
    """The pieces of one team in the order of time. N pieces, M places inside them.

    Not every box is kept, but places every half second for the shift of the team, every two seconds for how well a piece fits
    a name, and the mean looks of every four seconds."""

    def __init__(self, boxes, piece, looks, oddness, aim, known):
        order = np.lexsort((boxes.image, piece))
        order = order[piece[order] >= 0]
        first, _ = _starts(piece[order])
        self.rows = np.split(order, first[1:])                          # the boxes of each piece
        self.rows.sort(key=lambda rows: boxes.image[rows[0]])
        self.n = np.array([len(rows) for rows in self.rows])            # (N,) how many they are
        self.first, self.last = (np.array([boxes.image[rows[k]] for rows in self.rows]) for k in (0, -1))
        rows = np.concatenate(self.rows)
        begins = np.r_[0, np.cumsum(self.n)[:-1]]
        self.keeper = np.add.reduceat(boxes.keeper[rows].astype(float), begins)        # (N,) in how many he is a keeper
        self.noise = known["noise"] + known["noise_of_one"] / self.n[:, None]               # (N, LOOKS) variance of the looks
        self.halves = len(aim) // STEP + 1                              # half seconds
        self._take_places(boxes, aim)
        self._take_looks(boxes.image[rows] // BLOCK, looks[rows], known["mix"])
        odd = np.add.reduceat(oddness[rows], begins) / self.n[:, None]
        self.odds = self._signs(odd) @ known["nobody"]                      # (N,) logarithm of the odds that it is nobody

    def _take_places(self, boxes, aim):
        images, places = zip(*(_sampled(boxes.image[rows], boxes.place[rows]) for rows in self.rows))
        every = int(INSIDE_S * FPS / STEP)
        some = [np.unique(np.r_[0, np.arange(1, len(t) - 1)[::every], len(t) - 1]) for t in images]
        self.of = np.repeat(np.arange(len(self.rows)), [len(k) for k in some])              # (M,) the piece
        image = np.concatenate([t[k] for t, k in zip(images, some)])
        self.place = np.concatenate([p[k] for p, k in zip(places, some)])                   # (M, 2) metres
        self.known = np.isfinite(self.place[:, 0])                      # (M,)
        self.place = np.nan_to_num(self.place)
        self.aim, self.half = aim[image], image // STEP                 # (M, 2) where the camera looks then; (M,) half second
        self.a, many = _starts(self.of)                                 # (N,) the first place of each piece
        self.b = self.a + many - 1                                      # and the last one
        self.wait = np.r_[1, np.diff(image)] / FPS                      # (M,) seconds since the place before
        self.wait[self.a] = 1
        self.weight = np.minimum(self.wait, INSIDE_S) / (2 * FORGET_S)
        self.start, self.end = (np.array([_speed_at(t, p, k) for t, p in zip(images, places)]) for k in (0, -1))     # (N, 2) m/s

        of = np.repeat(np.arange(len(self.rows)), [len(t) for t in images])
        image, place = np.concatenate(images), np.concatenate(places)
        half = image // STEP
        keep = np.isfinite(place[:, 0]) & np.r_[True, (np.diff(half) != 0) | (np.diff(of) != 0)]
        self.each_half, self.each_of = half[keep], of[keep]             # the same for all places
        self.each_place, self.each_aim = place[keep], aim[image[keep]]

    def _take_looks(self, block, looks, mix):
        of = np.repeat(np.arange(len(self.rows)), self.n)
        first, _ = _starts(of, block)
        self.block, self.block_of = block[first], of[first]             # each row: four seconds of one piece
        self.block_n = np.add.reduceat(np.isfinite(looks).astype(float), first)             # how many boxes tell the looks
        self.block_look = np.add.reduceat(np.nan_to_num(looks), first) / np.maximum(self.block_n, 1)
        self.block_n[:, :6] = self.block_n[:, :6].min(1, keepdims=True)
        self.block_look[:, :6] = self.block_look[:, :6] @ mix.T         # the light now does the same to all six
        self.block_first, _ = _starts(self.block_of)
        self.look_n = np.add.reduceat(self.block_n, self.block_first)   # (N, LOOKS)

    def _signs(self, odd):
        long = np.log(self.n / 50)
        return np.c_[np.ones(len(long)), long, np.minimum(long, -1.2), np.maximum(long, 1),
                     odd[:, 0] * 5 - 3.5, np.minimum(odd[:, 1], 0.5) * 4, odd[:, 2] / 5 - 1,
                     np.minimum(odd[:, 3], 2), self.n / (self.last - self.first + 1)]


def _sampled(image, place):
    """Places every STEP images and at both ends of a piece, each the mean of ROUND images: images (T,) and metres (T, 2)."""
    a, b = image[0], image[-1]
    at = np.unique(np.r_[a, np.arange(a // STEP + 1, b // STEP + 1) * STEP, b])
    known = np.isfinite(place[:, 0])
    if not known.any():
        return at, np.full((len(at), 2), np.nan)
    every = np.arange(a - ROUND // 2, b + ROUND // 2 + 1)
    mean = [np.convolve(np.interp(every, image[known], x[known]), np.ones(ROUND) / ROUND, "valid") for x in place.T]
    return at, np.stack(mean, 1)[at - a]


def _speed_at(image, place, k):
    """The speed (2,) in m/s in the second around one end of a piece, 0 if it is too short to tell."""
    near = np.abs(image - image[k]) <= FPS
    if near.sum() < 2 or np.ptp(image[near]) < FPS / 3 or not np.isfinite(place[near]).all():
        return np.zeros(2)
    return np.clip(np.polyfit(image[near] / FPS, place[near], 1)[0], -TOP_SPEED, TOP_SPEED)


# ---- what is known of each name

def _first_men(team, known, seed):
    """STARTS different first guesses: a moment with many of the team in the picture tells the places, and who is missing starts
    near one of them."""
    many = np.zeros(team.halves)
    for a, b in zip(team.first // STEP, team.last // STEP):
        many[a:b + 1] += 1
    good = np.flatnonzero(many >= np.sort(many)[-len(many) // 10])
    home = np.empty((STARTS, ELEVEN, 2))
    for a in range(STARTS):
        rng = np.random.default_rng([seed, a])
        moment = rng.choice(good)
        seen = rng.permutation(np.flatnonzero((team.first // STEP <= moment) & (moment <= team.last // STEP)))[:ELEVEN]
        home[a] = known["home"] + rng.normal(size=(ELEVEN, 2)) * known["home_differs"] * 0.5
        for q, piece in enumerate(seen):
            inside = np.arange(team.a[piece], team.b[piece] + 1)
            i = inside[np.abs(team.half[inside] - moment).argmin()]
            home[a, q] = team.place[i] - known["pull"] * team.aim[i]
        for q in range(len(seen), ELEVEN):
            home[a, q] = home[a, rng.choice(len(seen)) if len(seen) else 0] + rng.normal(size=2) * 4
    each = np.ones((STARTS, ELEVEN, 1))
    return _Men(home, each * known["pull"], each * known["wander"] ** 2 * 1.5, np.zeros((STARTS, ELEVEN, LOOKS)),
                each * known["differs"], np.tile(known["differs"], (STARTS, 1)))


def _learn(team, share, shift, looks, known):
    """What is known of the names (_Men) if each piece belongs to each of them with the chances share (S, N, K).

    shift (S, M, 2): how far the team is off at each place. looks (S, N, LOOKS): from _in_the_same_light()."""
    starts, _, names = share.shape
    home, pull, sway = np.empty((3, starts, names, 2))
    weight = team.weight * team.known
    for a in range(starts):
        for d in (0, 1):                                               # a line: place = home + pull * aim
            u, y = team.aim[:, d], team.place[:, d] - shift[a, :, d]
            sums = np.stack([np.ones(len(u)), u, u * u, y, y * u, y * y], 1) * weight[:, None]
            n, su, suu, sy, syu, syy = (share[a].T @ np.add.reduceat(sums, team.a)).T
            usual = known["wander"][d] ** 2
            to_home, to_pull = 1 / known["home_differs"][d] ** 2, 1 / PULL_OFF ** 2
            a11, a12, a22 = n / usual + to_home, su / usual, suu / usual + to_pull
            b1, b2 = sy / usual + known["home"][d] * to_home, syu / usual + known["pull"][d] * to_pull
            whole = a11 * a22 - a12 ** 2
            h, p = (a22 * b1 - a12 * b2) / whole, (a11 * b2 - a12 * b1) / whole
            left = syy - 2 * h * sy - 2 * p * syu + h ** 2 * n + 2 * h * p * su + p ** 2 * suu
            home[a, :, d], pull[a, :, d] = h, p
            sway[a, :, d] = (SWAY * usual + np.maximum(left, 0)) / (SWAY + n)
    counts = TRUST / team.noise                                        # (N, LOOKS)
    differs = known["differs"]
    n = np.einsum("ajk,ajc->akc", share, counts * np.isfinite(looks))
    total = np.einsum("ajk,ajc->akc", share, counts * np.nan_to_num(looks))
    look = total / (n + 1 / differs)
    differ = np.minimum(look ** 2 + 1 / (n + 1 / differs), 9 * differs)           # the keeper wears something else: up to a limit
    differ = (ONE_TEAM * differs + differ.sum(1)) / (ONE_TEAM + names)
    unsure = 1 / (n + 1 / differ[:, None])
    return _Men(home, pull, sway, total * unsure, unsure, differ)


def _mean_looks(team, looks):
    """The mean (N, LOOKS) of each piece from those of every four seconds, NaN if it has too few."""
    out = np.add.reduceat(looks * team.block_n, team.block_first) / np.maximum(team.look_n, 1)
    out[team.look_n < FEW] = np.nan
    return out


def _in_the_same_light(team, men, share, keeper):
    """The looks of each piece (S, N, LOOKS) without what the light and the zoom do to the whole team just then: that is how much
    the others who are seen differ from themselves."""
    out = np.zeros((len(share), len(team.n), LOOKS))
    blocks = team.block.max() + 1
    for a, chances in enumerate(share):
        who = chances.argmax(1)
        weight = (chances.max(1) * (who != keeper[a]))[team.block_of]
        n = team.block_n * weight[:, None]
        off = (team.block_look - men.look[a][who[team.block_of]]) * n
        light = np.empty(off.shape)
        for k in range(LOOKS):
            all_off, all_n = (np.bincount(team.block, x[:, k], blocks)[team.block] for x in (off, n))
            light[:, k] = (all_off - off[:, k]) / (all_n - n[:, k] + USUAL_LIGHT)
        out[a] = _mean_looks(team, team.block_look - light)
    return out


def _shift(team, men, share, keeper):
    """How many metres (S, M, 2) the team mates in view are off their places on average, at each place of a piece. He himself and
    the keeper do not count."""
    out = np.zeros((len(share), len(team.of), 2))
    window = np.ones(SHIFTS) / SHIFTS
    for a, chances in enumerate(share):
        who = chances.argmax(1)
        weight = chances.max(1) * (who != keeper[a])

        def away(of, place, aim):
            return np.clip(place - men.home[a][who[of]] - men.pull[a][who[of]] * aim, -STRAY, STRAY)
        w = weight[team.each_of]
        off = away(team.each_of, team.each_place, team.each_aim) * w[:, None]
        total = np.stack([np.convolve(np.bincount(team.each_half, x, team.halves), window) for x in (*off.T, w)], 1)
        total = total[team.half + SHIFTS // 2]
        mine = weight[team.of] * team.known
        n = np.maximum(total[:, 2] - mine, 0)
        rest = total[:, :2] - away(team.of, team.place, team.aim) * mine[:, None]
        out[a] = np.where(n[:, None] > 0.5, rest / (n[:, None] + NEIGHBOURS), 0)
    return out


def _keeper(team, share):
    """The name (S,) that has most of the boxes of a keeper."""
    return np.einsum("ajk,j->ak", share, team.keeper).argmax(1)


def _learn_again(team, known, share, shift, looks):
    """One more turn: the names, then what the team and the light do, then the names once more."""
    keeper = _keeper(team, share)
    men = _learn(team, share, shift, looks, known)
    shift = _shift(team, men, share, keeper)
    looks = _in_the_same_light(team, men, share, keeper)
    return _learn(team, share, shift, looks, known), shift, looks


def _usual(men, known):
    """Logarithm (S,) of how usual the places and looks of the names are: it counts when starts are compared."""
    out = 0
    for d in (0, 1):
        usual = known["wander"][d] ** 2
        out = out - ((men.home[..., d] - known["home"][d]) / known["home_differs"][d]) ** 2 / 2
        out = out - ((men.pull[..., d] - known["pull"][d]) / PULL_OFF) ** 2 / 2
        out = out - SWAY / 2 * (np.log(men.sway[..., d] / usual) + usual / men.sway[..., d])
    looks = (TAILS + 1) / 2 * np.log1p(men.look ** 2 / men.differ[:, None] / TAILS)
    looks = looks.sum((1, 2)) + np.log(men.differ).sum(1) * men.look.shape[1] / 2 - np.log(men.unsure).sum((1, 2)) / 2
    return out.sum(1) - looks


# ---- which piece has which name

def _fit(team, men, shift, looks, known):
    """How well each piece fits each name (_Fit)."""
    starts, pieces, names = len(men.home), len(team.n), men.home.shape[1]
    begins, ends = (starts, pieces, names, 2), (starts, pieces + 1, names, 2)
    fit = _Fit(np.zeros(begins), np.zeros(ends), np.zeros(begins), np.zeros(ends), np.zeros(begins[:3]), np.zeros(begins[:2]))
    keeps = np.exp(-team.wait / FORGET_S)[:, None]                      # the part of what he has wandered off that is left
    both = team.known.copy()
    both[1:] &= team.known[:-1]
    both[team.a] = False

    def alike(off, variance):
        """Logarithm of how well looks fit that are so far off, summed over all that are seen."""
        seen = np.isfinite(off)
        tails = (TAILS + 1) * np.log1p(np.where(seen, off, 0) ** 2 / variance / TAILS) + np.log(variance)
        return -(tails * seen) @ TRUST / 2
    for a in range(starts):
        inside = np.zeros((pieces, names))
        for d in (0, 1):
            at = shift[a, :, d:d + 1] + men.home[a, :, d] + men.pull[a, :, d] * team.aim[:, d:d + 1]            # (M, K)
            off = team.place[:, d:d + 1] - at
            off[~team.known] = 0
            fit.at_start[a, :, :, d], fit.at_end[a, :-1, :, d] = at[team.a], at[team.b]
            fit.off_start[a, :, :, d], fit.off_end[a, :-1, :, d] = off[team.a], off[team.b]
            variance = men.sway[a, :, d] * (1 - keeps ** 2) + SHAKE
            surprise = np.zeros(off.shape)
            surprise[1:] = ((off[1:] - keeps[1:] * off[:-1]) ** 2 / variance[1:] + np.log(variance[1:])) * both[1:, None]
            inside += np.add.reduceat(surprise, team.a)
        fit.own[a] = alike(looks[a][:, None] - men.look[a][None], team.noise[:, None] + men.unsure[a][None]) - inside / 2
        fit.nobody[a] = team.odds + ANYWHERE - inside.min(1) / 2 + alike(looks[a], team.noise + men.differ[a])
    return fit


class _Gaps:
    """How far people get while they are out of sight."""

    def __init__(self, team, known):
        self.team, self.known = team, known
        self.end = np.r_[team.end, np.zeros((1, 2))]
        self.last = np.r_[team.last, -10 ** 9]
        tails = known["tails"]
        self.whole = gammaln((tails + 1) / 2) - gammaln(tails / 2) - np.log(tails / 2) / 2

    def __call__(self, fit, men, j, start, before, names):
        """Logarithm of how well piece j goes on from the pieces `before`, for these starts and names; before = N: from none."""
        team, known = self.team, self.known
        gap = team.first[j] - self.last[before]
        none = before == len(team.n)
        c = np.searchsorted(EDGES * FPS, gap, "right") - 1
        out = np.zeros(len(names))
        if team.known[team.a[j]]:
            for d in (0, 1):
                sway = men.sway[start, names, d]
                moved = fit.at_start[start, j, names, d] - fit.at_end[start, before, names, d]
                expected = (known["rest"][d, c] * fit.off_end[start, before, names, d]
                            + known["before"][d, c] * self.end[before, d]
                            + known["after"][d, c] * team.start[j, d] + known["formation"][d, c] * moved)
                variance = known["wide"][d, c] ** 2 * np.where(c >= LONG, sway / known["wander"][d] ** 2, 1)
                expected, variance = np.where(none, 0, expected), np.where(none, sway, variance)
                tails = np.where(none, 30, known["tails"][d, c])
                off = (fit.off_start[start, j, names, d] - expected) ** 2 / variance / tails
                out += np.where(none, 0, self.whole[d, c]) - np.log(variance) / 2 - (tails + 1) / 2 * np.log1p(off)
        late = gap <= 0
        if late.any():
            may = (gap > -OVERLAP) & (self.last[before] < team.last[j])
            out = np.where(late, np.where(may, out + TWICE, -np.inf), out)
        return out


def _marks(shape, seed):
    """Random numbers by which ways are known: a way has the sum of those of its start and of the last piece of each name."""
    return np.random.default_rng(seed).integers(0, 2 ** 62, shape, dtype=np.uint64)


def _hand_out(team, fit, men, gaps, wide, draws, rng):
    """Hand out the pieces in the order of time.

    Of each start the likeliest `wide` ways are followed side by side. All that matters for what comes is which piece each name
    had last, so ways that are the same in that become one; they are kept in mind for the draws.
    Returns the names (S, N) of the likeliest way, -1 for nobody, its logarithm (S,), and the names (S, draws, N) of ways that
    are drawn as often as they are likely."""
    starts, pieces, names = fit.own.shape
    marks, every = _marks((pieces + 1, names), 1), np.arange(names)      # the last row of the marks: no piece
    start = np.arange(starts)                                          # of each way: its start,
    last = np.full((starts, names), pieces)                            # the last piece of each name,
    likely, best = np.zeros(starts), np.zeros(starts)                  # how likely all ways that became it are, and the best,
    mark = _marks(starts, 2)                                           # and the number that it is known by
    steps = []
    for j in range(pieces):
        old = (gaps.last[last] < team.first[j] - AWAY) & (last != pieces)
        if old.any():
            mark = mark + ((marks[-1] - marks[last, every]) * old).sum(1, dtype=np.uint64)
            last = np.where(old, pieces, last)
        # what it costs that a name goes on with this piece depends on the start, the name and its last piece only
        pair, which = np.unique((start[:, None] * (pieces + 1) + last) * names + every, return_inverse=True)
        before, who = np.divmod(pair, names)
        of, before = np.divmod(before, pieces + 1)
        goes_on = gaps(fit, men, j, of, before, who) + fit.own[of, j, who]
        gain = np.c_[goes_on[which].reshape(last.shape), fit.nobody[start, j]]              # the last column: nobody
        total = likely[:, None] + gain
        least = np.maximum.reduceat(total.max(1), _starts(start)[0]) - CUT
        way, to = np.nonzero(total > least[start][:, None])

        man = np.minimum(to, names - 1)
        key = np.where(to < names, mark[way] + marks[j, man] - marks[last[way, man], man], mark[way])
        order = np.argsort(key)
        key, way, to = key[order], way[order], to[order]
        chance, score = total[way, to], best[way] + gain[way, to]
        first, many = _starts(key)                                     # ways that are now the same
        top = np.flatnonzero(score == np.repeat(np.maximum.reduceat(score, first), many))
        top = top[np.searchsorted(top, first)]                         # the best of them
        highest = np.maximum.reduceat(chance, first)
        sums = np.r_[0, np.cumsum(np.exp(chance - np.repeat(highest, many)))]
        chance = highest + np.log(sums[first + many] - sums[first])

        of = start[way[first]]
        keep = np.argsort(of * 1e4 - (chance - least[of]))             # start by start, the likeliest first
        begins, size = _starts(of[keep])
        keep = keep[np.arange(len(keep)) - np.repeat(begins, size) < wide]
        came, given = way[top[keep]], to[top[keep]]
        last = last[came]
        named = np.flatnonzero(given < names)
        last[named, given[named]] = j
        start, mark, best, likely = of[keep], key[first[keep]], score[top[keep]], chance[keep]
        begins, size = _starts(start)
        likely = likely - np.repeat(likely[begins], size)              # only differences count, and numbers stay small
        steps.append((came.astype(np.int32), given.astype(np.int8), first[keep].astype(np.int32),
                      (first + many)[keep].astype(np.int32), way.astype(np.int32), to.astype(np.int8), sums))
    return _traced(steps, start, likely, best, names, draws, rng)


def _traced(steps, start, likely, best, names, draws, rng):
    """Follow the best way of each start, and ways that are drawn, from the last piece back to the first."""
    begins, size = _starts(start)
    ends = begins + size
    way = np.array([a + best[a:b].argmax() for a, b in zip(begins, ends)])
    score = best[way]
    out = np.empty((len(begins), len(steps)), int)
    drawn = np.empty((len(begins) * draws, len(steps)), int)
    ways = []
    for a, b in zip(begins, ends):
        chance = np.exp(likely[a:b])
        ways.append(a + rng.choice(b - a, draws, p=chance / chance.sum()))
    ways = np.concatenate(ways).astype(int)
    for j in range(len(steps) - 1, -1, -1):
        came, given, low, high, all_came, all_given, sums = steps[j]
        out[:, j] = given[way]
        way = came[way]
        a, b = low[ways], high[ways]                                   # the ways that became this one
        at = np.searchsorted(sums, sums[a] + rng.random(len(ways)) * (sums[b] - sums[a]), "right") - 1
        at = np.clip(at, a, b - 1)
        drawn[:, j], ways = all_given[at], all_came[at]
    out[out == names], drawn[drawn == names] = -1, -1
    return out, score, drawn.reshape(len(begins), draws, len(steps))


def _shares(drawn):
    """How often each piece has each name in the ways that were drawn: (S, N, K)."""
    return np.stack([(drawn == q).mean(1) for q in range(ELEVEN)], 2)


def _solve(team, known, seed):
    """Name all pieces of a team with eleven names: (N,), -1 for nobody, and for each name (ELEVEN,) how sure it is."""
    rng, gaps = np.random.default_rng([seed, 7]), _Gaps(team, known)
    looks = np.repeat(_mean_looks(team, team.block_look)[None], STARTS, 0)
    state = _first_men(team, known, seed), np.zeros((STARTS, len(team.of), 2)), looks
    for stage in STAGES:
        ways, state = _improve(team, known, state, gaps, rng, *stage)
    return ways[0], _how_sure(ways, team.n)


def _improve(team, known, state, gaps, rng, turns, wide, draws):
    """Work on several starts in turns. state: _Men, the shift of the team, and the looks in the same light, of each. Returns the
    names (KEPT, N), the best first, and the state."""
    def hand_out(draws):
        men, shift, looks = state
        return _hand_out(team, _fit(team, men, shift, looks, known), men, gaps, wide, draws, rng)
    for _ in range(turns):
        state = _learn_again(team, known, _shares(hand_out(draws)[2]), *state[1:])
    ways, score, _ = hand_out(0)
    best = np.argsort(-score - _usual(state[0], known))[:KEPT]
    return ways[best], (state[0].some(best), state[1][best], state[2][best])


def _how_sure(ways, n):
    """For each name (ELEVEN,) how many of its boxes are probably of one man: what several starts agree on is mostly right.

    ways (S, N): the names of each piece from every start, the best one first. n (N,): boxes of the pieces."""
    boxes = np.maximum(np.bincount(ways[0][ways[0] >= 0], n[ways[0] >= 0], ELEVEN), 1)
    agree = []
    for other in ways[1:]:
        both = np.flatnonzero((ways[0] >= 0) & (other >= 0))
        table = np.zeros((ELEVEN, ELEVEN))
        np.add.at(table, (ways[0][both], other[both]), n[both])
        mine, same = linear_sum_assignment(-table)
        agree.append(table[mine, same] / boxes)
    return np.interp(np.mean(agree, 0), AGREE, SURE)


# ---- a half

def _name_half(boxes, aim, known, seed):
    """{team: (names, sure)} for one half. The names (N,) of all boxes are 0.. for the men of this team, and -1."""
    out, piece = {}, _cut_into_pieces(boxes)
    looks, oddness = _looks(boxes, piece), _oddness(boxes, piece)
    for t in (0, 1):
        mine = np.where(boxes.team == t, piece, -1)
        if (mine >= 0).any():
            team = _Team(boxes, mine, looks, oddness, aim, known)
            names, sure = _solve(team, known, seed)
            out[t] = _named(team, names, boxes.image), sure
    return out


def _named(team, names, image):
    """The name (N,) of each box. Pieces may overlap for a moment, and then the longer one counts: nobody is twice in one image,
    and no more than eleven of a team are."""
    rows, of = np.concatenate(team.rows), np.repeat(np.arange(len(team.n)), team.n)
    order = np.argsort(-team.n[of], kind="stable")
    order = order[names[of[order]] >= 0]
    rows, given = rows[order], names[of[order]]
    _, once = np.unique(np.stack([image[rows], given]), axis=1, return_index=True)
    once = np.sort(once)                                               # the longest pieces first, as before
    once = once[np.argsort(image[rows[once]], kind="stable")]
    first, many = _starts(image[rows[once]])
    keep = once[np.arange(len(once)) - np.repeat(first, many) < ELEVEN]
    out = np.full(len(image), -1)
    out[rows[keep]] = given[keep]
    return out


# ---- the halves

def _changes_of_ends(boxes, images):
    """The first image of each later half: the teams stand the other way round from there on. In a pause it lies anywhere."""
    wide = round(BIN_S * FPS)
    sums, many = np.zeros((2, images)), np.zeros((2, images))
    for t in (0, 1):
        mine = (boxes.team == t) & np.isfinite(boxes.place[:, 0])
        sums[t] = np.bincount(boxes.image[mine], boxes.place[mine, 0], images)
        many[t] = np.bincount(boxes.image[mine], minlength=images)
    ahead = np.where((many > 1).all(0), sums[1] / np.maximum(many[1], 1) - sums[0] / np.maximum(many[0], 1), 0)
    course = np.bincount(np.arange(images) // wide, ahead) / (60 * FPS)             # metres times minutes that B is right of A
    best, came = np.array([course[0], -course[0]]), []
    for a in course[1:]:                                               # the likeliest one, with few changes
        stay = best >= best[::-1] - TURN
        came.append(stay)
        best = np.where(stay, best, best[::-1] - TURN) + (a, -a)
    side = [int(best.argmax())]
    for stay in reversed(came):
        side.append(side[-1] if stay[side[-1]] else 1 - side[-1])
    side, out = np.array(side[::-1]), []
    for k in np.flatnonzero(np.diff(side)):
        near = np.arange(max(k - 1, 0) * wide, min((k + 3) * wide, images))
        so_far = np.cumsum(ahead[near]) * (1 - 2 * side[k])
        out.append(int(near[so_far[:-1].argmax()] + 1))
    return out

