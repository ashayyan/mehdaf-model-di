"""Who is who: players of the two teams, their keepers, the referee, people beside the pitch, and boxes with nobody in them.

Clothes tell the teams (onball/teams.py). With a pitch (a camera that gives metres) places tell the rest: a keeper is who
stays deepest at a goal, the referee is on the pitch in clothes of neither team, and the others are beside the lines. What
keepers and referee wear is learned on the way, so that they are known wherever they go.
"""
import numpy as np

from .schema import FPS, FRAME_H
from .teams import LOOK_FINEST, SURE, WIDE, TeamModel

SAMPLE_S = 0.4                 # seconds between the images that teach the clothes
STEADY_S, VIEWS = 1.0, 4.0     # who somebody is, is told by the seconds before and after too; they count as so many looks
PITCH_SURE = 0.3               # a camera less sure than this is no camera
BESIDE, LINE = 2.0, -1.0       # metres outside the lines: beside the pitch whatever he wears; where a linesman starts
SPOT, FAINT = 2.0, 0.6         # so near to a goalpost or bend, and with less confidence of the finder, it is nobody
DEEP, OFTEN = 18.0, 0.8        # a keeper is this near to the goal line, and nearly always the deepest
KEEPS = 15.0                   # metres from the goal line in which a keeper is usually found
ALIKE, WIDEST = 3.0, 1.5       # colours nearer than this, in units of teams.EVEN_OUT, are the same clothes; largest spread
FEW = 12                       # looks needed to learn what a keeper or the referee wears
FLOOR = 5.0                    # one look that fits nobody makes nobody much less likely
TURN = 30.0                    # metres times minutes that show that the teams have changed ends
A, B, KEEPER_A, KEEPER_B, REFEREE, OTHER = range(6)
ROLES = np.array(["player", "player", "keeper", "keeper", "referee", ""], "U8")
SHARES = np.array([0.42, 0.42, 0.05, 0.05, 0.05, 0.05])


def people(images, pitch=None, rate=FPS):
    """Name everybody in every image.

    images: (ids, boxes (K, 5), looks (K, WIDE)) of each image; ids and looks are those of tracks.Tracker.
    pitch: for each image an object with to_metres(pixels) -> (k, 2), sure and size, or None where the pitch is not known.
    Returns for each image (roles (K,), teams (K,), chances (K, 2)). Roles are player, keeper, referee, outside, nobody, or ""
    if not known. Teams are 0 for A, 1 for B, -1 for neither or not known; chances are those of A and B.
    """
    count = [len(ids) for ids, *_ in images]
    if not sum(count):
        return [(np.zeros(0, "U8"), np.zeros(0, int), np.zeros((0, 2))) for _ in images]
    image = np.repeat(np.arange(len(images)), count)
    ids, boxes, looks = (np.concatenate([np.reshape(i[k], shape) for i in images])
                         for k, shape in ((0, -1), (1, (-1, 5)), (2, (-1, WIDE))))
    around = _Around(ids, image, STEADY_S * rate)
    places, size = _places(boxes, np.cumsum(count)[:-1], pitch or [None] * len(images))
    half = np.array(size) / 2
    known = np.isfinite(places).all(1)
    steady = around.mean(places)
    out = (np.abs(steady) - half).max(1)                               # metres outside the lines, NaN if not known
    spot = np.linalg.norm(steady[:, None] - _spots(size), axis=2).min(1) < SPOT
    lesson = (image % max(round(SAMPLE_S * rate), 1) == 0) & ~(out > LINE) & ~spot

    lit = np.clip(np.where(known[:, None], places, 0), -half - 5, half + 5)                # the light changes with the place
    clothes = _Clothes(looks, lit if known.mean() > 0.5 else None, lesson)
    teams = clothes.chances()[:, :2]
    x = places[:, 0] * _ends(places[:, 0], teams, image, rate)
    depth = half[0] + np.stack([x, -x], 1)                             # A keeps the goal at 0, B the one at the other end
    for keeper in (0, 1):
        d = np.where(known & ~(out > 0) & ~spot, depth[:, keeper], np.inf)
        first = np.full(len(images), np.inf)
        np.minimum.at(first, image, d)
        always = around.mean(((d == first[image]) & (d < DEEP)).astype(float)[:, None])[:, 0] > OFTEN
        clothes.learn(KEEPER_A + keeper, lesson & always)
    stranger = around.mean(teams.sum(1)[:, None])[:, 0] < 0.3
    clothes.learn(REFEREE, lesson & stranger & (depth > DEEP).all(1))

    prior = np.tile(SHARES, (len(ids), 1))
    prior[:, [KEEPER_A, KEEPER_B]] *= np.where(known[:, None], np.exp(-(np.nan_to_num(depth) / KEEPS) ** 2 / 2) * 3, 1) + 1e-3
    sure = clothes.chances(around, prior)
    role = ROLES[sure.argmax(1)]
    role[sure.max(1) < SURE / 1.5] = ""
    role[(out > LINE) & np.isin(role, ["referee", ""])] = "outside"
    role[out > BESIDE] = "outside"
    faint = around.mean(boxes[:, 4:])[:, 0] < FAINT
    role[spot & (faint | (role == ""))] = "nobody"
    chance = sure[:, [A, B]] + sure[:, [KEEPER_A, KEEPER_B]]
    chance[np.isin(role, ["referee", "outside", "nobody"])] = 0
    team = np.where(chance.max(1) >= SURE, chance.argmax(1), -1)
    cuts = np.cumsum(count)[:-1]
    return list(zip(np.split(role, cuts), np.split(team, cuts), np.split(chance, cuts)))


def _places(boxes, cuts, pitch):
    """Metres of the feet in each box, NaN if not known, and the size of the pitch."""
    feet, out = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], np.full((len(boxes), 2), np.nan)
    sizes = []
    for camera, xy, to in zip(pitch, np.split(feet, cuts), np.split(out, cuts)):
        if camera is not None and camera.sure >= PITCH_SURE and len(xy):
            to[:] = camera.to_metres(xy)
            sizes.append(camera.size)
    out[boxes[:, 3] > FRAME_H - 4] = np.nan                            # the feet are below the picture
    return out, np.median(sizes, 0) if sizes else (105.0, 68.0)


def _spots(size):
    """Where the finder sees people who are not there: goalposts, corner flags, tight bends of lines."""
    long, wide = np.array(size) / 2
    one = np.array([(long, 3.66), (long, wide), (long - 16.5, 7.3), (long - 20.15, 0), (9.15, 0)])
    return np.concatenate([one * s for s in ((1, 1), (1, -1), (-1, 1), (-1, -1))])


def _ends(x, teams, image, rate):
    """For each person 1 while team A defends the left goal (x below 0), and -1 while it defends the right one."""
    n, minute = image.max() + 1, max(round(60 * rate), 1)
    ahead = np.zeros((n, 2))
    for t in (0, 1):
        mine = np.isfinite(x) & (teams[:, t] > SURE)
        seen = np.bincount(image[mine], minlength=n)
        ahead[:, t] = np.where(seen > 1, np.bincount(image[mine], x[mine], minlength=n) / np.maximum(seen, 1), np.nan)
    behind = np.nan_to_num(ahead[:, 1] - ahead[:, 0]) / minute         # A is behind B when it defends the left goal
    behind = np.bincount(np.arange(n) // minute, behind)
    best, came = np.array([behind[0], -behind[0]]), []
    for b in behind[1:]:                                               # the likeliest course, with few changes
        stay = best >= best[::-1] - TURN
        came.append(stay)
        best = np.where(stay, best, best[::-1] - TURN) + (b, -b)
    at = [int(best.argmax())]
    for stay in reversed(came):
        at.append(at[-1] if stay[at[-1]] else 1 - at[-1])
    return np.array([1, -1])[at[::-1]][image // minute]


class _Around:
    """Means over the images around each one in which the same person was seen."""

    def __init__(self, ids, image, reach):
        reach = int(reach)
        key = ids.astype(np.int64) * (int(image.max()) + reach + 1) + image
        self.order = np.argsort(key, kind="stable")
        key = key[self.order]
        self.first, self.last = np.searchsorted(key, key - reach), np.searchsorted(key, key + reach, "right")

    def mean(self, values, most=1.0):
        """Means of the values (N, k), NaN where none is known. most: times their number, but at most this many."""
        there = np.isfinite(values).all(1)[self.order]
        ends = lambda v: (s := np.concatenate([np.zeros((1, v.shape[1])), np.cumsum(v, 0)]))[self.last] - s[self.first]
        total, number = ends(np.where(there[:, None], values[self.order], 0.0)), ends(there[:, None].astype(float))
        out = np.empty_like(total)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[self.order] = total / number * np.minimum(number, most)
        return out


class _Clothes:
    """What the teams, the keepers and the referee wear, all in the same light."""

    def __init__(self, looks, places, lesson):
        self.model = TeamModel().fit(looks[lesson], None if places is None else places[lesson])
        self.fits = np.full((len(looks), 6), -np.inf)                  # logarithm of how well each one's clothes fit
        if self.model.centres is None:
            self.still = np.full((len(looks), 6), np.nan)
            self.fits[:, OTHER] = 0
            return
        self.still = self.model.still(looks, places)
        spread, _, even = self.model.rest
        for team in (A, B):
            self._put(team, self.model.centres[team], spread[team])
        self.fits[:, OTHER] = np.log(even)

    def _put(self, who, centre, spread):
        self.fits[:, who] = -(((self.still - centre) ** 2 / spread).sum(1) + np.log(2 * np.pi * spread).sum()) / 2

    def learn(self, who, rows):
        """Take the clothes that most of these rows share for those of `who`."""
        x = self.still[rows]
        x = x[np.isfinite(x).all(1)][:3000]
        if len(x) < FEW:
            return
        near = [(np.linalg.norm(x - c, axis=1) < ALIKE).sum() for c in x[::max(len(x) // 200, 1)]]
        centre = x[::max(len(x) // 200, 1)][int(np.argmax(near))]
        for _ in range(3):
            mine = x[np.linalg.norm(x - centre, axis=1) < ALIKE]
            centre = np.median(mine, 0)
        if len(mine) >= FEW:
            self._put(who, centre, np.clip(mine.var(0), LOOK_FINEST ** 2, WIDEST ** 2))

    def chances(self, around=None, prior=SHARES):
        """Chance (N, 6) that each one is A, B, a keeper, the referee or somebody else; `around` counts more images."""
        with np.errstate(invalid="ignore"):
            fits = np.logaddexp(self.fits, self.fits[:, OTHER:] - FLOOR)
        if around is not None:
            fits = around.mean(fits, VIEWS)
        with np.errstate(divide="ignore"):
            fits = fits + np.log(prior * np.isfinite(self.fits).any(0))
        fits[np.isnan(fits).any(1)] = np.where(np.arange(6) == OTHER, 0, -np.inf)          # clothes not seen
        fits = np.exp(fits - fits.max(1, keepdims=True))
        return fits / fits.sum(1, keepdims=True)
