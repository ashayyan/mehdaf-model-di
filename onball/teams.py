"""Tell the two teams apart by the colour of shirt and shorts. Keepers, the referee and look-alike kits come out as unknown."""
import cv2
import numpy as np

GROUND_NEAR = 8        # Lab distance under which a pixel is grass
MIN_SHARE = 0.2        # part of the shirt area that must not be grass
CLEAREST = 0.6         # part of the remaining pixels that is used
LIGHT = 0.6            # brightness counts less than hue: half the pitch may lie in shadow
FINEST = 2.0           # smallest spread of the shirts of one team, in weighted Lab
OTHERS = 0.1           # part of the shirts first taken for referee, keepers and mistakes
UNEVEN = 3.0           # the spread of a team is at most this many times larger or smaller than the common one
APART = 3.7            # teams closer than this, in units of their spread, are taken for one crowd of shirts: on 46
                       # simulated matches the letters were 50 to 60% right below it (once 81%), and 68 to 93% above
DIMMER = (1, 0.9, 0.8, 0.7)    # a shirt in the shade: light and colour both shrink, here down to a third of the light
DARK = np.array([16 * LIGHT, 0, 0])            # added to Lab, less light is a plain multiplication
SMALLEST = 0.2         # a team has at least this part of all shirts
SURE = 0.6

# What look() gives: Lab of the shirt, of the shorts and of the ground, and how small the player is.
WIDE = 10
SHIRT, SHORTS = (0.22, 0.5), (0.5, 0.68)       # from the top of the box down, in box heights
SMALL = 300                                    # pixels; divided by the height of the box
# How shirt and shorts of one team differ from player to player and from image to image, learned from five real halves and
# simulated matches. Times this, all differences are about one, and those of light, which change all colours, count least.
EVEN_OUT = np.array([[0.1045, 0, 0, 0, 0, 0],
                     [0.0254, 0.1548, 0, 0, 0, 0],
                     [-0.0127, 0.0789, 0.1662, 0, 0, 0],
                     [-0.0215, -0.0086, -0.0125, 0.1597, 0, 0],
                     [-0.0137, -0.0609, 0.0078, 0.0422, 0.1750, 0],
                     [-0.0020, -0.0259, -0.0587, -0.0138, 0.1196, 0.1973]])
USUAL = np.array([50, -29, 27, 10, 0, 0]), np.array([8.5, 8.5, 12, 2, 25, 15])   # ground, smallness, place: middle, spread
LOOK_FINEST, LOOK_APART = 0.8, 2.6             # as FINEST and APART, in units of EVEN_OUT: four real halves, whole or in pieces
                                               # of 3 minutes, had 3.0 to 4.5; one team with keepers and referee mostly 0 to 2.3, seldom 3
STIFF = 0.05                                   # holds back how much colours shift with the light
MOST, ENOUGH = 6000, 8                         # looks that are used, and of one player if there are many of them
VIEWS = 4.0                                    # many looks at one player tell no more than so many independent ones
FLOOR = 5.0                                    # one look that fits nobody makes nobody much less likely
EARLY = 8, 30                                  # turns before the light, and before the spread of each team, is fitted


def _around(image, box):
    """Lab picture of the box with the ground beside it, its left and top edge, and the columns of the player."""
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    w = x1 - x0
    left, top = max(round(x0 - 0.4 * w), 0), max(round(y0), 0)
    around = image[top:max(round(y1), 0), left:max(round(x1 + 0.4 * w), 0)]
    if not around.size:
        return None
    # Columns: beside the player, shirt, beside the player.
    return cv2.cvtColor(around.astype(np.float32) / 255, cv2.COLOR_RGB2LAB), top, \
        [max(round(x) - left, 0) for x in (x0, x0 + 0.2 * w, x1 - 0.2 * w, x1)]


def _clothes(around, top, columns, box, part, ground):
    """Mean colour of what is not ground between two heights of the box, or None if too little of it is visible."""
    y0, h = float(box[1]), float(box[3]) - float(box[1])
    clothes = around[max(round(y0 + part[0] * h) - top, 0):max(round(y0 + part[1] * h) - top, 0), columns[1]:columns[2]]
    if min(clothes.shape[:2]) < 2:
        return None
    clothes = clothes.reshape(-1, 3)
    if ground is not None:
        # Pixels on the edge of the player are half ground, so only the clearest ones count.
        off = np.linalg.norm(clothes - ground, axis=1)
        clear = int((off > GROUND_NEAR).sum())
        if clear < MIN_SHARE * len(off):
            return None
        clothes = clothes[np.argsort(-off)[:max(round(CLEAREST * clear), 1)]]
    return clothes.mean(0)


def _ground(around, columns):
    """What lies beside the player is the ground, whatever its colour in this light."""
    sides = np.concatenate([around[:, :columns[0]].reshape(-1, 3), around[:, columns[3]:].reshape(-1, 3)])
    if not len(sides):
        return None
    sides, last = np.sort(sides, 0), len(sides) - 1        # the median: np.median takes three times as long for so few
    return (sides[last // 2] + sides[len(sides) // 2]) / 2


def shirt_colour(image, box):
    """Mean Lab colour of the shirt in the upper middle of the box, or None if too little of it is visible."""
    found = _around(image, box)
    return None if found is None else _clothes(*found, box, SHIRT, _ground(found[0], found[2]))


def look(image, box):
    """Shirt, shorts and ground (Lab each) and smallness of a player: (WIDE,), NaN for what is not visible."""
    out, found = np.full(WIDE, np.nan), _around(image, box)
    if found is None:
        return out
    ground = _ground(found[0], found[2])
    for at, part in ((0, SHIRT), (3, SHORTS)):
        colour = _clothes(*found, box, part, ground)
        if colour is not None:
            out[at:at + 3] = colour
    if ground is not None:
        out[6:9] = ground
    out[9] = SMALL / max(float(box[3]) - float(box[1]), 5)
    return out


class TeamModel:
    """Two crowds of clothes, and other colours spread evenly over what is seen.

    A player is given by the Lab colour of the shirt, or better by look(). Then the light is known too: the colours of
    both teams may shift with the colour of the ground, with how small the player is, and with the place on the pitch if it
    is given in metres. On the side away from the sun white shirts are blue.
    """

    def __init__(self):
        self.centres = None    # (2, 3 or 6) in weighted Lab, A first; None as long as there are not two teams

    @staticmethod
    def _space(colours, places=None):
        """The colours in units that count alike, and the light they were seen in."""
        colours = np.asarray(colours, float)
        colours = colours.reshape(-1, WIDE if colours.shape[-1:] == (WIDE,) else 3)
        if colours.shape[1] == 3:
            return colours * (LIGHT, 1, 1), np.zeros((len(colours), 0))
        light = colours[:, 6:] if places is None else np.c_[colours[:, 6:], np.reshape(places, (-1, 2))]
        n = light.shape[1]
        return colours[:, :6] @ EVEN_OUT.T, (light - USUAL[0][:n]) / USUAL[1][:n]

    def _parts(self, x, centres, spread, share, even):
        """Density of A, of B and of the others at each colour."""
        d = ((x[:, None] - centres) ** 2 / spread).sum(2)
        crowd = np.exp(-d / 2) / np.sqrt((2 * np.pi) ** x.shape[1] * spread.prod(-1))
        return np.concatenate([crowd, np.full((len(x), 1), even)], 1) * share

    def fit(self, colours, places=None, tracks=None):
        """Find the two teams among the shirts. Leaves them unknown if there are not two clear ones.

        tracks: a number for each player. All looks at one player belong to one team, in the sun and in the shade.
        """
        self.centres, best = None, -np.inf
        if not len(colours):
            return self
        x, light = self._space(colours, places)
        ok, rng = np.isfinite(x).all(1) & np.isfinite(light).all(1), np.random.default_rng(0)
        x, light, wide = x[ok], light[ok], x.shape[1] > 3
        if len(x) < 20:
            return self
        same = None if tracks is None or not wide else np.asarray(tracks)[ok]
        if len(x) > (MOST if same is not None else 3000):
            some = rng.choice(len(x), 3000, replace=False) if same is None else _some(same, rng, MOST)
            x, light, same = x[some], light[some], None if same is None else same[some]
        if same is not None:
            same = np.unique(same, return_inverse=True)[1]
        finest, apart = (LOOK_FINEST, LOOK_APART) if wide else (FINEST, APART)
        even = 1 / np.prod((np.ptp(np.percentile(x, (1, 99), 0), 0) if wide else np.ptp(x, 0)) + 1)
        for _ in range(12):                    # from several starts, because a start may end in a poor place
            first = x[rng.integers(len(x))]
            away = ((x - first) ** 2).sum(1) + 1e-9
            centres = np.array([first, x[rng.choice(len(x), p=away / away.sum())]])
            spread, share = x.var(0) / 4 + finest ** 2, np.array([(1 - OTHERS) / 2, (1 - OTHERS) / 2, OTHERS])
            shift, still = np.zeros((light.shape[1], x.shape[1])), x           # still: the colours in the same light
            for turn in range(60):
                parts = self._parts(still, centres, spread, share, even)
                if same is not None and turn >= EARLY[0]:
                    parts, fits = _by_track(parts / share, same, share)
                else:
                    total = parts.sum(1)
                    parts, fits = parts / total[:, None], np.log(total).mean()
                count = parts.sum(0) + 1e-9
                if wide and turn >= EARLY[0]:
                    shift = _shift(x, light, parts[:, :2])
                    still = x - light @ shift
                centres = parts[:, :2].T @ still / count[:2, None]
                squares = np.array([parts[:, k] @ (still - centres[k]) ** 2 for k in (0, 1)])
                spread = np.maximum(squares.sum(0) / count[:2].sum(), finest ** 2)
                if turn >= EARLY[1]:           # first one spread for both, so that no team swallows the other
                    spread = np.maximum(np.clip(squares / count[:2, None], spread / UNEVEN, spread * UNEVEN), finest ** 2)
                share = np.maximum(count / count.sum(), 0.02)
                share /= share.sum()
            if share[:2].min() >= SMALLEST and fits > best:
                best, found = fits, (centres, spread, share, even, shift)
        if best > -np.inf:
            centres, spread, share, even, shift = found
            if ((centres[0] - centres[1]) ** 2 / spread.mean(0)).sum() >= apart ** 2:
                # Letters go by colour, not by who is seen more, so that every run on a match gives the same ones.
                one, two = (centres @ np.linalg.inv(EVEN_OUT).T)[:, :3] * (LIGHT, 1, 1) if wide else centres
                most = np.abs(one - two).argmax()
                order = [0, 1] if one[most] > two[most] else [1, 0]
                self.centres, self.shift = centres[order], shift
                self.rest = spread[order], share[[*order, 2]], even
        return self

    def still(self, colours, places=None):
        """The colours in one and the same light, in the units of `centres` and `rest`."""
        x, light = self._space(colours, places)
        return x - light @ self.shift

    def all_chances(self, colours, places=None):
        """Chance of team A and of team B for each player: (K, 2). The rest up to 1 is somebody else, or not known."""
        out = np.zeros((len(colours), 2))
        if self.centres is None or not len(colours):
            return out
        x = self.still(colours, places)
        ok = np.isfinite(x).all(1)
        x = x[ok]
        shades = [(self.centres + DARK) * dim - DARK for dim in DIMMER] if x.shape[1] == 3 else [self.centres]
        parts = np.max([self._parts(x, centres, *self.rest) for centres in shades], 0)
        out[ok] = parts[:, :2] / parts.sum(1, keepdims=True)
        return out

    def chances(self, colour, place=None):
        """The same for one player; the colour may be None."""
        return np.zeros(2) if colour is None else self.all_chances(np.asarray(colour)[None], place)[0]

    def predict(self, colour):
        """Return (team, confidence). The team is None when no team fits, or both do."""
        chances = self.chances(colour)
        best = int(chances.argmax())
        return ("AB"[best] if chances[best] >= SURE else None), float(chances[best])


def _shift(x, light, parts):
    """How the colours of both teams move with the light: least squares inside each team, held back by STIFF."""
    a, b = STIFF * len(x) * np.eye(light.shape[1]), 0
    for p in parts.T:
        off = light - p @ light / (p.sum() + 1e-9)
        a, b = a + off.T @ (p[:, None] * off), b + off.T @ (p[:, None] * x)
    return np.linalg.solve(a, b)


def _some(tracks, rng, most):
    """Which rows to keep so that about `most` are left: as many players as possible, of each at most ENOUGH looks drawn at
    random, or more if there are only a few players."""
    names, at, count = np.unique(tracks, return_inverse=True, return_counts=True)
    order = rng.permutation(len(tracks))
    order = order[np.argsort(at[order], kind="stable")]                # player after player
    first = np.repeat(np.cumsum(count) - count, count)
    order = order[np.arange(len(order)) - first < max(ENOUGH, most // len(names))]
    kept = np.bincount(at[order], minlength=len(names))
    turn = rng.permutation(len(names))
    chosen = np.zeros(len(names), bool)
    chosen[turn[np.cumsum(kept[turn]) <= most]] = True
    return np.sort(order[chosen[at[order]]])


def _by_track(densities, same, share):
    """Chance of A, B and others for each look when all looks at one player count together, and how well all fits."""
    fits = np.log(densities + 1e-300)
    fits = np.logaddexp(fits, fits[:, 2:] - FLOOR)
    count = np.bincount(same)
    weight = np.minimum(count, VIEWS) / count
    fits = np.stack([np.bincount(same, f) for f in fits.T], 1) * weight[:, None] + np.log(share)
    top = fits.max(1)
    parts = np.exp(fits - top[:, None])
    total = parts.sum(1)
    return (parts / total[:, None])[same], ((np.log(total) + top) / weight).sum() / len(same)
