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

# What look() gives: Lab of the shirt, of the shorts and of the ground, and how small the player is; then which part of the
# shirt and of the shorts stands out from the ground. TeamModel takes the first WIDE of these.
WIDE, WHOLE = 10, 12
SHIRT, SHORTS = (0.22, 0.5), (0.5, 0.68)       # from the top of the box down, in box heights
SMALL = 300                                    # pixels; divided by the height of the box
DUSK = 0.02            # added to linear red, green and blue before the logarithm: below it a camera shows only noise
# How shirt and shorts of one team, as logarithms of linear red, green and blue, differ from player to player and from image to
# image: learned from real halves. Times this all differences are about one, and those of light, which moves all six by the
# same step, count least.
EVEN_OUT = np.array([[6.42, -7.84, 1.81, -3.34, 3.76, -0.56],
                     [0, 4.63, -5.27, -0.16, -2.40, 2.92],
                     [0, 0, 3.98, 0.63, -0.20, -1.21],
                     [0, 0, 0, 5.15, -5.92, 0.96],
                     [0, 0, 0, 0, 3.82, -3.34],
                     [0, 0, 0, 0, 0, 2.75]])
USUAL = np.array([-2.4, -1.6, -2.4, 10, 0, 0]), np.array([0.35, 0.35, 0.35, 2, 25, 15])      # ground, smallness, place
LOOK_FINEST, LOOK_WIDEST = 0.7, 3.0            # smallest and largest spread, in units of EVEN_OUT
LOOK_APART = 2.0                               # as APART: 16 matches had 2.3 to 9.7, and the letters of whole matches were
                                               # 91% right or more. Black against dark blue, half in the shade, had 2.1: of the
                                               # letters 92% were right. One team alone has mostly 1 to 2, at times 2.6, but a
                                               # match shows both, and without letters nobody is told from the referee
BELIEF, LOOKS = 0.2, 200                       # how much of the usual spread stays, and how many looks the common one is worth
STIFF = 0.05                                   # holds back how much colours shift with the light
MOST, ENOUGH = 6000, 8                         # looks that are used, and of one player if there are many of them
VIEWS = 4.0                                    # many looks at one player tell no more than so many independent ones
FLOOR = 5.0                                    # one look that fits nobody makes nobody much less likely
EVEN, PICTURES = 0.1, 300                      # what uneven teams cost, from 0 to about 15, and images in which they are counted
ONE_SIDED = 3.0                                # a short clip may show nine of one team and three of the other: this much is free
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
    """Mean colour of what is not ground between two heights of the box, and which part of all that is; or None if nothing is
    visible. If hardly anything stands out, what does so most tells the colour."""
    y0, h = float(box[1]), float(box[3]) - float(box[1])
    clothes = around[max(round(y0 + part[0] * h) - top, 0):max(round(y0 + part[1] * h) - top, 0), columns[1]:columns[2]]
    if min(clothes.shape[:2]) < 2:
        return None
    clothes, stands_out = clothes.reshape(-1, 3), 1.0
    if ground is not None:
        # Pixels on the edge of the player are half ground, so only the clearest ones count.
        off = np.linalg.norm(clothes - ground, axis=1)
        stands_out = (off > GROUND_NEAR).mean()
        clear = max(stands_out, MIN_SHARE) * len(off)
        clothes = clothes[np.argsort(-off)[:max(round(CLEAREST * clear), 1)]]
    return clothes.mean(0), stands_out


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
    seen = None if found is None else _clothes(*found, box, SHIRT, _ground(found[0], found[2]))
    return None if seen is None or seen[1] < MIN_SHARE else seen[0]


def look(image, box):
    """What a player wears (WHOLE,), NaN for what is not visible."""
    out, found = np.full(WHOLE, np.nan), _around(image, box)
    if found is None:
        return out
    ground = _ground(found[0], found[2])
    for k, part in enumerate((SHIRT, SHORTS)):
        seen = _clothes(*found, box, part, ground)
        if seen is not None:
            out[3 * k:3 * k + 3], out[WIDE + k] = seen
    if ground is not None:
        out[6:9] = ground
    out[9] = SMALL / max(float(box[3]) - float(box[1]), 5)
    return out


def distinct(looks):
    """The looks (N, WIDE) without the clothes that hardly stand out from the ground: NaN, because they tell little."""
    out = np.array(looks[:, :WIDE])
    for k, stands_out in enumerate(looks[:, WIDE:].T):
        out[stands_out < MIN_SHARE, 3 * k:3 * k + 3] = np.nan
    return out


def shirts_of(colours, teams):
    """{"A": Lab, "B": Lab}: the middle shirt of each team. colours: (N, 3), NaN if not visible; teams: 0, 1, or -1 if not known."""
    clear = np.isfinite(colours).all(1)
    return {name: tuple(np.median(colours[clear & (teams == team)], 0).tolist())
            for team, name in enumerate("AB") if (clear & (teams == team)).any()}


class TeamModel:
    """Two crowds of clothes, and other colours spread evenly over what is seen.

    A player is given by the Lab colour of the shirt, or better by look(). Then the light is known too: the colours of
    both teams may shift with the colour of the ground, with how small the player is, and with the place on the pitch if it
    is given in metres. On the side away from the sun white shirts are blue.
    """

    def __init__(self):
        self.centres = None    # (2, 3 or 6) in the units of _space(), A first; None as long as there are not two teams

    @staticmethod
    def _space(colours, places=None):
        """The colours in units that count alike, and the light they were seen in."""
        colours = np.asarray(colours, float)
        colours = colours.reshape(-1, WIDE if colours.shape[-1:] == (WIDE,) else 3)
        if colours.shape[1] == 3:
            return colours * (LIGHT, 1, 1), np.zeros((len(colours), 0))
        shirt, shorts, ground = (logs(colours[:, k:k + 3]) for k in (0, 3, 6))
        seen_in = np.c_[ground, colours[:, 9:], np.zeros((len(colours), 0)) if places is None else np.reshape(places, (-1, 2))]
        n = seen_in.shape[1]
        return np.c_[shirt, shorts] @ EVEN_OUT.T, (seen_in - USUAL[0][:n]) / USUAL[1][:n]

    def fit(self, colours, places=None, tracks=None, images=None):
        """Find the two teams among the shirts. Leaves them unknown if there are not two clear ones.

        tracks: a number for each player. All looks at one player belong to one team, in the sun and in the shade.
        images: the number of the image of each look. Every image shows about as many players of one team as of the other.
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
        together = None if images is None else _together(np.asarray(images)[ok], x, light)
        if len(x) > (MOST if same is not None else 3000):
            some = rng.choice(len(x), 3000, replace=False) if same is None else _some(same, rng, MOST)
            x, light, same = x[some], light[some], None if same is None else same[some]
        if same is not None:
            same = np.unique(same, return_inverse=True)[1]
        limits = _round if wide else _straight
        even = -np.log((np.ptp(np.percentile(x, (1, 99), 0), 0) if wide else np.ptp(x, 0)) + 1).sum()
        for _ in range(12):                    # from several starts, because a start may end in a poor place
            first = x[rng.integers(len(x))]
            away = ((x - first) ** 2).sum(1) + 1e-9
            centres = np.array([first, x[rng.choice(len(x), p=away / away.sum())]])
            spread, share = [np.diag(x.var(0) / 4 + (1 if wide else FINEST ** 2))] * 2, np.array([(1 - OTHERS) / 2] * 2 + [OTHERS])
            shift, still = np.zeros((light.shape[1], x.shape[1])), x           # still: the colours in the same light
            for turn in range(60):
                fits = _fits(still, centres, [root_of(s) for s in spread], even)
                parts, good = _by_track(fits, same if turn >= EARLY[0] else None, share)
                count = parts.sum(0) + 1e-9
                if wide and turn >= EARLY[0]:
                    shift = _shift(x, light, parts[:, :2])
                    still = x - light @ shift
                centres = parts[:, :2].T @ still / count[:2, None]
                squares = [(p[:, None] * (still - c)).T @ (still - c) for p, c in zip(parts.T, centres)]
                spread = limits(squares, count, turn >= EARLY[1])
                share = np.maximum(count / count.sum(), 0.02)
                share /= share.sum()
            if share[:2].min() < SMALLEST:
                continue
            if together:
                uneven = _uneven(together, centres, [root_of(s) for s in spread], share, shift, even)
                good -= EVEN * max(uneven - ONE_SIDED, 0)
            if good > best:
                best, found = good, (centres, np.array(spread), np.array([root_of(s) for s in spread]), share, shift)
        if best > -np.inf:
            centres, spread, roots, share, shift = found
            if np.linalg.norm((centres[0] - centres[1]) @ root_of(spread.mean(0))) >= (LOOK_APART if wide else APART):
                # Letters go by colour, not by who is seen more, so that every run on a match gives the same ones.
                one, two = _lab((centres @ np.linalg.inv(EVEN_OUT).T)[:, :3]) * (LIGHT, 1, 1) if wide else centres
                most = np.abs(one - two).argmax()
                order = [0, 1] if one[most] > two[most] else [1, 0]
                self.centres, self.shift = centres[order], shift
                self.rest = roots[order], share[[*order, 2]], even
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
        roots, share, even = self.rest
        parts = np.exp(np.max([_fits(x, centres, roots, even) for centres in shades], 0)) * share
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


def logs(lab):
    """Logarithm of linear red, green and blue: weaker light takes the same off all of them, whatever the shirt."""
    rgb = np.clip(cv2.cvtColor(np.nan_to_num(lab).astype(np.float32)[None], cv2.COLOR_LAB2RGB)[0], 0, 1) if len(lab) else lab
    linear = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    return np.where(np.isfinite(lab).all(1)[:, None], np.log(linear + DUSK), np.nan)


def _lab(colours):
    """The way back from logs()."""
    linear = np.clip(np.exp(colours) - DUSK, 0, 1)
    rgb = np.where(linear > 0.0031308, 1.055 * linear ** (1 / 2.4) - 0.055, linear * 12.92)
    return cv2.cvtColor(rgb.astype(np.float32)[None], cv2.COLOR_RGB2LAB)[0]


def root_of(spread):
    """What to multiply differences by, so that their length is told in units of the spread (k, k)."""
    return np.linalg.cholesky(np.linalg.inv(spread))


def how_well(x, centre, root):
    """Logarithm of the density of a crowd at each colour."""
    away = (x - centre) @ root
    return np.log(np.diag(root)).sum() - ((away ** 2).sum(1) + x.shape[1] * np.log(2 * np.pi)) / 2


def _fits(x, centres, roots, even):
    """Logarithm of the density of A, of B and of the others at each colour."""
    return np.stack([*(how_well(x, c, r) for c, r in zip(centres, roots)), np.full(len(x), even)], 1)


def _straight(squares, count, own):
    """The spreads of shirts alone: each colour channel for itself. First one for both, so that no team swallows the other."""
    squares = np.array([np.diag(s) for s in squares])
    spread = np.maximum(squares.sum(0) / count[:2].sum(), FINEST ** 2)
    if own:
        spread = np.maximum(np.clip(squares / count[:2, None], spread / UNEVEN, spread * UNEVEN), FINEST ** 2)
    return [np.diag(s) for s in np.broadcast_to(spread, squares.shape)]


def _round(squares, count, own):
    """The spreads of looks: colours of shirt and shorts change together, much more in some ways than in others."""
    both = sum(squares) / count[:2].sum()
    out = []
    for spread in ([(s + LOOKS * both) / (c + LOOKS) for s, c in zip(squares, count)] if own else [both]):
        size, way = np.linalg.eigh(spread)
        out.append(way * np.clip((1 - BELIEF) * size + BELIEF, LOOK_FINEST ** 2, LOOK_WIDEST ** 2) @ way.T)
    return out if own else out * 2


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


def _together(images, x, light):
    """All looks of some of the images: the number of the image, colours, light."""
    names, at = np.unique(images, return_inverse=True)
    chosen = np.zeros(len(names), bool)
    chosen[np.linspace(0, len(names) - 1, min(len(names), PICTURES)).astype(int)] = True
    rows = chosen[at]
    return at[rows], x[rows], light[rows]


def _uneven(together, centres, roots, share, shift, even):
    """How much more players of one team than of the other the images show: about 1 if everybody is there by chance."""
    at, x, light = together
    said = (_fits(x - light @ shift, centres, roots, even) + np.log(share)).argmax(1)
    a, b = (np.bincount(at[said == k], minlength=at.max() + 1) for k in (0, 1))
    return ((a - b) ** 2 / np.maximum(a + b, 1)).sum() / max((a + b > 0).sum(), 1)


def _by_track(fits, same, share):
    """Chance of A, B and others for each look, and how well all fits. With `same` all looks at one player count together."""
    if same is None:
        fits, weight, number = fits + np.log(share), 1, len(fits)
    else:
        fits, number = np.logaddexp(fits, fits[:, 2:] - FLOOR), len(fits)
        count = np.bincount(same)
        weight = np.minimum(count, VIEWS) / count
        fits = np.stack([np.bincount(same, f) for f in fits.T], 1) * weight[:, None] + np.log(share)
    top = fits.max(1)
    parts = np.exp(fits - top[:, None])
    total = parts.sum(1)
    parts = parts / total[:, None]
    return parts if same is None else parts[same], ((np.log(total) + top) / weight).sum() / number
