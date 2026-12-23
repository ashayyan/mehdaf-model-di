"""Tell the two teams apart by shirt colour. Keepers, the referee and look-alike kits come out as unknown."""
import cv2
import numpy as np

GROUND_NEAR = 8        # Lab distance under which a pixel is grass
MIN_SHARE = 0.2        # part of the shirt area that must not be grass
CLEAREST = 0.6         # part of the remaining pixels that is used
LIGHT = 0.6            # brightness counts less than hue: half the pitch may lie in shadow
FINEST = 2.0           # smallest spread of the shirts of one team, in weighted Lab
OTHERS = 0.1           # part of the shirts first taken for referee, keepers and mistakes
UNEVEN = 3.0           # the spread of a team is at most this many times larger or smaller than the common one
APART = 4.5            # teams closer than this, in units of their spread, are one crowd of shirts and not two
DIMMER = (1, 0.9, 0.8, 0.7)    # a shirt in the shade: light and colour both shrink, here down to a third of the light
DARK = np.array([16 * LIGHT, 0, 0])            # added to Lab, less light is a plain multiplication
SMALLEST = 0.2         # a team has at least this part of all shirts
SURE = 0.6


def shirt_colour(image, box):
    """Mean Lab colour of the shirt in the upper middle of the box, or None if too little of it is visible."""
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    w, h = x1 - x0, y1 - y0
    left, top = max(round(x0 - 0.4 * w), 0), max(round(y0), 0)
    around = image[top:max(round(y1), 0), left:max(round(x1 + 0.4 * w), 0)]
    if not around.size:
        return None
    around = cv2.cvtColor(around.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    # Columns: beside the player, shirt, beside the player.
    a, b, c, d = (max(round(x) - left, 0) for x in (x0, x0 + 0.2 * w, x1 - 0.2 * w, x1))
    shirt = around[max(round(y0 + 0.22 * h) - top, 0):max(round(y0 + 0.5 * h) - top, 0), b:c]
    if min(shirt.shape[:2]) < 2:
        return None
    shirt = shirt.reshape(-1, 3)
    sides = np.concatenate([around[:, :a].reshape(-1, 3), around[:, d:].reshape(-1, 3)])
    if len(sides):
        # What lies beside the player is the ground, whatever its colour in this light. Pixels on the edge of the
        # player are half ground, so only the clearest ones count.
        off = np.linalg.norm(shirt - np.median(sides, 0), axis=1)
        clear = int((off > GROUND_NEAR).sum())
        if clear < MIN_SHARE * len(off):
            return None
        shirt = shirt[np.argsort(-off)[:max(round(CLEAREST * clear), 1)]]
    return shirt.mean(0)


class TeamModel:
    """Two crowds of shirt colours, and other colours spread evenly over what is seen."""

    def __init__(self):
        self.centres = None    # (2, 3) in weighted Lab, A first; None as long as there are not two teams

    @staticmethod
    def _space(colours):
        return np.asarray(colours, float).reshape(-1, 3) * (LIGHT, 1, 1)

    def _parts(self, x, centres, spread, share, even):
        """Density of A, of B and of the others at each colour."""
        d = ((x[:, None] - centres) ** 2 / spread).sum(2)
        crowd = np.exp(-d / 2) / np.sqrt((2 * np.pi) ** 3 * spread.prod(-1))
        return np.concatenate([crowd, np.full((len(x), 1), even)], 1) * share

    def fit(self, colours):
        """Find the two teams among the shirts. Leaves them unknown if there are not two clear ones."""
        self.centres, best = None, -np.inf
        x = self._space(colours)
        x, rng = x[np.isfinite(x).all(1)], np.random.default_rng(0)
        if len(x) < 20:
            return self
        if len(x) > 3000:
            x = x[rng.choice(len(x), 3000, replace=False)]
        even = 1 / np.prod(np.ptp(x, 0) + 1)
        for _ in range(12):                    # from several starts, because a start may end in a poor place
            first = x[rng.integers(len(x))]
            away = ((x - first) ** 2).sum(1) + 1e-9
            centres = np.array([first, x[rng.choice(len(x), p=away / away.sum())]])
            spread, share = x.var(0) / 4 + FINEST ** 2, np.array([(1 - OTHERS) / 2, (1 - OTHERS) / 2, OTHERS])
            for turn in range(60):
                parts = self._parts(x, centres, spread, share, even)
                total = parts.sum(1)
                parts /= total[:, None]
                count = parts.sum(0) + 1e-9
                centres = parts[:, :2].T @ x / count[:2, None]
                squares = np.array([parts[:, k] @ (x - centres[k]) ** 2 for k in (0, 1)])
                spread = np.maximum(squares.sum(0) / count[:2].sum(), FINEST ** 2)
                if turn >= 30:                 # first one spread for both, so that no team swallows the other
                    spread = np.maximum(np.clip(squares / count[:2, None], spread / UNEVEN, spread * UNEVEN), FINEST ** 2)
                share = np.maximum(count / count.sum(), 0.02)
                share /= share.sum()
            fits = np.log(total).mean()
            if share[:2].min() >= SMALLEST and fits > best:
                best, found = fits, (centres, spread, share, even)
        if best > -np.inf:
            (one, two), spread, share, even = found
            if ((one - two) ** 2 / spread.mean(0)).sum() >= APART ** 2 and not self._same_kit(one, two):
                # Letters go by colour, not by who is seen more, so that every run on a match gives the same ones.
                most = np.abs(one - two).argmax()
                order = [0, 1] if one[most] > two[most] else [1, 0]
                self.centres = found[0][order]
                self.rest = spread[order], share[[*order, 2]], even
        return self

    @staticmethod
    def _same_kit(one, two):
        """True if one colour is only the other in weaker light."""
        bright, dim = sorted((one + DARK, two + DARK), key=lambda c: -c[0])
        light = dim[0] / bright[0]
        return light > 0.6 and np.linalg.norm(bright[1:] * light - dim[1:]) < 8

    def chances(self, colour):
        """Chance of team A and of team B. The rest up to 1 is somebody else, or not known."""
        if colour is None or self.centres is None or not np.isfinite(colour).all():
            return np.zeros(2)
        x = self._space(colour)
        parts = np.max([self._parts(x, (self.centres + DARK) * dim - DARK, *self.rest)[0] for dim in DIMMER], 0)
        return parts[:2] / parts.sum()

    def predict(self, colour):
        """Return (team, confidence). The team is None when no team fits, or both do."""
        chances = self.chances(colour)
        best = int(chances.argmax())
        return ("AB"[best] if chances[best] >= SURE else None), float(chances[best])
