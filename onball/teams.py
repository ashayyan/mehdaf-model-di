"""Tell the two teams apart by shirt colour. Keepers, the referee and look-alike kits come out as unknown."""
import cv2
import numpy as np

GROUND_NEAR = 8        # Lab distance under which a pixel is grass
MIN_SHARE = 0.2        # part of the shirt area that must not be grass
CLEAREST = 0.6         # part of the remaining pixels that is used
LIGHT = 0.6            # brightness counts less than hue: half the pitch may lie in shadow
RADIUS = 14            # in weighted Lab, to find where the colours crowd together
REACH, REACH_LIMITS = 0.45, (12, 30)      # how far from its kit a player still counts, as part of the teams' distance
APART = 26             # closer kits than this cannot be told apart safely
SMALLEST = 0.15        # a second team smaller than this part of all shirts is a referee or keeper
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
    def __init__(self):
        self.centres = {}      # team -> weighted Lab

    @staticmethod
    def _space(colours):
        return np.asarray(colours, float).reshape(-1, 3) * (LIGHT, 1, 1)

    def fit(self, colours):
        """Find the two most common shirt colours. Leaves the teams unknown if there are not two clear ones."""
        self.centres = {}
        x = self._space(colours)
        x = x[np.isfinite(x).all(1)]
        if len(x) > 1000:
            x = x[np.random.default_rng(0).choice(len(x), 1000, replace=False)]
        free = np.ones(len(x), bool)
        for team in "AB":
            if free.sum() <= SMALLEST * len(x):
                break
            near = np.linalg.norm(x[free, None] - x[None], axis=2) < RADIUS
            centre = x[free][near.sum(1).argmax()]
            for _ in range(5):
                mine = np.linalg.norm(x - centre, axis=1) < RADIUS
                centre = x[mine].mean(0)
            if mine.sum() < SMALLEST * len(x):
                break
            self.centres[team] = centre
            free &= np.linalg.norm(x - centre, axis=1) >= APART
        if len(self.centres) == 2:              # the reach may be wider now that the distance between them is known
            reach = max(self._reach(), RADIUS)
            one, two = (x[np.linalg.norm(x - c, axis=1) < reach].mean(0) for c in self.centres.values())
            # Letters go by colour, not by who is seen more, so that every run on a match gives the same ones.
            most = np.abs(one - two).argmax()
            self.centres = dict(zip("AB", (one, two) if one[most] > two[most] else (two, one)))
        return self

    def _reach(self):
        apart = np.linalg.norm(self.centres["A"] - self.centres["B"])
        return float(np.clip(REACH * apart, *REACH_LIMITS)) if apart >= APART else 0.0

    def set_reference(self, team, colours):
        """Take the user's word for what `team` wears. The other team keeps the colour that fits least."""
        colour = np.median(self._space(colours), 0)
        others = sorted(self.centres.values(), key=lambda c: np.linalg.norm(c - colour))
        self.centres = {team: colour}
        if others:
            self.centres["B" if team == "A" else "A"] = others[-1]

    def predict(self, colour):
        """Return (team, confidence). The team is None when no team fits, or both do."""
        reach = self._reach() if len(self.centres) == 2 else 0
        if colour is None or not reach or not np.isfinite(colour).all():
            return None, 0.0
        x, spread = self._space(colour)[0], reach / 3
        fit = {t: np.exp(-((x - c) ** 2).sum() / (2 * spread ** 2)) for t, c in self.centres.items()}
        team = max(fit, key=fit.get)
        nobody = np.exp(-0.5 * 3 ** 2)               # as likely as a team at the end of its reach
        conf = float(fit[team] / (sum(fit.values()) + nobody))
        return (team if conf >= SURE else None), conf
