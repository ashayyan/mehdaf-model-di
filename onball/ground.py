"""The ground of a match: where its camera stands and how large its pitch is, learned from pictures all over the video.

Most matches are filmed by one camera on a tripod. It turns and zooms, but place, lens and pitch stay the same. Whoever
knows these needs only a few lines to tell where a picture looks, and cannot mistake a small pitch for a usual one.
"""
import cv2
import numpy as np

from . import pitch as p

LOOKS = 48                             # pictures that are looked at in a whole match
SIZES = (105, 68), (100, 64), (95, 60)
TRIED = 6                              # of the best single cameras, each with every size
BEST = 2                               # so many of them are worked out with the paint too
ONE = np.array([0, 1, 2, 7, 8, 9, 10, 11, 12])    # numbers of a camera that all pictures share
OWN = np.array([3, 4, 5, 6])                      # turned aside and down, lean, zoom
LOOSE = np.append(p.SPREAD, [6, 5])               # how far a ground may be from the usual one
ENOUGH, SHARE = 6, 0.4                 # so many pictures, and that part of those with marks, must agree
GOOD = 0.6                             # how well a picture must fit to agree


def learn(looks):
    """The ground from pairs of the finder's map and the image: numbers as for Follower(), or None if there is no single one."""
    looks = [_Look(heat, image) for heat, image in looks]
    looks = [x for x in looks if len(x.seen[3]) >= p.FEWEST]
    if len(looks) < ENOUGH:
        return None
    alone = sorted((x.alone() for x in looks), key=lambda x: -x[0])[:TRIED]
    tried = [_together(looks, np.r_[q[:11], size], (None, None)) for _, q in alone for size in SIZES]
    tried = sorted(tried, key=lambda x: -x[0])[:BEST]
    _, best = max((_together(looks, one, (16, 6)) for _, one in tried), key=lambda x: x[0])
    _, best = _together(looks, best, (10, 6))
    good = sum(x.fits > GOOD for x in looks)
    return best if good >= max(ENOUGH, SHARE * len(looks)) else None


class _Look:
    """One picture: what was seen in it, and its camera on the ground that is tried."""

    def __init__(self, heat, image):
        self.heat, self.image, self.seen, self.fits = heat, cv2.blur(image, (3, 3)), p.evidence(heat), 0.0
        self.follower = None

    def alone(self):
        """How well the best camera from this picture alone fits, and its numbers."""
        f = p.Follower()
        f.add(self.heat, self.image)
        return (0.0, np.append(p.USUAL, p.SIZE)) if f.q is None else (f._fits(self.seen), f.q)

    def place(self, one):
        """The likeliest camera on this ground, from the marks."""
        f = self.follower = p.Follower(one)
        usual, hold = np.append(f.usual, f.size), np.diag(np.append(f.spread, [f.size_free] * 2) ** -2.0)
        starts = np.concatenate([f.starts, np.tile(f.size, (len(f.starts), 1))], 1)
        turned = (((starts - usual)[:, OWN] / f.spread[OWN]) ** 2).sum(1)
        q = starts[(p._costs(starts, self.seen, p.LOOSE[0]) + turned).argmin()]
        f.q, f.off = p._solve(q, usual, hold, [self.seen], np.array(p.LOOSE) / p.FAR)

    def judge(self, reach):
        """How well its camera fits, by the marks alone if reach is None."""
        f = self.follower
        if reach is None:
            f.painted = p.PAINTED
        else:
            f._paint(self.image, reach)
        self.fits = f._fits(self.seen)

    def wants(self, reach):
        """What this picture alone wants of the 13 numbers."""
        f = self.follower
        return p.pulls(f.q, [self.seen] if reach is None else [self.seen, f._paint(self.image, reach)])


def _together(looks, one, reaches):
    """The ground near this one that suits all pictures, each with its own way to look, and how well it does.

    reaches: turn by turn how many pixels beside its place a line is looked for; None: only the marks count.
    """
    usual, hold = np.append(p.USUAL, p.SIZE), np.diag(LOOSE ** -2.0)
    for reach in reaches:
        for x in looks:
            if x.fits <= p.FITS or reach is None or x.follower is None:
                x.place(one)
            x.follower.q[ONE] = one[ONE]
            x.judge(reach)
        for _ in range(3):
            a, b, sides = hold[np.ix_(ONE, ONE)].copy(), (hold @ (one - usual))[ONE], []
            for x in looks:
                if x.fits <= p.FITS:
                    continue
                aa, bb = x.wants(reach)
                side = np.linalg.solve(aa[np.ix_(OWN, OWN)] + np.eye(4) * 1e-3, np.c_[aa[np.ix_(OWN, ONE)], bb[OWN]])
                a += aa[np.ix_(ONE, ONE)] - aa[np.ix_(ONE, OWN)] @ side[:, :-1]
                b += bb[ONE] - aa[np.ix_(ONE, OWN)] @ side[:, -1]
                sides.append((x.follower, side))
            step = np.linalg.solve(a, b)
            step /= max(1, np.abs(step / LOOSE[ONE]).max())
            one = one.copy()
            one[ONE] -= step
            for f, side in sides:
                f.q[OWN] -= np.clip(side[:, -1] - side[:, :-1] @ step, -0.3, 0.3)
                f.q[ONE] = one[ONE]
    for x in looks:
        x.follower.q[ONE] = one[ONE]
        x.judge(reaches[-1])
    return float(np.mean([x.fits for x in looks])), one
