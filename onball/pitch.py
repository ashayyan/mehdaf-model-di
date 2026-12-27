"""Where the pitch lies in the picture: marked points of the pitch -> a camera -> metres.

Metres count from the middle of the pitch: x along it, y across, growing away from the camera. Pixels are those of the
working image; a whole number is the centre of a pixel.
"""
import cv2
import numpy as np

from .schema import FRAME_H, FRAME_W

SIZE = (105.0, 68.0)                   # the usual pitch; real ones differ by some metres
EVERY = 4                              # the finder looks for the pitch in one image of so many
STRIDE = 8                             # pixels per cell of the map with the points
AROUND = 3                             # cells around the best one that belong to a mark
EDGE = 2                               # a box that ends so many pixels from the edge of the picture may go on beyond it
SEEN = 0.15                            # share of a point's map that must lie there


def points(size=SIZE, arc_at=11.0):
    """The marked points (POINTS, 2) in metres: 18 for the left side, the same for the right one, then the middle."""
    long, wide = size[0] / 2, size[1] / 2
    gate = [(0, y) for y in (-wide, -20.16, -9.16, -3.66, 3.66, 9.16, 20.16, wide)]            # on the goal line
    meet = np.sqrt(9.15 ** 2 - (16.5 - arc_at) ** 2)
    side = np.array([*gate, (5.5, -9.16), (5.5, 9.16), (16.5, -20.16), (16.5, 20.16), (16.5, -meet), (16.5, meet),
                     (arc_at + 9.15, 0), (arc_at, 0), (16.5, -wide), (16.5, wide)]) - [long, 0]
    turn = np.pi / 4 * np.arange(8)
    middle = [(0, 0), (0, -wide), (0, wide), *9.15 * np.stack([np.cos(turn), np.sin(turn)], 1),
              *((x, y) for x in (-18, 18) for y in (-wide, wide))]
    return np.concatenate([side, side * [-1, 1], middle])


POINTS = len(points())
FLIP = np.array([np.linalg.norm(points() - p * [-1, 1], axis=1).argmin() for p in points()])    # names in a mirror


def marks(heat):
    """What the finder's map (POINTS, h, w) of one image says: numbers of the points it sees, places (k, 2) in pixels,
    how far each is spread (k, 2, 2), and how much of the map lies there (k,)."""
    k, h, w = heat.shape
    best = heat.reshape(k, -1).argmax(1)
    which = np.flatnonzero(heat.reshape(k, -1)[np.arange(k), best] > SEEN / 20)
    r, c = np.divmod(best[which], w)
    step = np.arange(-AROUND, AROUND + 1)
    rows, cols = r[:, None] + step, c[:, None] + step
    p = heat[which[:, None, None], rows.clip(0, h - 1)[:, :, None], cols.clip(0, w - 1)[:, None]].astype(float)
    p *= ((rows >= 0) & (rows < h))[:, :, None] & ((cols >= 0) & (cols < w))[:, None]
    share = p.sum((1, 2))
    keep = share > SEEN
    which, share, p, r, c = which[keep], share[keep], p[keep], r[keep], c[keep]
    # near the edge of the picture only as much counts on the inner side as there is on the outer one
    p *= (np.abs(step) <= np.minimum(r, h - 1 - r)[:, None])[:, :, None] & (np.abs(step) <= np.minimum(c, w - 1 - c)[:, None])[:, None]
    p /= p.sum((1, 2))[:, None, None]
    down, side = p.sum(2), p.sum(1)
    dx, dy = side @ step, down @ step
    xx, yy, xy = side @ step ** 2 - dx ** 2, down @ step ** 2 - dy ** 2, np.einsum("krc,r,c->k", p, step, step) - dx * dy
    spread = np.stack([xx + 0.1, xy, xy, yy + 0.1], 1).reshape(-1, 2, 2)
    x, y = c + dx, r + dy
    return which, np.stack([x, y], 1) * STRIDE + (STRIDE - 1) / 2, spread * STRIDE ** 2, share


def lines(step=2.0, size=SIZE):
    """Places on the painted lines (k, 2) in metres, the line each belongs to, and which way the line runs there."""
    long, wide = size[0] / 2, size[1] / 2
    bend = np.arccos(5.5 / 9.15)
    ends = [((-long, s * wide), (long, s * wide)) for s in (-1, 1)] + [((0, -wide), (0, wide))]
    for s in (-1, 1):
        ends.append(((s * long, -wide), (s * long, wide)))
        for deep, half in ((16.5, 20.16), (5.5, 9.16)):
            ends += [((s * long, k * half), (s * (long - deep), k * half)) for k in (-1, 1)]
            ends.append(((s * (long - deep), -half), (s * (long - deep), half)))
    out = []
    for a, b in np.array(ends, float):
        part = np.linspace(0, 1, int(np.linalg.norm(b - a) / step) + 1)[:, None]
        out.append(np.c_[a + part * (b - a), np.tile((b - a) / np.linalg.norm(b - a), (len(part), 1))])
    for (x, y), a, b in (((0, 0), 0, 2 * np.pi), ((11 - long, 0), -bend, bend), ((long - 11, 0), np.pi - bend, np.pi + bend)):
        t = np.linspace(a, b, int((b - a) * 9.15 / step) + 1)
        out.append(np.c_[x + 9.15 * np.cos(t), y + 9.15 * np.sin(t), -np.sin(t), np.cos(t)])
    return np.concatenate(out)[:, :2], np.concatenate(out)[:, 2:]


# ---- the camera: eight numbers of a plane seen in perspective, two bends of the lens, length and width of the pitch

MIDDLE, HALF = np.array([(FRAME_W - 1) / 2, (FRAME_H - 1) / 2]), FRAME_W / 2
UNIT = 50.0                            # metres, so that all numbers of the camera are near 1


def _plane(x):
    return np.append(x[:8], 1).reshape(3, 3)


def _straight(xy, bends):
    """Pixels -> the picture a lens without bend would make, in half picture widths from the middle.

    The first bend is that of a barrel around the middle. The second bows level lines up or down: real pictures are often
    cut out of the lower or upper part of a wider one.
    """
    q = (np.asarray(xy, float).reshape(-1, 2) - MIDDLE) / HALF
    x2, r2 = np.minimum(q[:, 0] ** 2, 2), np.minimum((q ** 2).sum(1), 2)
    return np.stack([q[:, 0] * (1 + bends[0] * r2), q[:, 1] * (1 + bends[0] * r2) + bends[1] * x2], 1)


def _bent(u, bends):
    """The way back from _straight."""
    q = u.copy()
    for _ in range(6):
        x2, r2 = np.minimum(q[:, 0] ** 2, 2), np.minimum((q ** 2).sum(1), 2)
        q = np.stack([u[:, 0], u[:, 1] - bends[1] * x2], 1) / (1 + bends[0] * r2)[:, None]
    return q * HALF + MIDDLE


class Camera:
    """Pixels to metres and back for one image. sure: from 0 to 1."""

    def __init__(self, x, sure=1.0):
        self.x, self.sure, self.size = np.array(x, float), sure, (float(x[10]), float(x[11]))
        self._to = _plane(self.x)
        self._back = np.linalg.inv(self._to)

    def to_image(self, metres):
        """Places on the pitch (k, 2) to pixels, which may lie outside the picture; NaN behind the camera."""
        p = np.c_[np.asarray(metres, float).reshape(-1, 2) / UNIT, np.ones(np.size(metres) // 2)] @ self._to.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return _bent(np.where(p[:, 2:] > 1e-3, p[:, :2] / p[:, 2:], np.nan), self.x[8:10])

    def to_metres(self, xy):
        """Pixels (k, 2) to places on the ground; NaN for the sky and what is far from the pitch."""
        p = np.c_[_straight(xy, self.x[8:10]), np.ones(np.size(xy) // 2)] @ self._back.T
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(p[:, 2:] > 0, p[:, :2] / p[:, 2:], np.nan) * UNIT
            return np.where((np.abs(out) < (90, 75)).all(1)[:, None], out, np.nan)

    def heights(self, boxes):
        """How high what stands in each box (k, 4+) is, as a part of the height of the camera itself, which is not known.

        NaN if it stands nowhere on the ground, or if the edge of the picture may cut it off. What stands upright is as deep
        in the scene at its head as at its feet, so the drop from the camera to both tells it."""
        b = np.asarray(boxes, float)[:, :4]
        x = (b[:, 0] + b[:, 2]) / 2
        head, feet = (np.c_[_straight(np.c_[x, y], self.x[8:10]), np.ones(len(x))] @ self._back[2] for y in (b[:, 1], b[:, 3]))
        whole = (b[:, :2] > EDGE).all(1) & (b[:, 2:] < (FRAME_W - 1 - EDGE, FRAME_H - 1 - EDGE)).all(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(whole & (feet > 0), 1 - head / feet, np.nan)


# ---- following the pitch from image to image

# What is known of a camera are fourteen numbers. How it was set up: where it stands (metres / UNIT along and across the
# pitch, logarithm of the height), which way it looks (aside, down), how it leans, logarithm of the zoom, where the picture
# was cut out of a larger one (aside, down). Then the two bends, and length and width of the pitch.
NUMBERS = 13
ASIDE, DOWN, LEAN, ZOOM = 3, 4, 5, 6
USUAL = np.array([0, -1.2, -0.9, 0, 0.3, 0, 1.1, 0, -0.05, 0.02, -0.01])
SPREAD = np.array([0.4, 0.4, 0.6, 0.6, 0.2, 0.15, 0.5, 0.15, 0.2, 0.04, 0.015])
STARTS = USUAL + np.array([[0, 0, up, aside, down, 0, zoom, 0, 0, 0, 0] for up in (-0.7, 0.3) for aside in np.linspace(-0.9, 0.9, 7)
                           for down in (-0.12, 0.1) for zoom in (-0.5, 0, 0.5)])
FIXED = [0, 1, 2, 7, 8, 9, 10]          # what stays as it is on a known ground, and how much it may be off there
KNOWN = np.array([0.01, 0.01, 0.01, 0.02, 0.02, 0.003, 0.003])
TURNED = np.stack(np.meshgrid(np.linspace(-0.95, 0.95, 13), (0.12, 0.2, 0.3), (0.6, 1.1, 1.6)), -1).reshape(-1, 3)
SURPRISE = np.array([0.002, 0.002, 0.002, 0.03, 0.015, 0.01, 0.03, 0.005, 0.005, 0.003, 0.002])    # new in one look
PULL = 0.02                            # how much of the usual camera is believed anew in every look
AT_HOME = 0.04                         # cameras rarely walk: how far from its old place one may stand after a cut
SIZE_FREE, SIZE_PACE = 1.0, 0.02       # metres by which one image may want another size, and how much of that is believed
MARK, PAINT = 6.0, 1.5                 # pixels that a point and a place on a line are off for reasons nobody knows
FAR, OFF = 3.0, 2.0                    # how many times its usual error a point, a place on a line may be off and still count
LOOSE = 20, 10, 6, 4, 3, 3             # the same for points while a new camera is looked for, turn by turn
REACH = 8                              # pixels beside its place in which a line is looked for
CLEAR = 0.05                           # how much brighter paint is than the grass beside it
FEWEST, FEWEST_KNOWN = 5, 3            # points that must be seen for a new camera, and on a known ground
ENOUGH = 12                            # so many points that agree need no paint to prove them: lines may be worn
TURNS = 3                              # steps towards the likeliest camera
PAINTED = 0.6                          # part of the lines in view that shows clear paint if the camera is right
FITS, AGAIN, LOST = 0.45, 4, 6         # a camera that fits less is doubted; looks until a new one is tried, and it is given up
STEADY = 0.5                           # how fast the known speed of a camera follows the real one
DOUBT, LEAST = 3.0, 0.2                # metres of error that make a camera doubtful, and too little to answer
GRID = np.stack(np.meshgrid(np.linspace(40, 600, 6), np.linspace(60, 330, 4)), -1).reshape(-1, 2)


def _moves(metres):
    """How a place moves when the pitch is a metre longer or wider: with the line it belongs to."""
    return np.where(np.abs(metres) > 30, np.sign(metres) / 2, 0)


SPOTS, (LINES, ALONG) = points(), lines()
SPOTS_MOVE, LINES_MOVE = _moves(SPOTS), _moves(LINES)


def _built(q):
    """Cameras as they were set up (n, 13) -> as Camera has them (n, 12)."""
    side, down, zoom = q[:, ASIDE], q[:, DOWN], np.exp(q[:, ZOOM])[:, None]
    c, s = np.cos(q[:, LEAN])[:, None], np.sin(q[:, LEAN])[:, None]
    ahead = np.stack([np.sin(side) * np.cos(down), np.cos(side) * np.cos(down), -np.sin(down)], 1)
    right = np.stack([np.cos(side), -np.sin(side), 0 * side], 1)
    below = np.cross(ahead, right)
    h = np.stack([zoom * (c * right + s * below) + q[:, 7:8] * ahead, zoom * (c * below - s * right) + q[:, 8:9] * ahead, ahead], 1)
    h[:, :, 2] = -(h @ np.stack([q[:, 0], q[:, 1], np.exp(q[:, 2])], 1)[:, :, None])[:, :, 0]
    return np.concatenate([(h / h[:, 2:, 2:]).reshape(-1, 9)[:, :8], q[:, 9:]], 1)


def _turned(q):
    """A camera as Camera has it, and how that changes with the numbers of its set-up: (12,), (12, 13)."""
    every = _built(q + np.concatenate([np.zeros((1, NUMBERS)), np.eye(NUMBERS) * 1e-5]))
    return every[0], (every[1:] - every[0]).T / 1e-5


def _look(x, metres, move):
    """Places of the usual pitch as camera x sees them: like _straight (k, 2), their depth (k,), and the real metres."""
    real = np.ones((len(metres), 3))
    real[:, :2] = (metres + move * (x[10:] - SIZE)) / UNIT
    p = real @ _plane(x).T
    depth = np.where(p[:, 2] > 1e-3, p[:, 2], np.nan)
    return p[:, :2] / depth[:, None], depth, real


def _miss(x, places):
    """Where pixels are minus where places of the pitch should be. places: metres, _moves of them, pixels."""
    return _straight(places[2], x[8:10]) - _look(x, *places[:2])[0]


def _slope(x, places):
    """How _miss changes with the numbers of a Camera: (k, 2, 12)."""
    metres, move, xy = places
    u, depth, real = _look(x, metres, move)
    part, h, out = -real / depth[:, None], _plane(x), np.zeros((len(u), 2, 12))
    out[:, 0, :3] = out[:, 1, 3:6] = part
    out[:, :, 6:8] = -u[:, :, None] * part[:, None, :2]
    q = (xy - MIDDLE) / HALF
    out[:, :, 8] = q * np.minimum((q ** 2).sum(1), 2)[:, None]
    out[:, 1, 9] = np.minimum(q[:, 0] ** 2, 2)
    out[:, :, 10:] = (u[:, :, None] * h[2, :2] - h[:2, :2]) * (move / UNIT / depth[:, None])[:, None]
    return out


def evidence(heat):
    """The finder's marks as evidence for _solve."""
    which, xy, spread, share = marks(heat)
    wide, way = np.linalg.eigh(spread)                                           # a sharp mark is one cell wide
    wide = np.sqrt((wide - STRIDE ** 2).clip(0) / share[:, None] + MARK ** 2)
    pull = way.transpose(0, 2, 1) / wide[:, :, None] * HALF                      # misses -> numbers of usual errors
    return (SPOTS[which], SPOTS_MOVE[which], xy), pull, FAR, share


def pulls(q, evidence, loose=1.0):
    """What the evidence wants of the numbers of camera q: a (13, 13) and b (13,), the best change is -b / a."""
    x, turn = _turned(q)
    a, b = np.zeros((NUMBERS, NUMBERS)), np.zeros(NUMBERS)
    for places, rows, limit, share in evidence:
        miss = (rows @ _miss(x, places)[:, :, None])[:, :, 0]
        slope = rows @ _slope(x, places) @ turn
        weight = share / (1 + (miss ** 2).sum(1) / (limit * loose) ** 2) ** 2
        ok = np.isfinite(weight)
        s, m = slope[ok].reshape(-1, NUMBERS), miss[ok].ravel()
        weighed = s * np.repeat(weight[ok], rows.shape[1])[:, None]
        a += weighed.T @ s
        b += weighed.T @ m
    return a, b


def _solve(q, was, hold, evidence, limits):
    """The likeliest camera near q, and its uncertainty.

    was, hold: the camera expected and how firmly (13, 13). evidence: (places, misses -> usual errors, how many of those still
    count, weights). limits: one factor on what still counts for every step.
    """
    for loose in limits:
        a, b = pulls(q, evidence, loose)
        a, b = hold + a, hold @ (q - was) + b
        q = q - np.clip(np.linalg.solve(a, b), -0.5, 0.5) if loose > 1 else q - np.linalg.solve(a, b)
    return q, np.linalg.inv(a)


def _costs(starts, seen, limit):
    """How badly the marks fit each of many cameras (n, 13) that differ neither in bends nor in size: (n,)."""
    (metres, move, xy), pull, _, share = seen
    x = _built(starts)
    p = _look(x[0], metres, move)[2] @ np.c_[x[:, :8], np.ones(len(x))].reshape(-1, 3, 3).transpose(0, 2, 1)
    miss = _straight(xy, x[0, 8:10]) - p[:, :, :2] / np.where(p[:, :, 2:] > 1e-3, p[:, :, 2:], np.nan)
    far = np.nan_to_num(((pull @ miss[..., None]) ** 2).sum((2, 3)), nan=1e6)
    return (share * far / (1 + far / limit ** 2)).sum(1)


class Follower:
    """The camera of each image from the finder's marks and the white lines, one image after the other, without delay.

    A camera is known with an uncertainty that grows while the picture moves and shrinks with every mark and line seen. The
    size of the pitch and the place where the camera stands are learned slowly and kept through cuts, unless they are known
    from the start: ground is what onball.ground.learn() found.
    """

    def __init__(self, ground=None):
        self.size, self.home, self.known = np.array(SIZE), None, ground is not None
        self.usual, self.spread, self.surprise, self.starts, self.fewest = USUAL, SPREAD, SURPRISE, STARTS, FEWEST
        self.size_free, self.size_pace = SIZE_FREE, SIZE_PACE
        if self.known:
            self.size, self.home = ground[11:].copy(), ground[:3].copy()
            self.usual, self.spread, self.surprise = ground[:11].copy(), SPREAD.copy(), SURPRISE.copy()
            self.usual[ASIDE:7], self.spread[FIXED], self.surprise[FIXED] = USUAL[ASIDE:7], KNOWN, KNOWN / 10
            self.usual[ASIDE] = np.arctan2(-ground[0], -ground[1])               # towards the middle of the pitch
            self.starts = np.tile(self.usual, (len(TURNED), 1))
            self.starts[:, [ASIDE, DOWN, ZOOM]] = TURNED + [self.usual[ASIDE], 0, 0]
            self.size_free, self.size_pace, self.fewest = 0.1, 0, FEWEST_KNOWN
        self.reset()

    def reset(self):
        """After a cut: nothing is known about the camera."""
        self.q, self.off, self.speed, self.doubted, self.blind, self.failed = None, None, np.zeros(NUMBERS), 0, 0, 0

    def add(self, heat, image):
        """The finder's map (POINTS, h, w) and the image -> Camera, or None if the pitch cannot be told."""
        seen, image = evidence(heat), cv2.blur(image, (3, 3))
        if self.q is not None:
            before = self.q
            self._go_on()
            self._learn(seen, image)
            self.speed[ASIDE:9] += STEADY * (self.q - before - self.speed)[ASIDE:9]
            self.doubted = 0 if self._fits(seen) > FITS else self.doubted + 1
        if self.q is None:
            if len(seen[3]) < self.fewest:
                return None
            self.failed += 1                                                     # pauses if that goes on, it takes long
            if self.failed > AGAIN and self.failed % AGAIN or not self._begin(seen, image):
                return None
            self.failed = 0
        elif self.doubted % AGAIN == 1:
            self._begin(seen, image)
        if self.doubted >= LOST:
            return self.reset()
        camera = self._camera(self._fits(seen))
        if camera and camera.sure > 0.6 and not self.known:
            self.home = self.q[:3] if self.home is None else self.home + 0.1 * (self.q[:3] - self.home)
        return camera

    def ahead(self):
        """The Camera of the next look if it goes on as it did."""
        return _built((self.q + self.speed)[None])[0]

    def _begin(self, seen, image):
        """A camera from this image alone. If there is none, or it fits no better, everything stays as it was."""
        if len(seen[3]) < self.fewest:
            return False
        found = []
        for home in (None,) if self.known or self.home is None else (None, self.home):
            usual, spread = np.append(self.usual, self.size), np.append(self.spread, [self.size_free] * 2)
            starts = np.concatenate([self.starts, np.tile(self.size, (len(self.starts), 1))], 1)
            if home is not None:
                usual[:3], spread[:3], starts[:, :3] = home, AT_HOME, home

            def cost(q, limit):
                far = ((seen[1] @ _miss(_built(q[None])[0], seen[0])[:, :, None]) ** 2).sum((1, 2))
                far = np.nan_to_num(far, nan=1e6)
                return (seen[3] * far / (1 + far / limit ** 2)).sum() + (((q - usual) / spread) ** 2).sum()
            far = ((starts - usual) / spread) ** 2
            for q in starts[np.argsort(_costs(starts, seen, LOOSE[0]) + far.sum(1), kind="stable")[:2]]:
                q, off = _solve(q, usual, np.diag(spread ** -2), [seen], np.array(LOOSE) / FAR)
                found.append((cost(q, FAR), len(found), q, off))
        best, fits = dict(vars(self)), self._fits(seen) if self.q is not None else FITS
        for _, _, self.q, self.off in sorted(found)[:2]:
            self.speed, self.blind = np.zeros(NUMBERS), 0
            self._learn(seen, image, 3)
            new = self._fits(seen)
            if new > fits:
                best, fits = dict(vars(self), doubted=0 if new > FITS else self.doubted), new
        vars(self).update(best)
        return self.q is not None

    def _go_on(self):
        """The camera most likely moves on as it did."""
        self.q = np.append((self.q + self.speed)[:11], self.size)
        self.off = self.off.copy()
        self.off[11:], self.off[:, 11:] = 0, 0
        self.off[range(13), range(13)] += np.append((self.surprise * (1 + self.blind / 2)) ** 2, [self.size_free ** 2] * 2)

    def _learn(self, seen, image, rounds=1):
        """Move the camera to where the marks and then the paint near the lines want it."""
        usual = np.append(PULL * self.spread ** -2, [0, 0])
        hold = np.linalg.inv(self.off)
        a = hold + np.diag(usual)
        was = np.linalg.solve(a, hold @ self.q + usual * np.append(self.usual, [0, 0]))
        self.q, self.off = _solve(was, was, a, [seen], np.ones(2))
        for k in range(rounds)[::-1]:
            painted = self._paint(image, REACH * (1 + k))
            self.q, self.off = _solve(self.q, was, a, [seen, painted], np.ones(TURNS))
        self.blind = self.blind + 1 if len(seen[3]) < 2 and len(painted[3]) < 10 else 0
        self.size = self.size + self.size_pace * (self.q[11:] - self.size)

    def _paint(self, image, most):
        """White paint near the lines of this camera, as evidence for _solve: it says where a line is, not where on it."""
        x, turn = _turned(self.q)
        u, depth, _ = _look(x, LINES, LINES_MOVE)
        near = np.flatnonzero((np.abs(u) < 1.5).all(1))
        at = _bent(u[near], x[8:10])
        inside = ((at > REACH) & (at < [FRAME_W - REACH, FRAME_H - REACH])).all(1)
        near, at = near[inside], at[inside]
        h = _plane(x)
        metre = (h[:2, :2] - u[near][:, :, None] * h[2, :2]) * (HALF / UNIT / depth[near])[:, None, None]       # in pixels
        along, beside = ((metre @ d[:, :, None])[:, :, 0] for d in (ALONG[near], ALONG[near][:, ::-1] * [-1, 1]))
        across = along[:, ::-1] * [-1, 1] / np.maximum(np.hypot(along[:, 0], along[:, 1]), 1e-6)[:, None]
        slope = (across[:, None] @ _slope(x, (LINES[near], LINES_MOVE[near], at)))[:, 0] @ turn * HALF
        reach = 2 + 2 * np.sqrt(((slope @ self.off) * slope).sum(1))
        off = ridge(image, at, across, np.abs((beside * across).sum(1)), reach.clip(3, most))
        ok = _neighbours(off, near)
        self.painted = ok.mean() if len(ok) > 20 else 1.0
        found = LINES[near[ok]], LINES_MOVE[near[ok]], at[ok] + across[ok] * off[ok, None]
        return found, across[ok][:, None] * HALF / PAINT, OFF, np.ones(ok.sum())

    def _fits(self, seen):
        """From 0 to 1: marks that lie where the camera has them, and lines that are painted where they should be.

        Many marks that agree stand for the paint where it is worn or too faint to see.
        """
        places, share = seen[0], seen[3]
        miss = np.linalg.norm(np.nan_to_num(_miss(_built(self.q[None])[0], places), nan=99), axis=1) * HALF
        near = miss < 12
        agree = (near * share).sum() / share.sum() if share.sum() > 2 else 1
        return float(agree * min(max(self.painted / PAINTED, (miss < MARK).sum() / ENOUGH * agree), 1))

    def _camera(self, fits):
        """The camera with how sure it is: from the metres it may be off where the picture shows the pitch."""
        x, turn = _turned(self.q)
        at = Camera(x).to_metres(GRID)
        on = (np.abs(at) < (x[10] / 2 + 3, x[11] / 2 + 3)).all(1)
        if on.sum() < 2:
            return None
        at = at[on] - (x[10:] - SIZE)                                             # _look() adds that again
        slope = _slope(x, (at, np.ones_like(at), GRID[on]))
        slope = np.linalg.inv(slope[:, :, 10:]) @ slope[:, :, :10] @ turn[:10]   # pixels off -> metres off
        self.error = float(np.median(np.sqrt(np.einsum("kia,ab,kib->k", slope, self.off, slope))))
        sure = fits * np.exp(-self.error / DOUBT)
        return Camera(x, float(sure)) if sure > LEAST else None


class PitchPath:
    """The camera, or None, of every image of a video, from marks in one of EVERY. At most EVERY - 1 images late."""

    def __init__(self, ground=None):
        self.follower, self.seen, self.open = Follower(ground), 0, []
        self.last = self.next = None                   # the camera of the last look, and as it will be at the next

    def add(self, heats, images, cuts):
        """Images in order, whether each is the first after a cut, and the maps of number 0, EVERY, 2 EVERY ...

        Returns the cameras that have become final, one for each image.
        """
        out, heats = [], iter(heats)
        for image, cut in zip(images, cuts):
            self.open.append(cut)
            if cut:
                self.follower.reset()
            if self.seen % EVERY == 0:
                out += self._settle(self.follower.add(next(heats), image))
            self.seen += 1
        return out

    def finish(self):
        """The cameras that are still open."""
        out, self.open = self._between(None, [*self.open, False]), []
        return out

    def _settle(self, new):
        """The skipped images and the one that was just looked at."""
        out = [*self._between(new, self.open), new]
        self.open, self.last = [], new
        self.next = new and Camera(self.follower.ahead(), new.sure)
        return out

    def _between(self, new, cuts):
        """A skipped image lies between its neighbours. In front of a cut it goes on as before, after one it is like the next.

        cuts: for the skipped images and the new one, whether a cut is in front of it.
        """
        out = []
        for k in range(1, len(cuts)):
            old = None if any(cuts[:k]) else self.last
            later = self.next if new is None or any(cuts[k:]) else new
            if old:
                out.append(Camera(old.x + k / EVERY * (later.x - old.x), min(old.sure, later.sure)))
            else:
                out.append(None if any(cuts[k:]) else new)
        return out


def _neighbours(off, number):
    """Which of the places have paint that goes on at the same distance beside a place next to them."""
    same = (np.abs(np.diff(off)) < 1) & (np.diff(number) == 1)
    return (np.r_[same, False] | np.r_[False, same])[:len(off)]


def ridge(image, at, across, scale, reach):
    """How many pixels across the line white paint lies from each place; NaN where none is clear.

    It must be a narrow bright strip with darker, green ground on both sides. scale is the pixels of a metre there,
    reach how far beside the place to look.
    """
    steps = np.arange(-np.ceil(reach.max(initial=3)), np.ceil(reach.max(initial=3)) + 1)
    side = np.clip(0.3 * scale, 2.5, 7)                    # from the middle of the paint to the grass beside it
    shift = steps + np.stack([0 * side, -side, side])[:, :, None]                # (3, k, steps)
    spots = (at[:, None] + across[:, None] * shift[..., None]).astype(np.float32).reshape(-1, len(steps), 2)
    if not len(at):
        return np.zeros(0)
    c = cv2.remap(image, spots, None, cv2.INTER_LINEAR).astype(np.float32).reshape(3, len(at), len(steps), 3)
    dark = np.log(c.min(3) + 15)
    green = (c[..., 1] >= c[..., 0] * 0.8) & (c[..., 1] >= c[..., 2] * 0.8)
    strip = np.where(green.all(0) & (np.abs(steps) <= reach[:, None]), dark[0] - np.maximum(dark[1], dark[2]), -1)
    best, k = strip.argmax(1), np.arange(len(at))
    other = np.where(np.abs(steps - steps[best][:, None]) > np.maximum(side, 3)[:, None], strip, 0).max(1)
    good = (strip[k, best] > CLEAR) & (other < 0.6 * strip[k, best]) & (best > 0) & (best < len(steps) - 1)
    best = np.clip(best, 1, len(steps) - 2)
    a, b, c = (strip[k, best + d] for d in (-1, 0, 1))
    return np.where(good, steps[best] + 0.5 * np.clip((a - c) / np.minimum(a - 2 * b + c, -1e-4), -1, 1), np.nan)
