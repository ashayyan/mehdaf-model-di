"""Where the pitch lies in the picture: marked points of the pitch -> a camera -> metres.

Metres count from the middle of the pitch: x along it, y across, growing away from the camera. Pixels are those of the
working image; a whole number is the centre of a pixel.
"""
import cv2
import numpy as np

from .schema import FRAME_H, FRAME_W

SIZE = (105.0, 68.0)                   # the usual pitch; real ones differ by some metres
STRIDE = 8                             # pixels per cell of the map with the points
AROUND = 3                             # cells around the best one that belong to a mark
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
    for _ in range(8):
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


# ---- following the pitch from image to image

NUMBERS = 12                           # of a camera
START = np.array([0.02, -0.01]), np.array([0.04, 0.02])        # usual bends and how much they vary
SIZES = np.array([2.0, 2.0])           # metres by which pitches differ from the usual size
SIZE_KNOWN = 0.3                       # metres; nothing makes the size surer than this
MARK, PAINT = 2.0, 2.0                 # pixels that a point and a place on a line are off for reasons nobody knows
FAR, OFF = 3.0, 2.0                    # how many times its usual error a point, a place on a line may be off and still count
REACH = 8                              # pixels beside its place in which a line is looked for
CLEAR = 0.05                           # how much brighter paint is than the grass beside it
FEWEST = 5                             # points that must agree on a new camera
TURNS = 3                              # steps towards the likeliest camera
LOST = 4                               # images in a row whose points deny the camera, after which it is given up
KEEP, STEADY = 0.95, 0.4               # part of its speed a camera keeps, and how fast the known speed follows the real one
# how a picture moves: aside, down, closer, rolling, two leanings, stretched, skewed; and how much of it is a surprise
WAYS = np.zeros((8, 3, 3))
WAYS[0, 0, 2] = WAYS[1, 1, 2] = 1
WAYS[2, [0, 1], [0, 1]] = 1
WAYS[3, [0, 1], [1, 0]] = -1, 1
WAYS[4, 2, 0] = WAYS[5, 2, 1] = 1
WAYS[6, [0, 1], [0, 1]] = 1, -1
WAYS[7, 0, 1] = 1
SURPRISE = np.array([0.02, 0.01, 0.01, 0.002, 0.004, 0.004, 0.002, 0.002])
BENDS = 0.001                          # how much the bends change from one image to the next


def _moves(metres):
    """How a place moves when the pitch is a metre longer or wider: with the line it belongs to."""
    return np.where(np.abs(metres) > 30, np.sign(metres) / 2, 0)


SPOTS, (LINES, ALONG) = points(), lines()
SPOTS_MOVE, LINES_MOVE = _moves(SPOTS), _moves(LINES)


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
    """How _miss changes with the numbers of the camera: (k, 2, 12)."""
    metres, move, xy = places
    u, depth, real = _look(x, metres, move)
    part, h, out = -real / depth[:, None], _plane(x), np.zeros((len(u), 2, NUMBERS))
    out[:, 0, :3] = out[:, 1, 3:6] = part
    out[:, :, 6:8] = -u[:, :, None] * part[:, None, :2]
    q = (xy - MIDDLE) / HALF
    out[:, :, 8] = q * np.minimum((q ** 2).sum(1), 2)[:, None]
    out[:, 1, 9] = np.minimum(q[:, 0] ** 2, 2)
    out[:, :, 10:] = (u[:, :, None] * h[2, :2] - h[:2, :2]) * (move / UNIT / depth[:, None])[:, None]
    return out


class Follower:
    """The camera of each image from the finder's marks and the white lines, one image after the other, without delay.

    A camera is known with an uncertainty that grows while the picture moves and shrinks with every mark and line seen. What
    was learned about the size of the pitch is kept through cuts.
    """

    def __init__(self):
        self.size, self.size_off = np.array(SIZE), np.diag(SIZES ** 2)
        self.reset()

    def reset(self):
        """After a cut: nothing is known about the camera."""
        self.x, self.off, self.speed, self.denied, self.blind = None, None, np.zeros((3, 3)), 0, 0

    def add(self, heat, image):
        """The finder's map (POINTS, h, w) and the image -> Camera, or None if the pitch cannot be told."""
        which, xy, spread, share = marks(heat)
        spread = spread / share[:, None, None] + MARK ** 2 * np.eye(2)
        pull = np.linalg.inv(np.linalg.cholesky(spread)) * HALF                  # misses -> numbers of usual errors
        seen, image = (which, xy, pull, share), cv2.blur(image, (3, 3))
        if self.x is not None:
            before = self.x.copy()
            self._go_on()
            self._learn(seen, image)
            agree = self._agree(seen)
            self.denied = self.denied + 1 if agree < 0.5 else 0
            if self.denied >= LOST or not self._possible():
                self.reset()
            else:
                self._measure_speed(before)
        if self.x is None and not self._begin(seen, image):
            return None
        return self._camera(self._agree(seen))

    def _begin(self, seen, image):
        which, xy, pull, _ = seen
        if len(which) < FEWEST:
            return False
        bends = START[0]
        places = (SPOTS + SPOTS_MOVE * (self.size - SIZE))[which] / UNIT
        h, good = cv2.findHomography(places.astype(np.float32), _straight(xy, bends).astype(np.float32), cv2.RANSAC, 12 / HALF)
        if h is None or good.sum() < FEWEST or abs(h[2, 2]) < 1e-6:
            return False
        self.x = np.r_[(h / h[2, 2]).ravel()[:8], bends, self.size]
        self.off = np.diag(np.r_[np.full(8, 25.0), START[1] ** 2, 0, 0])
        self.off[10:, 10:] = self.size_off
        self.speed, self.denied, self.blind = np.zeros((3, 3)), 0, 0
        self._learn(seen, image, 3)
        if not self._possible() or self._agree(seen) < 0.6:
            self.reset()
            return False
        return True

    def _go_on(self):
        """The camera most likely moves on as it did."""
        h = _plane(self.x)
        ways = WAYS @ h
        ways = (ways - ways[:, 2:, 2:] * h).reshape(8, 9)[:, :8]
        moved = h + KEEP * self.speed @ h
        self.x[:8] = (moved / moved[2, 2]).ravel()[:8]
        self.off[:8, :8] += (ways * (SURPRISE[:, None] * (1 + self.blind / 4)) ** 2).T @ ways
        self.off[[8, 9], [8, 9]] += BENDS ** 2
        self.off[[10, 11], [10, 11]] = np.maximum(self.off[[10, 11], [10, 11]], SIZE_KNOWN ** 2)

    def _measure_speed(self, before):
        """How the picture moved since the last image, smoothed."""
        move = _plane(self.x) @ np.linalg.inv(_plane(before))
        self.speed += STEADY * (move / np.cbrt(np.linalg.det(move)) - np.eye(3) - self.speed)

    def _learn(self, seen, image, rounds=1):
        """Move the camera to where the marks and then the paint near the lines want it."""
        which, xy, pull, _ = seen
        start = self.x, np.linalg.inv(self.off)
        marked = (SPOTS[which], SPOTS_MOVE[which], xy), pull, FAR
        self._solve(start, [marked])
        for _ in range(rounds):
            painted = self._paint(image)
            self._solve(start, [marked, (*painted, OFF)])
        self.blind = self.blind + 1 if len(which) < 2 and len(painted[1]) < 10 else 0
        self.size, self.size_off = self.x[10:].copy(), self.off[10:, 10:].copy()

    def _solve(self, start, evidence):
        """The likeliest camera, given the one expected and the evidence: (places, usual errors, how far off still counts)."""
        (was, hold), x = start, self.x
        slopes = [rows @ _slope(x, places) for places, rows, _ in evidence]
        for _ in range(TURNS):
            a, b = hold.copy(), hold @ (x - was)
            for (places, rows, limit), slope in zip(evidence, slopes):
                miss = (rows @ _miss(x, places)[:, :, None])[:, :, 0]
                weight = 1 / (1 + (miss ** 2).sum(1) / limit ** 2) ** 2
                ok = np.isfinite(weight) & np.isfinite(slope).all((1, 2))
                s, m = slope[ok].reshape(-1, NUMBERS), miss[ok].ravel()
                weighed = s * np.repeat(weight[ok], rows.shape[1])[:, None]
                a += weighed.T @ s
                b += weighed.T @ m
            x = x - np.linalg.solve(a, b)
        self.x, self.off = x, np.linalg.inv(a)

    def _paint(self, image):
        """White paint near the lines of this camera: (metres, moves, pixels) and the direction across each line."""
        camera = Camera(self.x)
        place, step = LINES + LINES_MOVE * (self.x[10:] - SIZE), ALONG
        at = camera.to_image(place)
        in_it = np.flatnonzero(((at > REACH) & (at < [FRAME_W - REACH, FRAME_H - REACH])).all(1))
        at = at[in_it]
        along = camera.to_image(place[in_it] + step[in_it]) - at
        across = np.stack([-along[:, 1], along[:, 0]], 1) / np.maximum(np.linalg.norm(along, axis=1), 1e-6)[:, None]
        other = np.stack([-step[in_it, 1], step[in_it, 0]], 1)
        scale = np.abs(((camera.to_image(place[in_it] + other) - at) * across).sum(1))          # pixels of a metre
        slope = (across[:, None] @ _slope(self.x, (LINES[in_it], LINES_MOVE[in_it], at)))[:, 0] * HALF
        off = ridge(image, at, across, scale, 2 + 2 * np.sqrt(((slope @ self.off) * slope).sum(1)))
        ok = _neighbours(off, in_it)
        found = LINES[in_it[ok]], LINES_MOVE[in_it[ok]], at[ok] + across[ok] * off[ok, None]
        return found, across[ok][:, None] * HALF / PAINT

    def _agree(self, seen):
        """Share of the marks that lie where the camera has them; 1 if there are too few to say."""
        which, xy, pull, share = seen
        if share.sum() < 2:
            return 1.0
        miss = _miss(self.x, (SPOTS[which], SPOTS_MOVE[which], xy))
        near = np.linalg.norm(np.nan_to_num(miss, nan=99), axis=1) * HALF < 12
        return float((near * share).sum() / share.sum())

    def _possible(self):
        """Far is up and right is right wherever the picture shows the pitch."""
        if not np.isfinite(self.x).all() or np.abs(self.x[8:10]).max() > 0.3:
            return False
        at = Camera(self.x).to_metres(GRID)
        on = (np.abs(at) < (60, 42)).all(1)
        if on.sum() < 2:
            return False
        turn = _slope(self.x, (at[on], np.ones((on.sum(), 2)), GRID[on]))[:, :, 10:]
        return bool((np.linalg.det(turn) < 0).all())

    def _camera(self, agree):
        """The camera with how sure it is: from the metres it may be off where the picture shows the pitch."""
        at = Camera(self.x).to_metres(GRID)
        on = (np.abs(at) < (self.x[10] / 2 + 3, self.x[11] / 2 + 3)).all(1)
        if on.sum() < 2:
            return None
        at = at[on] - _moves(at[on]) * (self.x[10:] - SIZE)
        slope = _slope(self.x, (at, np.ones_like(at), GRID[on]))
        turn = np.linalg.inv(slope[:, :, 10:])                                   # pixels off -> metres off
        slope = turn @ slope[:, :, :10]
        error = np.sqrt(np.einsum("kia,ab,kib->k", slope, self.off[:10, :10], slope))
        self.error = float(np.median(error))
        sure = agree * np.exp(-self.error / DOUBT)
        return Camera(self.x, float(sure)) if sure > LEAST else None


DOUBT, LEAST = 3.0, 0.2                # metres of error that make a camera doubtful, and too little to answer
GRID = np.stack(np.meshgrid(np.linspace(40, 600, 6), np.linspace(60, 330, 4)), -1).reshape(-1, 2)


def _neighbours(off, number):
    """Which of the places have paint that goes on at the same distance beside a place next to them."""
    same = (np.abs(np.diff(off)) < 1) & (np.diff(number) == 1)
    return (np.r_[same, False] | np.r_[False, same])[:len(off)]


def ridge(image, at, across, scale, reach):
    """How many pixels across the line white paint lies from each place; NaN where none is clear.

    It must be a narrow bright strip with darker, green ground on both sides. scale is the pixels of a metre there,
    reach how far beside the place to look.
    """
    steps = np.arange(-REACH, REACH + 0.1, 1)
    side = np.clip(0.3 * scale, 2.5, 7)                    # from the middle of the paint to the grass beside it
    shift = steps + np.stack([0 * side, -side, side])[:, :, None]                # (3, k, steps)
    spots = (at[:, None] + across[:, None] * shift[..., None]).astype(np.float32).reshape(-1, len(steps), 2)
    if not len(at):
        return np.zeros(0)
    c = cv2.remap(image, spots, None, cv2.INTER_LINEAR).astype(np.float32).reshape(3, len(at), len(steps), 3)
    dark = np.log(c.min(3) + 15)
    green = (c[..., 1] >= c[..., 0] * 0.8) & (c[..., 1] >= c[..., 2] * 0.8)
    strip = np.where(green.all(0) & (np.abs(steps) <= np.maximum(reach, 3)[:, None]), dark[0] - np.maximum(dark[1], dark[2]), -1)
    best, k = strip.argmax(1), np.arange(len(at))
    other = np.where(np.abs(steps - steps[best][:, None]) > np.maximum(side, 3)[:, None], strip, 0).max(1)
    good = (strip[k, best] > CLEAR) & (other < 0.6 * strip[k, best]) & (best > 0) & (best < len(steps) - 1)
    best = np.clip(best, 1, len(steps) - 2)
    a, b, c = (strip[k, best + d] for d in (-1, 0, 1))
    return np.where(good, steps[best] + 0.5 * np.clip((a - c) / np.minimum(a - 2 * b + c, -1e-4), -1, 1), np.nan)
