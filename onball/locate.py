"""Read the locator's maps, follow the ball, and cut out what the encoder looks at."""
import cv2
import numpy as np

from .schema import CROP, FPS, FRAME_H, FRAME_W, OVER_H, OVER_W

CENTRE = FRAME_W / 2, FRAME_H / 2
BALL_STRIDE, PLAYER_STRIDE = 4, 8     # pixels per cell; cell i covers pixels i*stride to (i+1)*stride
BALL_MIN, PLAYER_MIN = 0.05, 0.3
BALLS = 6                             # places per image that may be the ball
MAX_PLAYERS, SAME_PLAYER = 40, 0.6    # boxes kept per image, overlap (IoU) that means one player seen twice
BRIDGE = int(0.5 * FPS)               # images
LAG = int(2 * FPS)                     # images after this one that help to decide where the ball is
STEP, JUMP, MISS = 15.0, 4.0, 1.5     # cost of the path: 1 per STEP pixels off, at most JUMP; MISS per image without ball
HIDDEN = 4                            # paths without the ball that are followed at once


def _balls(heat):
    """(N, 3): x, y, confidence of the best places, each put between cells by the 3x3 values around it."""
    r, c = np.nonzero((heat >= BALL_MIN) & (heat >= cv2.dilate(heat, np.ones((3, 3), np.uint8))))
    out = []
    for i in np.argsort(-heat[r, c], kind="stable"):
        y, x = r[i], c[i]
        r0, c0 = max(y - 1, 0), max(x - 1, 0)
        near = heat[r0:y + 2, c0:x + 2]
        rows, cols = np.mgrid[r0:r0 + near.shape[0], c0:c0 + near.shape[1]] + 0.5
        total = near.sum()
        place = (cols * near).sum() / total * BALL_STRIDE, (rows * near).sum() / total * BALL_STRIDE, heat[y, x]
        if all(abs(place[0] - o[0]) > 2 * BALL_STRIDE or abs(place[1] - o[1]) > 2 * BALL_STRIDE for o in out):
            out.append(place)
            if len(out) == BALLS:
                break
    return np.array(out, float).reshape(-1, 3)


def _players(heat, box):
    peak = (heat >= PLAYER_MIN) & (heat >= cv2.dilate(heat, np.ones((3, 3), np.uint8)))
    r, c = np.nonzero(peak)
    order = np.argsort(-heat[r, c], kind="stable")[:MAX_PLAYERS]
    r, c = r[order], c[order]
    dx, dy, w, h = box[:, r, c]
    x, y = (c + dx) * PLAYER_STRIDE, (r + dy) * PLAYER_STRIDE
    found = np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2, heat[r, c]], 1).astype(np.float32)
    keep = []
    for i, b in enumerate(found):
        if all(_iou(b, found[j]) < SAME_PLAYER for j in keep):
            keep.append(i)
    return found[keep]


def _iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def decode(ball, player, box):
    """Locator outputs for N images -> N dicts: places for the ball (x, y, conf), best first; player boxes x0,y0,x1,y1,score."""
    return [{"ball": _balls(b[0]), "players": _players(p[0], s)} for b, p, s in zip(ball, player, box)]


class BallPath:
    """Follows the ball through the images: the likeliest path through the places that look like it.

    A place is final once LAG more images are known. Rows are x, y, confidence, valid. A bridged gap is valid with half
    the confidence of its weaker end. Where the ball is lost confidence and valid are 0 and it stays at the last known
    place, or in the middle of the image if there is none.
    """

    def __init__(self):
        self.places, self.ages, self.costs = np.array([CENTRE]), np.array([LAG]), np.zeros(1)
        self.speeds = np.zeros((1, 2))
        self.steps = []              # per open image: places (N, 3), where each path came from
        self.last, self.gap = np.array([*CENTRE, 0.0]), BRIDGE + 1     # last sight of the ball, images since then

    def add(self, found):
        """Take in results of decode(). Returns the rows that have become final."""
        rows = []
        for f in found:
            self._extend(f["ball"])
            if len(self.steps) > LAG:
                rows.append(self._row(self._path()))
        return np.array(rows).reshape(-1, 4)

    def finish(self):
        """The rows that are still open."""
        path, rows = self._path(), []
        while self.steps:
            rows.append(self._row(path))
            path = path[1:]
        return np.array(rows).reshape(-1, 4)

    def _extend(self, balls):
        """One more image. A path goes to one of the balls, or on without a ball from where it was.

        Staying in place and going on at the same speed are free; what costs is a change.
        """
        gone = 1 + self.ages
        move = balls[:, None, :2] - self.places
        off = np.minimum(np.linalg.norm(move, axis=2), np.linalg.norm(move - self.speeds * gone[:, None], axis=2))
        change = np.minimum(off / (STEP * gone), JUMP)
        came = (self.costs + change).argmin(1)
        to = np.arange(len(balls)), came
        speeds = np.where(change[to][:, None] < JUMP, move[to] / gone[came][:, None], 0)      # a jump is not a speed
        hidden = np.argsort(self.costs, kind="stable")[:HIDDEN]
        costs = np.concatenate([(self.costs + change)[to] - np.log(balls[:, 2].clip(1e-3)), self.costs[hidden] + MISS])
        self.steps.append((balls, np.concatenate([came, hidden])))
        self.places = np.concatenate([balls[:, :2], self.places[hidden]])
        self.speeds = np.concatenate([speeds, self.speeds[hidden]])
        self.ages = np.concatenate([np.zeros(len(balls), int), self.ages[hidden] + 1])
        self.costs = costs - costs.min()

    def _path(self):
        """The best path as it looks now: (x, y, confidence) or None for each open image."""
        at, path = int(self.costs.argmin()), []
        for balls, came in reversed(self.steps):
            path.append(balls[at] if at < len(balls) else None)
            at = int(came[at])
        return path[::-1]

    def _row(self, path):
        """Close the oldest open image."""
        self.steps.pop(0)
        if path[0] is not None:
            self.last, self.gap = path[0], 0
            return (*path[0], 1)
        self.gap += 1
        until = next((i for i, p in enumerate(path) if p is not None), None)
        if until is None or self.gap + until - 1 > BRIDGE:
            self.gap = max(self.gap, 1)
            return (*self.last[:2], 0, 0)
        part = self.gap / (self.gap + until)
        x, y = self.last[:2] + part * (path[until] - self.last)[:2]
        return x, y, min(self.last[2], path[until][2]) / 2, 1


def smooth_ball(found):
    """The whole ball path (T, 4) at once; see BallPath."""
    path = BallPath()
    return np.concatenate([path.add(found), path.finish()])


def crops(image, xy):
    """Sharp square around the ball (moved to stay inside the image) and the whole image made small."""
    h, w = image.shape[:2]
    x = int(np.clip(round(float(xy[0])) - CROP // 2, 0, w - CROP))
    y = int(np.clip(round(float(xy[1])) - CROP // 2, 0, h - CROP))
    return image[y:y + CROP, x:x + CROP].copy(), cv2.resize(image, (OVER_W, OVER_H), interpolation=cv2.INTER_AREA)
