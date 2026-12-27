"""Read the locator's maps, follow the ball, and cut out what the encoder looks at."""
import cv2
import numpy as np

from .schema import CROP, FPS, FRAME_H, FRAME_W, OVER_H, OVER_W

CENTRE = FRAME_W / 2, FRAME_H / 2
BALL_STRIDE, PLAYER_STRIDE = 4, 8     # pixels per cell; cell i covers pixels i*stride to (i+1)*stride
BALL_MIN, PLAYER_MIN = 0.05, 0.3
BALLS = 6                             # places per image that may be the ball
MAX_PLAYERS, SAME_PLAYER = 40, 0.45   # usual boxes kept per image, overlap (IoU) that means one player seen twice
BESIDE_IT, APART = 0.5, 0.5            # cells next to a peak show another player if so sure and so many people away
SECOND, OTHER = 0.4, 0.5               # a box that only somebody who was followed until now may have: at least so sure, and
                                       # with less overlap than this with anybody else
BIG, PARTS = 44, 0.28                 # a box of so many pixels may be half a player: then this overlap means the same
CROWD = 8                              # so many people in an image show how tall one is at each place of it
PART, WHOLE = 0.95, 1.3                # one box over another is the same person if both are smaller than one, and together no taller
BOTH = 1.5                             # their heights add up to about one person, those of two people to nearly two
OVER, GAP = 0.5, 0.15                  # and if they share so much of the narrower width, with no more than this height between them
SAME_BEFORE = 0.6                     # the overlap of version 1, for finders that do not see the pitch
BRIDGE = int(0.5 * FPS)               # images
LAG = int(2 * FPS)                     # images after this one that help to decide where the ball is
STEP, JUMP, MISS = 15.0, 4.0, 1.5     # cost of the path: 1 per STEP pixels off, at most JUMP; MISS per image without ball
HIDDEN = 4                            # paths without the ball that are followed at once
# What a place for the ball costs more, once it is known where the pitch lies; compare MISS
DOUBT, CLEAR = 1.0, (0.5, 1.0)        # on paint, or where something lies still; less for a confidence between these two
PAINT = 2.0                           # metres around a corner or bend of the lines
PASSING = 4                           # on paint so many times fewer images are enough to say that something lies still
STAY, SPOT = int(4 * FPS), 1.5        # lies still: was there in most of so many images, within these metres
OUTSIDE, BESIDE = 1.5, (1.5, 4.5)     # beyond the lines: nothing at the first number of metres, all of it at the second
FLYING = 0.4                          # and only this part of it for what does not lie still


def _balls(heat, stride=BALL_STRIDE):
    """(N, 3): x, y, confidence of the best places, each put between cells by the 3x3 values around it."""
    r, c = np.nonzero((heat >= BALL_MIN) & (heat >= cv2.dilate(heat, np.ones((3, 3), np.uint8))))
    out = []
    for i in np.argsort(-heat[r, c], kind="stable"):
        y, x = r[i], c[i]
        r0, c0 = max(y - 1, 0), max(x - 1, 0)
        near = heat[r0:y + 2, c0:x + 2]
        rows, cols = np.mgrid[r0:r0 + near.shape[0], c0:c0 + near.shape[1]] + 0.5
        total = near.sum()
        place = (cols * near).sum() / total * stride, (rows * near).sum() / total * stride, heat[y, x]
        if all(abs(place[0] - o[0]) > 2 * BALL_STRIDE or abs(place[1] - o[1]) > 2 * BALL_STRIDE for o in out):
            out.append(place)
            if len(out) == BALLS:
                break
    return np.array(out, float).reshape(-1, 3)


def _players(heat, box, whole, larger=1.0):
    """Boxes of the people in one image. Somebody may still be two: see _join()."""
    same, big = (SAME_PLAYER, BIG) if whole else (SAME_BEFORE, np.inf)
    peak = (heat >= PLAYER_MIN) & (heat >= cv2.dilate(heat, np.ones((3, 3), np.uint8)))
    r, c = np.nonzero(peak | (heat >= BESIDE_IT) if whole else peak)
    order = np.argsort(-heat[r, c], kind="stable")
    r, c = r[order], c[order]
    (x, y, w, h), found = _boxes(heat, box, r, c, larger)
    if whole:                         # people far away stand closer than the cells of a peak: each cell tells its own
        near = np.abs(x[:, None] - x) < APART * (w[:, None] + w) / 2
        near &= np.abs(y[:, None] - y) < APART * (h[:, None] + h) / 2
        own, first = np.zeros(len(r), bool), peak[r, c]
        for k in range(len(r)):
            own[k] = first[k] or not (near[k] & own).any()
        found = found[own]
    found = found[:MAX_PLAYERS]
    kept = []                         # the sure box, and what it became together with its other parts
    for b in found:
        for first, all_of_it in kept:
            tall = max(b[3] - b[1], first[3] - first[1]) >= big
            if _iou(b, first) >= (PARTS if tall else same):
                if tall:
                    all_of_it[:4] = [*np.minimum(all_of_it[:2], b[:2]), *np.maximum(all_of_it[2:4], b[2:4])]
                break
        else:
            kept.append((b, b.copy()))
    kept = np.array([w for _, w in kept], np.float32).reshape(-1, 5)
    return kept


def _seconds(heat, box, known, larger=1.0):
    """What else the map shows: boxes that share too little with each one of `known` to be the same person.

    Most stand half behind somebody else, too near for _players(). But some of these boxes are of nobody."""
    r, c = np.nonzero(heat >= SECOND)
    boxes = _boxes(heat, box, r, c, larger)[1]
    there = list(known)
    for b in boxes[np.argsort(-boxes[:, 4], kind="stable")]:
        if all(_iou(b, a) < (PARTS if max(b[3] - b[1], a[3] - a[1]) >= BIG else OTHER) for a in there):
            there.append(b)
    return np.array(there[len(known):], np.float32).reshape(-1, 5)


def _boxes(heat, box, r, c, larger):
    """Middle and size of the person that each of these cells shows, and the box x0, y0, x1, y1, sureness."""
    dx, dy, w, h = box[:, r, c]
    x, y, w, h = (c + dx) * PLAYER_STRIDE / larger, (r + dy) * PLAYER_STRIDE / larger, w / larger, h / larger
    return (x, y, w, h), np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2, heat[r, c]], 1).astype(np.float32)


def _tall(boxes):
    """How tall a person is whose feet are where those of each box are: a plane through the heights of all boxes."""
    height = boxes[:, 3] - boxes[:, 1]
    place = np.stack([np.ones(len(boxes)), boxes[:, 3] / FRAME_H, (boxes[:, 0] + boxes[:, 2]) / 2 / FRAME_W], 1)
    tall = np.maximum(height, 8)
    weight = 1 / tall
    for _ in range(8):                # few boxes are halves or two people: count what is far off for less
        plane = np.linalg.lstsq(place * weight[:, None], height * weight, rcond=None)[0]
        tall = np.maximum(place @ plane, 8)
        off = (height - tall) / tall
        weight = np.where(off < 0, 0.7, 1.0) / tall / np.sqrt(np.maximum(np.abs(off), 0.05))
    return tall


def _join(boxes):
    """One box for each person whose upper and lower part were found apart."""
    if len(boxes) < CROWD:
        return boxes
    tall = _tall(boxes)
    while True:                       # row: the upper box, column: the lower one
        x0, y0, x1, y1 = boxes[:, :4].T
        height, width, together = y1 - y0, x1 - x0, (y1 - y0[:, None]) / tall
        part = height[:, None] <= PART * tall
        part &= (height <= PART * tall) & (y0[:, None] < y0) & (y1[:, None] < y1) & (together <= WHOLE)
        part &= (height[:, None] + height <= BOTH * tall) & (y0 - y1[:, None] <= GAP * tall)
        part &= np.minimum(x1[:, None], x1) - np.maximum(x0[:, None], x0) >= OVER * np.minimum(width[:, None], width)
        if not part.any():
            return boxes
        a, b = np.unravel_index(np.argmin(np.where(part, np.abs(together - 1), np.inf)), part.shape)
        boxes, first = boxes.copy(), min(a, b)
        boxes[first] = [*np.minimum(boxes[a, :2], boxes[b, :2]), *np.maximum(boxes[a, 2:], boxes[b, 2:])]
        tall[first] = tall[b]
        boxes, tall = np.delete(boxes, max(a, b), 0), np.delete(tall, max(a, b))


def _iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def _paint(size):
    """The corners and bends of the lines that look most like a ball, as distances from the middle of the pitch."""
    long = size[0] / 2
    return np.array([(long - 19, 4.3), (long - 16.5, 20.16), (long - 16.5, 7.31), (long - 5.5, 9.16), (long, 3.66), (9, 2)])


def decode(ball, player, box, pitch=None, role=None, *, whole=True, second=False):
    """Locator outputs for N images -> N dicts: places for the ball (x, y, conf), best first; player boxes x0,y0,x1,y1,score.

    From a finder that knows roles also "kinds" (K, 4): how likely each of these players is what schema.KINDS names.
    A finder of larger pictures has maps with more cells; its answers are places in the usual picture all the same.
    whole=False leaves two boxes on the parts of a big player, as version 1 did: an old models folder has to give the same
    answers as ever.
    second=True adds, after the usual players, boxes that Tracker.update() may use for who is half hidden, and "second" (K,)
    that tells which these are.
    """
    larger = ball.shape[-1] * BALL_STRIDE / FRAME_W
    out = []
    for b, p, s in zip(ball, player, box):
        parts = _players(p[0], s, whole, larger)
        players = _join(parts) if whole else parts
        out.append({"ball": _balls(b[0], BALL_STRIDE / larger), "players": players})
        if second:                    # half of a person is not somebody else than the whole
            more = _seconds(p[0], s, np.concatenate([players, parts]), larger)
            out[-1]["second"] = np.arange(len(players) + len(more)) >= len(players)
            out[-1]["players"] = np.concatenate([players, more])
    for found, r in zip(out, role if role is not None else []):
        found["kinds"] = _kinds(found["players"], r, PLAYER_STRIDE / larger)
    return out


def _kinds(boxes, role, stride):
    """What the map of roles says in the cells where the middles of the boxes are."""
    _, rows, columns = role.shape
    x, y = ((boxes[:, :2] + boxes[:, 2:4]) / 2 // stride).astype(int).T
    return role[:, y.clip(0, rows - 1), x.clip(0, columns - 1)].T.astype(np.float32)


class BallPath:
    """Follows the ball through the images: the likeliest path through the places that look like it.

    A place is final once LAG more images are known. Rows are x, y, confidence, valid. A bridged gap is valid with half
    the confidence of its weaker end. Where the ball is lost confidence and valid are 0 and it stays at the last known
    place, or in the middle of the image if there is none.

    Who knows where the pitch lies passes that along, for each image an object or None: to_metres(pixels) gives places
    from the middle of the pitch, size its length and width, sure how much to rely on it, 0 to 1. Then places on bends of
    the lines, beyond the lines, or where something lies still for long, lose against others.
    """

    def __init__(self):
        self.places, self.ages, self.costs = np.array([CENTRE]), np.array([LAG]), np.zeros(1)
        self.speeds = np.zeros((1, 2))
        self.steps = []              # per open image: places (N, 3), where each path came from
        self.last, self.gap = np.array([*CENTRE, 0.0]), BRIDGE + 1     # last sight of the ball, images since then
        self.before, self.turn = np.full((STAY, BALLS, 2), np.inf), 0      # places in the latest images, in metres

    def add(self, found, pitches=None):
        """Take in results of decode(). Returns the rows that have become final."""
        rows = []
        for f, pitch in zip(found, pitches or [None] * len(found)):
            self._extend(f["ball"], self._doubt(f["ball"], pitch))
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

    def _doubt(self, balls, pitch):
        """(K,): what a place costs because of where it lies on the pitch."""
        now, self.turn = self.turn, (self.turn + 1) % STAY
        if pitch is None or not len(balls):
            self.before[now] = np.inf
            return np.zeros(len(balls))
        metres = pitch.to_metres(balls[:, :2])
        beyond = np.linalg.norm(np.maximum(np.abs(np.nan_to_num(metres, nan=999.0)) - np.array(pitch.size) / 2, 0), axis=1)
        painted = np.linalg.norm(np.abs(metres)[:, None] - _paint(pitch.size), axis=2).min(1) < PAINT
        stayed = (np.linalg.norm(metres[:, None, None] - self.before, axis=3).min(2) < SPOT).sum(1)
        self.before[now] = np.inf
        self.before[now, :len(balls)] = np.nan_to_num(metres[:BALLS], nan=np.inf)      # the sky is no place
        # A ball that lies still for a free kick is mostly seen clearly; bends and corners of lines seldom look that sure.
        faint = np.clip((CLEAR[1] - balls[:, 2]) / (CLEAR[1] - CLEAR[0]), 0, 1)
        # A ball that only rolls across a bend is not there for long, unlike the bend.
        still = np.where(painted, PASSING * stayed / STAY - 0.4, 2 * stayed / STAY - 0.6)
        doubt = DOUBT * faint * np.clip(still, 0, 1)
        # What moves there may be a ball high in the air, which hides a place far behind it.
        far = np.clip((beyond - BESIDE[0]) / (BESIDE[1] - BESIDE[0]), 0, 1) * np.clip(2 * stayed / STAY, FLYING, 1)
        return pitch.sure * (doubt + OUTSIDE * far)

    def _extend(self, balls, doubt):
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
        costs = np.concatenate([(self.costs + change)[to] - np.log(balls[:, 2].clip(1e-3)) + doubt, self.costs[hidden] + MISS])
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


def smooth_ball(found, pitches=None):
    """The whole ball path (T, 4) at once; see BallPath."""
    path = BallPath()
    return np.concatenate([path.add(found, pitches), path.finish()])


def crops(image, xy):
    """Sharp square around the ball (moved to stay inside the image) and the whole image made small."""
    h, w = image.shape[:2]
    x = int(np.clip(round(float(xy[0])) - CROP // 2, 0, w - CROP))
    y = int(np.clip(round(float(xy[1])) - CROP // 2, 0, h - CROP))
    return image[y:y + CROP, x:x + CROP].copy(), cv2.resize(image, (OVER_W, OVER_H), interpolation=cv2.INTER_AREA)
