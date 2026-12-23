"""Read the locator's maps, follow the ball, and cut out what the encoder looks at."""
import cv2
import numpy as np

from .schema import CROP, FPS, FRAME_H, FRAME_W, OVER_H, OVER_W

CENTRE = FRAME_W / 2, FRAME_H / 2
BALL_STRIDE, PLAYER_STRIDE = 4, 8     # pixels per cell; cell i covers pixels i*stride to (i+1)*stride
BALL_MIN, PLAYER_MIN = 0.2, 0.3
MAX_PLAYERS, SAME_PLAYER = 40, 0.6    # boxes kept per image, overlap (IoU) that means one player seen twice
JUMP = 90                             # pixels per image; no real ball moves this fast and comes straight back
BRIDGE = int(0.5 * FPS)               # images
MARGIN = 2 * BRIDGE + 1               # images on each side of a piece that make smooth_ball agree with a full run


def _ball(heat):
    """The peak, placed between cells by the 3x3 values around it."""
    r, c = np.unravel_index(heat.argmax(), heat.shape)
    conf = float(heat[r, c])
    if conf < BALL_MIN:
        return None
    r0, c0 = max(r - 1, 0), max(c - 1, 0)
    near = heat[r0:r + 2, c0:c + 2]
    rows, cols = np.mgrid[r0:r0 + near.shape[0], c0:c0 + near.shape[1]] + 0.5
    total = near.sum()
    return float((cols * near).sum() / total * BALL_STRIDE), float((rows * near).sum() / total * BALL_STRIDE), conf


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
    """Locator outputs for N images -> N dicts of ball (x, y, conf) or None, and player boxes x0,y0,x1,y1,score."""
    return [{"ball": _ball(b[0]), "players": _players(p[0], s)} for b, p, s in zip(ball, player, box)]


def smooth_ball(found, start=CENTRE):
    """Ball path (T,4): x, y, confidence, valid.

    A bridged gap is valid with half the confidence of its weaker end. Where the ball is lost confidence and valid are
    0 and it stays at the last known place, or at `start` if there is none.
    """
    out = np.zeros((len(found), 4))
    raw = [(t, np.array(d["ball"])) for t, d in enumerate(found) if d["ball"] is not None]
    known = []
    for i, (t, b) in enumerate(raw):
        if 0 < i < len(raw) - 1:
            (t0, a), (t1, c) = raw[i - 1], raw[i + 1]
            there, back = np.hypot(*(b - a)[:2]), np.hypot(*(c - b)[:2])
            if t - t0 <= BRIDGE and t1 - t <= BRIDGE and there > JUMP * (t - t0) and back > JUMP * (t1 - t) \
                    and np.hypot(*(c - a)[:2]) < min(there, back) / 2:
                continue
        known.append((t, b))
    out[:, :2] = start
    for i, (t, b) in enumerate(known):
        out[t:known[i + 1][0] if i + 1 < len(known) else None, :2] = b[:2]
        out[t, 2:] = b[2], 1
        if i and 1 < t - known[i - 1][0] <= BRIDGE + 1:
            t0, a = known[i - 1]
            step = np.arange(1, t - t0)[:, None] / (t - t0)
            out[t0 + 1:t, :2] = a[:2] + step * (b - a)[:2]
            out[t0 + 1:t, 2:] = min(a[2], b[2]) / 2, 1
    return out


def crops(image, xy):
    """Sharp square around the ball (moved to stay inside the image) and the whole image made small."""
    h, w = image.shape[:2]
    x = int(np.clip(round(float(xy[0])) - CROP // 2, 0, w - CROP))
    y = int(np.clip(round(float(xy[1])) - CROP // 2, 0, h - CROP))
    return image[y:y + CROP, x:x + CROP].copy(), cv2.resize(image, (OVER_W, OVER_H), interpolation=cv2.INTER_AREA)
