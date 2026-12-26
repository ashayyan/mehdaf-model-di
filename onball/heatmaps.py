"""What the locator should draw for a picture, and how far off it is."""
import numpy as np
import torch.nn.functional as F

from .schema import FRAME_H, FRAME_W


def _splat(grid, x, y, sigma):
    h, w = grid.shape
    x0, x1, y0, y1 = max(int(x) - 4, 0), min(int(x) + 5, w), max(int(y) - 4, 0), min(int(y) + 5, h)
    if x1 > x0 and y1 > y0:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        np.maximum(grid[y0:y1, x0:x1], np.exp(-((xx - int(x)) ** 2 + (yy - int(y)) ** 2) / (2 * sigma ** 2)),
                   out=grid[y0:y1, x0:x1])


def targets(ball, boxes, size=(FRAME_W, FRAME_H)):
    """Heat maps for one image. ball is (x, y) or None, boxes is (k, 4) in pixels."""
    w, h = -(-size[0] // 8), -(-size[1] // 8)
    b, p, box, on = (np.zeros(s, np.float32) for s in ((-(-size[1] // 4), -(-size[0] // 4)), (h, w), (4, h, w), (h, w)))
    if ball is not None:
        _splat(b, ball[0] / 4, ball[1] / 4, 1.0)
    for x0, y0, x1, y1 in boxes:
        cx, cy = (x0 + x1) / 16, (y0 + y1) / 16
        if 0 <= cx < w and 0 <= cy < h and y1 - y0 > 5:
            _splat(p, cx, cy, 0.8)
            i, j = int(cy), int(cx)
            box[:, i, j], on[i, j] = (cx - j, cy - i, x1 - x0, y1 - y0), 1
    return b[None], p[None], box, on[None]


def focal(logit, target, known=1):
    """known is 0 for pictures in which nobody can say what is right."""
    p, hit = logit.sigmoid(), (target > 0.999).float()
    pos = -F.logsigmoid(logit) * (1 - p) ** 2 * hit
    neg = -F.logsigmoid(-logit) * p ** 2 * (1 - target) ** 4 * (1 - hit)
    return ((pos + neg) * known).sum() / hit.sum().clamp(min=1)
