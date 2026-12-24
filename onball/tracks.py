"""Keep one number per player from image to image."""
import cv2
import numpy as np

from .schema import FPS
from .teams import LIGHT, WIDE, look

KEEP = int(2 * FPS)            # images a lost player is remembered
REACH, SPREAD, FAR = 1.0, 0.12, 2.5    # search distance in body heights: at once, extra per lost image, at most
COLOUR = 55                    # weighted Lab distance beyond which it is somebody else
MEMORY = 0.15                  # weight of the newest colour once a few have been seen


class _Track:
    def __init__(self, number, centre, height, move, colour):
        self.id, self.centre, self.height, self.move = number, centre, height, move
        self.colour, self.colours_seen, self.lost = colour, int(np.isfinite(colour).all()), 0


class Tracker:
    """Of each box given to the last update, `colours` holds the steady shirt colour (Lab, NaN if unknown), and `looks`
    what teams.look() saw in this image alone."""

    def __init__(self):
        self.tracks, self.next_id, self.colours, self.looks = [], 0, np.zeros((0, 3)), np.zeros((0, WIDE))

    def reset(self):
        """Forget everybody: after a camera cut positions mean nothing. Numbers are never used again."""
        self.tracks = []

    def update(self, boxes, image):
        """boxes (K, 4 or more) x0,y0,x1,y1 -> K ids."""
        boxes = np.asarray(boxes, float)[:, :4] if len(boxes) else np.zeros((0, 4))
        centres, heights = (boxes[:, :2] + boxes[:, 2:]) / 2, np.maximum(boxes[:, 3] - boxes[:, 1], 1)
        self.looks = np.array([look(image, b) for b in boxes], float).reshape(-1, WIDE)
        colours = self.looks[:, :3]
        for t in self.tracks:
            t.centre, t.lost = t.centre + t.move, t.lost + 1
        given = self._match(centres, heights, colours)
        # A new player most likely moves as the picture does.
        pan = np.median([t.move for t in given if t], 0) if any(given) else np.zeros(2)
        for i, t in enumerate(given):
            if t is None:
                given[i] = _Track(self.next_id, centres[i], heights[i], pan, colours[i])
                self.next_id += 1
                self.tracks.append(given[i])
                continue
            t.move = t.move + 0.5 * (centres[i] - t.centre) / t.lost
            t.centre, t.height, t.lost = centres[i], heights[i], 0
            if np.isfinite(colours[i]).all():
                t.colours_seen += 1
                old = t.colour if t.colours_seen > 1 else colours[i]
                t.colour = old + max(MEMORY, 1 / t.colours_seen) * (colours[i] - old)
        self.tracks = [t for t in self.tracks if t.lost <= KEEP]
        self.colours = np.array([t.colour for t in given], float).reshape(-1, 3)
        return np.array([t.id for t in given], np.int64)

    def _match(self, centres, heights, colours):
        """Nearest and most alike first."""
        given = [None] * len(centres)
        if not len(centres) or not self.tracks:
            return given
        lost = np.array([t.lost for t in self.tracks])
        away = np.linalg.norm(np.array([t.centre for t in self.tracks])[:, None] - centres, axis=2)
        away /= np.maximum(np.array([t.height for t in self.tracks])[:, None], heights)
        unlike = np.array([t.colour for t in self.tracks])[:, None] - colours
        unlike = np.linalg.norm(unlike * (LIGHT, 1, 1), axis=2) / COLOUR
        possible = (away <= np.minimum(REACH + SPREAD * (lost - 1), FAR)[:, None]) & ~(unlike > 1)
        cost = away + np.nan_to_num(unlike, nan=0.5) + 0.02 * lost[:, None]
        used = set()
        for k in np.argsort(cost, axis=None):
            a, b = divmod(int(k), len(centres))
            if possible[a, b] and a not in used and given[b] is None:
                given[b] = self.tracks[a]
                used.add(a)
        return given


def small(image):
    """All that is_cut looks at. Passing this in place of the image saves work."""
    return cv2.resize(image, (80, 45), interpolation=cv2.INTER_AREA)


def is_cut(prev, image):
    """True if the camera view changed between two images."""
    if prev is None:
        return False
    a, b = small(prev), small(image)
    hists = [cv2.calcHist([i], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel() for i in (a, b)]
    shared = np.minimum(*hists).sum() / hists[0].sum()
    if shared < 0.7 and np.abs(a.astype(int) - b).mean() > 10:         # other colours
        return True
    old, new = (cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in (a, b))
    middle = old[6:-6, 14:-14]
    # The same place seen from elsewhere: the old picture is not found in the new one, not even moved a little.
    return bool(middle.std() > 2 and cv2.matchTemplate(new, middle, cv2.TM_CCOEFF_NORMED).max() < 0.4)
