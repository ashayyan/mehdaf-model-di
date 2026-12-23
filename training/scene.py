"""What is really in the pictures of a match: where the pitch lies, and who stands where.

python -m training.scene DATA OUT --halves 117093_1st 117093_2nd ...

Metres: x along the pitch, y across, from its middle; y grows towards the side far from the camera.

SoccerTrack v2 films with a camera that stands still or sways a little in the wind, and a rendered match shows a window of
that big video. The published camera puts the lines up to ten pixels beside the painted ones. So one clean picture of the
whole pitch is made from windows of the whole half, and a camera is fitted to the white paint in it. That takes two to five
minutes; the answer is kept in OUT/scenes/NUMBER.npz. Simulated matches have a camera that is known exactly.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from onball.schema import FRAME_H, FRAME_W
from sim.camera import project, ray

from .soccertrack import EVERY, NUMBERS, fill, number, read_table, smooth

SIZE = (105.0, 68.0)                    # the usual pitch; real ones differ by some metres
SIM_SIZE = (110.0, 72.0)                # measured in the simulator's picture of its lines, and
SIM_ARC = 10.0                          # the arc at its boxes is drawn around a point 10 m from the goal line, not 11
BIG = 4096, 1080                        # the big video
SEAM = 4.0                              # metres beside the halfway line over which two lenses are blended
CLEAR = 0.05                            # how much brighter paint is than the grass beside it
GREEN = -0.48, -0.57                    # how green at least the paint is, which is thin, and the grass (in the shade it is blue)
STEADY = 1.5                            # pixels of the big video; a camera that sways more is followed in every image
SURE = 0.05                             # below this answer of the comparison nobody knows how far the camera swayed
CLICKS = 0.15                           # what a mark that people clicked weighs against a place where paint is seen
TWINS = 2.0                             # how strongly two lenses are held to be alike: they sit in one box
FIRST = 10, 20, 32                      # how far beside its place a line is looked for at first; then nearer and nearer


# ---- the pitch

def lines(step=1.0, size=SIZE, arc_at=11.0):
    """The painted lines as a list of (k, 2) metres. Boxes and circles always have the same size.

    Order: near and far touchline, halfway line, circle; then for the left and the right side the goal line, the box (near
    side, far side, front), the small box (the same) and the arc.
    """
    long, wide = np.array(size) / 2

    def seg(a, b):
        a, b = np.array(a, float), np.array(b, float)
        return a + np.linspace(0, 1, max(int(np.linalg.norm(b - a) / step), 1) + 1)[:, None] * (b - a)

    def arc(c, r, a, b):
        t = np.linspace(a, b, max(int(abs(b - a) * r / step), 2) + 1)
        return np.array(c) + r * np.stack([np.cos(t), np.sin(t)], 1)
    out = [seg((-long, s * wide), (long, s * wide)) for s in (-1, 1)]
    out += [seg((0, -wide), (0, wide)), arc((0, 0), 9.15, 0, 2 * np.pi)]
    for s in (-1, 1):
        out.append(seg((s * long, -wide), (s * long, wide)))
        for deep, half in ((16.5, 20.16), (5.5, 9.16)):
            out += [seg((s * long, k * half), (s * (long - deep), k * half)) for k in (-1, 1)]
            out.append(seg((s * (long - deep), -half), (s * (long - deep), half)))
        a = np.arccos((16.5 - arc_at) / 9.15)
        out.append(arc((s * (long - arc_at), 0), 9.15, *((-a, a) if s < 0 else (np.pi - a, np.pi + a))))
    return out


def moves(metres):
    """Which way a place on the usual pitch moves when the pitch is a metre longer or wider: with the line it belongs to."""
    return np.where(np.abs(metres) > 30, np.sign(metres) / 2, 0)


def stretch(metres, size):
    """Places on the usual pitch to the same places (corner, box, spot) on a pitch of this size."""
    metres = np.asarray(metres, float)
    return metres + moves(metres) * (np.array(size) - SIZE)


def region(metres, size=SIZE):
    """Names for parts of the pitch: corner, box, centre or other."""
    x, y = np.abs(np.asarray(metres, float)).T
    long, wide = np.array(size) / 2
    return np.select([(x > long - 12) & (y > wide - 10), (x > long - 18) & (y < 21), (x < 12) & (y < 12)],
                     ["corner", "box", "centre"], "other")


# ---- the camera of the big video

def lens(x, metres):
    """Places on the pitch to a panorama: across it the angle to the side, down it the slope of the view.

    x: two scales, the middle (2), lean, bends (4), turn (3), move (3).
    """
    p = np.c_[metres, np.zeros(len(metres))] @ cv2.Rodrigues(x[9:12])[0].T + x[12:15]
    side, down = np.arctan2(p[:, 0], p[:, 2]), p[:, 1] / np.maximum(np.hypot(p[:, 0], p[:, 2]), 1e-6)
    s2 = side * side
    return np.stack([x[0] * (side * (1 + x[5] * s2 + x[6] * s2 * s2) + x[4] * down) + x[2],
                     x[1] * down * (1 + x[7] * down + x[8] * s2) + x[3]], 1)


def see(x, metres):
    """One lens, or two: a big video put together from two cameras has one for each side of the halfway line."""
    x = np.reshape(x, (-1, 15))
    if len(x) == 1:
        return lens(x[0], metres)
    t = np.clip(metres[:, :1] / SEAM / 2 + 0.5, 0, 1)
    t = t * t * (3 - 2 * t)
    return lens(x[0], metres) * (1 - t) + lens(x[1], metres) * t


class View:
    """Places on the pitch to pixels of the big video and back. x: the numbers of one lens or two, size: of the pitch."""

    def __init__(self, x, size):
        self.x, self.size, self.net = np.reshape(np.asarray(x, float), (-1, 15)), tuple(map(float, size)), None

    def big(self, metres):
        return see(self.x, np.asarray(metres, float).reshape(-1, 2))

    def slopes(self, metres, h=0.05):
        """How the pixels move with the metres: (k, 2 pixels, 2 metres)."""
        return np.stack([(self.big(metres + d) - self.big(metres - d)) / (2 * h) for d in np.eye(2) * h], 2)

    def folds(self):
        """Whether the pitch, with three metres around it, turns over somewhere in the picture."""
        long, wide = np.array(self.size) / 2 + 3
        grid = np.stack(np.meshgrid(np.linspace(-long, long, 57), np.linspace(-wide, wide, 38)), -1).reshape(-1, 2)
        return bool((np.linalg.det(self.slopes(grid)) >= 0).any())

    def ground(self, pixels):
        """Pixels of the big video to metres; NaN for what is not on the ground near the pitch."""
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        near = max(-(cv2.Rodrigues(x[9:12])[0].T @ x[12:15])[1] for x in self.x) + 3        # not below the camera
        if self.net is None:
            grid = np.stack(np.meshgrid(np.arange(-80, 81, 4.0), np.arange(near, 71, 3.0)), -1).reshape(-1, 2)
            self.net = grid, self.big(grid)
        at = np.stack([self.net[0][((self.net[1] - p) ** 2).sum(1).argmin()] for p in pixels]).reshape(-1, 2) \
            if len(pixels) else np.zeros((0, 2))
        for _ in range(12):
            j, off = self.slopes(at), self.big(at) - pixels
            det = np.linalg.det(j)
            det = np.where(np.abs(det) < 1e-9, 1e-9, det)
            step = np.stack([j[:, 1, 1] * off[:, 0] - j[:, 0, 1] * off[:, 1],
                             j[:, 0, 0] * off[:, 1] - j[:, 1, 0] * off[:, 0]], 1) / det[:, None]
            at = np.clip(at - step * np.minimum(1, 10 / np.maximum(np.linalg.norm(step, axis=1), 1e-9))[:, None],
                         [-90, near - 1], [90, 90])
        good = np.linalg.norm(self.big(at) - pixels, axis=1) < 0.5
        return np.where(good[:, None], at, np.nan)


# ---- finding the paint

def whiteness(image):
    """Two layers: the darkest colour of each pixel, which only white paint has bright, and how green it is.

    Both are logarithms, so that paint in the shade stands out as much as paint in the sun. Green is measured against the
    usual colour of the picture, which is grass: some turf is bluish, and under floodlights little is green. Blue counts
    for less than red, because shade is lit by the sky.
    """
    c = cv2.GaussianBlur(image, (3, 3), 0).astype(np.float32)
    green = np.log((c[..., 1] + 10) / (np.maximum(c[..., 0] * 0.75, c[..., 2]) + 10))
    shown = green[c.max(2) > 20]
    return np.dstack([np.log(c.min(2) + 15), green - (np.clip(np.median(shown), 0, 0.42) if len(shown) else 0)])


def _across(places):
    along = np.gradient(places, axis=0)
    return np.stack([-along[:, 1], along[:, 0]], 1) / np.maximum(np.linalg.norm(along, axis=1), 1e-6)[:, None]


def paint(white, places, reach, scale, outward=0):
    """How many pixels across the line the white paint really is from `places` (k, 2) along it; NaN if none is clear.

    It must be a narrow bright ridge with grass on both sides. scale is the pixels of a metre across the line. outward is
    1 or -1 for the line around the pitch: beyond it kerbs and boards look like paint, so what lies further in is preferred.
    """
    across, steps = _across(places), np.arange(-reach, reach + 0.1, 0.5)
    half = np.clip(np.ones(len(places)) * scale * 0.3, 2.5, 7)               # from the paint to the grass beside it

    def row(shift):
        at = (places[:, None] + across[:, None] * (steps + shift[:, None])[..., None]).astype(np.float32)
        return np.moveaxis(cv2.remap(white, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderValue=0), 2, 0)
    (middle, green), (left, green1), (right, green2) = (row(s) for s in (0 * half, -half, half))
    grass = (green > GREEN[0]) & (np.minimum(green1, green2) > GREEN[1])
    ridge = np.where(grass, middle - np.maximum(left, right), -1)
    liked = np.where(ridge > CLEAR, ridge, 0) * np.exp(-outward * steps / max(3, reach / 3))
    at, k = liked.argmax(1), np.arange(len(places))
    other = np.where(np.abs(steps - steps[at][:, None]) > np.maximum(half, 3)[:, None], liked, 0).max(1)
    good = (liked[k, at] > 0) & (other < 0.7 * liked[k, at]) & (at > 0) & (at < len(steps) - 1)
    at = np.clip(at, 1, len(steps) - 2)
    a, b, c = (ridge[k, at + d] for d in (-1, 0, 1))
    off = np.where(good, steps[at] + 0.25 * np.clip((a - c) / np.minimum(a - 2 * b + c, -1e-4), -1, 1), np.nan)
    out = off.copy()                    # half of the neighbours along the line must lie with a place on one straight line
    for i in range(len(off)):
        k = np.arange(max(i - 4, 0), min(i + 5, len(off)))
        apart = np.abs(off[k] - off[i] - np.linspace(-1.5, 1.5, 7)[:, None] * (k - i))
        if (apart < 1).sum(1).max() < len(k) / 2:
            out[i] = np.nan
    return out


def _outward(p, size, scale):
    """1 or -1 for a line around the pitch: which side of it is outside. 0 for the lines inside."""
    around = np.abs(np.abs(p).min(0) - np.array(size) / 2).min() < 1e-6
    return around * np.sign((_across(p) * p).sum(1).mean() * scale.mean())


def look(view, white, reach, step=1.0):
    """All places of the lines where paint is clear: metres, pixels where the view has them, across, distance."""
    out = []
    for p in lines(step, view.size):
        at, across = view.big(p), _across(p)
        scale = ((view.big(p + across / 2) - view.big(p - across / 2)) * _across(at)).sum(1)
        off = paint(white, at, reach, np.abs(scale), _outward(p, view.size, scale))
        ok = np.isfinite(off)
        out.append(np.c_[p, at, _across(at), off][ok])
    return np.split(np.concatenate(out), [2, 4, 6], axis=1)


def pictures(video, which):
    """The images with these numbers, in order."""
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    which = set(np.asarray(which).tolist())
    for i in range(max(which) + 1):
        if not cap.grab():
            break
        if i in which:
            yield cap.retrieve()[1]


def clean(images, window, moved=None, keep=13):
    """The big picture without the players: the middle value of up to `keep` windows that showed a place.

    moved: how far the camera had swayed in each image, in pixels of the big video.
    """
    pile, count = np.zeros((keep, BIG[1], BIG[0], 3), np.uint8), np.zeros(BIG[::-1], int)
    rng = np.random.default_rng(0)
    for i, image in enumerate(images):
        x, y, w = window[i]
        big = cv2.resize(image, (w, round(w * FRAME_H / FRAME_W)), interpolation=cv2.INTER_CUBIC)
        shown = np.ones(big.shape[:2], bool)
        if moved is not None:
            part = np.float32([[1, 0, -moved[i, 0]], [0, 1, -moved[i, 1]]])
            big = cv2.warpAffine(big, part, big.shape[1::-1], borderValue=0)
            shown = cv2.warpAffine(shown.astype(np.uint8), part, big.shape[1::-1]) > 0
        big, shown = big[:max(BIG[1] - y, 0), :BIG[0] - x], shown[:max(BIG[1] - y, 0), :BIG[0] - x]
        seen = count[y:y + big.shape[0], x:x + big.shape[1]]
        slot = np.where(seen < keep, seen, (rng.random() * (seen + 1)).astype(int))      # later windows replace earlier ones
        a, b = np.nonzero((slot < keep) & shown)
        pile[slot[a, b], y + a, x + b] = big[a, b]
        seen += shown
    out = np.zeros_like(pile[0])
    for r in range(0, BIG[1], 40):
        n = np.minimum(count[r:r + 40], keep)
        part = np.where((np.arange(keep)[:, None, None] < n)[..., None], pile[:, r:r + 40].astype(np.int16), 256)
        part.sort(0)
        middle = np.take_along_axis(part, np.maximum(n - 1, 0)[None, ..., None] // 2, 0)[0]
        out[r:r + 40] = np.where(n[..., None] > 0, middle, 0)
    return out


def sway(images, window, picture):
    """How far each image has moved against the clean big picture: (n, 2) pixels of the big video, NaN if unclear."""
    grey, out = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), []
    edge = cv2.createHanningWindow((FRAME_W, FRAME_H), cv2.CV_32F)

    def detail(image, shown):
        """Fine detail only, and nothing of the black border, which never moves."""
        image = image.astype(np.float32)
        return np.clip(image - cv2.GaussianBlur(image, (0, 0), 6), -25, 25) * shown
    for image, (x, y, w) in zip(images, window):
        h = round(w * FRAME_H / FRAME_W)
        part = np.zeros((h, w), np.uint8)
        there = grey[y:y + h, x:x + w]
        part[:there.shape[0], :there.shape[1]] = there
        a, b = cv2.resize(part, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        shown = cv2.erode(((a > 4) & (b > 4)).astype(np.uint8), np.ones((25, 25), np.uint8), borderValue=1) * edge
        shift, sure = cv2.phaseCorrelate(detail(a, shown), detail(b, shown))
        out.append(np.array(shift) * [w / FRAME_W, h / FRAME_H] if sure > SURE else (np.nan, np.nan))
    return np.array(out, float).reshape(-1, 2)


def watch(video, window, every=30, often=2):
    """(clean big picture, how far each image has moved against it): one goes with the other, so they are made in turns."""
    some, moved, images = np.arange(0, len(window), every), None, list(pictures(video, range(0, len(window), every)))
    for _ in range(4):
        picture = clean(images, window[some], moved)
        moved = fill(sway(images, window[some], picture))
        steady = np.percentile(np.abs(moved), 95) < STEADY
        if steady:
            break
    del images
    if not steady:
        some = np.arange(0, len(window), often)
        moved = sway(pictures(video, some), window[some], picture)
        moved[np.linalg.norm(moved - median(fill(moved)), axis=1) > 3] = np.nan
    moved = fill(moved)
    if steady:                                               # what is left is a slow drift
        moved = smooth(median(moved), 1)
    return picture, np.stack([np.interp(np.arange(len(window)), some, c) for c in moved.T], 1)


def median(track, reach=2):
    """The middle value of a few neighbours."""
    padded = np.pad(track, ((reach, reach), (0, 0)), "edge")
    return np.median(np.stack([padded[k:len(track) + k] for k in range(2 * reach + 1)]), 0)


# ---- fitting

def _soft(r, near):
    """Distances for least squares, but what is far off counts little."""
    return r / (1 + (r / near) ** 2) ** 0.25


def solve(miss, x, turns=40):
    """Damped least squares."""
    size = np.maximum(np.abs(x), 1e-2) * 1e-5 + 1e-7
    r, damp = miss(x), 1e-3
    for _ in range(turns):
        slope = np.stack([(miss(x + h) - r) / size[j] for j, h in enumerate(np.diag(size))], 1)
        a, b, before = slope.T @ slope, slope.T @ r, r @ r
        for _ in range(12):
            new = x - np.linalg.solve(a + damp * np.diag(np.diag(a) + 1e-12), b)
            now = miss(new)
            if np.isfinite(now).all() and now @ now < before:
                x, r, damp = new, now, damp / 5
                break
            damp *= 5
        else:
            break
        if before - r @ r < 1e-7 * before:
            break
    return x


def _box(q):
    """What two cameras in one box have in common: where they stand in metres, scales and bends."""
    return np.r_[-cv2.Rodrigues(q[9:12])[0].T @ q[12:15], np.log(np.maximum(q[:2], 1)) * 20, q[4:9] * 20]


def usual(x):
    """A weak wish for plain lenses that agree in the middle: some of their numbers can stand in for each other."""
    x = np.reshape(x, (-1, 15))
    out = [np.r_[q[4:9] * 30, (q[2] - BIG[0] / 2) * 0.01, (q[3] - 500) * 0.02] for q in x]
    if len(x) == 2:
        middle = np.stack([np.zeros(9), np.linspace(-32, 32, 9)], 1)
        out += [(lens(x[0], middle) - lens(x[1], middle)).ravel() * 0.5, TWINS * (_box(x[0]) - _box(x[1]))]
    return np.concatenate(out)


def fit(picture, x, marks, pixels):
    """The View of a clean big picture, from a rough lens and marks (places on the usual pitch) that people clicked at pixels.

    The marks lead to the paint and then hold only what the paint leaves open. Paint says where a line is, not where on it.
    Several searches are made, wide and narrow ones, and the view that explains most paint wins, with one lens or two.
    """
    white = whiteness(picture)
    x = solve(lambda x: np.r_[_soft((lens(x, marks) - pixels).ravel(), 6), usual(x)], np.asarray(x, float))
    one = _search(View(x, SIZE), white, FIRST, marks, pixels)
    two = _search(View(np.r_[one[1].x, one[1].x], one[1].size), white, FIRST, marks, pixels)
    return max(two, one, key=lambda b: b[0])[1]


def _search(view, white, widths, marks, pixels):
    """(metres of line that lie on paint, the view), the best of several searches; then again from there."""
    def search(view, first):
        for reach in np.maximum(first * 0.75 ** np.arange(10), 3):
            view = _nearer(view, white, reach, marks, pixels)
        return (0 if view.folds() else int((np.abs(look(view, white, 3)[3]) < 1).sum())), view
    best = max((search(view, first) for first in widths), key=lambda b: b[0])
    while True:
        new = search(best[1], widths[0])
        if new[0] <= best[0]:
            return best
        best = new


def _nearer(view, white, reach, marks, pixels):
    """One round: the view that lies nearest to the paint that is found around the lines of this one."""
    metres, at, across, off = look(view, white, reach)
    move, was, n = moves(metres), np.array(view.size), view.x.size

    def miss(q):
        line = ((see(q[:n], metres + move * (q[n:] - was)) - at) * across).sum(1) - off[:, 0]
        mark = (see(q[:n], stretch(marks, q[n:])) - pixels).ravel()
        return np.r_[_soft(line, max(reach / 3, 1)), CLICKS * _soft(mark, 6), 0.5 * usual(q[:n]), (q[n:] - SIZE) * 0.05]
    q = solve(miss, np.r_[view.x.ravel(), was], 8)
    return View(q[:n], q[n:])


# ---- a match

def start(camera):
    """The rough lens that the published camera of the big video stands for."""
    turn, move = (np.array(camera[k].ravel().tolist(), float).ravel()[:3] for k in ("rvecs", "tvecs"))
    turn = cv2.Rodrigues(turn)[0]
    move = move + turn @ [52.5, 34, 0]                       # it counts from a corner
    turn = cv2.Rodrigues(turn @ np.diag([1.0, -1, -1]))[0]   # and across the pitch towards the camera
    return np.r_[camera["K"][0, 0], camera["K"][1, 1], BIG[0] / 2, 500, np.zeros(5), turn.ravel(), move]


class Scene:
    """One real half. Images are numbered as in the rendered video.

    size: length and width of the pitch in metres. window: left, top, width of each image in the big video.
    """

    def __init__(self, data, out, half):
        self.half, match = half, half[:6]
        name = f"{number(half):04d}"
        self.window = np.round(np.load(out / f"found/{name}.npz")["path"]).astype(int)         # as the pictures were cut
        store = out / f"scenes/{name}.npz"
        if not store.exists():
            marks = json.loads((data / f"raw/{match}/{match}_keypoints.json").read_text())
            spots = np.array([[float(v) for v in k.strip("()").split(",")] for k in marks]) - [52.5, 34]
            picture, moved = watch(out / f"rendered/match_{name}.mp4", self.window)
            view = fit(picture, start(read_table(data / f"raw/{match}/{match}_camera_intrinsics.npz")),
                       spots * [1, -1], np.array(list(marks.values()), float))
            store.parent.mkdir(parents=True, exist_ok=True)
            half_done = store.with_suffix(".part.npz")
            np.savez(half_done, x=view.x, size=view.size, moved=moved.astype(np.float32))
            half_done.replace(store)                                     # others may be looking for it
        z = np.load(store)
        self.view = View(z["x"], z["size"])
        self.corner = self.window[:, :2] - z["moved"]                    # of each image, in the big video at rest
        self.size, self._data, self._people = self.view.size, data / f"gsr/{half}.npz", None

    def lines(self, step=1.0):
        return lines(step, self.size)

    def _scale(self, i):
        w = self.window[i, 2]
        return np.array([FRAME_W / w, FRAME_H / round(w * FRAME_H / FRAME_W)])

    def image(self, i, metres):
        """Places on the pitch to pixels of image i, which may lie outside it."""
        return (self.view.big(metres) - self.corner[i] + 0.5) * self._scale(i) - 0.5

    def metres(self, i, xy):
        """Pixels of image i to places on the pitch; NaN for the sky and what is far away."""
        return self.view.ground((np.asarray(xy, float).reshape(-1, 2) + 0.5) / self._scale(i) - 0.5 + self.corner[i])

    def standing(self, i):
        """Players of image i: metres, feet in the image, team (0 or 1), keeper or not, number."""
        if self._people is None:
            p = np.load(self._data)
            keep = np.flatnonzero((p["frame"] % EVERY == 1) & (p["frame"] <= len(self.window) * EVERY))
            keep = keep[np.argsort(p["frame"][keep], kind="stable")]
            self._people = p["frame"][keep] // EVERY, {k: p[k][keep] for k in ("team", "role", "player", "pitch", "box")}
        frame, people = self._people
        a, b = np.searchsorted(frame, [i, i + 1])
        p = {k: v[a:b] for k, v in people.items()}
        ok = np.isfinite(p["pitch"]).all(1)
        metres = p["pitch"][ok].astype(float) * [1, -1]
        return metres, self.image(i, metres), p["team"][ok].astype(int), p["role"][ok] == 1, p["player"][ok]


class SimScene:
    """A simulated match with the same functions. FOLDER/match_NUMBER.npz and .json are the simulator's own files."""
    size = SIM_SIZE

    def lines(self, step=1.0):
        return lines(step, self.size, SIM_ARC)

    def __init__(self, folder, name):
        z = np.load(folder / f"match_{name:04d}.npz")
        self.pose, self.players = z["camera"], z["players"]
        self.numbers = np.array(json.loads((folder / f"match_{name:04d}.json").read_text())["kits"]["numbers"])
        self.half, self.window = f"{name:04d}", np.tile([0, 0, FRAME_W], (len(self.pose), 1))

    def image(self, i, metres):
        metres = np.asarray(metres, float).reshape(-1, 2)
        return project(self.pose[i], np.c_[metres, np.zeros(len(metres))], FRAME_W, FRAME_H) - 0.5

    def metres(self, i, xy):
        """The ray through a pixel meets the ground, or NaN."""
        ends = ray(self.pose[i], np.asarray(xy, float).reshape(-1, 2) + 0.5, FRAME_W, FRAME_H)
        high = self.pose[i][6]
        with np.errstate(divide="ignore", invalid="ignore"):
            far = np.where(ends[:, 2] < -1e-3, -high / ends[:, 2], np.nan)
        spot = self.pose[i][4:6] + ends[:, :2] * far[:, None]
        return np.where((np.abs(spot) < 90).all(1)[:, None], spot, np.nan)

    def standing(self, i):
        metres = self.players[i].reshape(-1, 2).astype(float)
        keeper = np.arange(22) % 11 == 0
        return metres, self.image(i, metres), np.repeat([0, 1], 11), keeper, self.numbers.ravel()


def scene(data, out, sim, name):
    """The scene of a match by its number: below 800 a simulated one."""
    if name < 800:
        return SimScene(sim, name)
    half = next(m + h for m in NUMBERS for h in ("_1st", "_2nd") if number(m + h) == name)
    return Scene(data, out, half)


def miss(scene, i, image, reach=10):
    """How far the paint in an image lies from where the scene has it: metres of each place (k, 2), and pixels (k,)."""
    white, out = whiteness(image), [np.zeros((0, 3))]
    for p in scene.lines():
        at, across = scene.image(i, p), _across(p)
        inside = ((at > 8) & (at < [FRAME_W - 8, FRAME_H - 8])).all(1)
        if inside.sum() < 4:
            continue
        p, at, across = p[inside], at[inside], across[inside]
        scale = ((scene.image(i, p + across / 2) - scene.image(i, p - across / 2)) * _across(at)).sum(1)
        off = paint(white, at, reach, np.abs(scale), _outward(p, scene.size, scale))
        out.append(np.c_[p, np.abs(off)][np.isfinite(off)])
    out = np.concatenate(out)
    return out[:, :2], out[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--halves", nargs="+", default=[m + h for m in NUMBERS for h in ("_1st", "_2nd")])
    a = ap.parse_args()
    cv2.setNumThreads(1)
    for half in a.halves:
        s = Scene(a.data, a.out, half)
        which = np.arange(15, len(s.window), 270)           # none of these was used to find the camera
        seen = [miss(s, i, image) for i, image in zip(which, pictures(a.out / f"rendered/match_{number(half):04d}.mp4", which))]
        part, off = region(np.concatenate([m for m, _ in seen]), s.size), np.concatenate([o for _, o in seen])
        table = "  ".join(f"{name} {np.median(off[k]):.2f} {np.percentile(off[k], 90):.2f}"
                          for name in ("box", "corner", "centre", "other") if (k := part == name).any())
        print(f"{half} {s.size[0]:.1f} x {s.size[1]:.1f} m, pixels off (half of all, 90%): all {np.median(off):.2f} "
              f"{np.percentile(off, 90):.2f}  {table}", flush=True)


if __name__ == "__main__":
    main()
