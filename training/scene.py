"""What is really in the pictures of a SoccerTrack v2 match: where the pitch lies, and who stands where.

The camera of the big video is known, and so is the window that a rendered match shows of it. So every place on the pitch,
in metres from its middle (x along, y across, positive y further from the camera), has a known place in every image.
"""
import json

import cv2
import numpy as np

from onball.schema import FRAME_W

from .soccertrack import EVERY, number, read_table, to_picture



def refit(camera, metres, pixels, turns=60):
    """The camera whose picture of the marks lies nearest to where people saw them; a mark far off counts little.

    The published numbers put the lines some ten pixels beside the painted ones. Damped least squares.
    """
    k = camera["K"].astype(float)
    x = np.r_[k[0, 0], k[1, 1], k[0, 2], k[1, 2], k[0, 1], camera["D"].astype(float).ravel()[:4],
              *(np.array(camera[n].ravel().tolist(), float).ravel()[:3] for n in ("rvecs", "tvecs"))]
    size = np.maximum(np.abs(x), 1e-2) * 1e-5 + 1e-7

    def as_camera(x):
        return {"K": np.array([[x[0], x[4], x[2]], [0, x[1], x[3]], [0, 0, 1.0]]), "D": x[5:9, None],
                "rvecs": x[9:12, None], "tvecs": x[12:15, None]}

    def miss(x):
        return (to_picture(as_camera(x), metres) - pixels).ravel()

    def cost(r):
        d = np.hypot(*r.reshape(-1, 2).T)
        return (np.minimum(d, 25) ** 2).sum()
    r, damp = miss(x), 1e-3
    for _ in range(turns):
        slope = np.stack([(miss(x + h) - r) / size[j] for j, h in enumerate(np.diag(size))], 1)
        weight = np.repeat(1 / (1 + (np.hypot(*r.reshape(-1, 2).T) / 6) ** 2), 2)
        a, b = slope.T @ (slope * weight[:, None]), slope.T @ (r * weight)
        for _ in range(12):
            new = x - np.linalg.solve(a + damp * np.diag(np.diag(a) + 1e-12), b)
            now = miss(new)
            if np.isfinite(now).all() and cost(now) < cost(r):
                x, r, damp = new, now, damp / 5
                break
            damp *= 5
        else:
            break
    return as_camera(x)


def paint(image, places, reach):
    """Where the white line really is for points (k, 2) along a line that should be at `places`; NaN if none is clear.

    Looks across the line for a narrow bright ridge.
    """
    grey = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    along = np.gradient(places, axis=0)
    across = np.stack([-along[:, 1], along[:, 0]], 1) / np.maximum(np.linalg.norm(along, axis=1), 1e-6)[:, None]
    steps = np.arange(-reach - 4, reach + 4.1)
    at = (places[:, None] + across[:, None] * steps[:, None]).astype(np.float32)
    row = cv2.remap(grey, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderValue=0)
    ridge = row[:, 4:-4] - np.maximum(row[:, :-8], row[:, 8:])           # brighter than 4 pixels to either side
    best = ridge.argmax(1)
    inside = ((places > 12) & (places < np.array(image.shape[1::-1]) - 12)).all(1)
    two = np.where(np.abs(np.arange(ridge.shape[1]) - best[:, None]) > 3, ridge, -1).max(1)
    good = inside & (ridge.max(1) > 14) & (two < 0.6 * ridge.max(1))
    return np.where(good[:, None], places + across * steps[4 + best][:, None], np.nan)


class Scene:
    """One half. Images are numbered as in the rendered video."""

    def __init__(self, data, out, half):
        self.half, match = half, half[:6]
        self.window = np.load(out / f"found/{number(half):04d}.npz")["path"]           # left, top, width in the big video
        self.camera = read_table(data / f"raw/{match}/{match}_camera_intrinsics.npz")
        people = np.load(data / f"gsr/{half}.npz")
        keep = np.flatnonzero((people["frame"] % EVERY == 1) & (people["frame"] <= len(self.window) * EVERY))
        keep = keep[np.argsort(people["frame"][keep], kind="stable")]
        self.frame = people["frame"][keep] // EVERY
        self.people = {k: people[k][keep] for k in ("team", "role", "player", "pitch", "box")}
        marks = json.loads((data / f"raw/{match}/{match}_keypoints.json").read_text())
        self.marks = (np.array([[float(v) for v in k.strip("()").split(",")] for k in marks]) - [52.5, 34],
                      np.array(list(marks.values()), float))
        self.camera = refit(self.camera, *self.marks)

    def big(self, metres):
        """Places on the pitch to pixels of the big video."""
        return to_picture(self.camera, np.asarray(metres, float).reshape(-1, 2))

    def follow_paint(self, video, looks=60):
        """Fit the camera to the painted lines, seen in images from all over the half. Returns how far off it was and is."""
        points = [p for p in lines() if len(p) > 3]
        cap, left = cv2.VideoCapture(str(video)), []
        frames = np.linspace(50, len(self.window) - 50, looks).astype(int)
        images = []
        for i in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            images.append(cap.read()[1])
        for reach in (24, 14, 8, 6, 5):
            found = {}
            for i, image in zip(frames, images):
                for k, p in enumerate(points):
                    real = paint(image, self.image(i, p), reach)
                    for j in np.flatnonzero(np.isfinite(real[:, 0])):
                        found.setdefault((k, j), []).append(self.window[i, :2] + real[j] * self.window[i, 2] / FRAME_W)
            keys = [q for q, v in found.items() if len(v) >= 3]
            metres = np.array([points[k][j] for k, j in keys])
            pixels = np.array([np.median(found[q], 0) for q in keys])
            left.append((len(keys), float(np.median(np.linalg.norm(self.big(metres) - pixels, axis=1)))))
            # a point of a line only says where the line lies, not where on it: the marks hold the rest a little
            self.camera = refit(self.camera, metres, pixels)
        return left

    def image(self, i, metres):
        """Places on the pitch to pixels of image i, which may lie outside it."""
        return (self.big(metres) - self.window[i, :2]) * FRAME_W / self.window[i, 2]

    def standing(self, i):
        """Players of image i: metres, feet in the image, team (0 or 1), keeper or not, number."""
        a, b = np.searchsorted(self.frame, [i, i + 1])
        p = {k: v[a:b] for k, v in self.people.items()}
        ok = np.isfinite(p["pitch"]).all(1)
        metres = p["pitch"][ok].astype(float)
        return metres, self.image(i, metres) if len(metres) else metres, p["team"][ok], p["role"][ok] == 1, p["player"][ok]


def lines(step=1.0):
    """The painted lines of a 105 x 68 m pitch as a list of (k, 2) metres."""
    def seg(a, b):
        a, b = np.array(a, float), np.array(b, float)
        return a + np.linspace(0, 1, max(int(np.linalg.norm(b - a) / step), 1) + 1)[:, None] * (b - a)

    def arc(c, r, a, b):
        t = np.linspace(a, b, max(int(abs(b - a) * r / step), 2) + 1)
        return np.array(c) + r * np.stack([np.cos(t), np.sin(t)], 1)
    out = [seg((-52.5, s * 34), (52.5, s * 34)) for s in (-1, 1)] + [seg((0, -34), (0, 34)), arc((0, 0), 9.15, 0, 2 * np.pi)]
    for s in (-1, 1):
        out.append(seg((s * 52.5, -34), (s * 52.5, 34)))
        for deep, wide in ((16.5, 20.16), (5.5, 9.16)):
            out += [seg((s * 52.5, k * wide), (s * (52.5 - deep), k * wide)) for k in (-1, 1)]
            out.append(seg((s * (52.5 - deep), -wide), (s * (52.5 - deep), wide)))
        a = np.arccos(5.5 / 9.15)
        out.append(arc((s * 41.5, 0), 9.15, *((-a, a) if s < 0 else (np.pi - a, np.pi + a))))
    return out
