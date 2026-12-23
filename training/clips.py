"""Read short clips from prepared matches."""
import cv2
import numpy as np

from onball.schema import CROP, FRAME_H, FRAME_W
from training.augment import Look

ANSWERS = ("action", "offset", "length", "success", "on_target", "restart")
HELD_OUT = range(800, 1000)
CHECKS = range(800, 900)          # for a look at progress; the rest is only for the final exam


class Match:
    def __init__(self, path):
        z = np.load(path)
        self.name = path.stem
        self.ends, self.xy, self.at, self.seen, self.facts = (z[k] for k in ("ends", "xy", "at", "seen", "facts"))
        self.answers = {k: z[k] for k in ANSWERS}
        self.blob = np.memmap(path.with_suffix(".img"), np.uint8, "r")
        self.n = len(self.xy)

    def picture(self, frame, view):
        """view 0 is the large crop at the ball, 1 the overview."""
        k = 2 * frame + view
        return cv2.imdecode(self.blob[self.ends[k - 1] if k else 0:self.ends[k]], 1)


def matches(folder, train):
    return [Match(f) for f in sorted(folder.glob("*.npz"))
            if (int(f.stem) not in HELD_OUT if train else int(f.stem) in CHECKS)]


def load_clip(match, start, length, rng, style=None):
    """A clip as arrays. With rng, the whole clip gets one random look, zoom and mirror, and small ball errors.

    style is a seed for look, zoom and mirror, so that several clips of a match can share them.
    """
    look, mirror, zoom = None, False, 1.0
    if rng is not None:
        s = rng if style is None else np.random.default_rng(style)
        look, mirror, zoom = Look(s), s.random() < 0.5, float(np.exp(s.uniform(np.log(0.75), np.log(2.4))))
    crops, views, where = [], [], []
    for f in range(start, start + length):
        ball, conf, valid = match.xy[f].astype(float), 1.0, 1.0
        if rng is not None:
            ball = ball + rng.normal(0, 25 if rng.random() < 0.02 else 1.5, 2)
            conf = rng.uniform(0.4, 1)
        if not match.seen[f] or (rng is not None and rng.random() < 0.03):
            conf = valid = 0.0
        ball = np.clip(ball, 0, [FRAME_W - 1, FRAME_H - 1])
        half = CROP / 2 / zoom
        centre = np.clip(ball, half, [FRAME_W - half, FRAME_H - half]) - (match.at[f] - 96)
        m = np.array([[zoom, 0, CROP / 2 - zoom * centre[0]], [0, zoom, CROP / 2 - zoom * centre[1]]])
        crop = cv2.warpAffine(match.picture(f, 0), m, (CROP, CROP), flags=cv2.INTER_LINEAR if zoom != 1 else cv2.INTER_NEAREST)
        view = match.picture(f, 1)
        if look:
            crop, view = look(crop, rng), look.colour(view)
        if mirror:
            crop, view, ball[0] = crop[:, ::-1], view[:, ::-1], FRAME_W - ball[0]
        crops.append(crop[..., ::-1])
        views.append(view[..., ::-1])
        where.append((ball[0] / FRAME_W, ball[1] / FRAME_H, conf, valid))
    facts = match.facts[start:start + length].copy()
    if mirror:
        facts[:, 0] *= -1
    return dict(crop=np.stack(crops).transpose(0, 3, 1, 2), overview=np.stack(views).transpose(0, 3, 1, 2),
                where=np.array(where, np.float32), facts=facts, seen=match.seen[start:start + length],
                **{k: v[start:start + length] for k, v in match.answers.items()})
