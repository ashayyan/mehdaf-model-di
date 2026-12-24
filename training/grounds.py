"""Painted pictures of pitches on many grounds, seen by many cameras: the finder should know a pitch anywhere.

Real matches with a known camera come from one stadium. Here everything around the lines changes: size of the pitch, place
and zoom of the camera, grass, light, track, boards, buildings, people. Only the lines and goals follow the rules.

python -m training.grounds OUT.jpg --seed 0          a sheet of examples with the marked points
python -m training.grounds FOLDER --many 20000       pictures for training.train_pitch, 1000 in a file
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from onball.pitch import ASIDE, DOWN, HALF, LEAN, MIDDLE, UNIT, ZOOM, Camera, _bent, _built, _straight, lines, points
from onball.schema import FRAME_H, FRAME_W
from training.augment import Look

FINE = 2                       # painted this much larger, then made smaller, for soft edges
SHIFT = 4                      # cv2 takes places in 1/16 pixels


def camera(rng):
    """The numbers of a camera beside a pitch, as onball.pitch has them. Most stand on a low stand near the halfway line."""
    long, wide = (rng.normal(105, 2), rng.normal(68, 1.5)) if rng.random() < 0.5 else (rng.uniform(92, 112), rng.uniform(56, 74))
    high = np.exp(rng.uniform(np.log(5), np.log(30)))
    x = rng.normal(0, 5) if rng.random() < 0.7 else rng.uniform(-45, 45)
    y = -wide / 2 - rng.uniform(5, 25) - high * rng.uniform(0, 1.2)
    aim = np.array([rng.uniform(-0.55, 0.55) * long, rng.uniform(-0.4, 0.5) * wide]) - [x, y]
    q = np.zeros(13)
    q[:3] = x / UNIT, y / UNIT, np.log(high / UNIT)
    q[ASIDE], q[DOWN] = np.arctan2(*aim), np.arctan2(high, np.hypot(*aim))
    q[LEAN] = rng.normal(0, 0.04) if rng.random() < 0.6 else rng.uniform(-0.52, 0.52)     # cut out of a wide view it leans
    q[ZOOM] = rng.uniform(np.log(1.1), np.log(4.5))
    q[7:9], q[9], q[10] = rng.normal(0, 0.04, 2), rng.normal(0, 0.025), rng.normal(0, 0.005)
    q[11:] = long, wide
    return q


class Sight:
    """What a camera sees of things that stand up from the ground."""

    def __init__(self, q):
        self.q, self.camera = q, Camera(_built(q[None])[0])
        side, down, c, s = q[ASIDE], q[DOWN], np.cos(q[LEAN]), np.sin(q[LEAN])
        ahead = np.array([np.sin(side) * np.cos(down), np.cos(side) * np.cos(down), -np.sin(down)])
        right = np.array([np.cos(side), -np.sin(side), 0])
        below = np.cross(ahead, right)
        zoom = np.exp(q[ZOOM])
        self.turn = np.stack([zoom * (c * right + s * below) + q[7] * ahead, zoom * (c * below - s * right) + q[8] * ahead, ahead])
        self.stand = np.array([q[0], q[1], np.exp(q[2])]) * UNIT

    def pixels(self, places):
        """Places (..., 3) in metres, the last one up, to pixels (..., 2); NaN behind the camera and far aside."""
        places = np.asarray(places, float)
        p = (places.reshape(-1, 3) - self.stand) @ self.turn.T
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.where(p[:, 2:] > 1, p[:, :2] / p[:, 2:], np.nan)
        u = np.where((np.abs(u) < 4).all(1)[:, None], u, np.nan)
        return _bent(u, self.q[9:11]).reshape(*places.shape[:-1], 2)

    def far(self, place):
        return ((np.asarray(place, float) - self.stand) @ self.turn.T)[..., 2]

    def ground(self):
        """Metres (h, w, 2) of every pixel on the ground, far places too; NaN for the sky."""
        grid = np.stack(np.meshgrid(np.arange(FRAME_W), np.arange(FRAME_H)), -1).reshape(-1, 2)
        p = np.c_[_straight(grid, self.q[9:11]), np.ones(len(grid))] @ self.camera._back.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return (np.where(p[:, 2:] > 1e-6, p[:, :2] / p[:, 2:], np.nan).reshape(FRAME_H, FRAME_W, 2) * UNIT).astype(np.float32)


def colour(rng, hue, sat, val):
    """A random BGR colour within ranges of hue (0-180), saturation and brightness (0-255)."""
    hsv = np.uint8([[[rng.uniform(*hue) % 180, rng.uniform(*sat), rng.uniform(*val)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def cloth(rng):
    return colour(rng, (0, 180), (0, 255), (20, 255)).astype(float)


def fill(img, at, paint):
    """Paint a shape given in pixels of the small picture into the large one."""
    if np.isfinite(at).all():
        at = np.round(((at + 0.5) * FINE - 0.5) * 2 ** SHIFT).astype(np.int64).clip(-2 ** 20, 2 ** 20).astype(np.int32)
        cv2.fillPoly(img, [at.reshape(-1, 1, 2)], tuple(map(float, np.atleast_1d(paint))), cv2.LINE_8, SHIFT)


def cloudy(rng, cells, size):
    """Soft random patches between -1 and 1."""
    return cv2.resize(rng.uniform(-1, 1, (cells, cells)).astype(np.float32), size, interpolation=cv2.INTER_CUBIC)


def turf(rng, metres, size):
    """The ground: grass with its mowing, what lies around it, and the sky as far as nothing stands in front of it."""
    x, y = metres[..., 0], metres[..., 1]
    with np.errstate(invalid="ignore"):
        away = np.maximum(np.abs(x) - size[0] / 2, np.abs(y) - size[1] / 2)
    grass = colour(rng, (28, 95), (30, 200), (45, 165))
    light = np.zeros(x.shape, np.float32)
    kind = rng.random()
    broad, strong = rng.uniform(3.5, 9), rng.uniform(0.03, 0.3)
    x0, y0 = np.nan_to_num(x), np.nan_to_num(y)
    if kind < 0.5:
        across = np.floor((x0 + rng.uniform(0, 9)) / broad) % 2
        along = np.floor((y0 + rng.uniform(0, 9)) / broad) % 2
        light += strong * ((across if kind < 0.3 else along if kind < 0.4 else across != along) - 0.5)
    patches = cloudy(rng, 40, (256, 256)) * rng.uniform(0, 0.25)
    light += cv2.remap(patches, np.float32(x0 + 128).clip(0, 255), np.float32(y0 + 128).clip(0, 255), cv2.INTER_LINEAR)
    img = grass * (1 + light[..., None])
    if rng.random() < 0.3:                                             # the mouth of the goal is worn
        worn = np.exp(-((np.abs(x0) - size[0] / 2 + 4) / 5) ** 2 - (y0 / 6) ** 2)[..., None] * rng.uniform(0.2, 0.8)
        img = img * (1 - worn) + colour(rng, (10, 30), (40, 140), (90, 180)) * worn
    edge = rng.uniform(1, 7)
    for _ in range(rng.integers(1, 4)):                                # track, sand, concrete, more grass
        band = away > edge
        around = colour(rng, *[((0, 180), (90, 190), (80, 200)), ((165, 190), (60, 180), (90, 210)), ((10, 28), (20, 120), (110, 220)),
                               ((0, 180), (0, 25), (60, 200)), ((30, 90), (40, 180), (40, 150))][rng.integers(5)])
        img = np.where(band[..., None], around * (1 + light[..., None] * 0.3), img)
        if rng.random() < 0.4:                                         # lanes of the track
            lane = np.abs((away - edge) % 1.22 - 0.61) < 0.05
            img = np.where((band & lane)[..., None], img * 0.4 + 140, img)
        edge += rng.uniform(1.5, 12)
    sky = np.isnan(x) | (away > 150)
    top, low = (colour(rng, (95, 120), (0, 160), (120, 255)) for _ in range(2)) if rng.random() < 0.6 else \
        (colour(rng, (0, 180), (0, 120), (0, 60)) for _ in range(2))
    part = np.linspace(0, 1, x.shape[0], dtype=np.float32)[:, None, None]
    return np.where(sky[..., None], top * (1 - part) + low * part, img)


def strips(at, along, half, step):
    """Corners (k, 4, 3) of the short pieces a painted line is made of."""
    side = np.stack([-along[:, 1], along[:, 0]], 1) * half
    ahead = along * step * 0.52
    flat = np.stack([at - ahead - side, at + ahead - side, at + ahead + side, at - ahead + side], 1)
    return np.concatenate([flat, np.zeros((*flat.shape[:2], 1))], 2)


def draw_lines(rng, sight, size):
    """Share of paint (h, w) for the lines of the pitch."""
    big = np.zeros((FRAME_H * FINE, FRAME_W * FINE), np.uint8)
    for quad in sight.pixels(strips(*lines(1.0, size), rng.uniform(0.05, 0.075), 1.0)):
        fill(big, quad, 255)
    spot = np.stack([np.cos(np.linspace(0, 6.28, 9)), np.sin(np.linspace(0, 6.28, 9)), np.zeros(9)], 1) * 0.15
    for x in (0, 11 - size[0] / 2, size[0] / 2 - 11):
        fill(big, sight.pixels(spot + [x, 0, 0]), 255)
    return cv2.resize(big, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def draw_others(rng, sight, size):
    """Lines that are not those of the pitch: coaches' areas, a small pitch across, scuffs."""
    big = np.zeros((FRAME_H * FINE, FRAME_W * FINE), np.uint8)
    if rng.random() < 0.5:
        for x in (-1, 1):
            for off in np.arange(4, 24, 2.0):
                a = np.array([[x * off, -size[1] / 2 - 1.2]])
                fill(big, sight.pixels(strips(a, np.array([[1.0, 0]]), 0.05, 1.0))[0], 200)
    if rng.random() < 0.15:                                            # a pitch for children: two on one half each
        small, along = lines(1.0, (size[1] * 0.9, size[0] * 0.45))
        for x in (-1, 1):
            at = small[:, ::-1] + [x * size[0] / 4, 0]
            for quad in sight.pixels(strips(at, along[:, ::-1], 0.04, 1.0)):
                fill(big, quad, 110)
    for _ in range(rng.integers(0, 12)):
        at, turn = rng.uniform(-0.5, 0.5, (1, 2)) * size, rng.uniform(0, 6.28)
        fill(big, sight.pixels(strips(at, np.array([[np.cos(turn), np.sin(turn)]]), 0.1, rng.uniform(0.2, 2)))[0], 150)
    return cv2.resize(big, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def panel(big, sight, a, b, low, high, paint):
    """A wall between two places on the ground."""
    at = sight.pixels(np.array([[*a, low], [*b, low], [*b, high], [*a, high]]))
    fill(big, at, paint)
    return at


def draw_around(rng, big, sight, size):
    """Boards, fences, stands and buildings on the three sides that are in view, the farthest first."""
    long, wide = size[0] / 2, size[1] / 2
    for off in np.sort(rng.uniform(4, 60, rng.integers(1, 5)))[::-1]:
        x, y, kind = long + off, wide + off * rng.uniform(0.4, 1), rng.random()
        high = rng.uniform(1.5, 4) if off < 15 else rng.uniform(3, 18)
        paint = cloth(rng)
        for a, b in (((-x, y), (x, y)), ((-x, -wide), (-x, y)), ((x, -wide), (x, y))):
            a, b = np.array(a), np.array(b)
            if rng.random() < 0.25:
                continue
            many = max(int(np.linalg.norm(b - a) / rng.uniform(4, 14)), 1)
            for k in range(many):
                p, r = a + (b - a) * k / many, a + (b - a) * (k + 1) / many
                each = cloth(rng) if kind < 0.45 else paint * rng.uniform(0.85, 1.1)
                tall = high * (rng.uniform(0.4, 1) if kind < 0.25 else 1)
                at = panel(big, sight, p, r, 0, tall, each)
                if not np.isfinite(at).all():
                    continue
                kind2 = rng.random()
                if kind2 < 0.25:                                       # windows, doors, letters: bright marks with edges
                    for _ in range(3):
                        u, v = np.sort(rng.random(2)), np.sort(rng.random(2)) * tall
                        panel(big, sight, p + (r - p) * u[0], p + (r - p) * u[1], v[0], v[1], cloth(rng))
                elif kind2 < 0.4:                                      # fence posts, white frames
                    white = rng.uniform(150, 255, 1).repeat(3) if rng.random() < 0.6 else cloth(rng)
                    for u in np.linspace(0, 1, rng.integers(2, 6)):
                        c = p + (r - p) * u
                        fill(big, sight.pixels(np.array([[*c, 0], [*c, tall], [*(c + (r - p) * 0.012), tall], [*(c + (r - p) * 0.012), 0]])), white)
    if rng.random() < 0.3:                                             # a mast
        c, t = rng.uniform(-60, 60), wide + rng.uniform(4, 20)
        panel(big, sight, (c, t), (c + rng.uniform(0.2, 0.8), t), 0, 40, cloth(rng))


def draw_goal(rng, big, sight, size, x):
    """Posts and bar of 12 cm, and a net as a veil."""
    way, white = np.sign(x), rng.uniform(190, 255)
    net = big.copy()
    back = x + way * rng.uniform(1.2, 2.2)
    for shape in ([(x, -3.66, 0), (x, -3.66, 2.44), (back, -3.66, 1.5), (back, -3.66, 0)], [(x, 3.66, 0), (x, 3.66, 2.44), (back, 3.66, 1.5), (back, 3.66, 0)],
                  [(back, -3.66, 0), (back, 3.66, 0), (back, 3.66, 1.5), (x, 3.66, 2.44), (x, -3.66, 2.44), (back, -3.66, 1.5)]):
        fill(net, sight.pixels(shape), [white] * 3)
    veil = rng.uniform(0, 0.35)
    cv2.addWeighted(net, veil, big, 1 - veil, 0, big)
    for y in (-3.72, 3.72):
        near = sight.pixels([(x, y - 0.06, 0), (x, y + 0.06, 0), (x, y + 0.06, 2.5), (x, y - 0.06, 2.5)])
        thick = sight.pixels([(x - 0.06, y, 0), (x + 0.06, y, 0), (x + 0.06, y, 2.5), (x - 0.06, y, 2.5)])
        for at in (near, thick):
            fill(big, at, [white] * 3)
    fill(big, sight.pixels([(x, -3.72, 2.44), (x, 3.72, 2.44), (x, 3.72, 2.56), (x, -3.72, 2.56)]), [white] * 3)


def draw_person(rng, big, shade, sight, at, shirt, shorts, sun):
    """Somebody who stands at a place on the ground, with a shadow."""
    foot, head = sight.pixels([(*at, 0), (*at, rng.uniform(1.65, 1.95))])
    if not (np.isfinite(foot).all() and np.isfinite(head).all()):
        return
    tall = foot[1] - head[1]
    if tall < 3 or foot[1] < -20 or head[1] > FRAME_H + 20 or not -40 < foot[0] < FRAME_W + 40:
        return
    if sun is not None:
        fill(shade, sight.pixels([(*(at + d), 0) for d in ([-0.2, 0], [0.2, 0], sun + [0.15, 0], sun - [0.15, 0])]), 255)
    skin, wide = colour(rng, (5, 18), (60, 160), (50, 220)), tall * rng.uniform(0.11, 0.17)
    for low, high, w, c in ((0, 0.28, 0.55, skin if rng.random() < 0.5 else shirt), (0.25, 0.52, 0.8, shorts), (0.48, 0.86, 1.0, shirt)):
        lean = rng.uniform(-0.05, 0.05) * tall
        a, b = foot[1] - low * tall, foot[1] - high * tall
        fill(big, np.array([[foot[0] - w * wide, a], [foot[0] + w * wide, a], [foot[0] + w * wide + lean, b], [foot[0] - w * wide + lean, b]]), c)
    middle = ((np.array([foot[0], foot[1] - 0.93 * tall]) + 0.5) * FINE).astype(int)
    cv2.circle(big, tuple(map(int, middle)), max(int(0.07 * tall * FINE), 1), (skin * rng.choice([0.3, 1.0])).astype(float), -1)


def ground(rng, people=None, clutter=True):
    """A picture (h, w, 3) in BGR, the marked points of the pitch in it (NaN where not in view), and its camera.

    people: how many; by default a random number. clutter False leaves the ground empty, for tests.
    """
    rng, looks, crowd, stuff = (np.random.default_rng(int(s)) for s in rng.integers(1 << 62, size=4))
    sight = Sight(camera(rng))
    size = sight.camera.size
    img = turf(rng, sight.ground(), size)
    paint = (draw_lines(rng, sight, size) * rng.uniform(0.45, 1))[..., None]
    white = np.array([rng.uniform(200, 255)] * 3) * rng.uniform(0.85, 1, 3)
    if clutter:
        others = draw_others(stuff, sight, size)[..., None] * stuff.uniform(0.2, 0.8)
        img = img * (1 - others) + (cloth(stuff) if stuff.random() < 0.3 else white) * others
    img = img * (1 - paint) + white * paint
    big = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), None, fx=FINE, fy=FINE, interpolation=cv2.INTER_LINEAR)
    shade = np.zeros(big.shape[:2], np.uint8)
    if clutter:
        if stuff.random() < 0.3:                                       # the stand throws its shadow
            edge = stuff.uniform(-30, 30, 2)
            fill(shade, sight.pixels([(-80, -34, 0), (80, -34, 0), (80, edge[0], 0), (-80, edge[1], 0)]), 255)
        draw_around(stuff, big, sight, size)
        for x in (-size[0] / 2, size[0] / 2):
            if stuff.random() < 0.95:
                draw_goal(stuff, big, sight, size, x)
        if stuff.random() < 0.15:                                      # another goal beside the pitch
            draw_goal(stuff, big, sight, size, stuff.choice([-1, 1]) * (size[0] / 2 + stuff.uniform(3, 12)))
    many = crowd.integers(8, 34) if people is None else people
    kits, sun = [(cloth(crowd), cloth(crowd)) for _ in range(3)], crowd.uniform(-5, 5, 2) if crowd.random() < 0.6 else None
    middle = crowd.uniform(-0.45, 0.45, 2) * size
    spots = np.where(crowd.random((many, 1)) < 0.5, middle + crowd.normal(0, 9, (many, 2)), crowd.uniform(-0.56, 0.56, (many, 2)) * size)
    bodies = big.copy()
    for at in spots[np.argsort(-sight.far(np.c_[spots, np.zeros(many)]))]:
        draw_person(crowd, bodies, shade, sight, at, *kits[crowd.integers(3)], sun)
    dark = 1 - cv2.resize(shade, None, fx=1 / FINE, fy=1 / FINE, interpolation=cv2.INTER_AREA)[..., None] / 255 * looks.uniform(0.25, 0.6)
    img = cv2.resize(bodies, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA) * dark
    img *= 1 + cloudy(looks, 4, (FRAME_W, FRAME_H))[..., None] * looks.uniform(0, 0.3)
    img += looks.standard_normal(img.shape, np.float32) * looks.uniform(0, 6)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if clutter and stuff.random() < 0.6:                               # score, clock, sign of the channel
        for x, y in ((stuff.integers(10, 60), stuff.integers(8, 40)), (stuff.integers(480, 560), stuff.integers(8, 40))):
            w = int(stuff.integers(30, 170))
            cv2.rectangle(img, (int(x), int(y)), (int(x) + w, int(y) + int(stuff.integers(10, 30))), cloth(stuff), -1)
            cv2.putText(img, "".join(map(chr, stuff.integers(48, 90, 6))), (int(x) + 3, int(y) + 12), 0, 0.4, cloth(stuff), 1, cv2.LINE_AA)
    at = sight.camera.to_image(points(size))
    inside = (at >= 0).all(1) & (at < [FRAME_W - 0.5, FRAME_H - 0.5]).all(1)
    return Look(looks)(img, looks), np.where(inside[:, None], at, np.nan), sight.camera


def store(folder, first, many):
    """Write pictures of the seeds from `first` on: jpegs one after the other, where each ends, and their points."""
    cv2.setNumThreads(1)
    made = [ground(np.random.default_rng(seed)) for seed in range(first, first + many)]
    blobs = [cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for img, *_ in made]
    np.savez(folder / f"{first:06d}.tmp.npz", blob=np.frombuffer(b"".join(blobs), np.uint8), ends=np.cumsum([len(b) for b in blobs]),
             at=np.float32([at for _, at, _ in made]))
    (folder / f"{first:06d}.tmp.npz").replace(folder / f"{first:06d}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--many", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.many:
        a.out.mkdir(parents=True, exist_ok=True)
        todo = [k for k in range(a.seed, a.seed + a.many, 1000) if not (a.out / f"{k:06d}.npz").exists()]
        with ProcessPoolExecutor(a.workers) as pool:
            for k, _ in zip(todo, pool.map(store, [a.out] * len(todo), todo, [1000] * len(todo))):
                print(k, flush=True)
        return
    shown = []
    for seed in range(a.seed, a.seed + 12):
        img, at, _ = ground(np.random.default_rng(seed))
        for x, y in at[np.isfinite(at[:, 0])]:
            cv2.circle(img, (int(round(x)), int(round(y))), 4, (255, 0, 255), 1)
        shown.append(img)
    cv2.imwrite(str(a.out), np.vstack([np.hstack(shown[k:k + 3]) for k in range(0, 12, 3)]))


if __name__ == "__main__":
    main()
