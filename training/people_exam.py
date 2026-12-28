"""How well the engine knows the people in real matches: right team, right role.

python -m training.people_exam DATA OUT LOCATOR.onnx WORK --numbers 850 851 852 853 [--whole]

--whole runs the engine over whole halves without a break, with the pitch as it finds it. That is what a user gets, and what
counts; it takes ten minutes or more for a half. The rest is about the quick exam.

DATA and OUT are the folders of training/soccertrack.py. The finder and the tracker run over WINDOWS pieces of ten seconds
of each half, and every box is compared with the published players (training/scene.py). Referees, coaches and substitutes
are not published: somebody on the pitch far from all 22 players is taken for a referee, and beyond the lines for an
outsider. What the finder saw is kept in WORK, so that the next run is quick.
"""
import argparse
import hashlib
from collections import Counter
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from onball import closer, engine, locate, pitch, teams, tracks
from onball.locate import decode
from onball.people import people
from onball.runtime import load
from onball.schema import FPS, FRAME_H
from onball.video import VideoReader
from training.scene import scene

WINDOWS, LONG = 20, round(10 * FPS)      # pieces of a half, and images in each
LOOK = 10                                # of a whole half one image in so many is compared with the truth
NEAR, ALONE = 2.5, 4.5                   # metres: a box this near to a player is his, one this far from all is not a player
SAFE = 1.5                               # metres by which players of the other team must be farther off than the own one
EDGE = 0.5                               # metres: linesmen walk on the line
BENCH = 7.0                              # people who sit behind the far line get boxes that reach down this far into the pitch
FAINT, POST = 0.55, 0.65                 # the finder is less sure than this of most things that are no players; goalposts
OFF = 1.0                                # metres: error of the stand-in camera, along and across
KINDS = "player", "keeper", "referee", "outside", "thing"
SEEN = "ids", "boxes", "looks", "kinds", "closer"  # what the engine keeps of each image


def pieces(n):
    """Numbers of the images that are looked at in a half of n images: (WINDOWS, LONG)."""
    starts = np.linspace(0.02 * n, 0.98 * n - LONG, WINDOWS).astype(int)
    return starts[:, None] + np.arange(LONG)


def pictures(video, which):
    """RGB images; `which` holds rows of numbers that follow each other."""
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    for row in which:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row[0]))
        for _ in row:
            yield cap.read()[1][..., ::-1]


def look(video, which, locator, store):
    """Boxes of the finder in these images, a list of (K, 5), and what it sees them as, (K, 4) or None. Kept in the file `store`."""
    if not store.exists():
        net, found, kinds = load(locator, "cpu", threads=1), [], []
        for image in pictures(video, which):
            image = engine.resized(image, net.picture)
            said = decode(*net({"image": image.transpose(2, 0, 1)[None].astype(np.float32) / 255}))[0]
            found.append(said["players"])
            kinds += [said["kinds"]] if "kinds" in said else []
        store.parent.mkdir(parents=True, exist_ok=True)
        np.savez(store, boxes=np.concatenate(found), count=[len(f) for f in found], **({"kinds": np.concatenate(kinds)} if kinds else {}))
    with np.load(store) as z:
        cuts = np.cumsum(z["count"])[:-1]
        return np.split(z["boxes"], cuts), np.split(z["kinds"], cuts) if "kinds" in z else [None] * (len(cuts) + 1)


def _things(feet, size, sure):
    """Whether each box is likely one of those that the finder puts on goals and round lines."""
    x, y = np.abs(feet).T
    long = size[0] / 2
    circle, arc = np.hypot(x, y) - 9.15, np.hypot(x - long + 11, y) - 9.15
    round_ = (np.abs(circle) < 1.5) | (np.abs(arc) < 1.5) & (x < long - 15)
    return (np.abs(x - long) < 3) & (y < 6.5) & (sure < POST) | round_ & (sure < FAINT)


def truth(scene, i, boxes):
    """Who is in each box of image i: (kind, team). Kinds: player, keeper, referee, outside, thing, or "" if not clear."""
    kind, team = np.full(len(boxes), "", "U8"), np.full(len(boxes), -1)
    people, _, teams, keeper, _ = scene.standing(i)
    if not len(boxes) or not len(people):
        return kind, team
    feet = np.nan_to_num(scene.metres(i, np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]), nan=1e3)
    shift = np.zeros(2)                  # at times all published places lie a few metres off, the same way for all
    for reach in (2 * NEAR, 2 * NEAR, NEAR, NEAR):
        away = np.linalg.norm(feet[:, None] - people - shift, axis=2)
        pairs = [(b, p) for b, p in zip(*linear_sum_assignment(np.minimum(away, reach))) if away[b, p] < reach]
        if len(pairs) > 3:
            shift = np.median([feet[b] - people[p] for b, p in pairs], 0)
    away = np.linalg.norm(feet[:, None] - people - shift, axis=2)
    for b, p in pairs:
        others = away[b][teams != teams[p]]
        if away[b, p] < NEAR and others.min(initial=99) > away[b, p] + SAFE:
            kind[b], team[b] = "keeper" if keeper[p] else "player", teams[p]
    alone = away.min(1) > ALONE
    long, wide = np.array(scene.size) / 2
    beyond = (np.abs(feet[:, 0]) > long - EDGE) | (feet[:, 1] < EDGE - wide) | (feet[:, 1] > wide - EDGE)
    bench = feet[:, 1] > wide - BENCH
    faint = boxes[:, 4] < FAINT
    kind[alone] = np.select([_things(feet, scene.size, boxes[:, 4]), bench & (faint | beyond), bench, beyond, ~faint],
                            ["thing", "outside", "", "outside", "referee"], "")[alone]
    kind[boxes[:, 3] > FRAME_H - 4] = ""       # the feet are below the picture
    return kind, team


def follow(video, which, boxes, work):
    """What the tracker makes of the boxes: (ids, boxes, looks, shirt colours) of each image. Kept while the code is the same."""
    code = hashlib.sha1(b"".join(Path(m.__file__).read_bytes() for m in (teams, tracks))).hexdigest()[:10]
    store = work / f"tracks_{video.stem[-4:]}_{code}.npz"
    if not store.exists():
        tracker, ids, looks, colours = tracks.Tracker(), [], [], []
        for t, (image, b) in enumerate(zip(pictures(video, which), boxes)):
            if t % LONG == 0:
                tracker.reset()
            ids.append(tracker.update(b, image))
            looks.append(tracker.looks.astype(np.float32))
            colours.append(tracker.colours.astype(np.float32))
        np.savez(store, ids=np.concatenate(ids), looks=np.concatenate(looks), colours=np.concatenate(colours))
    cuts = np.cumsum([len(b) for b in boxes])[:-1]
    with np.load(store) as z:
        return list(zip(np.split(z["ids"], cuts), boxes, np.split(z["looks"], cuts), np.split(z["colours"], cuts)))


def truths(scene, which, boxes, store):
    """truth() of all images, and the places in metres that belong to the boxes. Kept in the file `store`."""
    if not store.exists():
        kind, team = (np.concatenate(x) for x in zip(*(truth(scene, i, b) for i, b in zip(which.ravel(), boxes))))
        places = [scene.metres(i, np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]) if len(b) else np.zeros((0, 2))
                  for i, b in zip(which.ravel(), boxes)]
        np.savez(store, kind=kind.astype("U8"), team=team, places=np.concatenate(places))
    cuts = np.cumsum([len(b) for b in boxes])[:-1]
    with np.load(store) as z:
        return list(zip(np.split(z["kind"], cuts), np.split(z["team"], cuts))), np.split(z["places"], cuts)


def colours_only(seen):
    """The engine of version 1: everybody is a player, and the shirt alone tells the team."""
    model = teams.TeamModel().fit(np.concatenate([c for *_, c in seen[::5]]))
    out = []
    for ids, _, _, colours in seen:
        said = [model.predict(c) for c in colours]
        out.append((np.full(len(ids), "player"), np.array([{"A": 0, "B": 1}.get(t, -1) for t, _ in said], int),
                    np.array([p for _, p in said], float)))
    return out


class Camera:
    """The true camera of one image with an error of about a metre: a stand-in for the pitch that the engine finds.

    It knows the places of the boxes of its image alone."""
    sure = 1.0

    def __init__(self, places, size):
        self.places, self.size = places, size

    def to_metres(self, xy):
        assert len(xy) == len(self.places)
        return self.places


def whole(video, locator, store):
    """The engine's own way through a whole half: (ids, boxes, looks, kinds and closer look if seen) and the camera or None of each
    image. The closer look is that from the folder of the locator, or that of the app."""
    if not store.exists():
        net = load(locator, "cpu", threads=1)
        look = engine.closer_file(Path(locator).parent)
        look = closer.CloserLook(load(look, "cpu", threads=1)) if look else None
        scan = engine._Scan(net, lambda x: [np.zeros((len(x["crop"]), 1))], 1, engine.look_around(video, net), look)
        with VideoReader(video) as v:
            more = {"closer": (closer.LOOK_EVERY, closer.size_for)} if look else {}
            frames = v.frames(size=net.picture, **more)
            while images := [each for _, *each in islice(frames, engine.BATCH)]:
                scan.add(*map(list, zip(*images)))
        scan._follow(scan.pitch.finish() if scan.pitch else [])
        seen = {name: np.concatenate(each) for name, each in zip(SEEN, zip(*scan.boxes))}
        found = np.array([np.full(13, np.nan) if c is None else [*c.x, c.sure] for c in scan.cameras])
        store.parent.mkdir(parents=True, exist_ok=True)
        np.savez(store, **seen, count=[len(b[0]) for b in scan.boxes], cameras=found)
    with np.load(store) as z:
        cuts = np.cumsum(z["count"])[:-1]
        return list(zip(*(np.split(z[k], cuts) for k in SEEN if k in z))), \
            [None if np.isnan(c[0]) else pitch.Camera(c[:12], c[12]) for c in z["cameras"]]


def cameras(places, size, seed=0):
    """A camera for each image. The error drifts: it is another one in every piece, and changes slowly in it."""
    rng = np.random.default_rng(seed)
    ends = rng.normal(0, OFF, (len(places) // LONG, 2, 2))
    part = np.linspace(0, 1, LONG)[:, None]
    off = ends[:, :1] * np.cos(part * np.pi / 2) + ends[:, 1:] * np.sin(part * np.pi / 2)
    return [Camera(p + o, size) for p, o in zip(places, off.reshape(-1, 2))]


def count(true, said):
    """How often each kind of person got each answer: {kind: Counter}. The letters go to the teams they fit best."""
    kind, team = (np.concatenate(x) for x in zip(*true))
    role, letter = (np.concatenate(x) for x in list(zip(*said))[:2])
    known = (kind == "player") & (letter >= 0)
    if (letter == team)[known].mean() < 0.5:
        letter = np.where(letter >= 0, 1 - letter, -1)
    out = {}
    for k in KINDS:
        c = out[k] = Counter(n=int((kind == k).sum()))
        for r, l, t in zip(role[kind == k], letter[kind == k], team[kind == k]):
            c["role"] += r == k or (k, r) in (("thing", "nobody"), ("outside", "referee"))      # truth() knows no linesmen
            c["called referee"] += r == "referee"
            c["right"] += t >= 0 and l == t
            c["wrong"] += t >= 0 and l == 1 - t
            c["other"] += r not in ("player", "keeper", "")
            c["in a team"] += l >= 0
    return out


def table(rows):
    """Lines of text for {name: count()}, with all halves together at the end."""
    rows = dict(rows, all={k: sum((r[k] for r in rows.values()), Counter()) for k in KINDS})
    share = lambda c, what: f"{100 * c[what] / max(c['n'], 1):5.1f}"
    lines = ["half  | players: n, right team, wrong, taken for somebody else | keepers: n, right role, right team, wrong | "
             "referee: n, in a team, right role | outside: the same, called referee | things: n, in a team, right role"]
    for name, r in rows.items():
        p, k = r["player"], r["keeper"]
        lines.append(f"{name:5} | {p['n']:6} {share(p, 'right')} {share(p, 'wrong')} {share(p, 'other')} | "
                     f"{k['n']:5} {share(k, 'role')} {share(k, 'right')} {share(k, 'wrong')} | "
                     + " | ".join(f"{r[w]['n']:5} {share(r[w], 'in a team')} {share(r[w], 'role')}"
                                  + f" {share(r[w], 'called referee')}" * (w == "outside") for w in KINDS[2:]))
    return "\n".join(lines)


def exam_whole(scene, video, locator, work):
    """What people() says in one image of LOOK of a whole half: (truth, answers)."""
    code = hashlib.sha1(b"".join(Path(m.__file__).read_bytes() for m in (closer, engine, locate, pitch, teams, tracks)))
    for net in filter(None, (Path(locator), engine.closer_file(Path(locator).parent))):
        code.update(net.read_bytes())
    seen, found = whole(video, locator, work / f"whole_{video.stem[-4:]}_{code.hexdigest()[:10]}.npz")
    some = range(0, min(len(seen), len(scene.window)), LOOK)
    said = people(seen, found)
    return [truth(scene, i, seen[i][1]) for i in some], [said[i] for i in some]


def main():
    ap = argparse.ArgumentParser()
    for name in ("data", "out", "locator", "work"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--pitch", choices=("true", "none"), default="true")
    ap.add_argument("--shirts", action="store_true", help="shirt colours alone, as the engine of version 1 did")
    ap.add_argument("--numbers", nargs="+", type=int, default=[850, 851, 852, 853])
    ap.add_argument("--whole", action="store_true", help="whole halves without a break, as the app does it")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    rows, code = {}, hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:10]
    own = a.work / hashlib.sha1(a.locator.read_bytes()).hexdigest()[:10]       # what one finder saw is nothing to another
    for n in a.numbers:
        s, video = scene(a.data, a.out, None, n), a.out / f"rendered/match_{n:04d}.mp4"
        if a.whole:
            rows[f"{n:04d}"] = count(*exam_whole(s, video, a.locator, a.work))
            continue
        which = pieces(len(s.window))
        boxes, kinds = look(video, which, a.locator, own / f"boxes_{n:04d}.npz")
        seen = follow(video, which, boxes, own)
        true, places = truths(s, which, boxes, own / f"truth_{n:04d}_{code}.npz")
        if a.shirts:
            said = colours_only(seen)
        else:
            said = people([(*one[:3], *([] if k is None else [k])) for one, k in zip(seen, kinds)],
                          cameras(places, s.size) if a.pitch == "true" else None)
        rows[f"{n:04d}"] = count(true, said)
    print(table(rows))


if __name__ == "__main__":
    main()
