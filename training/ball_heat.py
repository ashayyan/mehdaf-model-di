"""Make a new finder as sure of the ball as the one before it was, so that everything after the finder goes on as it was.

How hot the finder's map is at the ball depends on how it was trained, on the size of its pictures above all. The ball path
and the temporal network have learned from the heat of an earlier finder. If a new one is less sure, places that are right get
lost, although it finds the ball more often. This turns the heat (as logits: times, plus something) in the last layer of the
network. Which place is the likeliest one never changes.

python -m training.finder_exam DATA OUT --locator OLD.onnx --keep KEPT        the same for NEW.onnx, on practice halves
python -m training.ball_heat DATA OUT KEPT OLD.onnx NEW.onnx NEW.pt TURNED.pt
Afterwards: python -m training.train_pitch export TURNED.pt TURNED.onnx
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch

from training import finder_exam
from training.scene import scene
from training.soccertrack import number

TIMES, ADD = (1.0, 1.3, 1.6), (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)


def turned(state, times, add):
    """The weights of the finder with other logits for the ball."""
    state = {k: v.clone() for k, v in state.items()}
    state["ball.1.weight"] *= times
    state["ball.1.bias"] = state["ball.1.bias"] * times + add
    return state


def hotter(balls, times, add):
    """The same for places that were kept: x, y, heat."""
    sure = np.clip(balls[:, 2], 1e-6, 1 - 1e-6)
    return np.c_[balls[:, :2], 1 / (1 + np.exp(-(times * np.log(sure / (1 - sure)) + add)))]


def best(tried, before):
    """The way to turn it that finds the ball most often without being wrong more often than the finder before.

    tried = {way: (share right, share wrong)}. If all are wrong more often: the one that is least.
    """
    fair = {k: v for k, v in tried.items() if v[1] <= before[1]}
    return max(fair, key=lambda k: (fair[k][0], -fair[k][1])) if fair else min(tried, key=lambda k: tried[k][1])


def paths(data, out, store, half, ways):
    """{way: (images with a sure label, right, wrong)} of the ball path, from the answers that finder_exam kept."""
    from onball.locate import decode, smooth_ball
    name = f"{number(half):04d}"
    xy, sure = finder_exam.labels(out, name)
    where, at, looked = scene(data, out, None, number(half)), finder_exam.answers(store), finder_exam.stretches(len(xy))
    off = finder_exam.drift(len(xy), 1.0, np.random.default_rng(0))
    found = [[decode(*at(i))[0]["ball"] for i in row] for row in looked]
    pitch, which, rows = [[finder_exam.Shown(where, i, off[i]) for i in row] for row in looked], looked.ravel(), {}
    for way in ways:
        path = np.concatenate([smooth_ball([{"ball": hotter(b, *way)} for b in f], p) for f, p in zip(found, pitch)])
        near, has = np.linalg.norm(path[:, :2] - xy[which], axis=1) < 10, path[:, 3] > 0
        rows[way] = np.array([sure[which].sum(), (near & has & sure[which]).sum(), (~near & has & sure[which]).sum()])
    return rows


def main():
    ap = argparse.ArgumentParser()
    for name in ("data", "out", "kept", "old", "new", "weights", "into"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--halves", nargs="+", default=["117093_1st", "117093_2nd", "132877_1st", "132877_2nd"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    def share(locator, ways):
        kept = finder_exam.folder(a.kept, locator)
        with ProcessPoolExecutor(a.workers) as pool:
            jobs = [pool.submit(paths, a.data, a.out, kept / f"{number(h):04d}.npz", h, ways) for h in a.halves]
            each = [job.result() for job in jobs]
        total = {way: sum(e[way] for e in each) for way in ways}
        return {way: (t[1] / t[0], t[2] / t[0]) for way, t in total.items()}
    before = share(a.old, [(1.0, 0.0)])[1.0, 0.0]
    tried = share(a.new, list(product(TIMES, ADD)))
    way = best(tried, before)
    for name, (right, wrong) in (("before", before), ("new", tried[1.0, 0.0]), (f"turned {way}", tried[way])):
        print(f"{name}: ball right {right:.3f}, wrong {wrong:.3f}", flush=True)
    torch.save(turned(torch.load(a.weights, map_location="cpu", weights_only=True), *way), a.into)


if __name__ == "__main__":
    main()
