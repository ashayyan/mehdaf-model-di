"""Put the size of the finder's boxes right after training.

A small network is careful: it makes people far away too large and those near the camera too small, and then their feet are
not where the box ends. How much is the same on grounds that it never saw. This learns that from pictures with boxes by the
teacher, and puts it into the last layer, so that the engine has nothing more to do.

python -m training.box_sizes IN.pt OUT.pt PREPARED --matches 1212 1213
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, minimize

from onball.engine import resized
from onball.locate import decode
from onball.schema import FRAME_W
from training.train_locator import Pictures
from training.train_pitch import finder

UNIT = 8.0               # the network gives sizes as UNIT * softplus(output)
SAME = 0.25              # overlap from which a box that was found and one of the teacher show the same person
EDGE = 3                 # people so many pixels from the border may be cut off
NEAR = 0.05              # errors much smaller than this part of the size count like squares, larger ones as they are


def overlap(a, b):
    """(len(a), len(b)): intersection over union."""
    both = np.clip(np.minimum(a[:, None, 2:4], b[None, :, 2:4]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None).prod(2)
    size = [(x[:, 2:4] - x[:, :2]).prod(1) for x in (a, b)]
    return both / (size[0][:, None] + size[1] - both)


def pairs(net, pictures, names):
    """(k, 2, 2): width and height of every person as found and as the teacher has it."""
    out = [np.zeros((0, 2, 2))]
    for name in names:
        for raw, _, boxes, marked, _ in pictures.load(pictures.folder / f"{name:04d}.npz"):
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
            high, wide = img.shape[:2]
            real = boxes[np.isfinite(boxes).all(1)]
            real = real[(real[:, :2] > EDGE).all(1) & (real[:, 2] < wide - EDGE - 1) & (real[:, 3] < high - EDGE - 1)]
            img = resized(img, net.size)                           # decode() gives the usual pixels again
            with torch.no_grad():
                said = [o.numpy() for o in net(torch.from_numpy(img[..., ::-1].transpose(2, 0, 1)[None].copy()).float() / 255)[:3]]
            found = decode(*said)[0]["players"]
            if marked[1] and len(real) and len(found):
                share = overlap(found, real)
                i, j = linear_sum_assignment(-share)
                same = share[i, j] > SAME
                out.append(np.stack([x[:, 2:4] - x[:, :2] for x in (found[i[same]], real[j[same]])], 2))
    return np.concatenate(out)


def line(found, real):
    """What to add to the output of the last layer, and by what to multiply it first, so that found sizes become real ones."""
    was = np.log(np.expm1(np.maximum(found / UNIT, 0.02)))

    def off(x):
        return np.sqrt(np.log(UNIT * np.logaddexp(0, x[0] + x[1] * was) / real) ** 2 + NEAR ** 2).mean()
    return minimize(off, (0.0, 1.0), method="Nelder-Mead").x


def correct(state, sizes):
    """The weights of the finder with another last layer. sizes: what pairs() gave."""
    state = {k: v.clone() for k, v in state.items()}
    weight, bias = state["player.1.weight"], state["player.1.bias"]
    larger = int(state["frame"][0]) / FRAME_W if "frame" in state else 1       # the layer works in the pixels of the network
    for row, k in ((3, 0), (4, 1)):
        add, times = line(*sizes[:, k].T * larger)
        weight[row] *= times
        bias[row] = bias[row] * times + add
    return state


def main():
    ap = argparse.ArgumentParser()
    for name in ("weights", "out", "prepared"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--matches", type=int, nargs="+", required=True)
    a = ap.parse_args()
    state = torch.load(a.weights, weights_only=True)
    pictures = Pictures(a.prepared, False)
    for turn in ("before", "after"):
        sizes = pairs(finder(state).eval(), pictures, a.matches)
        ratio = [np.median((sizes[:, 1, 0] / sizes[:, 1, 1])[near]) for near in (sizes[:, 1, 1] < 18, sizes[:, 1, 1] > 32)]
        print(f"{turn}: {len(sizes)} people, height as found / real: far away {ratio[0]:.2f}, near {ratio[1]:.2f}", flush=True)
        if turn == "before":
            state = correct(state, sizes)
    torch.save(state, a.out)


if __name__ == "__main__":
    main()
