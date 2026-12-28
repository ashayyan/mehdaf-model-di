"""Teach the network of onball/closer.py who is a player, a keeper, a referee or from beside the pitch.

python -m training.train_closer DATA OUT --held CLIP CLIP ... [--epochs 24]

DATA holds a .npz file for each clip: `crops` (N, 96, 64, 3), people cut out by closer.cut() from a picture whose colours are
in the order of OpenCV, and `letters` (N,): A or B for a player of that team, a or b for its keeper, R for a referee, O for
somebody from beside the pitch; others are not used. Clips named after --held only tell how good it is. Writes closer.pt and
closer.onnx to OUT.
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from onball.nets import Closer
from onball.onnx_export import export
from onball.schema import KINDS

LETTERS = {"A": 0, "B": 0, "a": 1, "b": 1, "R": 2, "O": 3}      # places in schema.KINDS
RARE = 0.7                     # kinds are seen as often as their number to the power of 1 - RARE
PEAK, SMOOTH = 4e-3, 0.05
BLURS = (0.2, 1 / 2), (0.15, 1 / 3), (0.07, 0.22)              # shares of the people shown as if they were so much farther off


def read(files):
    crops, kinds = [], []
    for file in files:
        with np.load(file) as z:
            known = np.isin(z["letters"], list(LETTERS))
            crops.append(z["crops"][known])
            kinds += [LETTERS[c] for c in z["letters"][known]]
    return torch.from_numpy(np.concatenate(crops)).permute(0, 3, 1, 2).contiguous(), torch.tensor(kinds)


def vary(x):
    """The same people (N, 3, H, W) in 0..255 from a bit elsewhere, in other light, mirrored and less sharp, in 0..1."""
    n, x = len(x), x.float() / 255
    size, mirror = torch.exp(torch.randn(n) * 0.12), (torch.rand(n) < 0.5).float() * 2 - 1
    lean, right, down = torch.randn(n) * 0.06, torch.randn(n) * 0.08, torch.randn(n) * 0.06
    tall = x.shape[2] / x.shape[3]
    where = torch.stack([torch.stack([size * mirror * lean.cos(), -size * lean.sin() * tall, right], 1),
                         torch.stack([size * mirror * lean.sin() / tall, size * lean.cos(), down], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(where, x.shape, align_corners=False), padding_mode="border", align_corners=False)

    def by(spread, colours=1):
        return torch.exp(torch.randn(n, colours, 1, 1) * spread)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * by(0.25) + mean * by(0.3)
    grey = x.mean(1, keepdim=True)
    x = (grey + (x - grey) * by(0.35)) * by(0.07, 3)
    draw, start = torch.rand(n), 0.0
    for share, times in BLURS:
        far = (draw >= start) & (draw < start + share)
        start += share
        if far.any():
            x[far] = F.interpolate(F.interpolate(x[far], scale_factor=times, mode="area"), x.shape[2:], mode="bilinear",
                                   align_corners=False)
    return (x + torch.randn_like(x) * torch.rand(n, 1, 1, 1) * 0.05).clamp(0, 1)


def check(net, crops, kinds):
    """Of each kind the part that is named right, and of those named so the part that is."""
    net.eval()
    with torch.no_grad():
        said = torch.cat([net(x.float() / 255).argmax(1) for x in crops.split(256)])
    return " ".join(f"{name} {(said[kinds == k] == k).float().mean():.1%}/{(kinds[said == k] == k).float().mean():.1%}"
                    for k, name in enumerate(KINDS))


def learn(crops, kinds, epochs, batch, report):
    net = Closer()
    calm = copy.deepcopy(net)                          # a running mean of the weights: that is what is kept
    often = (1 / torch.bincount(kinds, minlength=len(KINDS)).clamp(1).float() ** RARE)[kinds]
    steps = max(epochs * len(crops) // batch, 1)
    optimiser = torch.optim.AdamW(net.parameters(), weight_decay=0.02)
    pace = torch.optim.lr_scheduler.OneCycleLR(optimiser, PEAK, total_steps=steps, pct_start=0.2)
    for step in range(steps):
        rows = torch.multinomial(often, batch, True)
        loss = F.cross_entropy(net(vary(crops[rows])), kinds[rows], label_smoothing=SMOOTH)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        pace.step()
        keep = min(0.998, step / (step + 20))
        with torch.no_grad():
            for a, b in zip(calm.state_dict().values(), net.state_dict().values()):
                a.copy_(a * keep + b * (1 - keep) if a.is_floating_point() else b)
        if (step + 1) % max(steps // 8, 1) == 0:
            report((step + 1) / steps, calm)
    return calm.eval()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--held", nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    files = sorted(a.data.glob("*.npz"))
    held = [f for f in files if f.stem in a.held]
    if {f.stem for f in held} != set(a.held):
        ap.error(f"not in {a.data}: {', '.join(sorted(set(a.held) - {f.stem for f in held}))}")
    a.out.mkdir(parents=True, exist_ok=True)                           # before the work, not when it is done
    files = [f for f in files if f not in held]
    crops, kinds = read(files)
    test = read(held)
    began = time.time()
    print(f"{len(files)} clips, {len(held)} held out, {len(crops)} people. Of each kind right / of those named so right:", flush=True)
    net = learn(crops, kinds, a.epochs, a.batch,
                lambda done, now: print(f"{done:4.0%} {time.time() - began:5.0f} s  {check(now, *test)}", flush=True))
    torch.save(net.state_dict(), a.out / "closer.pt")
    export(net, a.out / "closer.onnx")


if __name__ == "__main__":
    main()
