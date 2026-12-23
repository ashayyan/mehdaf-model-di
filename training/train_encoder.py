"""Teach the encoder what is happening at the ball, together with a small network over 12 images in a row.

python -m training.train_encoder PREPARED OUT.pt --minutes 90 --weights backbone.pt
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from onball.nets import Encoder, _Block
from onball.schema import ACTIONS
from training.clips import load_clip, matches

LENGTH = 12


class Context(nn.Module):
    """Only used while training: reads the clip and answers for each image."""

    def __init__(self, dim, width=128):
        super().__init__()
        self.enter = nn.Linear(dim + 4, width)
        self.blocks = nn.Sequential(_Block(width, 1, 0.1), _Block(width, 2, 0.1), _Block(width, 1, 0.1))
        self.head = nn.Linear(width, len(ACTIONS) + 1 + 10)
        self.single = nn.Linear(dim, 10)

    def forward(self, features, where):
        out = self.head(self.blocks(self.enter(torch.cat([features, where], -1))))
        return out[..., :9], out[..., 9:], self.single(features)


class Clips(IterableDataset):
    def __init__(self, folder, train, seed):
        self.folder, self.train, self.seed = Path(folder), train, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        cv2.setNumThreads(1)
        rng = np.random.default_rng(self.seed + (info.id if info else 0))
        if not self.train:
            for m in matches(self.folder, False):
                for start in range(0, m.n - LENGTH, 60):
                    yield load_clip(m, start, LENGTH, None)
            return
        while True:
            pool = matches(self.folder, True)      # matches keep arriving while training runs
            spots = {a: [(m, f) for m in pool for f in np.flatnonzero(m.answers["action"] == a)] for a in range(1, 9)}
            kinds = [a for a, s in spots.items() if s]
            for _ in range(3000):
                if rng.random() < 0.7:
                    s = spots[int(rng.choice(kinds))]
                    m, f = s[rng.integers(len(s))]
                    start = f - int(rng.integers(1, LENGTH - 1))
                else:
                    m = pool[rng.integers(len(pool))]
                    start = int(rng.integers(0, m.n - LENGTH))
                yield load_clip(m, int(np.clip(start, 0, m.n - LENGTH)), LENGTH, rng)


def loss_fn(net, head, batch, weight):
    n, t = batch["crop"].shape[:2]
    feats = net(batch["crop"].flatten(0, 1).float() / 255, batch["overview"].flatten(0, 1).float() / 255).view(n, t, -1)
    action, facts, single = head(feats, batch["where"])
    known = batch["facts"].isfinite().all(-1)
    want, seen = batch["facts"].nan_to_num(), batch["seen"] & known
    a = F.cross_entropy(action.flatten(0, 1), batch["action"].flatten().long(), weight=weight, label_smoothing=0.02,
                        ignore_index=-1)

    def fact_loss(got):
        pos = F.smooth_l1_loss(got[..., :5] * 5, want[..., :5] * 5, reduction="none").mean(-1)
        colour = F.smooth_l1_loss(got[..., 5:8] * 3, want[..., 5:8] * 3, reduction="none").mean(-1) * want[..., 9]
        flags = F.binary_cross_entropy_with_logits(got[..., 8:], want[..., 8:], reduction="none").mean(-1)
        return ((pos + colour + flags) * seen).sum() / seen.sum().clamp(min=1)

    return a, fact_loss(facts), fact_loss(single), action


def mean_parts(parts, known):
    """Mean of (action, facts, single) losses. The last two count by how many images had known facts."""
    parts, known = np.array(parts), np.array(known)
    return np.r_[parts[:, 0].mean(), (parts[:, 1:] * known[:, None]).sum(0) / max(known.sum(), 1)]


@torch.no_grad()
def check(net, head, loader, weight):
    net.eval(), head.eval()
    parts, known, n, tp, fp = [], [], np.zeros(9), np.zeros(9), np.zeros(9)
    for batch in loader:
        a, f, s, action = loss_fn(net, head, batch, weight)
        parts.append([float(a), float(f), float(s)])
        known.append(int((batch["facts"].isfinite().all(-1) & batch["seen"]).sum()))
        got, want = action.argmax(-1).flatten().numpy(), batch["action"].flatten().numpy()
        for k in range(9):
            n[k] += (want == k).sum()
            tp[k] += ((want == k) & (got == k)).sum()
            fp[k] += ((want != k) & (want >= 0) & (got == k)).sum()
    net.train(), head.train()
    f1 = 2 * tp / np.maximum(2 * tp + fp + (n - tp), 1)
    names = ["none", *ACTIONS]
    return " ".join(f"{v:.3f}" for v in mean_parts(parts, known)) + " | per-image F1 " + \
        " ".join(f"{names[k]} {f1[k]:.2f}/{int(n[k])}" for k in range(9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prepared")
    ap.add_argument("out", type=Path)
    ap.add_argument("--weights")
    ap.add_argument("--start", type=Path, help="continue from this checkpoint")
    ap.add_argument("--minutes", type=float, default=90)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    torch.manual_seed(0)
    net = Encoder(weights=a.weights)
    head = Context(net.dim)
    if a.start:
        state = torch.load(a.start, weights_only=True)
        net.load_state_dict(state["net"]), head.load_state_dict(state["head"])
    params = [*net.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, a.lr, weight_decay=1e-2)
    weight = torch.tensor([0.3] + [1.0] * 8)
    data = DataLoader(Clips(a.prepared, True, int(time.time())), a.batch, num_workers=a.workers)
    held = DataLoader(Clips(a.prepared, False, 0), 4)
    begin = last = time.time()
    checked, step, seen = begin, 0, np.zeros(3)
    for batch in data:
        done = (time.time() - begin) / (a.minutes * 60)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / 50) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(done, 1))))
        action, facts, single, _ = loss_fn(net, head, batch, weight)
        opt.zero_grad()
        (action + facts + 0.5 * single).backward()
        torch.nn.utils.clip_grad_norm_(params, 2)
        opt.step()
        step += 1
        seen += [float(action.detach()), float(facts.detach()), float(single.detach())]
        if step % 50 == 0:
            print(f"{done:5.0%} step {step} action {seen[0] / 50:.3f} facts {seen[1] / 50:.3f} single {seen[2] / 50:.3f} "
                  f"{50 * a.batch * LENGTH / (time.time() - last):.1f} img/s", flush=True)
            torch.save(dict(net=net.state_dict(), head=head.state_dict()), a.out)
            seen[:], last = 0, time.time()
        if done >= 1 or time.time() - checked > 900:
            print("check", check(net, head, held, weight), flush=True)
            torch.save(dict(net=net.state_dict(), head=head.state_dict()), a.out)
            checked = last = time.time()
        if done >= 1:
            return


if __name__ == "__main__":
    main()
