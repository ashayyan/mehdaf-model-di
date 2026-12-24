"""Train the whole finder, its answer about the pitch included: the eyes learn to see faint lines too, not only the head.

python -m training.train_both PREPARED OUT.pt --finder FINDER.pt --head HEAD.pt --grounds PAINTED --data ST2 --sim SIM --minutes 120

PREPARED are the pictures of training.train_locator, PAINTED those of training.grounds, ST2 and SIM as for training.train_pitch.
Afterwards: python -m training.train_pitch export OUT.pt OUT.onnx
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from onball.nets import PitchFinder
from training import train_locator, train_pitch
from training.train_locator import Pictures, mine

PAINTED = 0.5                                      # share of painted pictures among those that teach the pitch
KNOWN = 0.5                                        # share of the grounds of --known, if any, among the others
WEIGHT = 0.5                                       # of the pitch next to ball, players and boxes


class Pitches(IterableDataset):
    """Endless pictures (3, 360, 640) with the pixels of the marked points: painted ones, and real or simulated ones varied.

    known: more real ones, as from train_pitch.kept(), few but from other grounds.
    """

    def __init__(self, grounds, jobs, seed=0, known=()):
        self.grounds, self.jobs, self.seed, self.known = grounds, jobs, seed, known or ()

    def __iter__(self):
        info = get_worker_info()
        cv2.setNumThreads(1)
        rng = np.random.default_rng((self.seed, info.id if info else 0))
        painted = train_pitch.Grounds(self.grounds, None)
        while True:
            if not self.jobs or rng.random() < PAINTED:
                img, at = painted.one(rng)
            else:
                jobs = self.known if self.known and rng.random() < KNOWN else self.jobs
                raw, at = jobs[rng.integers(len(jobs))]
                img, at = train_pitch.vary(cv2.imdecode(raw, 1), at, rng)
            yield img[..., ::-1].transpose(2, 0, 1).copy(), np.float32(at)


class Through:
    """Pictures for train_pitch.check(), seen through the finder as it is now."""

    def __init__(self, net, jobs):
        self.net, self.jobs = net, jobs

    @torch.no_grad()
    def batch(self, which):
        images = [cv2.imdecode(self.jobs[k][0], 1)[..., ::-1].transpose(2, 0, 1) for k in which]
        return layers(self.net, torch.from_numpy(np.stack(images))), torch.from_numpy(np.float32([self.jobs[k][1] for k in which]))


def layers(net, images):
    return list(net.body(net.norm(images.float() / 255))[2:])


def loss_fn(net, batch, pitches):
    """Ball, players, boxes, pitch. Few whole pictures say little about averages: for them those of all others count."""
    parts = train_locator.loss_fn(_Three(net), batch)
    net.body.eval()
    images, at = pitches
    wrong = train_pitch.loss(net.pitch.raw(*layers(net, images)), at)
    net.body.train()
    return *parts, wrong


class _Three:
    """The finder without its answer about the pitch."""

    def __init__(self, net):
        self.net = net

    def raw(self, image):
        return self.net._read(self.net.body(self.net.norm(image)))

    def __call__(self, image):
        return self.net(image)[:3]

    def __getattr__(self, name):
        return getattr(self.net, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prepared", type=Path)
    ap.add_argument("out", type=Path)
    for name in ("finder", "head", "grounds", "data", "sim"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--known", type=Path, help="folder of train_pitch.keep(): pictures of more grounds with a known camera")
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pitches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    net = PitchFinder().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(a.finder, weights_only=True), strict=False)
    net.pitch.load_state_dict(torch.load(a.head, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-3)
    learn, held = ([p for n in names for p in train_pitch.shown_with_points(a.data, a.sim, n)[::every]]
                   for names, every in ((train_pitch.REAL + train_pitch.SIM, 1), (train_pitch.CHECK, 8)))
    hard, rng = a.out.with_suffix(".hard.npy"), np.random.default_rng(1)
    people = Pictures(a.prepared, True, 1, hard)
    rows = mine(net, people, rng, 400)
    np.save(hard, rows)
    pitches = iter(DataLoader(Pitches(a.grounds, learn, 1, a.known and train_pitch.kept(a.known)), a.pitches, num_workers=1))
    watch = DataLoader(Pictures(a.prepared, False), 8)
    begin, seen = time.time(), np.zeros(4)
    for step, batch in enumerate(DataLoader(people, a.batch, num_workers=1), 1):
        done = (time.time() - begin) / (a.minutes * 60)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, step / 100) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(done, 1))))
        parts = loss_fn(net, batch, next(pitches))
        opt.zero_grad()
        (sum(parts[:3]) + WEIGHT * parts[3]).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        seen += [float(x.detach()) for x in parts]
        if step % 50 == 0:
            print(f"{done:5.1%} step {step} ball, player, box, pitch", *(seen / 50).round(3), flush=True)
            seen[:] = 0
            rows = (rows + mine(net, people, rng, 32))[-3000:]
            np.save(hard.with_suffix(".tmp.npy"), rows)
            hard.with_suffix(".tmp.npy").replace(hard)
        if done >= 1 or step % 500 == 0:
            print("check", {k: round(float(v), 3) for k, v in train_locator.check(_Three(net), watch).items()}, flush=True)
            net.eval()
            print("check", {k: round(float(v), 3) for k, v in
                            train_pitch.check(net.pitch, Through(net, held), np.arange(len(held))).items()}, flush=True)
            net.train()
            torch.save(net.state_dict(), a.out)
        if done >= 1:
            return


if __name__ == "__main__":
    main()
