"""Fit the temporal network. Needs PyTorch; runs on NVIDIA, on AMD with the ROCm build, or on the processor."""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")   # spinning threads make this many times slower on a busy PC
os.environ.setdefault("KMP_BLOCKTIME", "0")
import numpy as np
import torch
import torch.nn.functional as F

torch.set_flush_denormal(True)
CLIP, CONTEXT = 256, 64
ANSWERS = ("length", "success", "on_target", "restart")
OUTPUTS = ("action", "offset", "length", "success", "on_target", "restart")


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def empty_targets(n):
    """Answers for n images: nothing happens. In every answer but action, -1 means "do not train on this"."""
    return dict(action=np.zeros(n, np.int64), offset=np.zeros(n, np.float32),
                **{k: np.full(n, -1, np.int64) for k in ANSWERS})


def _pad(a, start, length):
    """a[start:start+length], filled with zeros outside."""
    out = np.zeros((length, *a.shape[1:]), a.dtype)
    lo, hi = max(start, 0), min(start + length, len(a))
    if hi > lo:
        out[lo - start:hi - start] = a[lo:hi]
    return out


def _places(sequences):
    """{action number: [(sequence, image)]} for reviewed images."""
    out = {}
    for i, s in enumerate(sequences):
        for f in np.nonzero(s["targets"]["action"] * s["use"])[0]:
            out.setdefault(int(s["targets"]["action"][f]), []).append((i, int(f)))
    return out


def _clip(sequences, places, rng):
    """A random clip. Half are placed on an action, with every kind of action equally likely."""
    if places and rng.random() < 0.5:
        spots = places[int(rng.choice(list(places)))]
        i, f = spots[rng.integers(len(spots))]
        start = f - int(rng.integers(CLIP // 8, CLIP * 7 // 8))
    else:
        size = np.array([len(s["x"]) for s in sequences], float)
        i = int(rng.choice(len(sequences), p=size / size.sum()))
        start = int(rng.integers(-CLIP // 4, max(len(sequences[i]["x"]) - CLIP * 3 // 4, 1)))
    s = sequences[i]
    return dict(x=_pad(s["x"], start, CLIP), use=_pad(s["use"], start, CLIP),
                **{k: _pad(v, start, CLIP) for k, v in s["targets"].items()})


def loss(out, want, kind_weight):
    """Mean loss over reviewed images; 0 when there are none."""
    action, offset, length, success, target, restart = out
    use, hit = want["use"], want["use"] & (want["action"] > 0)
    if not use.any():
        return action.sum() * 0
    w = kind_weight[want["action"][use]]
    total = (F.cross_entropy(action[use], want["action"][use], reduction="none", label_smoothing=0.02) * w).sum() / w.sum()
    if hit.any():
        total = total + F.smooth_l1_loss(offset[hit] * 10, want["offset"][hit] * 10)
    for logits, key, share in ((length, "length", .3), (restart, "restart", .3)):
        ok = hit & (want[key] >= 0)
        if ok.any():
            total = total + share * F.cross_entropy(logits[ok], want[key][ok])
    for logits, key, share in ((success, "success", .5), (target, "on_target", .3)):
        ok = hit & (want[key] >= 0)
        if ok.any():
            total = total + share * F.binary_cross_entropy_with_logits(logits[ok], want[key][ok].float())
    return total


def fit_temporal(net, sequences, steps, batch=8, lr=1e-3, seed=0, decay=1e-2, on_step=None, cancelled=None):
    """Train in place. Each sequence is {"x": (T, D+4), "targets": see empty_targets, "use": (T,) bool}."""
    rng, dev = np.random.default_rng(seed), device()
    net.to(dev).train()
    places = _places(sequences)
    count = np.array([sum(int(s["use"].sum()) for s in sequences)] + [len(places.get(a, ())) for a in range(1, 9)], float)
    kind_weight = np.where(count > 0, np.clip((count[1:].sum() / np.maximum(count, 1)) ** 0.5, 1, 6), 1)
    kind_weight[0] = 0.5
    kind_weight = torch.tensor(kind_weight, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=decay)
    for step in range(steps):
        if cancelled and cancelled():
            break
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (step + 1) / 20) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        clips = [_clip(sequences, places, rng) for _ in range(batch)]
        want = {k: torch.from_numpy(np.stack([c[k] for c in clips])).to(dev) for k in clips[0]}
        for k in ("action", *ANSWERS):
            want[k] = want[k].long()
        value = loss(net(want.pop("x").float()), want, kind_weight)
        opt.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if on_step:
            on_step(step + 1, steps, float(value.detach()))
    return net.eval()


@torch.no_grad()
def predict(net, x):
    """Answers for a whole match (T, D+4) as arrays of logits, from overlapping windows."""
    net.eval()
    dev, n, stride = next(net.parameters()).device, len(x), CLIP - 2 * CONTEXT
    parts = []
    starts = list(range(-CONTEXT, max(n - CONTEXT, 1 - CONTEXT), stride))
    for at in range(0, len(starts), 16):
        clips = np.stack([_pad(x, s, CLIP) for s in starts[at:at + 16]]).astype(np.float32)
        parts.append([o[:, CONTEXT:-CONTEXT].flatten(0, 1).cpu().numpy() for o in net(torch.from_numpy(clips).to(dev))])
    return {k: np.concatenate([p[i] for p in parts])[:n] for i, k in enumerate(OUTPUTS)}
