"""Fit the temporal network, also to the user's labels. Needs PyTorch; runs on NVIDIA, on AMD with the ROCm build, or on the processor."""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")   # spinning threads make this many times slower on a busy PC
os.environ.setdefault("KMP_BLOCKTIME", "0")
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .engine import sequence
from .nets import Temporal
from .onnx_export import export
from .schema import FPS
from .score import score
from .spot import pick
from .targets import event_targets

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


# From the user's labels

NEEDED = 20                    # labels before training makes sense
HELD_OUT = 0.2                 # share of the labels kept for the before and after scores
NEAR_S, GUESS_S = 0.3, 0.5     # time around an answer, or around a guess nobody answered, that it speaks for


def lessons(events, watched, n):
    """(use, targets) for n images. Only what the user answered or watched teaches anything."""
    use = np.zeros(n, bool)

    def mark(start_s, end_s, value):
        use[max(round(start_s * FPS), 0):max(round(end_s * FPS) + 1, 0)] = value
    for start, end in watched:
        mark(start, end, True)
    for status, width, value in (("candidate", GUESS_S, False), ("rejected", NEAR_S, True), ("confirmed", NEAR_S, True)):
        for e in events:
            if e["status"] == status:
                mark(e["time_s"] - width, e["time_s"] + width, value)
    known = [dict(e, frame=round(e["time_s"] * FPS)) for e in events if e["status"] == "confirmed"]
    return use, event_targets(known, n)


def split(videos, learned=None):
    """Keep some labels out: a whole match if there are enough, else the last part of each match by time.

    videos is {id: {"use", "events", ...}}. learned is that of meta.json, see remember(): what an earlier training
    learned is never kept out, and only matches that are new to it count for keeping out a whole one, so that enough
    new ones are left to learn from. Returns {id: image from which on it is kept out}.
    """
    learned = {v: (learned or {}).get(str(v), 0) for v in videos}
    new = {v: sum(e["status"] == "confirmed" for e in d["events"]) for v, d in videos.items() if not learned[v]}
    whole = [v for v, c in new.items() if c >= NEEDED / 2 and sum(new.values()) - c >= NEEDED]
    if whole:
        out = min(whole, key=new.get)
        return {v: 0 if v == out else len(d["use"]) for v, d in videos.items()}
    ends = {}
    for v, d in videos.items():
        times = sorted(e["time_s"] for e in d["events"] if e["status"] == "confirmed")
        first = times[-max(round(len(times) * HELD_OUT), 1)] if times else np.inf
        ends[v] = min(max(round(max(first - NEAR_S, 0) * FPS), learned[v]), len(d["use"])) if times else len(d["use"])
    return ends


def remember(meta, videos, start, marks=None):
    """Note in meta["learned"] up to which image each match was learned: {video id as string: images}.

    marks is {video id: ball marks} if the ball finder learned them too.
    """
    learned = meta["learned"] = dict(meta.get("learned", {}))
    for v, d in lesson_part(videos, start).items():
        seen = np.flatnonzero(d["use"]).tolist() + [round(t * FPS) for t, *_ in (marks or {}).get(v, ())]
        last = max((f for f in seen if f < start[v]), default=-1)
        if last >= 0:
            learned[str(v)] = max(learned.get(str(v), 0), last + 1)


def scores(net, videos, start, meta):
    """Per action {"matched", "truth", "predicted"} on the kept-out images that the user answered or watched."""
    total = {}
    for v, d in videos.items():
        if start[v] >= len(d["use"]):
            continue
        out = predict(net, d["x"])
        z = out["action"] / meta["temperature"].get("action", 1)
        prob = np.exp(z - z.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        found = [dict(type=a, time_s=t) for f, t, a, _ in pick(prob, out["offset"], meta["thresholds"])
                 if f >= start[v] and d["use"][f]]
        true = [e for e in d["events"] if e["status"] == "confirmed" and round(e["time_s"] * FPS) >= start[v]]
        for kind, row in score(found, true).items():
            sums = total.setdefault(kind, dict(matched=0, truth=0, predicted=0))
            for k in sums:
                sums[k] += row[k]
    return total


def outcome(old, new, note=""):
    """What a training returns. Without any checked moment that was kept out, the scores would say nothing."""
    if not any(row["truth"] for row in old.values()):
        old, new = {}, {}
        note += (" The old and the new version cannot be compared, because every checked moment was already used for "
                 "training. Check some more moments for that.")
    return {"old": old, "new": new, "note": note.strip()}


def quick(project, caches, models_dir, out_dir, on_progress=None, cancelled=None, steps=400):
    """Teach the temporal network the user's labels, using the image vectors stored by the analysis.

    caches is {video id: the file analyse() wrote}. Writes a complete models folder to out_dir and leaves models_dir
    alone. Returns {"old", "new"}: scores of both on labels that were kept out of the training, and "note": what the
    user should know about it, or "". Both scores are empty when there is nothing to compare them on.
    """
    models, out = Path(models_dir), Path(out_dir)
    meta = json.loads((models / "meta.json").read_text(encoding="utf-8"))
    videos = load_videos(project, caches, meta["version"])
    start = split(videos, meta.get("learned"))
    net = load_temporal(models, meta)
    old = scores(net, videos, start, meta)
    fit_labels(net, videos, start, steps, on_progress and (lambda s, n, _: on_progress(s, n)), cancelled)
    if cancelled and cancelled():
        return {"old": {}, "new": {}}
    new = scores(net, videos, start, meta)
    remember(meta, videos, start)
    write_models(models, out, meta, temporal=net)
    return outcome(old, new)


def load_videos(project, caches, version):
    """{video id: {"x", "use", "targets", "events"}} for the analysed videos. ValueError if the labels are too few."""
    videos = {}
    for v, file in caches.items():
        with np.load(file) as z:
            if str(z["version"]) != str(version):
                continue                      # analysed by another version: the vectors do not fit
            ball, x = z["ball"], sequence(z["features"], z["ball"])
        events = [e for e in project.events(v) if round(e["time_s"] * FPS) < len(x)]     # the rest has no vectors
        use, targets = lessons(events, project.reviewed(v), len(x))
        videos[v] = dict(x=x, ball=ball, use=use, targets=targets, events=events)
    labels = sum(e["status"] == "confirmed" for d in videos.values() for e in d["events"])
    if labels < NEEDED:
        raise ValueError(f"it needs at least {NEEDED} checked moments in what this version has analysed, and there are "
                         f"{labels}. Moments answered with \"No action\" do not count")
    return videos


def load_temporal(models, meta):
    net = Temporal(meta["feature_dim"], width=meta.get("width", 192))
    net.load_state_dict(load_half(models / "temporal.pt"))
    return net.to(device())


def lesson_part(videos, start):
    """What may be learned from: everything before the part that is kept out."""
    return {v: dict(d, use=d["use"] & (np.arange(len(d["use"])) < start[v])) for v, d in videos.items() if start[v]}


def fit_labels(net, videos, start, steps, on_step=None, cancelled=None):
    fit_temporal(net, list(lesson_part(videos, start).values()), steps, batch=8, lr=5e-4, on_step=on_step,
                 cancelled=cancelled)


def write_models(models, out, meta, **nets):
    """A complete models folder, which appears under its final name only when it is whole."""
    part = out.with_name(out.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    shutil.copytree(models, part)
    for name, net in nets.items():
        export(net.cpu(), part / f"{name}.onnx")
        save_half(net, part / f"{name}.pt")
    (part / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    part.rename(out)


def save_half(net, path):
    """Weights at half size, enough to continue training from."""
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, path)


def load_half(path):
    return {k: v.float() if v.is_floating_point() else v
            for k, v in torch.load(path, map_location="cpu", weights_only=True).items()}
