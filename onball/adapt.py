"""Full training: teach every network the user's own footage. Slow without a graphics card."""
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .engine import analyse
from .heatmaps import focal, targets
from .locate import crops
from .nets import Encoder, Locator
from .schema import FPS, FRAME_H, FRAME_W
from .train import (CLIP, _clip, _places, device, fit_labels, lesson_part, load_half, load_temporal, load_videos, loss,
                    scores, split, write_models)
from .video import VideoReader

MARKS_NEEDED = 20              # ball marks before the ball finder is trained
RIGHT_PX = 10                  # a ball found this close to the mark is right
SPAN = 24                      # images in a row that the encoder learns from at once
MAX_IMAGES = 12000             # crops kept in memory, about 1.4 GB


def _chw(images, dev):
    return torch.from_numpy(np.stack(images)).to(dev).permute(0, 3, 1, 2).float() / 255


def _trainable(net, dev):
    """Weights learn, but the running averages of the original training stay: a few pictures would spoil them."""
    net.to(dev).eval()
    return torch.optim.AdamW(net.parameters(), weight_decay=1e-2)


def _ramp(opt, lr, step, steps):
    for g in opt.param_groups:
        g["lr"] = lr * min(1, (step + 1) / 10) * (1 - 0.95 * step / steps)


def fit_locator(net, marked, steps, lr=2e-4, seed=0, on_step=None, cancelled=None):
    """marked = [(image, (x, y))]. Players are held where the network saw them before."""
    dev, rng = device(), np.random.default_rng(seed)
    teacher = Locator().to(dev).eval()
    teacher.load_state_dict(net.state_dict())
    opt = _trainable(net, dev)
    for step in range(steps):
        if cancelled and cancelled():
            break
        _ramp(opt, lr, step, steps)
        images, balls = [], []
        for i in rng.integers(len(marked), size=6):
            image, (x, y) = marked[i]
            flip = rng.random() < 0.5
            gain = rng.uniform(0.75, 1.25)
            images.append(np.clip((image[:, ::-1] if flip else image) * gain, 0, 255).astype(np.uint8))
            balls.append((FRAME_W - 1 - x if flip else x, y))
        batch = _chw(images, dev)
        want = torch.from_numpy(np.stack([targets(b, [])[0] for b in balls])).to(dev)
        with torch.no_grad():
            _, player, box = teacher.raw(batch)
        ball, player_now, box_now = net.raw(batch)
        keep = player.sigmoid()
        value = focal(ball, want) + 20 * F.binary_cross_entropy_with_logits(player_now, keep) \
            + ((box_now - box).abs() * keep).mean()
        opt.zero_grad()
        value.backward()
        opt.step()
        if on_step:
            on_step(step + 1, steps, float(value.detach()))
    return net


@torch.no_grad()
def _balls_right(net, marked):
    dev, right = device(), 0
    net.to(dev).eval()
    for image, xy in marked:
        at = int(net(_chw([image], dev))[0].flatten().argmax())
        right += np.hypot(at % 160 * 4 + 2 - xy[0], at // 160 * 4 + 2 - xy[1]) < RIGHT_PX
    return right / max(len(marked), 1)


def fit_encoder(encoder, temporal, sequences, steps, batch=4, lr=1e-4, seed=0, on_step=None, cancelled=None):
    """Teach the encoder through the temporal network.

    Sequences are those of fit_temporal plus "crops": {image number: (crop, overview)}. In each clip a short span of
    stored vectors is replaced by fresh ones, so that only those images have to be read.
    """
    dev, rng = device(), np.random.default_rng(seed)
    opt = _trainable(encoder, dev)
    temporal.to(dev).eval()
    index = [dict(x=s["x"], use=s["use"], targets=dict(s["targets"], number=np.arange(1, len(s["x"]) + 1)))
             for s in sequences]
    for i, s in enumerate(index):
        s["targets"]["video"] = np.full(len(s["x"]), i)
    places = _places(index)
    weight = torch.ones(9, device=dev)
    weight[0] = 0.3
    for step in range(steps):
        if cancelled and cancelled():
            break
        _ramp(opt, lr, step, steps)
        clips, spans = [], []
        while len(clips) < batch:
            c = _clip(index, places, rng)
            busy = np.flatnonzero(c["use"])
            if len(busy):
                clips.append(c)
                spans.append(int(np.clip(rng.choice(busy) - rng.integers(SPAN), 0, CLIP - SPAN)))
        x = torch.from_numpy(np.stack([c["x"] for c in clips])).to(dev).float()
        near, far, rows, cols = [], [], [], []
        for k, (c, at) in enumerate(zip(clips, spans)):
            for f in range(at, at + SPAN):
                views = sequences[c["video"][f]]["crops"].get(int(c["number"][f]) - 1) if c["number"][f] else None
                if views:
                    near.append(views[0]), far.append(views[1]), rows.append(k), cols.append(f)
        if not rows:
            continue
        x = x.clone()
        x[torch.tensor(rows), torch.tensor(cols), :encoder.dim] = encoder(_chw(near, dev), _chw(far, dev))
        want = {k: torch.from_numpy(np.stack([c[k] for c in clips])).to(dev) for k in clips[0]
                if k not in ("x", "number", "video")}
        for k in want:
            if k not in ("use", "offset"):
                want[k] = want[k].long()
        value = loss(temporal(x), want, weight)
        opt.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()
        if on_step:
            on_step(step + 1, steps, float(value.detach()))
    return encoder


def _views(path, ball, use):
    """Crops of the images around what the user answered, nearest first if there are too many."""
    near = np.convolve(use, np.ones(2 * SPAN + 1), "same") > 0
    wanted = np.flatnonzero(near)
    if len(wanted) > MAX_IMAGES:
        wanted = np.sort(wanted[np.argsort(~use[wanted], kind="stable")[:MAX_IMAGES]])
    out, breaks = {}, np.flatnonzero(np.diff(wanted) > 5 * FPS)
    with VideoReader(path) as video:
        for part in np.split(wanted, breaks + 1):
            if len(part):
                chosen = set(part.tolist())
                for k, (_, image) in enumerate(video.frames(start_s=part[0] / FPS, end_s=(part[-1] + 1) / FPS), part[0]):
                    if k in chosen:
                        out[k] = crops(image, ball[k])
    return out


def full(project, caches, models_dir, out_dir, on_progress=None, cancelled=None, steps=(400, 600, 400)):
    """Like train.quick, but the ball finder learns the user's ball marks and the encoder the user's pictures.

    The matches with labels are analysed again at the end. The new version gives new image vectors, so other matches
    have to be analysed again before they can be used for training.
    """
    models, out = Path(models_dir), Path(out_dir)
    meta = json.loads((models / "meta.json").read_text(encoding="utf-8"))
    videos = load_videos(project, caches, meta["version"])
    start, paths = split(videos), {v["id"]: v["path"] for v in project.videos()}
    nothing = {"old": {}, "new": {}}

    def stopped():
        return bool(cancelled and cancelled())

    def part(first, last):
        return lambda s, n, *_: on_progress and on_progress(round(first + (last - first) * min(s / max(n, 1), 1)), 100)

    temporal = load_temporal(models, meta)
    old = scores(temporal, videos, start, meta)
    nets = {}
    marked = [(v, t, (x, y)) for v in videos for t, x, y in project.ball_marks(v)]
    if len(marked) >= MARKS_NEEDED and not stopped():
        pictures = []
        for v in videos:
            with VideoReader(paths[v]) as video:
                pictures += [(video.at(t, (FRAME_W, FRAME_H)), xy) for w, t, xy in marked if w == v]
        order = np.random.default_rng(0).permutation(len(pictures))
        test, train = [pictures[i] for i in order[::5]], [pictures[i] for k, i in enumerate(order) if k % 5]
        locator = Locator()
        locator.load_state_dict(load_half(models / "locator.pt"))
        before = _balls_right(locator, test)
        fit_locator(locator, train, steps[0], on_step=part(0, 20), cancelled=cancelled)
        if _balls_right(locator, test) >= before:
            nets["locator"] = locator
    encoder = Encoder(meta["feature_dim"])
    encoder.load_state_dict(load_half(models / "encoder.pt"))
    lesson = lesson_part(videos, start)
    for k, (v, d) in enumerate(lesson.items()):
        if stopped():
            return nothing
        d["crops"] = _views(paths[v], d["ball"], d["use"])
        part(20, 35)(k + 1, len(lesson))
    fit_encoder(encoder, temporal, list(lesson.values()), steps[1], on_step=part(35, 60), cancelled=cancelled)
    if stopped():
        return nothing
    nets["encoder"] = encoder
    meta["version"] = f"{str(meta['version']).split('+')[0]}+{time.strftime('%Y%m%d%H%M%S')}"
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        middle = Path(work) / "models"
        write_models(models, middle, meta, **nets)
        fresh = {}
        for k, v in enumerate(videos):
            if stopped():
                return nothing
            fresh[v] = Path(work) / f"{v}.npz"
            span = part(60 + 30 * k / len(videos), 60 + 30 * (k + 1) / len(videos))
            analyse(paths[v], middle, on_progress=span, cancelled=cancelled, cache=fresh[v])
        if stopped():
            return nothing
        videos = load_videos(project, fresh, meta["version"])
        fit_labels(temporal, videos, start, steps[2], part(90, 100), cancelled)
        if stopped():
            return nothing
        new = scores(temporal, videos, start, meta)
        write_models(middle, out, meta, temporal=temporal)
    return {"old": old, "new": new}
