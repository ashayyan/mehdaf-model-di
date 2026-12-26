"""Full training: teach every network the user's own footage. Slow without a graphics card."""
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .engine import analyse, sequence
from .heatmaps import focal, targets
from .locate import crops
from .nets import Encoder, finder
from .schema import FPS, FRAME_H, FRAME_W
from .train import (CLIP, _clip, _pad, _places, device, fit_labels, lesson_part, load_half, load_temporal, load_videos,
                    loss, outcome, remember, scores, split, write_models)
from .video import VideoReader

MARKS_NEEDED = 20              # ball marks before the ball finder is trained; half of them must be free to learn from
RIGHT_PX = 10                  # a ball found this close to the mark is right
ROLES_HELD = 10                # times as strongly as the pitch: a person is only a few cells of the map
SPAN = 24                      # images in a row that the encoder learns from at once
MAX_IMAGES = 12000             # crops kept in memory for all matches together, about 1.4 GB


def _chw(images, dev):
    return torch.from_numpy(np.stack(images)).to(dev).permute(0, 3, 1, 2).float() / 255


def _trainable(net, dev):
    """Weights learn, but the running averages of the original training stay: a few pictures would spoil them."""
    net.to(dev).eval()
    return torch.optim.AdamW(net.parameters(), weight_decay=1e-2)


def _ramp(opt, lr, step, steps):
    for g in opt.param_groups:
        g["lr"] = lr * min(1, (step + 1) / 10) * (1 - 0.95 * step / steps)


def _other_kinds(now, old, there):
    """How far apart two answers (N, kinds, rows, columns) are about what people are, where `there` says that they stand."""
    apart = F.kl_div(now.log_softmax(1), old.softmax(1), reduction="none").sum(1, keepdim=True)
    return (apart * there).sum() / there.sum()


def fit_locator(net, marked, steps, lr=2e-4, seed=0, on_step=None, cancelled=None, hold=1.0):
    """marked = [(image, (x, y))], images in the size that the network reads and places in the usual one.

    Players, and with the weight `hold` the pitch and what people are, stay where the network saw them before.
    """
    dev, rng = device(), np.random.default_rng(seed)
    teacher = finder(net.state_dict()).to(dev).eval()
    if hasattr(net, "role"):                           # nothing teaches it here, so its own weights had better not move
        net.role.requires_grad_(False)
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
        larger = net.size[0] / FRAME_W
        want = torch.from_numpy(np.stack([targets((x * larger, y * larger), [], net.size)[0] for x, y in balls])).to(dev)
        with torch.no_grad():
            _, player, box, *pitch = teacher.raw(batch)
        ball, player_now, box_now, *pitch_now = net.raw(batch)
        keep = player.sigmoid()
        value = focal(ball, want) + 20 * F.binary_cross_entropy_with_logits(player_now, keep) \
            + ((box_now - box).abs() * keep).mean()
        for old, now in zip(pitch[:1], pitch_now[:1]):       # none in a finder that does not see the pitch
            value = value + hold * F.kl_div(now.log_softmax(2), old.softmax(2), reduction="sum") / len(old.flatten(0, 1))
        for old, now in zip(pitch[1:], pitch_now[1:]):       # what people are, in the places where there are any
            value = value + ROLES_HELD * hold * _other_kinds(now, old, keep)
        opt.zero_grad()
        value.backward()
        opt.step()
        if on_step:
            on_step(step + 1, steps, float(value.detach()))
    net.requires_grad_(True)
    return net


@torch.no_grad()
def _balls_right(net, marked):
    dev, right = device(), 0
    net.to(dev).eval()
    for image, xy in marked:
        heat = net(_chw([image], dev))[0][0, 0]
        row, column = divmod(int(heat.flatten().argmax()), heat.shape[1])
        cell = FRAME_W / heat.shape[1]
        right += np.hypot((column + 0.5) * cell - xy[0], (row + 0.5) * cell - xy[1]) < RIGHT_PX
    return right / max(len(marked), 1)


def fit_encoder(encoder, temporal, sequences, steps, batch=4, lr=1e-4, seed=0, on_step=None, cancelled=None):
    """Teach the encoder through the temporal network.

    Sequences are those of fit_temporal plus "crops": {image number: (crop, overview)}. In each clip a short span of
    stored vectors is replaced by fresh ones, so that only those images have to be read.
    """
    dev, rng = device(), np.random.default_rng(seed)
    opt = _trainable(encoder, dev)
    temporal.to(dev).eval()
    index = [dict(x=s["x"], use=s["use"], targets=dict(s["targets"])) for s in sequences]
    for i, (s, given) in enumerate(zip(index, sequences)):
        number = np.arange(1, len(s["x"]) + 1)         # 0 where there are no crops
        s["targets"]["number"] = number * np.isin(number - 1, list(given["crops"]))
        s["targets"]["video"] = np.full(len(s["x"]), i)
    if not any((s["use"] & (s["targets"]["number"] > 0)).any() for s in index):
        return encoder             # no clip to learn from could ever be found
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
            busy = np.flatnonzero(c["use"] & (c["number"] > 0))
            if len(busy):
                clips.append(c)
                spans.append(int(np.clip(rng.choice(busy) - rng.integers(SPAN), 0, CLIP - SPAN)))
        x = torch.from_numpy(np.stack([c["x"] for c in clips])).to(dev).float()
        near, far, rows, cols = [], [], [], []
        for k, (c, at) in enumerate(zip(clips, spans)):
            for f in range(at, at + SPAN):
                if c["number"][f]:
                    views = sequences[c["video"][f]]["crops"][int(c["number"][f]) - 1]
                    near.append(views[0]), far.append(views[1]), rows.append(k), cols.append(f)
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


def _views(path, ball, use, limit):
    """Crops of the images around what the user answered. Above limit: spans of them from all over the match."""
    near = np.convolve(use, np.ones(2 * SPAN + 1), "same") > 0
    wanted = np.flatnonzero(near)
    if len(wanted) > limit:
        turn = np.random.default_rng(0).random(len(use) // SPAN + 1)
        turn[np.flatnonzero(use) // SPAN] -= 1         # spans with an answer in them come first
        wanted = np.sort(wanted[np.argsort(turn[wanted // SPAN], kind="stable")[:limit]])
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

    The matches that the user worked on are analysed again at the end. The new version gives new image vectors, so other
    matches have to be analysed again before they can be used for training.
    """
    models, out = Path(models_dir), Path(out_dir)
    meta = json.loads((models / "meta.json").read_text(encoding="utf-8"))
    paths = {v["id"]: v["path"] for v in project.videos()}
    marks = {v: project.ball_marks(v) for v in caches}
    worked_on = [v for v in caches if marks[v] or project.reviewed(v)
                 or any(e["status"] != "candidate" for e in project.events(v))]
    gone = [Path(paths[v]).name for v in worked_on if not os.path.isfile(paths[v])]
    note = f"Left out, because the video was not found: {', '.join(gone)}." if gone else ""
    try:
        videos = load_videos(project, {v: caches[v] for v in worked_on if os.path.isfile(paths[v])}, meta["version"])
    except ValueError as e:
        raise ValueError(f"{e}. {note}" if gone else str(e)) from None
    out.parent.mkdir(parents=True, exist_ok=True)      # now, and not after hours of training
    start = split(videos, meta.get("learned"))
    nothing = {"old": {}, "new": {}}

    def stopped():
        return bool(cancelled and cancelled())

    def part(first, last):
        return lambda s, n, *_: on_progress and on_progress(round(first + (last - first) * min(s / max(n, 1), 1)), 100)

    temporal = load_temporal(models, meta)
    old = scores(temporal, videos, start, meta)
    nets = {}
    free = [round(t * FPS) < start[v] for v in videos for t, *_ in marks[v]]
    if len(free) >= MARKS_NEEDED and sum(free) >= MARKS_NEEDED / 2 and not stopped():
        locator = finder(load_half(models / "locator.pt"))
        train, test = [], []       # marks in the part that is kept out only test the finder
        for v in videos:
            with VideoReader(paths[v]) as video:
                for t, *xy in marks[v]:
                    (train if round(t * FPS) < start[v] else test).append((video.at(t, locator.size), xy))
        if len(test) < 4:          # too few to judge by
            train, test = [p for i, p in enumerate(train) if i % 5], test + train[::5]
        before = _balls_right(locator, test)
        fit_locator(locator, train, steps[0], on_step=part(0, 20), cancelled=cancelled)
        if _balls_right(locator, test) >= before:
            nets["locator"] = locator
    encoder = Encoder(meta["feature_dim"])
    encoder.load_state_dict(load_half(models / "encoder.pt"))
    lesson, room = lesson_part(videos, start), MAX_IMAGES
    for k, (v, d) in enumerate(sorted(lesson.items(), key=lambda i: i[1]["use"].sum())):
        if stopped():
            return nothing
        d["crops"] = _views(paths[v], d["ball"], d["use"], room // (len(lesson) - k))    # small ones leave more room
        room -= len(d["crops"])
        part(20, 35)(k + 1, len(lesson))
    fit_encoder(encoder, temporal, list(lesson.values()), steps[1], on_step=part(35, 60), cancelled=cancelled)
    if stopped():
        return nothing
    nets["encoder"] = encoder
    remember(meta, videos, start, marks if "locator" in nets else None)
    meta["version"] = f"{str(meta['version']).split('+')[0]}+{time.strftime('%Y%m%d%H%M%S')}"
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        middle = Path(work) / "models"
        write_models(models, middle, meta, **nets)
        for k, (v, d) in enumerate(videos.items()):
            if stopped():
                return nothing
            fresh = Path(work) / f"{v}.npz"
            span = part(60 + 30 * k / len(videos), 60 + 30 * (k + 1) / len(videos))
            analyse(paths[v], middle, on_progress=span, cancelled=cancelled, cache=fresh)
            if stopped():
                return nothing
            with np.load(fresh) as z:      # same labels and same length as before, for a fair comparison
                d["x"] = _pad(sequence(z["features"], z["ball"]), 0, len(d["use"]))
        fit_labels(temporal, videos, start, steps[2], part(90, 100), cancelled)
        if stopped():
            return nothing
        new = scores(temporal, videos, start, meta)
        write_models(middle, out, meta, temporal=temporal)
    return outcome(old, new, note)
