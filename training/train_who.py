"""Learn who acts from the simulator's truth, and write it into meta.json. See onball/who.py.

python -m training.train_who PREPARED RENDERED MODELS WORK --seeds 100 101 102 ... --unseen 904 905 906 907

Runs after train_temporal. --unseen are matches that no network has learned from: there the engine makes its usual
mistakes, so how well one action tells the team of the next is learned from them alone.
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from onball import engine
from onball.schema import FPS, FRAME_H, FRAME_W
from onball.score import match_events
from onball.who import GAP, RULE, STEPS, candidates, link, who_acts
from training.train_temporal import truth

GROUPS = ("kick", "carry", "win")
PULL = 0.2                     # keeps the weights small
PRIOR = 6                      # imagined pairs of actions, half of them by the same team


def scan(video, models, out):
    """What the engine knows about a match when it names the teams, and where every player stood. Kept in the file `out`."""
    if out.is_file():
        return pickle.loads(out.read_bytes())
    kept, events, near_ball, load_net = {"boxes": []}, engine._events, engine.near_ball, engine.load

    def spy_events(answers, scanned, meta):
        kept.update(near=scanned.near, shirts=scanned.shirts, events=events(answers, scanned, meta))
        return kept["events"]

    def spy_near(ball, boxes, ids, colours):
        kept["boxes"].append((np.asarray(ids), np.asarray(boxes, np.float32)))
        return near_ball(ball, boxes, ids, colours)
    engine._events, engine.near_ball = spy_events, spy_near
    engine.load = lambda path, device: load_net(path, device, threads=1)       # matches run side by side
    try:
        engine.analyse(video, models, "cpu")
    finally:
        engine._events, engine.near_ball, engine.load = events, near_ball, load_net
    part = out.with_suffix(".part")
    part.write_bytes(pickle.dumps(kept))
    os.replace(part, out)
    return kept


def scan_folder(work, models):
    """Scans of other networks, or of an engine that worked differently, must not be used again."""
    meta = {k: v for k, v in json.loads((models / "meta.json").read_text()).items() if k != "who"}
    made_by = hashlib.sha1(json.dumps(meta, sort_keys=True).encode())
    code = Path(engine.__file__).parent
    for f in (*(models / f"{n}.onnx" for n in ("locator", "encoder", "temporal")), *filter(None, [engine.closer_file(models)]),
              *(code / f"{n}.py" for n in ("engine", "locate", "tracks", "teams", "people", "pitch", "spot", "who", "closer"))):
        made_by.update(f.read_bytes())
    folder = work / f"who_{made_by.hexdigest()[:12]}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def overlap(box, boxes):
    """Shared part of the area of a box and each of the others."""
    x0, y0, x1, y1 = np.asarray(boxes, float).reshape(len(boxes), -1)[:, :4].T
    wide = np.maximum(np.minimum(box[2], x1) - np.maximum(box[0], x0), 0)
    shared = wide * np.maximum(np.minimum(box[3], y1) - np.maximum(box[1], y0), 0)
    return shared / ((box[2] - box[0]) * (box[3] - box[1]) + (x1 - x0) * (y1 - y0) - shared)


def actor(true_box, seen, frame):
    """Track that most often covers the real actor around the contact, or None. true_box(image) is where they are."""
    votes = Counter()
    for t in range(max(frame - 3, 0), min(frame + 4, len(seen))):
        box, (ids, boxes) = true_box(t), seen[t]
        if len(ids) and np.isfinite(box).all():
            shared = overlap(box, boxes)
            if shared.max() > 0.35:
                votes[int(ids[shared.argmax()])] += 1
    return votes.most_common(1)[0][0] if votes else None


def choices(near, events, contacts, actors):
    """[(group, closeness (K, steps * 2), index of the actor)] where there is a choice."""
    out = []
    for e, contact, who in zip(events, contacts, actors):
        ids, close, _ = candidates(near, contact)
        if who in ids and len(ids) > 1:
            out.append((GROUPS.index(RULE.get(e["type"], "win")), close.reshape(len(ids), -1), ids.index(who)))
    return out


def fit_weights(rows):
    """{group: (steps, 2)}: weights with which the real actor comes out as the likeliest."""
    size = max(len(c) for _, c, _ in rows)
    x, there = torch.zeros(len(rows), size, 2 * len(STEPS)), torch.zeros(len(rows), size, dtype=torch.bool)
    for i, (_, c, _) in enumerate(rows):
        x[i, :len(c)], there[i, :len(c)] = torch.from_numpy(c), True
    group, right = torch.tensor([g for g, *_ in rows]), torch.tensor([r for *_, r in rows])
    weights = torch.zeros(len(GROUPS), 2 * len(STEPS), requires_grad=True)
    opt = torch.optim.LBFGS([weights], max_iter=300)

    def closure():
        opt.zero_grad()
        score = (x * weights[group][:, None]).sum(2).masked_fill(~there, -1e9)
        loss = torch.nn.functional.cross_entropy(score, right) + PULL * (weights ** 2).mean() * len(GROUPS)
        loss.backward()
        return loss
    opt.step(closure)
    return {g: w.reshape(len(STEPS), 2).round(decimals=2).tolist() for g, w in zip(GROUPS, weights.detach())}


def fit_links(matches):
    """{link: chance of the same team} from matches = [events in time order with type, contact, success, truth]."""
    seen, same = Counter(), Counter()
    for events in matches:
        for a, b in zip(events, events[1:]):
            if None not in (a["truth"], b["truth"]) and b["contact"] - a["contact"] <= GAP:
                seen[link(a, b)] += 1
                same[link(a, b)] += a["truth"] == b["truth"]
    return {k: round((same[k] + PRIOR / 2) / (n + PRIOR), 2) for k, n in sorted(seen.items())}


def found_events(kept, true):
    """The engine's actions as who_acts wants them, with the true team of those that are right, else None."""
    pairs = dict(match_events(kept["events"], true, 1.0))
    return [dict(type=e["type"], contact=round(e["time_s"] * FPS), success=e["success"],
                 truth=true[pairs[i]]["team"] if i in pairs else None) for i, e in enumerate(kept["events"])]


def check(matches, rules):
    """(share answered, share of those right) for the team, without tackles and for tackles."""
    count = Counter()
    for kept, events in matches:
        said = [w[0] for w in who_acts(events, kept["near"], engine.team_model(kept["shirts"]), rules)]
        both = [(e["type"] == "tackle", s, e["truth"]) for e, s in zip(events, said) if e["truth"] is not None]
        first = sum(((s == "A") == (t == 0)) - ((s == "A") != (t == 0)) for k, s, t in both if s and not k) >= 0
        for tackle, s, t in both:
            count[tackle, "none" if s is None else "right" if ((s == "A") == (t == 0)) == first else "wrong"] += 1
    out = []
    for tackle in (False, True):
        right, said = count[tackle, "right"], count[tackle, "right"] + count[tackle, "wrong"]
        out.append((round(said / max(said + count[tackle, "none"], 1), 3), round(right / max(said, 1), 3)))
    return out


def load(job):
    """One match: (what the engine kept, its events with the true team, rows to learn the weights from)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
    from camera import player_boxes
    prepared, rendered, models, work, seed = job
    torch.set_num_threads(1)
    kept = scan(rendered / f"match_{seed:04d}.mp4", models, work / f"who_{seed:04d}.pkl")
    true = truth(prepared, f"{seed:04d}")
    with np.load(rendered / f"match_{seed:04d}.npz") as z:
        camera, players = z["camera"], z["players"]

    def box_of(e):
        return lambda t: player_boxes(camera[t], players[t, e["team"]][[e["player"]]], FRAME_W, FRAME_H)[0]
    actors = [actor(box_of(e), kept["boxes"], e["frame"]) for e in true]
    contacts = [min(e["frame"], len(kept["near"]) - 1) for e in true]
    rows = choices(kept["near"], true, contacts, actors)
    pairs = match_events(kept["events"], true, 0.5)
    rows += choices(kept["near"], [true[j] for _, j in pairs],
                    [round(kept["events"][i]["time_s"] * FPS) for i, _ in pairs], [actors[j] for _, j in pairs])
    return kept, found_events(kept, true), rows


def main():
    ap = argparse.ArgumentParser()
    for name in ("prepared", "rendered", "models", "work"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--unseen", nargs="+", type=int, required=True)
    ap.add_argument("--check", nargs="+", type=int, default=[800, 801, 802, 803])
    a = ap.parse_args()
    folder, seeds = scan_folder(a.work, a.models), a.seeds + a.unseen + a.check
    jobs = [(a.prepared, a.rendered, a.models, folder, s) for s in seeds]
    with ProcessPoolExecutor(4) as pool:
        done = dict(zip(seeds, pool.map(load, jobs)))

    def learn(unseen):
        rows = [r for s in a.seeds + unseen for r in done[s][2]]
        return {"who": fit_weights(rows), "next": fit_links([done[s][1] for s in unseen])}
    for s in a.unseen:         # each judged by what the others taught
        print(s, "team answered, right; tackles:", check([done[s][:2]], learn([o for o in a.unseen if o != s])), flush=True)
    rules = learn(a.unseen)
    print("check matches", check([done[s][:2] for s in a.check], rules))
    meta = json.loads((a.models / "meta.json").read_text())
    meta["who"] = rules
    (a.models / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(rules["next"], indent=1))


if __name__ == "__main__":
    main()
