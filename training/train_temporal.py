"""Train the temporal network on encoder features, tune it on validation matches, and write the finished models folder.

python -m training.train_temporal PREPARED RENDERED WORK MODELS --locator loc.pt --encoder enc.pt
"""
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from onball import engine, locate, pitch
from onball.engine import _answers, analyse, sequence
from onball.nets import Encoder, Temporal, finder
from onball.schema import ACTIONS
from onball.train import OUTPUTS, fit_temporal, predict, save_half
from training.clips import load_clip, matches
from onball.onnx_export import export
from training.tune import best_thresholds, temperature



def work_folder(work, *checkpoints):
    """A folder for vectors that only these networks and this way of following the ball give."""
    parts = [*checkpoints, engine.__file__, locate.__file__, pitch.__file__]
    folder = work / hashlib.sha256(b"".join(Path(p).read_bytes() for p in parts)).hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def networks(locator, encoder):
    """The finder, which may be one that sees the pitch, and the encoder of these files."""
    net = Encoder()
    net.load_state_dict(torch.load(encoder, weights_only=True)["net"])
    return finder(torch.load(locator, weights_only=True)), net.eval()


@torch.no_grad()
def featurise(net, match, seed):
    """Encoder output for a whole match in one random style (T, D + 4)."""
    rng, parts = np.random.default_rng(seed), []
    for start in range(0, match.n, 48):
        c = load_clip(match, start, min(48, match.n - start), rng, style=seed)
        f = net(torch.from_numpy(c["crop"].copy()).float() / 255, torch.from_numpy(c["overview"].copy()).float() / 255)
        parts.append(np.concatenate([f.numpy(), c["where"]], 1).astype(np.float16))
    return np.concatenate(parts)


def as_seen(features, ball, answers):
    """What the engine saw in a match, its mistakes included, with the true answers. The lengths may differ a little."""
    n = min(len(features), len(answers["action"]))
    return dict(x=sequence(features[:n], ball[:n]), targets={k: v[:n] for k, v in answers.items()},
                use=answers["action"][:n] >= 0)


def truth(prepared, name, unclear=False):
    """True events of a match in the schema's words. unclear=True adds those that count neither as right nor as wrong."""
    events = json.loads((prepared / f"{name}.events.json").read_text())
    return [dict(e, time_s=e["frame"] / 12.5) for e in events if unclear or not e.get("unclear")]


def main():
    ap = argparse.ArgumentParser()
    for name in ("prepared", "rendered", "work", "models"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--locator", type=Path, required=True)
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--styles", type=int, default=2, help="random looks per training match")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--version", default="1")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    cv2.setNumThreads(1)
    a.work = work_folder(a.work, a.locator, a.encoder)
    a.models.mkdir(parents=True, exist_ok=True)

    locator, encoder = networks(a.locator, a.encoder)
    temporal = Temporal(encoder.dim)
    save_half(locator, a.models / "locator.pt")       # full training on the user's matches starts from these
    save_half(encoder, a.models / "encoder.pt")
    export(locator, a.models / "locator.onnx")
    export(encoder, a.models / "encoder.onnx")
    export(temporal, a.models / "temporal.onnx")      # untrained; lets the engine run to give validation features
    meta = dict(version=a.version, feature_dim=encoder.dim, thresholds=dict.fromkeys(ACTIONS, 0.5), temperature={},
                unsure=0.6)
    before = a.models / "meta.json"
    if before.is_file() and "who" in (old := json.loads(before.read_text())):
        meta["who"] = old["who"]
    before.write_text(json.dumps(meta))

    def seen_by_engine(name):
        f = a.work / f"{name}_engine.npz"
        if not f.exists():
            done = analyse(a.rendered / f"match_{name}.mp4", a.models, "cpu", cache=f)
            print(f"features {f.name} {done.seconds:.0f} s", flush=True)
        return np.load(f)

    sequences = []
    for m in matches(a.prepared, True):
        for k in range(a.styles):
            f = a.work / f"{m.name}_{k}.npy"
            if not f.exists():
                np.save(f, featurise(encoder, m, int(m.name) * 10 + k))
                print("features", f.name, flush=True)
            sequences.append(dict(x=np.load(f), targets=dict(m.answers), use=m.answers["action"] >= 0))
        if (a.rendered / f"match_{m.name}.mp4").exists():       # else only the true ball is known
            z = seen_by_engine(m.name)
            sequences.append(as_seen(z["features"], z["ball"], m.answers))

    held = []
    for m in matches(a.prepared, False):
        z = seen_by_engine(m.name)
        held.append((m, z["features"], z["ball"], truth(a.prepared, m.name, unclear=True)))

    def runs(answer):
        return [(answer(f, b)["action"], answer(f, b)["offset"], t) for _, f, b, t in held]

    def logits(f, b):
        return predict(temporal, sequence(f, b))

    def report(step, steps, value):
        if step % 250 == 0:
            print(f"step {step}/{steps} loss {value:.3f}", flush=True)
    fit_temporal(temporal, sequences, a.steps, batch=16, lr=1.5e-3, on_step=report)
    save_half(temporal, a.models / "temporal.pt")

    outs = [logits(f, b) for _, f, b, _ in held]
    for key in OUTPUTS:
        if key != "offset":
            z = np.concatenate([o[key][:m.n] for o, (m, *_) in zip(outs, held)])
            y = np.concatenate([m.answers[key][:len(o[key])] for o, (m, *_) in zip(outs, held)])
            meta["temperature"][key] = round(temperature(z, y), 3)
    export(temporal.cpu(), a.models / "temporal.onnx")
    from onball.runtime import load
    net = load(a.models / "temporal.onnx", "cpu")
    meta["thresholds"] = best_thresholds(runs(lambda f, b: _answers(net, f, b, meta["temperature"])))
    (a.models / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
