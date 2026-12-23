import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import json
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
torch.set_num_threads(1)
from onball.nets import Temporal  # noqa: E402
from onball.train import empty_targets, fit_temporal, lessons, predict, quick, split  # noqa: E402


def toy(n, seed):
    """Channel 0 spikes at a pass; channel 1 goes up 20 images later if it succeeded."""
    rng = np.random.default_rng(seed)
    x, t = rng.normal(0, .3, (n, 12)).astype(np.float32), empty_targets(n)
    for f in range(30, n - 40, 45):
        good = rng.random() < .5
        x[f, 0] += 4
        x[f + 20:f + 24, 1] += 4 if good else -4
        t["action"][f], t["offset"][f], t["success"][f] = 1, 0, good
    return dict(x=x, targets=t, use=np.ones(n, bool))


def test_training_learns_the_action_and_its_later_outcome():
    torch.manual_seed(0)
    net = Temporal(dim=8, width=32, drop=0.0)
    fit_temporal(net, [toy(1500, s) for s in range(4)], steps=300, batch=8, lr=3e-3, seed=0)
    test = toy(600, 99)
    out = predict(net, test["x"])
    at = np.nonzero(test["targets"]["action"])[0]
    assert (out["action"].argmax(-1)[at] == 1).mean() > 0.9
    assert ((out["success"][at] > 0) == test["targets"]["success"][at].astype(bool)).mean() > 0.9
    assert (out["action"].argmax(-1) == 1).sum() < 2 * len(at)


def test_time_the_user_did_not_review_teaches_nothing():
    a = toy(400, 1)
    a["use"][:] = False
    net = Temporal(dim=8, width=16, drop=0.0)
    before = [p.clone() for p in net.parameters()]
    fit_temporal(net, [a], steps=3, batch=2, lr=1e-2, seed=0, decay=0.0)
    assert all(torch.equal(p, q) for p, q in zip(before, net.parameters()))


def test_prediction_does_not_depend_on_where_windows_fall():
    net = Temporal(dim=8, width=16).eval()
    x = toy(700, 2)["x"]
    whole, part = predict(net, x), predict(net, x[128:])
    assert np.abs(whole["action"][300:500] - part["action"][172:372]).max() < 0.05


# Training from the user's labels

@pytest.fixture
def labelled(tmp_path):
    """A project with one analysed video whose features show passes clearly, and a base model that knows nothing."""
    from onball.engine import sequence
    from onball.project import Project
    from onball.onnx_export import export
    n, rng = 3000, np.random.default_rng(5)
    features, ball = rng.normal(0, .3, (n, 8)).astype(np.float16), np.zeros((n, 4), np.float32)
    at = np.arange(30, n - 30, 40)
    features[at, 0] += 4
    torch.manual_seed(1)
    net, models = Temporal(dim=8, width=32, drop=0.0), tmp_path / "models"
    models.mkdir()
    for name in ("locator.onnx", "encoder.onnx"):
        (models / name).write_bytes(name.encode())
    export(net, models / "temporal.onnx")
    torch.save(net.state_dict(), models / "temporal.pt")
    from onball.schema import ACTIONS
    (models / "meta.json").write_text(json.dumps(dict(version="1", feature_dim=8, width=32, unsure=.6, temperature={},
                                                      thresholds=dict.fromkeys(ACTIONS, .5))))
    np.savez(tmp_path / "1.npz", features=features, ball=ball, version="1")
    project = Project(tmp_path / "p.db")
    video = project.add_video("match.mp4")
    assert sequence(features, ball).shape == (n, 12)
    yield dict(project=project, video=video, at=at, caches={video: tmp_path / "1.npz"}, models=models,
               out=tmp_path / "new", n=n)
    project.close()


def label(d, count):
    from onball.schema import new_event
    for f in d["at"][:count]:
        d["project"].save_label(None, d["video"], new_event("pass", f / 12.5, team="A", success=True))


def test_quick_training_learns_from_labels_and_keeps_the_old_model(labelled):
    d = labelled
    label(d, 73)
    d["project"].set_reviewed(d["video"], 0, d["n"] / 12.5)
    before = {f.name: f.read_bytes() for f in d["models"].iterdir()}
    seen = []
    r = quick(d["project"], d["caches"], d["models"], d["out"], on_progress=lambda a, b: seen.append((a, b)))
    assert r["new"]["pass"]["matched"] >= 0.8 * r["new"]["pass"]["truth"] > 0
    assert r["old"]["pass"]["matched"] < r["new"]["pass"]["matched"]
    assert r["new"]["pass"]["truth"] == r["old"]["pass"]["truth"] < 25        # only the part kept out
    assert {f.name: f.read_bytes() for f in d["models"].iterdir()} == before
    assert {f.name for f in d["out"].iterdir()} == set(before)
    assert seen[-1][0] == seen[-1][1]


def test_too_few_labels_says_how_many_are_needed(labelled):
    label(labelled, 7)
    with pytest.raises(ValueError, match="20.*7.*No action"):
        quick(labelled["project"], labelled["caches"], labelled["models"], labelled["out"])
    assert not labelled["out"].exists()


def test_labels_past_the_analysed_part_do_not_count(labelled):
    from onball.schema import new_event
    for i in range(22):
        labelled["project"].save_label(None, labelled["video"], new_event("pass", labelled["n"] / 12.5 + i, team="A"))
    with pytest.raises(ValueError, match="20.*0"):
        quick(labelled["project"], labelled["caches"], labelled["models"], labelled["out"])


def match(labels, seconds=1000):
    """A match as split() sees it, with this many labels, evenly spread."""
    return dict(use=np.ones(round(seconds * 12.5), bool),
                events=[dict(time_s=(i + .5) * seconds / labels, status="confirmed") for i in range(labels)])


def test_a_match_that_was_learned_is_not_kept_out_as_a_whole():
    videos = {1: match(40), 2: match(60)}
    assert split(videos) == {1: 0, 2: 12500}
    start = split(videos, {"1": 9000})                  # the last part of both, or the new one would teach nothing
    assert 9000 <= start[1] < 12500 and 9000 < start[2] < 12500
    assert split({**videos, 3: match(30)}, {"1": 9000}) == {1: 12500, 2: 12500, 3: 0}


def test_the_part_that_was_learned_is_never_kept_out():
    assert split({1: match(40)}, {"1": 11000}) == {1: 11000}
    assert split({1: match(40)}, {"1": 99999}) == {1: 12500}


def test_the_new_version_knows_what_it_learned(labelled):
    d = labelled
    label(d, 40)
    r = quick(d["project"], d["caches"], d["models"], d["out"], steps=1)
    first = json.loads((d["out"] / "meta.json").read_text())["learned"][str(d["video"])]
    assert d["at"][31] < first <= d["at"][32]           # the last eight were kept out
    assert r["new"]["pass"]["truth"] == 8 and not r["note"]
    assert "learned" not in json.loads((d["models"] / "meta.json").read_text())
    for e in d["project"].events(d["video"])[32:]:      # only what it learned is left to test it on
        d["project"].reject(e["id"])
    r = quick(d["project"], d["caches"], d["out"], d["out"].with_name("newer"), steps=1)
    assert (r["old"], r["new"]) == ({}, {}) and "cannot be compared" in r["note"]


def test_a_missing_onnx_package_shows_before_the_training(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnx", None)
    monkeypatch.delitem(sys.modules, "onball.onnx_export")
    with pytest.raises(ImportError):
        import onball.onnx_export  # noqa: F401


def test_stopping_writes_nothing(labelled):
    label(labelled, 40)
    r = quick(labelled["project"], labelled["caches"], labelled["models"], labelled["out"], cancelled=lambda: True)
    assert r == {"old": {}, "new": {}}
    assert not labelled["out"].exists()


def test_which_time_teaches_what():
    from onball.schema import new_event
    events = [dict(new_event("pass", 4.0), status="confirmed"), dict(new_event("shot", 8.0), status="rejected"),
              dict(new_event("pass", 12.0), status="candidate"), dict(new_event("pass", 16.0), status="candidate")]
    use, t = lessons(events, [(11.0, 14.0)], 250)
    assert use[50] and t["action"][50] == 1             # the confirmed pass
    assert use[100] and t["action"][100] == 0           # surely no shot
    assert not use[75] and not use[200]                 # never looked at
    assert use[140] and t["action"][140] == 0           # watched and quiet
    assert not use[150]                                 # watched, but the app's guess was not answered
