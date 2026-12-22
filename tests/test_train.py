import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
torch.set_num_threads(1)
from onball.nets import Temporal  # noqa: E402
from onball.train import empty_targets, fit_temporal, predict  # noqa: E402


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
