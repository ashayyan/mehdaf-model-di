import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
torch.set_num_threads(2)
from onball.nets import BIG, SMALL, Encoder, Locator, PitchFinder, Temporal, finder  # noqa: E402
from onball.onnx_export import export  # noqa: E402


def test_locator_shapes_and_ranges():
    ball, player, box = Locator().eval()(torch.rand(2, 3, 360, 640))
    assert (ball.shape, player.shape, box.shape) == ((2, 1, 90, 160), (2, 1, 45, 80), (2, 4, 45, 80))
    assert 0 <= float(ball.min()) and float(ball.max()) <= 1 and float(box[:, 2:].min()) >= 0


@pytest.mark.parametrize("kind", [Locator, PitchFinder])
@pytest.mark.parametrize("body", [SMALL, BIG])
def test_the_weights_tell_which_finder_they_belong_to(kind, body):
    net, x = kind(body=body).eval(), torch.rand(5, 3, 360, 640)
    again = finder(net.state_dict()).eval()
    assert type(again) is kind
    with torch.no_grad():
        old, new = net(x), again(x)
    assert all(torch.equal(a, b) for a, b in zip(old, new))
    assert [tuple(t.shape[1:]) for t in new[:3]] == [(1, 90, 160), (1, 45, 80), (4, 45, 80)]


def test_the_bigger_finder_has_about_three_times_the_weights():
    small, big = (sum(p.numel() for p in PitchFinder(body=b).parameters()) for b in (SMALL, BIG))
    assert 2.5 < big / small < 4


def test_encoder_reads_both_views():
    net = Encoder(dim=32).eval()
    crop, over = torch.rand(1, 3, 128, 128), torch.rand(1, 3, 112, 200)
    with torch.no_grad():
        a = net(crop, over)
        assert a.shape == (1, 32)
        assert not torch.allclose(a, net(1 - crop, over), atol=1e-4)
        assert not torch.allclose(a, net(crop, 1 - over), atol=1e-4)


def test_temporal_sees_three_seconds_ahead():
    net = Temporal(dim=8, width=16).eval()
    x = torch.randn(1, 128, 12)
    y = x.clone()
    y[0, 60 + 40] += 5
    with torch.no_grad():
        a, b = net(x), net(y)
    assert [tuple(t.shape) for t in a] == [(1, 128, 9), (1, 128), (1, 128, 3), (1, 128), (1, 128), (1, 128, 7)]
    assert not torch.allclose(a[3][0, 60], b[3][0, 60], atol=1e-6)


@pytest.mark.parametrize("make,inputs", [
    (Locator, {"image": (2, 3, 360, 640)}),
    (lambda: Encoder(dim=16), {"crop": (3, 3, 128, 128), "overview": (3, 3, 112, 200)}),
    (lambda: Temporal(dim=8, width=16), {"sequence": (2, 256, 12)}),
])
def test_exported_model_gives_the_same_numbers(tmp_path, make, inputs):
    ort = pytest.importorskip("onnxruntime")
    net = make().eval()
    path = tmp_path / "m.onnx"
    export(net, path)
    feed = {k: np.random.default_rng(0).random(s, np.float32) for k, s in inputs.items()}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    got = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]).run(None, feed)
    with torch.no_grad():
        want = net(*[torch.from_numpy(v) for v in feed.values()])
    for g, w in zip(got, want if isinstance(want, tuple) else (want,)):
        assert np.abs(g - w.numpy()).max() < 2e-3
