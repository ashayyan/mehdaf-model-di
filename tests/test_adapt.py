import json
import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import av
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
torch.set_num_threads(2)
from onball.adapt import fit_encoder, fit_locator, full  # noqa: E402
from onball.nets import Encoder, Locator, Temporal  # noqa: E402
from onball.onnx_export import export  # noqa: E402
from onball.project import Project  # noqa: E402
from onball.schema import ACTIONS, new_event  # noqa: E402
from onball.train import empty_targets, save_half  # noqa: E402


def picture(x, y):
    """Grass with a red square where this odd sport keeps its ball, and white and black squares that are not it."""
    img = np.full((360, 640, 3), (60, 140, 60), np.uint8)
    rng = np.random.default_rng(int(x * 1000 + y))
    for k in range(8):
        u, v = rng.integers((10, 10), (630, 350))
        if abs(u - x) > 24 or abs(v - y) > 24:
            img[v - 5:v + 6, u - 5:u + 6] = 250 if k % 2 else 5
    img[int(y) - 5:int(y) + 6, int(x) - 5:int(x) + 6] = (230, 20, 20)
    return img


def ball_error(net, places):
    x = torch.from_numpy(np.stack([picture(*p) for p in places])).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        at = net.eval()(x)[0].flatten(1).argmax(1)
    got = np.stack([at % 160 * 4 + 2, at // 160 * 4 + 2], 1)
    return np.linalg.norm(got - np.array(places), axis=1)


def test_locator_learns_the_ball_from_clicks():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net, places = Locator(), [tuple(rng.uniform((40, 40), (600, 320))) for _ in range(40)]
    assert (ball_error(net, places[30:]) < 10).mean() < 0.5
    fit_locator(net, [(picture(*p), p) for p in places[:30]], steps=60, lr=3e-3, seed=0)
    assert (ball_error(net, places[30:]) < 10).mean() > 0.8


def test_encoder_learns_from_actions_through_the_temporal_network():
    torch.manual_seed(0)
    encoder, temporal = Encoder(dim=16), Temporal(dim=16, width=16, drop=0)
    n = 300
    t = empty_targets(n)
    t["action"][100:130] = 1
    crops = {f: (np.full((128, 128, 3), 200 if 100 <= f < 130 else 40, np.uint8), np.zeros((112, 200, 3), np.uint8))
             for f in range(60, 180)}
    seq = dict(x=np.zeros((n, 20), np.float32), use=np.ones(n, bool), targets=t, crops=crops)
    seen = []
    before = encoder.near_out.weight.detach().clone()
    fit_encoder(encoder, temporal, [seq], steps=12, batch=2, lr=3e-3, seed=0, on_step=lambda s, n, v: seen.append(v))
    assert np.mean(seen[-3:]) < np.mean(seen[:3])
    assert not torch.equal(before, encoder.near_out.weight.cpu())


@pytest.fixture
def small(tmp_path):
    """A 12 second video, labels on it and a models folder of tiny untrained networks."""
    rng, video = np.random.default_rng(0), tmp_path / "m.mp4"
    with av.open(str(video), "w") as f:
        s = f.add_stream("libx264", rate=25)
        s.width, s.height, s.pix_fmt = 640, 360, "yuv420p"
        for i in range(300):
            for p in s.encode(av.VideoFrame.from_ndarray(picture(100 + i, 180), format="rgb24")):
                f.mux(p)
        for p in s.encode():
            f.mux(p)
    models = tmp_path / "models"
    models.mkdir()
    torch.manual_seed(0)
    for name, net in (("locator", Locator()), ("encoder", Encoder(dim=8)), ("temporal", Temporal(dim=8, width=16))):
        export(net, models / f"{name}.onnx")
        save_half(net, models / f"{name}.pt")
    (models / "meta.json").write_text(json.dumps(dict(version="1", feature_dim=8, width=16, unsure=.6, temperature={},
                                                      thresholds=dict.fromkeys(ACTIONS, .5))))
    np.savez(tmp_path / "1.npz", features=rng.random((150, 8)).astype(np.float16), version="1",
             ball=np.tile([320., 180, 1, 1], (150, 1)).astype(np.float32))
    p = Project(tmp_path / "p.db")
    v = p.add_video(video)
    for i in range(22):
        p.save_label(None, v, new_event("pass", .4 + i * .5, team="A", success=True))
    yield dict(project=p, video=v, models=models, caches={v: tmp_path / "1.npz"}, out=tmp_path / "new")
    p.close()


def test_full_training_gives_a_complete_new_version_and_leaves_the_old_one_alone(small):
    for i in range(30):
        small["project"].mark_ball(small["video"], i * .36, 100 + i * 9, 180)
    before = {f.name: f.read_bytes() for f in small["models"].iterdir()}
    r = full(small["project"], small["caches"], small["models"], small["out"], steps=(2, 2, 3))
    assert {f.name for f in small["out"].iterdir()} == set(before)
    assert {f.name: f.read_bytes() for f in small["models"].iterdir()} == before
    meta = json.loads((small["out"] / "meta.json").read_text())
    assert meta["version"] != "1"                      # the stored image vectors no longer fit
    assert r["new"]["pass"]["truth"] == r["old"]["pass"]["truth"] > 0


def test_full_training_can_be_stopped_at_any_point(small):
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 6
    assert full(small["project"], small["caches"], small["models"], small["out"], cancelled=stop,
                steps=(2, 2, 3)) == {"old": {}, "new": {}}
    assert not small["out"].exists()
