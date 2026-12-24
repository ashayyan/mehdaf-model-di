import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
torch.set_num_threads(2)
from onball.nets import Locator, PitchFinder, PitchHead  # noqa: E402
from onball.onnx_export import export  # noqa: E402
from onball.pitch import EVERY, FLIP, POINTS, marks, points  # noqa: E402
from training import train_pitch as t  # noqa: E402


def test_every_point_has_a_mirror_image():
    p = points((100, 60))
    assert len(p) == POINTS == len(np.unique(p.round(3), axis=0))
    assert p[FLIP] == pytest.approx(p * [-1, 1], abs=1e-9) and (FLIP[FLIP] == np.arange(POINTS)).all()
    assert np.abs(p).max(0).tolist() == [50, 30]


def test_the_finder_says_exactly_the_same_with_the_new_head():
    torch.manual_seed(0)
    old = Locator().eval()
    new = PitchFinder().eval()
    new.load_state_dict(old.state_dict(), strict=False)
    x = torch.rand(5, 3, 360, 640)
    with torch.no_grad():
        a, b = old(x), new(x)
    assert all(torch.equal(p, q) for p, q in zip(a, b)) and len(b) == 4
    assert b[3].shape == (1 + 4 // EVERY, POINTS, 45, 80) and float(b[3].flatten(2).sum(2).max()) <= 1.0001


def test_the_exported_finder_says_the_same_too(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    net, options = PitchFinder().eval(), ort.SessionOptions()
    options.intra_op_num_threads = 2
    export(net, tmp_path / "m.onnx")
    x = np.random.default_rng(0).random((5, 3, 360, 640), np.float32)
    session = ort.InferenceSession(str(tmp_path / "m.onnx"), options, providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == ["ball", "player", "box", "pitch"]
    with torch.no_grad():
        want = net(torch.from_numpy(x))
    for got, w in zip(session.run(None, {"image": x}), want):
        assert got.shape == w.shape and np.abs(got - w.numpy()).max() < 2e-3


def test_marks_read_back_what_training_asks_for():
    at = np.full((POINTS, 2), np.nan, np.float32)
    at[3], at[7], at[9] = (100.3, 60.8), (3.0, 356.0), (300, 200)
    heat = t.target(torch.from_numpy(at[None]))[0, :, :-1].reshape(POINTS, 45, 80).numpy()
    which, xy, spread = marks(heat)[:3]
    assert which.tolist() == [3, 7, 9]
    assert np.abs(xy - at[which]).max(1) == pytest.approx([0, 1, 0], abs=1.2)       # at the edge half of it is cut off
    assert spread.shape == (3, 2, 2) and (np.linalg.eigvalsh(spread) > 0).all()


def test_a_point_that_is_not_in_the_picture_asks_for_the_last_place():
    want = t.target(torch.full((1, POINTS, 2), float("nan")))
    assert want.shape == (1, POINTS, 45 * 80 + 1) and (want[..., -1] == 1).all() and want.sum() == POINTS


def test_a_warped_picture_and_its_points_stay_together():
    img, at = np.zeros((360, 640, 3), np.uint8), np.full((POINTS, 2), np.nan)
    at[5] = 300, 180
    cv2.circle(img, (300, 180), 6, (255, 255, 255), -1)
    seen = 0
    for seed in range(20):
        got, spots = t.vary(img, at, np.random.default_rng(seed))
        k = np.flatnonzero(np.isfinite(spots).all(1))
        if len(k) and (np.abs(spots[k[0]] - [320, 180]) < [290, 150]).all():
            seen += 1
            assert k[0] in (5, FLIP[5])
            white = got.min(2) > 0.6 * got.min(2).max()
            y, x = np.nonzero(white)
            assert np.hypot(x.mean() - spots[k[0], 0], y.mean() - spots[k[0], 1]) < 4
    assert seen > 8


def test_the_head_learns(monkeypatch):
    torch.manual_seed(0)
    head, rng = PitchHead(), np.random.default_rng(0)
    parts = [torch.randn(4, c, h, w) for c, h, w in ((24, 45, 80), (48, 23, 40), (576, 12, 20))]
    at = torch.from_numpy(rng.uniform([0, 0], [640, 360], (4, POINTS, 2)).astype(np.float32))
    opt = torch.optim.AdamW(head.parameters(), 1e-2)
    losses = []
    for _ in range(12):
        loss = t.loss(head.raw(*parts), at)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.8 * losses[0]


def test_finder_and_head_are_joined(tmp_path):
    finder, head = Locator().eval(), PitchHead().eval()
    torch.save(finder.state_dict(), tmp_path / "f.pt")
    torch.save(head.state_dict(), tmp_path / "h.pt")
    net, x = t.join(tmp_path / "f.pt", tmp_path / "h.pt"), torch.rand(1, 3, 360, 640)
    with torch.no_grad():
        *old, pitch = net(x)
        assert all(torch.equal(a, b) for a, b in zip(old, finder(x)))
        assert torch.equal(pitch, head(*finder.body(finder.norm(x))[2:]))


def test_a_right_camera_is_no_metre_off():
    class Scene:
        size = (105, 68)
        image = staticmethod(lambda i, m: np.asarray(m) * 5 + [320, 180])
        lines = staticmethod(lambda step: [np.array([[0.0, 0], [50, 0], [90, 0]])])
        standing = staticmethod(lambda i: (np.array([[1.0, 2], [80, 0]]), np.array([[325.0, 190], [720, 180]])))

    class Camera:
        to_metres = staticmethod(lambda xy: (xy - [320, 180]) / 5 + [0.5, 0])
    players, on_lines = t.compare(Camera, Scene, 0)
    assert players == pytest.approx([0.5]) and on_lines == pytest.approx([0.5, 0.5])


def test_some_real_pictures_are_tilted():
    rng = np.random.default_rng(0)
    lean = []
    for _ in range(1000):
        m, mirror = t.another(rng)
        a, b = (m @ [[200, 440], [180, 180], [1, 1]]).T
        way = (b[:2] / b[2] - a[:2] / a[2]) * ([-1, 1] if mirror else [1, 1])
        lean.append(abs(np.degrees(np.arctan2(way[1], way[0]))))
    assert 0.08 < (np.array(lean) > 15).mean() < 0.3 and np.median(lean) < 5
