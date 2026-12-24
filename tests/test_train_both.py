import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
torch.set_num_threads(2)
from onball.nets import PitchFinder  # noqa: E402
from onball.pitch import POINTS  # noqa: E402
from training import train_both as t  # noqa: E402
from training.grounds import store  # noqa: E402
from training.train_locator import targets  # noqa: E402


def test_painted_and_real_pictures_teach_the_pitch(tmp_path):
    store(tmp_path, 0, 2)
    raw = cv2.imencode(".jpg", np.full((360, 640, 3), 200, np.uint8))[1]
    nowhere = np.full((POINTS, 2), np.nan)
    seen = [x for x, _ in zip(t.Pitches(tmp_path, [(raw, nowhere)]), range(40))]
    assert all(img.shape == (3, 360, 640) and img.dtype == np.uint8 and at.shape == (POINTS, 2) for img, at in seen)
    assert 8 < sum(np.isfinite(at).any() for _, at in seen) < 32


def test_pictures_with_a_known_camera_teach_the_pitch(tmp_path):
    seen, at = np.full((2, 360, 640, 3), 90, np.uint8), np.full((2, POINTS, 2), np.nan)
    at[1, 7] = 300, 200
    t.train_pitch.keep(tmp_path / "ground.npz", [cv2.imencode(".jpg", x)[1] for x in seen], at)
    jobs = t.train_pitch.kept(tmp_path)
    assert len(jobs) == 2 and np.isnan(jobs[0][1]).all() and tuple(jobs[1][1][7]) == (300, 200)
    assert cv2.imdecode(jobs[1][0], 1).shape == (360, 640, 3)
    (tmp_path / "painted").mkdir()
    store(tmp_path / "painted", 0, 2)
    nowhere = np.full((POINTS, 2), np.nan)
    marked = [(jobs[1][0], np.where(np.arange(POINTS)[:, None] < 40, (320, 180), nowhere))]
    many = [np.isfinite(at).any() for _, (_, at) in zip(range(60), t.Pitches(tmp_path / "painted", [(jobs[0][0], nowhere)], 0, marked))]
    assert 30 < sum(many) < 57                                     # painted and known ones show the pitch, the rest does not


def test_the_eyes_learn_from_the_pitch_too():
    torch.manual_seed(0)
    net = PitchFinder()
    b, p, box, on = targets((100, 60), np.array([[100, 50, 112, 80]], float), (320, 192))
    batch = [torch.from_numpy(np.stack([x] * 2)) for x in (np.zeros((3, 192, 320), np.uint8), b, p, box, on)]
    batch += [torch.tensor([[100, 60.0]] * 2), torch.ones(2, 2)]
    at = torch.full((1, POINTS, 2), float("nan"))
    at[0, 3] = torch.tensor([200.0, 100])
    before = [x.clone() for x in net.body.buffers()]
    parts = t.loss_fn(net, batch, (torch.randint(0, 255, (1, 3, 360, 640), dtype=torch.uint8), at))
    assert len(parts) == 4 and net.body.training and any((x != y).any() for x, y in zip(before, net.body.buffers()))
    parts[3].backward()
    assert next(net.body.parameters()).grad.abs().sum() > 0
    assert net.ball[-1].weight.grad is None                       # the pitch pictures say nothing about ball and players
    with torch.no_grad():
        assert t._Three(net)(torch.zeros(1, 3, 192, 320))[0].shape[1] == 1
