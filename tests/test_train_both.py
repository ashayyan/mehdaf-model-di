import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
torch.set_num_threads(2)
from onball.nets import BIG, PitchFinder, RoleFinder  # noqa: E402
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


def test_a_bigger_finder_starts_from_published_weights_and_the_answers_of_the_small_one(tmp_path):
    torch.manual_seed(0)
    small, published = PitchFinder().state_dict(), PitchFinder(body=BIG).body.state_dict()
    torch.save(published, tmp_path / "body.pt")
    net = t.beginning(small, tmp_path / "body.pt").state_dict()
    assert all(torch.equal(net[f"body.{k}"], v) for k, v in published.items())
    for name in ("ball.1.weight", "player.1.bias", "pitch.mix8.2.weight"):
        assert torch.equal(net[name], small[name])
    assert net["lat.3.weight"].shape[1] == 960
    assert all(torch.equal(v, small[k]) for k, v in t.beginning(small).state_dict().items())


def test_the_mean_of_the_weights_follows_the_training_slowly():
    net = torch.nn.BatchNorm1d(2)
    mean = t.Mean(net)
    for step in range(1, 51):
        with torch.no_grad():
            net.weight.fill_(5.0 if step > 40 else 1.0)
        net.num_batches_tracked += 1                               # not a weight: taken as it is
        mean.add(net, step)
    got = mean.weights(net)
    assert 1.5 < float(got["weight"][0]) < 4.8 and int(got["num_batches_tracked"]) == 50
    assert net.weight.tolist() == [5, 5]                           # the training itself goes on from where it was


def test_a_big_finder_goes_on_from_all_it_has_learned(tmp_path):
    torch.manual_seed(0)
    big, published = PitchFinder(body=BIG).state_dict(), PitchFinder(body=BIG).body.state_dict()
    torch.save(published, tmp_path / "body.pt")
    for body in (None, tmp_path / "body.pt"):                     # what it learned is worth more than where it once began
        net = t.beginning(big, body).state_dict()
        assert net.keys() == big.keys() and all(torch.equal(net[k], v) for k, v in big.items())


def test_a_finder_that_sees_roles_in_larger_pictures_goes_on():
    old = RoleFinder(frame=(960, 540)).state_dict()
    net = t.beginning(old)
    assert net.size == (960, 540) and all(torch.equal(net.state_dict()[k], v) for k, v in old.items())


def test_weights_that_do_not_fit_are_not_left_out_silently():
    old = PitchFinder().state_dict()
    old["ball.1.weight"] = old["ball.1.weight"][:, :5]
    with pytest.raises(RuntimeError):
        t.beginning(old)
    without = {k: v for k, v in PitchFinder().state_dict().items() if not k.startswith("pitch.")}
    net = t.beginning(without).state_dict()                       # a finder that never saw a pitch may begin
    assert all(torch.equal(net[k], v) for k, v in without.items())
