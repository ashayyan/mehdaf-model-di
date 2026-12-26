import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from onball.nets import RoleFinder  # noqa: E402
from training import ball_heat  # noqa: E402


def logit(p):
    return np.log(p / (1 - p))


def test_only_how_sure_the_ball_is_changes():
    torch.manual_seed(0)
    net, x = RoleFinder().eval(), torch.rand(1, 3, 360, 640)
    other = RoleFinder().eval()
    other.load_state_dict(ball_heat.turned(net.state_dict(), 1.3, 2.0))
    with torch.no_grad():
        before, after = net(x), other(x)
    assert all(torch.equal(a, b) for a, b in zip(before[1:], after[1:]))
    assert logit(after[0].numpy()) == pytest.approx(logit(before[0].numpy()) * 1.3 + 2, abs=1e-2)
    assert after[0].argmax() == before[0].argmax()


def test_heat_is_turned_as_the_network_will_do_it():
    balls = np.array([[10, 20, 0.5], [30, 40, 0.1]])
    out = ball_heat.hotter(balls, 1.3, 2.0)
    assert out[:, :2].tolist() == balls[:, :2].tolist()
    assert logit(out[:, 2]) == pytest.approx(logit(balls[:, 2]) * 1.3 + 2)
    assert ball_heat.hotter(np.zeros((0, 3)), 1.3, 2.0).shape == (0, 3)


def test_the_most_right_places_that_are_not_more_often_wrong_than_before():
    before = 0.96, 0.027
    tried = {(1, 0): (0.91, 0.018), (1, 1.5): (0.964, 0.026), (1.3, 2): (0.965, 0.024), (1, 2): (0.97, 0.032)}
    assert ball_heat.best(tried, before) == (1.3, 2)
    assert ball_heat.best({(1, 0): (0.9, 0.04), (1, 1): (0.95, 0.05)}, before) == (1, 0)      # none: the least wrong
