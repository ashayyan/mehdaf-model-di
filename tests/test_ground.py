import numpy as np
import pytest

from onball import ground
from onball import pitch as p
from tests.test_pitch import grid, off, picture


def pose(aim, zoom=1.8, eye=(4.0, -46.0, 9.0), size=(95.0, 60.0)):
    """A camera on a tripod that looks at a place of the pitch."""
    eye = np.array(eye)
    ahead = np.array([*aim, 0]) - eye
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right)
    turn = np.stack([right, -np.cross(right, ahead), ahead])
    h = np.diag([zoom, zoom, 1]) @ np.c_[turn[:, :2] * p.UNIT, -turn @ eye]
    return p.Camera(np.r_[(h / h[2, 2]).ravel()[:8], 0.01, 0, size])


def shown(cameras):
    return [picture(c)[::-1] for c in cameras]


def aims(count, rng):
    return zip(np.c_[rng.uniform(-42, 42, count), rng.uniform(-8, 12, count)], rng.uniform(1.2, 2.2, count))


@pytest.fixture(scope="module")
def small_pitch():
    """What is learned of a small pitch from 18 pictures and 6 more in which the finder is all wrong."""
    rng = np.random.default_rng(0)
    looks = shown(pose(aim, zoom) for aim, zoom in aims(24, rng))
    for k in range(0, 24, 4):
        looks[k] = rng.permutation(looks[k][0]), looks[k][1]
    return ground.learn(looks)


def test_place_and_size_are_learned_from_a_few_pictures(small_pitch):
    assert small_pitch[11:] == pytest.approx((95, 60), abs=0.5)
    assert small_pitch[:2] * p.UNIT == pytest.approx((4, -46), abs=0.7)
    assert np.exp(small_pitch[2]) * p.UNIT == pytest.approx(9, abs=0.4)


def test_cameras_from_everywhere_are_no_ground():
    rng = np.random.default_rng(1)
    eyes = zip(rng.uniform(-40, 40, 16), rng.uniform(-90, -42, 16), rng.uniform(5, 25, 16))
    assert ground.learn(shown(pose(aim, zoom, eye) for (aim, zoom), eye in zip(aims(16, rng), eyes))) is None
    assert ground.learn([]) is None


def test_on_a_known_ground_three_points_are_enough(small_pitch):
    true = pose((-20, 0), 2.0)
    img, heat = picture(true)
    seen = np.flatnonzero(heat.reshape(p.POINTS, -1).any(1))
    heat[seen[3:]] = 0
    assert p.Follower().add(heat, img) is None
    assert off(p.Follower(small_pitch).add(heat, img), true).max() < 0.5


def test_a_known_ground_does_not_wander(small_pitch):
    f = p.Follower(small_pitch)
    wrong = pose((10, 0), 1.6, size=(105.0, 68.0))                # marks of the usual pitch, as a finder may see them
    for _ in range(30):
        f.add(picture(wrong)[1], picture(wrong)[0])
    f.reset()
    true = pose((25, 0))
    assert off(f.add(*picture(true)[::-1]), true).max() < 0.5 and len(grid(true)) > 50


@pytest.mark.parametrize("aim", [(-25, -5), (0, 0), (25, -5)])
def test_a_tiny_pitch_is_known_as_surely_as_a_usual_one(aim):
    eye, sure = (4.0, -38.0, 10.5), []
    for size in (p.SIZE, (90.0, 45.0)):
        known = np.append(p.USUAL, size)
        known[:3], known[7:11] = [eye[0] / p.UNIT, eye[1] / p.UNIT, np.log(eye[2] / p.UNIT)], [0, 0, 0.01, 0]
        true = pose(aim, 1.4, eye, size)
        img, heat = picture(true)
        got = p.Follower(known).add(heat, img)
        assert got and off(got, true).max() < 1
        sure.append(got.sure)
    assert sure[1] > sure[0] - 0.1
