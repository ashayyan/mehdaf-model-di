from functools import lru_cache

import cv2
import numpy as np
import pytest

from onball.pitch import FLIP, LEAN, points
from onball.schema import FRAME_H, FRAME_W
from training.grounds import camera, ground, store


@lru_cache(None)
def seen(seed):
    return ground(np.random.default_rng(seed))


def test_a_ground_comes_out_the_same_for_the_same_seed():
    a, b = seen(3), ground(np.random.default_rng(3))
    assert a[0].shape == (FRAME_H, FRAME_W, 3) and a[0].dtype == np.uint8
    assert (a[0] == b[0]).all()
    np.testing.assert_array_equal(a[1], b[1])
    assert (a[0] != seen(4)[0]).any()


def test_points_lie_where_the_camera_has_them():
    for seed in range(30):
        _, at, camera = seen(seed)
        assert at.shape == points().shape
        there = np.isfinite(at[:, 0])
        np.testing.assert_allclose(at[there], camera.to_image(points(camera.size))[there], atol=1e-3)
        assert ((at[there] >= 0) & (at[there] < [FRAME_W, FRAME_H])).all()


def test_the_lines_are_painted_where_the_points_are():
    """On an empty ground the paint at the corners of the penalty area is brighter than the grass around it."""
    brighter = []
    for seed in range(60):
        image, at, camera = ground(np.random.default_rng(seed), people=0, clutter=False)
        grey = image.astype(float).mean(2)
        for x, y in at[[10, 11, 28, 29]]:
            if np.isfinite(x) and 12 < x < FRAME_W - 12 and 12 < y < FRAME_H - 12:
                r, c = int(round(y)), int(round(x))
                near = grey[r - 10:r + 11, c - 10:c + 11]
                brighter.append(grey[r - 1:r + 2, c - 1:c + 2].max() - np.median(near))
    assert len(brighter) > 30
    assert np.mean(np.array(brighter) > 5) > 0.8


def test_grounds_are_seen_in_many_ways():
    cameras = [seen(s)[2] for s in range(60)]
    marks = [np.isfinite(seen(s)[1][:, 0]).sum() for s in range(60)]
    length, width = np.array([c.size for c in cameras]).T
    assert length.min() < 98 and length.max() > 108 and width.min() < 62 and width.max() > 70
    assert np.mean(np.array(marks) >= 5) > 0.7            # most show enough to find a camera


@pytest.mark.parametrize("seed", range(3))
def test_nothing_of_the_pitch_shines_through_a_person(seed):
    """People and things stand in front: pictures with and without them differ, the points stay."""
    a, b = (ground(np.random.default_rng(seed), people=n, clutter=False) for n in (0, 20))
    assert (a[0] != b[0]).any()
    np.testing.assert_array_equal(a[1], b[1])


def test_stored_grounds_can_be_read_again(tmp_path):
    store(tmp_path, 5, 2)
    z = np.load(tmp_path / "000005.npz")
    second = cv2.imdecode(z["blob"][z["ends"][0]:z["ends"][1]], 1)
    assert np.abs(second.astype(float) - seen(6)[0]).mean() < 12
    np.testing.assert_allclose(z["at"][1], seen(6)[1], atol=1e-3)
    assert len(list(tmp_path.iterdir())) == 1


def test_painted_grounds_reach_the_training_through_the_finder(tmp_path):
    """Half of them are mirrored: the points change sides and names with the picture."""
    torch = pytest.importorskip("torch")
    from onball.nets import Locator
    from training.train_pitch import Grounds
    store(tmp_path, 0, 3)
    net = Locator().eval()
    layers, at = Grounds(tmp_path, net).batch(16, np.random.default_rng(0))
    assert [tuple(x.shape) for x in layers] == [(16, 24, 45, 80), (16, 48, 23, 40), (16, 576, 12, 20)]
    assert not any(x.requires_grad for x in layers)
    as_painted = [np.isclose(row, seen(s)[1], atol=1e-3, equal_nan=True).all() for row in at.numpy() for s in range(3)]
    mirrored = [np.isclose(row[FLIP] * [-1, 1] + [FRAME_W - 1, 0], seen(s)[1], atol=1e-3, equal_nan=True).all() for row in at.numpy() for s in range(3)]
    assert sum(as_painted) + sum(mirrored) == 16 and 0 < sum(mirrored) < 16


def test_some_cameras_lean_and_most_stand_straight():
    rng = np.random.default_rng(0)
    lean = np.degrees(np.abs([camera(rng)[LEAN] for _ in range(1000)]))
    assert 0.1 < (lean > 15).mean() < 0.3 and 25 < lean.max() < 32 and np.median(lean) < 4
