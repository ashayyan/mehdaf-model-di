import numpy as np
import pytest

from sim.camera import player_boxes, project

W, H = 640, 360


def pose(fov=30.0):
    """Camera 40 m behind and 20 m above the origin, aimed at the origin."""
    a = np.arctan2(40, 20) / 2
    return np.array([np.sin(a), 0, 0, np.cos(a), 0, -40, 20, fov])


def test_aimed_point_is_the_image_centre():
    assert project(pose(), [[0, 0, 0]], W, H)[0] == pytest.approx([W / 2, H / 2], abs=1e-3)


def test_right_is_right_and_up_is_up():
    right, up = project(pose(), [[2, 0, 0], [0, 0, 2]], W, H)
    assert right[0] > W / 2 and right[1] == pytest.approx(H / 2, abs=1e-3)
    assert up[1] < H / 2


def test_vertical_field_of_view_sets_the_scale():
    d = np.hypot(40, 20)
    x = project(pose(30), [[1, 0, 0]], W, H)[0, 0]
    assert x - W / 2 == pytest.approx(H / 2 / np.tan(np.radians(15)) / d, rel=1e-4)


def test_point_behind_the_camera_is_nan():
    assert np.isnan(project(pose(), [[0, -100, 20]], W, H)).all()


def test_player_box_stands_on_the_feet_position():
    x0, y0, x1, y1 = player_boxes(pose(), [[3, 1]], W, H)[0]
    foot = project(pose(), [[3, 1, 0]], W, H)[0]
    assert (x0 + x1) / 2 == pytest.approx(foot[0], abs=1.5)
    assert y0 < foot[1] - 10 and y1 >= foot[1]
