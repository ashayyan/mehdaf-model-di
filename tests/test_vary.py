import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import cv2
import numpy as np

from training.vary import beside, kits, shadow

GRASS, BOXES = (60, 130, 70), np.array([[100, 100, 116, 140], [200, 110, 216, 150], [300, 90, 316, 130]], float)


def picture(shirts=((40, 40, 200), (40, 40, 200), (200, 80, 40))):
    """Three people on plain grass, each with a head, a shirt and dark legs."""
    img = np.full((360, 640, 3), GRASS, np.uint8)
    for (x0, y0, x1, y1), shirt in zip(BOXES.astype(int), shirts):
        cv2.rectangle(img, (x0 + 6, y0), (x1 - 7, y0 + 5), (120, 150, 190), -1)
        cv2.rectangle(img, (x0 + 2, y0 + 6), (x1 - 3, y0 + 22), shirt, -1)
        cv2.rectangle(img, (x0 + 4, y0 + 23), (x1 - 5, y1 - 1), (30, 30, 30), -1)
    return img


def test_a_team_gets_one_new_shirt_and_the_grass_stays():
    old, new = picture(), picture()
    kits(new, BOXES, np.random.default_rng(1))
    shirts = [new[int(y0) + 14, int(x0) + 8].astype(int) for x0, y0, *_ in BOXES]
    assert np.abs(shirts[0] - (40, 40, 200)).sum() > 60 and np.array_equal(shirts[0], shirts[1])
    assert not np.array_equal(shirts[0], shirts[2])
    away = np.ones(old.shape[:2], bool)
    for x0, y0, x1, y1 in BOXES.astype(int):
        away[y0:y1, x0:x1] = False
        assert np.array_equal(new[y0 + 2, x0 + 8], old[y0 + 2, x0 + 8])              # the head
    assert np.array_equal(new[away], old[away])


def test_a_shadow_darkens_one_side_of_the_picture():
    img = np.full((360, 640, 3), GRASS, np.uint8)
    for seed in range(5):
        out = shadow(img, np.random.default_rng(seed))
        part = out[..., 1] / img[..., 1]
        assert out.dtype == np.uint8 and part.max() > 0.98 and 0.4 < part.min() < 0.85
        assert ((part > 0.98) | (part < part.min() + 0.02)).mean() > 0.9


def test_people_are_copied_half_in_front_of_others_or_half_behind_them():
    everywhere, more = np.ones((360, 640), np.uint8), 0
    for seed in range(20):
        old, new = picture(), picture()
        boxes = beside(new, BOXES, everywhere, np.random.default_rng(seed))
        assert np.array_equal(boxes[:3], BOXES)
        more += len(boxes) - 3
        inside = np.zeros(old.shape[:2], bool)
        for x0, y0, x1, y1 in boxes[3:].astype(int):
            inside[y0:y1, x0:x1] = True
            assert (new[y0:y1, x0:x1] != old[y0:y1, x0:x1]).any()
            assert any(min(x1, b[2]) > max(x0, b[0]) and min(y1, b[3]) > max(y0, b[1]) for b in BOXES)
        assert np.array_equal(new[~inside], old[~inside])
    assert more > 20


def test_nobody_is_copied_to_where_nobody_can_say_who_stands_there():
    img = picture()
    assert len(beside(img, BOXES, np.zeros((360, 640), np.uint8), np.random.default_rng(0))) == 3
    assert np.array_equal(img, picture())
    assert len(beside(img, np.zeros((0, 4)), np.ones((360, 640), np.uint8), np.random.default_rng(0))) == 0


def test_the_ball_is_neither_copied_nor_covered():
    everywhere, ball, more = np.ones((360, 640), np.uint8), np.array([117.0, 138.0]), 0
    for seed in range(40):
        old, new = picture(), picture()
        for img in (old, new):
            cv2.circle(img, (117, 138), 3, (250, 250, 250), -1)
        boxes = beside(new, BOXES, everywhere, np.random.default_rng(seed), ball=ball)
        more += len(boxes) - 3
        white = [(img.min(2) > 230) for img in (old, new)]
        assert np.array_equal(*white)
    assert more > 20


def test_a_box_without_height_is_left_alone():
    img, flat = picture(), np.array([[100, 100, 116, 100]], float)
    assert np.array_equal(beside(img, flat, np.ones((360, 640), np.uint8), np.random.default_rng(0)), flat)
