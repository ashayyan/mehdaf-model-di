import numpy as np
import pytest

from onball.closer import CROP, SHARPEST, CloserLook, cut, size_for


def test_a_person_fills_the_same_part_of_the_picture_however_far_away():
    for scale in (1, 2, 3):
        image = np.zeros((360 * scale, 640 * scale, 3), np.uint8)
        image[100 * scale:140 * scale, 200 * scale:216 * scale] = 255, 120, 0
        crop = cut(image, (200, 100, 216, 140))
        assert crop.shape == (*CROP, 3)
        there = crop[..., 0] > 127
        rows, columns = np.flatnonzero(there.any(1)), np.flatnonzero(there.any(0))
        assert len(rows) == pytest.approx(CROP[0] / 1.4, abs=3) and rows.mean() == pytest.approx(CROP[0] / 2, abs=1.5)
        assert len(columns) == pytest.approx(CROP[0] / 1.4 * 16 / 40, abs=3)
        assert columns.mean() == pytest.approx(CROP[1] / 2, abs=1.5)
        assert crop[CROP[0] // 2, CROP[1] // 2].tolist() == [255, 120, 0]


def test_somebody_at_the_edge_or_hardly_there_still_gives_a_picture():
    image = np.full((360, 640, 3), 90, np.uint8)
    for box in ((-8, -10, 8, 30), (630, 340, 650, 370), (50, 50, 50, 50)):
        assert (cut(image, box) == 90).all()


def test_the_closer_look_is_as_sharp_as_the_video_but_no_sharper_than_was_learned():
    assert size_for(1920, 1080) == (1920, 1080) and size_for(1280, 720) == (1280, 720)
    assert size_for(3840, 2160) == (640 * SHARPEST, 360 * SHARPEST)
    assert size_for(320, 180) == (640, 360)
    assert size_for(1440, 1080) == (1920, 1080)          # with bars at the sides, as the finder's picture has


def test_everybody_gets_chances_a_few_at_a_time():
    asked = []

    def net(inputs):
        x = inputs["person"]
        asked.append(x.shape)
        assert x.dtype == np.float32 and 0 <= x.min() and x.max() <= 1
        return [np.c_[x[:, 2].mean((1, 2)), x[:, 0].mean((1, 2)), np.zeros((len(x), 2))] * 1000]       # blue first: BGR inside
    image = np.zeros((360, 640, 3), np.uint8)
    image[:, :320, 0] = 255
    image[:, 320:, 2] = 255
    boxes = np.array([(100, 100, 116, 140, 0.8), (500, 100, 516, 140, 0.8)] * 40)
    chances = CloserLook(net)(image, boxes)
    assert chances.shape == (80, 4) and chances.sum(1) == pytest.approx(1)
    assert (chances[::2].argmax(1) == 0).all() and (chances[1::2].argmax(1) == 1).all()
    assert sum(s[0] for s in asked) == 80 and max(s[0] for s in asked) <= 32 and asked[0][1:] == (3, *CROP)
    assert CloserLook(net)(image, boxes[:0]).shape == (0, 4)
