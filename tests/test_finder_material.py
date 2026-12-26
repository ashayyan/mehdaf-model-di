import cv2
import numpy as np
import pytest

from training.finder_exam import answers, cells, look, maps, pairs, tall, things
from training.finder_material import teach, whole

GRASS, SHIRT, SHADE = (60, 140, 70), (230, 230, 230), (30, 70, 35)


class Flat:
    """A pitch that looks the same size everywhere, five pixels to the metre across and three along: a person has seven."""
    size = (120.0, 68.0)

    def __init__(self, *metres):
        self.people = np.array(metres, float).reshape(-1, 2)

    def image(self, i, metres):
        return np.asarray(metres, float).reshape(-1, 2) * (5, -3) + (320, 180)

    def metres(self, i, xy):
        return (np.asarray(xy, float).reshape(-1, 2) - (320, 180)) * (1 / 5, -1 / 3)

    def standing(self, i):
        n = len(self.people)
        return self.people, self.image(i, self.people), np.zeros(n, int), np.zeros(n, bool), np.arange(n)


def answer(*boxes):
    """Outputs of the network with these boxes: x0, y0, x1, y1, heat. """
    ball, player, box = np.zeros((1, 1, 90, 160)), np.zeros((1, 1, 45, 80)), np.zeros((1, 4, 45, 80))
    for x0, y0, x1, y1, heat in boxes:
        c, r = int((x0 + x1) / 16), int((y0 + y1) / 16)
        player[0, 0, r, c] = heat
        box[0, :, r, c] = (x0 + x1) / 16 - c, (y0 + y1) / 16 - r, x1 - x0, y1 - y0
    return [np.float32(o) for o in (ball, player, box)]


def at(x, y, heat, high=7, wide=4):
    """A box for somebody who stands at these metres."""
    x, y = 320 + 5 * x, 180 - 3 * y
    return x - wide / 2, y - high, x + wide / 2, y, heat


def cell(x, y):
    return int((180 - 3 * y - 3.5) // 8), int((320 + 5 * x) // 8)


class Tilted:
    """A camera that looks down at the pitch at this angle, a thousand pixels of focal length, forty metres away."""

    def __init__(self, degrees):
        self.down = np.radians(degrees)

    def image(self, i, metres, up=0.0):
        x, y = np.asarray(metres, float).reshape(-1, 2).T
        deep = 40 + y * np.cos(self.down) - up * np.sin(self.down)
        return np.c_[320 + 1000 * x / deep, 180 - 1000 * (y * np.sin(self.down) + up * np.cos(self.down)) / deep]


@pytest.mark.parametrize("degrees", [5, 20, 45])
def test_a_person_seen_from_above_looks_shorter(degrees):
    camera, spot = Tilted(degrees), np.zeros((1, 2))
    true = camera.image(0, spot)[0, 1] - camera.image(0, spot, 1.8)[0, 1]
    assert tall(camera, 0, spot)[0] == pytest.approx(true, rel=0.05)


def test_a_picture_says_who_is_there_and_who_is_not():
    scene, image = Flat((10, 10), (-20, 5), (30, -20)), np.full((360, 640, 3), GRASS, np.uint8)
    found = answer(at(10.4, 10, .7), at(-20, 5.3, .6), at(-5, -15, .6), at(60, 3.66, .5), at(20, 25, .2))
    boxes, care = teach(found, scene, 0, image)
    assert sorted(boxes[:, 0].round()) == [320 - 100 - 2, 320 + 52 - 2]
    assert care[cell(0, 0)] and care[cell(-40, 20)]                    # empty grass: nobody
    assert care[cell(60, 3.66)]                                        # a goalpost: nobody
    assert not care[cell(-5, -15)] and not care[cell(20, 25)]          # may be the referee
    assert not care[cell(30, -20)]                                     # a player whom the finder did not see
    assert not care[0, 40] and not care[44, 40]                        # beyond the lines


def test_a_finder_of_larger_pictures_says_the_same():
    scene, image = Flat((10, 10), (-20, 5), (30, -20)), np.full((360, 640, 3), GRASS, np.uint8)
    people = [at(10.4, 10, .7), at(-20, 5.3, .6), at(-5, -15, .6), at(60, 3.66, .5), at(20, 25, .2)]
    large = [np.zeros(shape, np.float32) for shape in ((1, 1, 135, 240), (1, 1, 68, 120), (1, 4, 68, 120))]
    for x0, y0, x1, y1, sure in people:
        x, y, w, h = np.array([x0 + x1, y0 + y1, 2 * (x1 - x0), 2 * (y1 - y0)]) / 2 * 1.5
        r, c = int(y // 8), int(x // 8)
        large[1][0, 0, r, c], large[2][0, :, r, c] = sure, (x / 8 - c, y / 8 - r, w, h)
    (boxes, care), (boxes_large, care_large) = (teach(found, scene, 0, image) for found in (answer(*people), large))
    np.testing.assert_allclose(boxes_large, boxes, atol=0.01)
    np.testing.assert_array_equal(care_large, care)


def test_a_picture_from_a_break_is_left_out():
    found, image = answer(at(10, 10, .7)), np.full((360, 640, 3), GRASS, np.uint8)
    assert teach(found, Flat((10, 10), (20, 5), (30, -20), (0, 0)), 0, image) is None


def test_the_box_of_a_big_player_is_made_whole():
    image = np.full((360, 640, 3), GRASS, np.uint8)
    cv2.rectangle(image, (300, 100), (319, 169), SHIRT, -1)
    cv2.rectangle(image, (320, 164), (380, 169), SHADE, -1)            # his shadow
    assert whole(image, (302, 100, 320, 145), 70) == pytest.approx([300, 100, 320, 170], abs=1)
    assert whole(image, (302, 100, 320, 145), 120) is None             # far too small for the place where he stands
    empty = np.full((360, 640, 3), GRASS, np.uint8)
    assert whole(empty, (302, 100, 320, 172), 70).tolist() == [302, 100, 320, 172]


def test_a_shadow_or_line_that_touches_a_big_player_is_not_part_of_him():
    image = np.full((360, 640, 3), GRASS, np.uint8)
    cv2.rectangle(image, (300, 100), (319, 169), SHIRT, -1)
    cv2.line(image, (319, 166), (420, 176), (70, 70, 40), 3)           # a shadow that is a little blue
    cv2.line(image, (200, 130), (420, 140), SHIRT, 2)
    assert whole(image, (302, 100, 320, 145), 70) == pytest.approx([300, 100, 320, 170], abs=2)


def test_the_box_of_a_big_player_does_not_take_in_his_neighbour():
    image = np.full((360, 640, 3), GRASS, np.uint8)
    cv2.rectangle(image, (300, 100), (319, 169), SHIRT, -1)
    cv2.rectangle(image, (312, 80), (331, 149), (200, 60, 30), -1)     # somebody behind him
    assert whole(image, (301, 103, 319, 168), 70).tolist() == [301, 103, 319, 168]


def test_answers_of_the_network_survive_being_kept():
    outputs = answer(at(10, 10, .7), at(-20, 5, .6))
    outputs[0][0, 0, 5, 7] = 0.5
    for a, b in zip(outputs, maps(*cells(*outputs))):
        np.testing.assert_allclose(a, b)


def test_the_maps_of_a_finder_of_larger_pictures_keep_their_size():
    outputs = [np.zeros(shape, np.float32) for shape in ((1, 1, 135, 240), (1, 1, 68, 120), (1, 4, 68, 120))]
    outputs[0][0, 0, 130, 230], outputs[1][0, 0, 67, 119], outputs[2][0, :, 67, 119] = 0.5, 0.9, 7
    for a, b in zip(outputs, maps(*cells(*outputs), (960, 540)), strict=True):
        np.testing.assert_allclose(a, b)


def test_the_exam_reads_a_finder_that_marks_the_pitch_too(tmp_path, monkeypatch):
    three = answer((100, 100, 120, 160, .9))
    for more in ([], [np.ones((1, 51, 45, 80), np.float32)]):
        net = lambda x: [np.repeat(o, len(x["image"]), 0) for o in [*three, *more]]
        net.picture = 640, 360
        monkeypatch.setattr("onball.runtime.load", lambda *a, **k: net)
        monkeypatch.setattr("training.scene.pictures", lambda video, which: (np.zeros((360, 640, 3), np.uint8) for _ in which))
        look("locator.onnx", "video", np.arange(20, 30), tmp_path / "0850.npz")
        said = answers(tmp_path / "0850.npz")
        for a, b in zip(said(29), three):
            np.testing.assert_allclose(a, b)


def test_boxes_and_players_are_paired_by_their_feet():
    boxes = np.array([at(20, 5, .9), at(10, 10, .9), at(-40, -20, .9)])
    a, b, shown = pairs(boxes, Flat((10, 10.5), (20, 5), (90, 0)), 0)
    assert dict(zip(a.tolist(), b.tolist())) == {0: 1, 1: 0} and shown.tolist() == [True, True, False]


class Pitch:
    """Five pixels are one metre, the middle of the picture is the middle of the pitch."""
    size, sure = (120.0, 68.0), 0.9

    def to_metres(self, xy):
        return (np.asarray(xy, float).reshape(-1, 2) - (320, 180)) * (0.2, -0.2)


def test_a_post_or_the_bend_of_a_line_is_not_taken_for_a_person():
    rows = np.array([(613, 118, 627, 163, .5),         # stands on the foot of a goalpost
                     (358, 160, 374, 205, .4),         # its middle is where the centre circle turns
                     (358, 160, 374, 205, .7),         # a player who stands there is much surer
                     (300, 160, 316, 205, .4),         # nothing is painted here
                     (512, 158, 526, 203, .4)])        # the arc at the box
    assert things(rows, Pitch()).tolist() == [True, True, False, False, True]
    assert not things(rows, None).any() and things(np.zeros((0, 5)), Pitch()).shape == (0,)
