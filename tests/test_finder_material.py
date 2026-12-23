import cv2
import numpy as np
import pytest

from training.finder_exam import cells, maps, pairs
from training.finder_material import teach, whole

GRASS, SHIRT, SHADE = (60, 140, 70), (230, 230, 230), (30, 70, 35)


class Flat:
    """A pitch seen from straight above, five pixels to the metre, on which people are drawn upright all the same."""
    size = (120.0, 68.0)

    def __init__(self, *metres):
        self.people = np.array(metres, float).reshape(-1, 2)

    def image(self, i, metres):
        return np.asarray(metres, float).reshape(-1, 2) * (5, -5) + (320, 180)

    def metres(self, i, xy):
        return (np.asarray(xy, float).reshape(-1, 2) - (320, 180)) * (0.2, -0.2)

    def standing(self, i):
        n = len(self.people)
        return self.people, self.image(i, self.people), np.zeros(n, int), np.zeros(n, bool), np.arange(n)


def answer(*boxes):
    """Outputs of the network with these boxes: x0, y0, x1, y1, heat. Nine pixels are a person here."""
    ball, player, box = np.zeros((1, 1, 90, 160)), np.zeros((1, 1, 45, 80)), np.zeros((1, 4, 45, 80))
    for x0, y0, x1, y1, heat in boxes:
        c, r = int((x0 + x1) / 16), int((y0 + y1) / 16)
        player[0, 0, r, c] = heat
        box[0, :, r, c] = (x0 + x1) / 16 - c, (y0 + y1) / 16 - r, x1 - x0, y1 - y0
    return [np.float32(o) for o in (ball, player, box)]


def at(x, y, heat, high=9, wide=5):
    """A box for somebody who stands at these metres."""
    x, y = 320 + 5 * x, 180 - 5 * y
    return x - wide / 2, y - high, x + wide / 2, y, heat


def cell(x, y):
    return int((180 - 5 * y - 4.5) // 8), int((320 + 5 * x) // 8)


def test_a_picture_says_who_is_there_and_who_is_not():
    scene, image = Flat((10, 10), (-20, 5), (30, -20)), np.full((360, 640, 3), GRASS, np.uint8)
    found = answer(at(10.4, 10, .7), at(-20, 5.3, .6), at(-5, -15, .6), at(60, 3.66, .5), at(20, 25, .2))
    boxes, care = teach(found, scene, 0, image)
    assert sorted(boxes[:, 0].round()) == [round(320 - 100 - 2.5), round(320 + 52 - 2.5)]
    assert care[cell(0, 0)] and care[cell(-40, 20)]                    # empty grass: nobody
    assert care[cell(60, 3.66)]                                        # a goalpost: nobody
    assert not care[cell(-5, -15)] and not care[cell(20, 25)]          # may be the referee
    assert not care[cell(30, -20)]                                     # a player whom the finder did not see
    assert not care[0, 40] and not care[44, 40]                        # beyond the lines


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


def test_answers_of_the_network_survive_being_kept():
    outputs = answer(at(10, 10, .7), at(-20, 5, .6))
    outputs[0][0, 0, 5, 7] = 0.5
    for a, b in zip(outputs, maps(*cells(*outputs))):
        np.testing.assert_allclose(a, b)


def test_boxes_and_players_are_paired_by_their_feet():
    boxes = np.array([at(20, 5, .9), at(10, 10, .9), at(-40, -20, .9)])
    a, b, shown = pairs(boxes, Flat((10, 10.5), (20, 5), (90, 0)), 0)
    assert dict(zip(a.tolist(), b.tolist())) == {0: 1, 1: 0} and shown.tolist() == [True, True, False]
