import numpy as np
import pytest

from training.teacher import (MOST, PASSES, choose, correct, label, merge, open_cells, overlaps, pack, small, starts, tiles,
                              uncut)


def test_tiles_cover_the_rows_they_are_for_and_overlap():
    assert starts(500, 640, 100) == [0]
    for w, h, overlap, scale, rows in PASSES:
        seen = np.zeros((1080, 1920), bool)
        for x, y, tw, th, _ in tiles(1920, 1080, [(w, h, overlap, scale, rows)]):
            assert 0 <= x and 0 <= y and x + tw <= 1920 and y + th <= 1080
            seen[y:y + th, x:x + tw] = True
        assert seen[int(rows[0] * 1080):int(rows[1] * 1080)].all()
    x = starts(1920, 720, 110)
    assert all(a + 720 - b >= 110 for a, b in zip(x, x[1:]))


def test_a_person_cut_by_the_side_of_a_tile_is_left_to_the_next_tile():
    boxes = np.array([[700, 300, 719, 340], [600, 300, 630, 340], [0, 300, 20, 340]], float)
    assert uncut(boxes, (0, 200, 720, 368, 1.5), 1920, 1080).tolist() == [False, True, True]
    assert uncut(np.array([[1900, 300, 1920, 340.]]), (1200, 200, 720, 368, 1.5), 1920, 1080).all()


def test_merge_keeps_one_box_per_person_also_in_a_crowd():
    found = np.array([[100, 100, 130, 190, .9, 0], [101, 101, 131, 188, .8, 1],      # one person in two tiles
                      [112, 104, 142, 196, .7, 1],                                  # another one close behind
                      [100, 100, 130, 140, .6, 2]], np.float32)                      # the upper half of the first
    kept = merge(found)
    assert kept[:, 4].tolist() == pytest.approx([.9, .7])
    assert merge(found[:0]).shape == (0, 5)


def test_overlaps():
    iou, part = overlaps([[0, 0, 10, 10]], [[5, 0, 15, 10], [2, 2, 4, 4], [20, 0, 30, 10]])
    assert iou[0].round(3).tolist() == [.333, .04, 0] and part[0].tolist() == [.5, 1, 0]


def test_small_uses_pixel_centres():
    assert np.allclose(small([[0, 0], [1919, 1079]]), [[-1 / 3, -1 / 3], [639 + 1 / 3, 359 + 1 / 3]])
    assert np.allclose(small([[1, 1, 4, 4]]), [[0, 0, 1, 1]])


def test_choose_teaches_only_sure_people_near_the_pitch():
    rows = np.array([[0, 50, 10, 90, .9], [2, 52, 9, 70, .3], [50, 50, 60, 90, .3], [70, 0, 80, 20, .8], [90, 0, 95, 9, .3]])
    sure, maybe = choose(rows, lambda r: r[:, 3] > 30)
    assert sure[:, 0].tolist() == [0]                  # the faint part of the first person is no question
    assert maybe[:, 0].tolist() == [50, 70]            # a faint one near the pitch, a sure one far from it


def test_open_cells_keep_the_middle_of_sure_people_closed():
    cells = open_cells([[16, 8, 30, 30]], [[17, 9, 30, 23]])
    assert cells.shape == (45, 80) and np.argwhere(cells).tolist() == [[1, 2], [1, 3], [2, 2], [3, 2], [3, 3]]


def test_correct():
    boxes = [[0, 0, 10, 10], [4, 0, 14, 10]]
    assert correct(boxes, [(9, 5)], [[50, 50, 60, 70]]).tolist() == [[0, 0, 10, 10], [50, 50, 60, 70]]
    assert len(correct(boxes)) == 2
    with pytest.raises(ValueError):
        correct(boxes, [(30, 5)])


def test_pack():
    clip = pack([np.zeros((0, 4)), [[1, 2, 3, 4]]], [[np.nan, np.nan], [5, 6]], [True, True], np.zeros((2, 45, 80)))
    assert clip["boxes"].shape == (2, MOST, 4) and np.isnan(clip["boxes"][0]).all() and clip["boxes"][1, 0].tolist() == [1, 2, 3, 4]
    assert clip["open"].dtype == bool and clip["ball"].shape == (2, 2)
    with pytest.raises(ValueError):
        pack([np.zeros((MOST + 1, 4))], [[1, 1]], [True], np.zeros((1, 45, 80)))


def test_label_of_one_picture():
    people = np.array([[300, 300, 330, 390, .9, 0], [301, 301, 331, 389, .8, 1], [600, 90, 612, 120, .9, 1]], np.float32)
    ball = np.array([[96, 96, 108, 108, .7, 0]], np.float32)
    boxes, place, known, cells = label(people, ball, (1920, 1080), far=200)
    assert np.allclose(boxes, small(people[:1, :4])) and known and np.allclose(place, small([102, 102]))
    assert cells[4, 25] and not cells[15, 13]                       # the one outside is open, the player is not
    boxes, place, known, cells = label(people[:0], ball * [1, 1, 1, 1, .5, 1], (1920, 1080))
    assert boxes.shape == (0, 4) and not known and np.isnan(place).all() and not cells.any()
    clip = pack(*zip(label(people, ball, (1920, 1080)), label(people[:0], ball[:0], (1920, 1080))))
    assert np.isfinite(clip["boxes"][:, :, 0]).sum(1).tolist() == [2, 0] and clip["ball_known"].tolist() == [True, False]
    crowd = np.array([[40 * k, 500, 40 * k + 20, 550, .9 - k / 100, 0] for k in range(MOST + 3)], np.float32)
    boxes, _, _, cells = label(crowd, ball[:0], (1920, 1080))
    assert len(boxes) == MOST and cells.any() and np.allclose(boxes, small(crowd[:MOST, :4]))
