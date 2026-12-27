import numpy as np

from onball.tracks import Tracker, is_cut

GRASS, RED, BLUE = (60, 120, 50), (200, 30, 40), (30, 60, 200)


def draw(players):
    """players: [(x, y, colour)] centres; later ones are drawn in front. Returns the image and all boxes."""
    image = np.full((360, 640, 3), GRASS, np.uint8)
    for x, y, colour in players:
        image[y - 14:y + 14, x - 5:x + 5] = colour
    boxes = np.array([[x - 6, y - 15, x + 6, y + 15, 0.9] for x, y, _ in players], np.float32).reshape(-1, 5)
    return image, boxes


def test_ids_survive_a_crossing_of_different_colours():
    tracker, seen = Tracker(), []
    for t in range(40):
        red, blue = 200 + 4 * t, 356 - 4 * t
        image, boxes = draw([(red, 180, RED), (blue, 182, BLUE)])
        if abs(red - blue) < 10:                    # only the one in front is found
            boxes = boxes[1:]
        elif t % 2:                                 # the order of the boxes means nothing
            boxes = boxes[::-1]
        ids = tracker.update(boxes, image)
        if len(ids) == 2:
            seen.append(tuple(ids if boxes[0, 0] == red - 6 else ids[::-1]))
    assert len(seen) > 30 and set(seen) == {seen[0]} and seen[0][0] != seen[0][1]


def test_found_again_within_two_seconds_nearby_with_the_same_colour():
    def second_id(gap, x, colour):
        tracker = Tracker()
        for _ in range(5):
            image, boxes = draw([(300, 180, RED)])
            first = tracker.update(boxes, image)[0]
        empty, none = draw([])
        for _ in range(gap):
            assert len(tracker.update(none, empty)) == 0
        image, boxes = draw([(x, 180, colour)])
        return tracker.update(boxes, image)[0] == first
    assert second_id(20, 320, RED)
    assert not second_id(40, 320, RED)
    assert not second_id(20, 320, BLUE)
    assert not second_id(20, 500, RED)


def test_reset_starts_new_ids_and_never_reuses_old_ones():
    tracker = Tracker()
    image, boxes = draw([(300, 180, RED), (400, 180, BLUE)])
    old = set(tracker.update(boxes, image))
    assert set(tracker.update(boxes, image)) == old
    tracker.reset()
    assert not old & set(tracker.update(boxes, image))


def test_camera_pan_keeps_ids():
    tracker, seen = Tracker(), []
    for t in range(20):
        shift = min(t * t // 2, 12 * t)
        image, boxes = draw([(100 + 30 * i + shift, 100 + 40 * (i % 3), RED if i % 2 else BLUE) for i in range(8)])
        seen.append(tuple(tracker.update(boxes, image)))
    assert set(seen) == {seen[0]}


def test_colours_follow_the_boxes():
    tracker = Tracker()
    image, boxes = draw([(300, 180, RED), (400, 180, BLUE)])
    tracker.update(boxes, image)
    assert tracker.colours.shape == (2, 3)
    assert tracker.colours[0, 1] > 50 and tracker.colours[1, 2] < -50        # red is +a, blue is -b


def texture(seed, tint):
    rng = np.random.default_rng(seed)
    small = np.clip(rng.normal(tint, 25, (23, 45, 3)), 0, 255).astype(np.uint8)
    return np.kron(small, np.ones((16, 16, 1), np.uint8))[:360]


def test_cut_is_seen_and_a_pan_is_not():
    wide = texture(0, GRASS)
    assert is_cut(wide[:, :640], texture(1, (120, 90, 80))[:, :640])
    assert is_cut(wide[:, :640], texture(2, GRASS)[:, :640])           # the same pitch from another camera
    assert not is_cut(wide[:, :640], wide[:, 30:670])
    plain = np.full((360, 640, 3), GRASS, np.uint8)
    assert not is_cut(plain, plain + 4)                                # a cloud over plain grass
    assert not is_cut(None, wide[:, :640])


def follow(steps):
    """Ids of each update; a step is (players as for draw(), which of them are second)."""
    tracker, out = Tracker(), []
    for players, second in steps:
        image, boxes = draw(players)
        out.append(tracker.update(boxes, image, np.array(second, bool)).tolist())
    return out


def test_a_second_box_goes_on_with_somebody_who_was_followed():
    """Blue walks behind red: the finder shows him in a second box only."""
    apart = [([(300, 180, RED), (330 - t, 180, BLUE)], [False, False]) for t in range(20)]
    behind = [([(300, 180, RED), (310 - t % 2, 180, BLUE)], [False, True]) for t in range(10)]
    ids = follow(apart + behind)
    assert all(i == ids[0] for i in ids) and -1 not in ids[0]


def test_a_second_box_is_nobody_new():
    alone = [([(300, 180, RED)], [False])] * 20
    twice = [([(300, 180, RED), (306, 180, RED)], [False, True])] * 10
    ids = follow(alone + twice + alone)
    assert ids[:20] == ids[30:] and all(i == [ids[0][0], -1] for i in ids[20:30])


def test_a_second_box_takes_nobody_who_is_far_or_was_hardly_seen():
    both, one = [(300, 180, RED), (330, 180, BLUE)], [(300, 180, RED)]
    for before, x in ((20, 342), (11, 330)):
        ids = follow([(both, [False, False])] * before + [(one, [False])] * 2 + [([one[0], (x, 180, BLUE)], [False, True])])
        assert ids[-1] == [ids[0][0], -1], (before, x)
    for before, x in ((20, 339), (12, 332)):
        ids = follow([(both, [False, False])] * before + [(one, [False])] * 2 + [([one[0], (x, 180, BLUE)], [False, True])])
        assert ids[-1] == ids[0], (before, x)


def test_a_usual_box_comes_before_a_second_one():
    both = [(300, 180, RED), (330, 180, BLUE)]
    ids = follow([(both, [False, False])] * 20 + [([*both, (331, 181, BLUE)], [False, False, True])] * 5)
    assert all(i == [*ids[0], -1] for i in ids[20:])
