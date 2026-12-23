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
