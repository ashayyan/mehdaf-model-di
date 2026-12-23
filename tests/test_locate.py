import numpy as np
import pytest

from onball.locate import LAG, BallPath, crops, decode, smooth_ball


def heads(n=1):
    return (np.zeros((n, 1, 90, 160), np.float32), np.zeros((n, 1, 45, 80), np.float32),
            np.zeros((n, 4, 45, 80), np.float32))


def seen(*places):
    return {"ball": np.array(places, float).reshape(-1, 3), "players": np.zeros((0, 5), np.float32)}


LOST = seen()


def test_decode_finds_known_ball_and_boxes():
    ball, player, box = heads(2)
    ball[1, 0, 30, 100] = 0.8
    player[1, 0, 10, 20], player[1, 0, 10, 21] = 0.9, 0.7    # the weaker neighbour is the same player
    box[1, :, 10, 20] = 0.5, 0.25, 12, 30
    box[1, :, 10, 21] = 0.5, 0.25, 12, 30
    player[1, 0, 40, 70] = 0.6
    box[1, :, 40, 70] = 0.0, 0.0, 10, 20
    nothing, found = decode(ball, player, box)
    assert nothing["ball"].shape == (0, 3) and nothing["players"].shape == (0, 5)
    np.testing.assert_allclose(found["ball"], [(402, 122, 0.8)], atol=1e-4)
    np.testing.assert_allclose(found["players"], [[158, 67, 170, 97, 0.9], [555, 310, 565, 330, 0.6]], atol=1e-4)


def test_decode_reads_the_ball_between_cells():
    ball, player, box = heads()
    ball[0, 0, 30, 100] = ball[0, 0, 30, 101] = 0.6
    (x, y, _), = decode(ball, player, box)[0]["ball"]
    assert abs(x - 404) < 0.01 and abs(y - 122) < 0.01


def test_overlapping_boxes_of_one_player_become_one():
    ball, player, box = heads()
    player[0, 0, 10, 20], player[0, 0, 12, 20] = 0.9, 0.8
    box[0, :, 10, 20] = 0, 0, 20, 60
    box[0, :, 12, 20] = 0, -1.5, 20, 60
    assert len(decode(ball, player, box)[0]["players"]) == 1


def test_decode_gives_the_best_places_for_the_ball_first():
    ball, player, box = heads()
    for k in range(9):
        ball[0, 0, 10, 10 + 15 * k] = 0.1 * (k + 1)
    places = decode(ball, player, box)[0]["ball"]
    assert len(places) == 6 and list(places[:, 2]) == sorted(places[:, 2], reverse=True)
    np.testing.assert_allclose(places[0], (522, 42, 0.9), atol=1e-4)


def test_short_gaps_are_bridged_and_long_ones_held():
    path = smooth_ball([seen((100, 50, .9))] + [LOST] * 5 + [seen((160, 80, .9))] + [LOST] * 10 + [seen((200, 80, .9))])
    np.testing.assert_allclose(path[3], (130, 65, 0.45, 1), atol=1e-4)
    np.testing.assert_allclose(path[7:17], [(160, 80, 0, 0)] * 10)     # held at the last known place
    np.testing.assert_allclose(path[17], (200, 80, 0.9, 1), atol=1e-4)


def test_a_short_jump_is_dropped_but_a_cut_is_followed():
    near, far = [seen((100 + 4 * i, 50, .9)) for i in range(9)], [seen((500, 300, .9))]
    path = smooth_ball(near[:4] + far + near[5:])
    np.testing.assert_allclose(path[4], (116, 50, 0.45, 1), atol=1e-4)
    path = smooth_ball(near + far * 9)
    np.testing.assert_allclose(path[9:], [(500, 300, 0.9, 1)] * 9, atol=1e-4)


def test_the_moving_ball_wins_over_brighter_places_that_come_and_go():
    rng, dets = np.random.default_rng(0), []
    for t in range(100):
        dets.append(seen((*rng.uniform((0, 0), (640, 360)), 0.8), (50 + 5 * t, 100, 0.4)))
    path = smooth_ball(dets)
    assert (np.abs(path[:, :2] - [(50 + 5 * t, 100) for t in range(100)]).max(1) < 1).mean() > 0.95


@pytest.mark.parametrize("step, sure, spot", [(25, .95, None), (15, .6, None), (40, .95, None), (20, .9, .5), (25, .9, .3)])
def test_a_fast_ball_is_followed_even_past_a_spot_that_looks_like_a_ball(step, sure, spot):
    x = np.r_[np.full(20, 20.0), 20 + step * np.arange(1, 15), np.full(20, 20.0 + step * 14)]
    dets = [seen(*sorted([(a, 100, sure)] + ([(300, 300, spot)] if spot else []), key=lambda p: -p[2])) for a in x]
    path = smooth_ball(dets)
    assert (np.abs(path[:, 0] - x) < 1).sum() >= len(x) - 1 and path[:, 3].sum() >= len(x) - 1


def test_before_the_ball_is_ever_seen():
    path = smooth_ball([LOST] * 20 + [seen((10, 20, .9))])
    np.testing.assert_allclose(path[0], (320, 180, 0, 0))
    assert smooth_ball([]).shape == (0, 4)


def test_the_path_does_not_depend_on_how_many_images_come_at_once():
    rng = np.random.default_rng(0)
    dets = [seen(*[(*rng.uniform(0, 300, 2), rng.random()) for _ in range(rng.integers(0, 4))]) for _ in range(300)]
    whole, path, parts = smooth_ball(dets), BallPath(), []
    for start in range(0, 300, 7):
        parts.append(path.add(dets[start:start + 7]))
        assert sum(map(len, parts)) == max(min(start + 7, 300) - LAG, 0)
    np.testing.assert_allclose(np.concatenate([*parts, path.finish()]), whole)


def test_crops_stay_inside_the_image_and_keep_their_scale():
    image = np.random.default_rng(0).integers(0, 255, (360, 640, 3), np.uint8)
    crop, over = crops(image, (320.2, 180.4))
    assert crop.dtype == over.dtype == np.uint8 and over.shape == (112, 200, 3)
    np.testing.assert_array_equal(crop, image[116:244, 256:384])
    np.testing.assert_array_equal(crops(image, (-50, 1000))[0], image[232:, :128])
    np.testing.assert_array_equal(crops(image, (639, 0))[0], image[:128, 512:])
    assert crop.base is None                                 # a view would keep the whole image in memory
