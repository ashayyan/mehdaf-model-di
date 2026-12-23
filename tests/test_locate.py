import numpy as np

from onball.locate import MARGIN, crops, decode, smooth_ball


def heads(n=1):
    return (np.zeros((n, 1, 90, 160), np.float32), np.zeros((n, 1, 45, 80), np.float32),
            np.zeros((n, 4, 45, 80), np.float32))


def seen(x, y, conf=0.9):
    return {"ball": (x, y, conf), "players": np.zeros((0, 5), np.float32)}


LOST = {"ball": None, "players": np.zeros((0, 5), np.float32)}


def test_decode_finds_known_ball_and_boxes():
    ball, player, box = heads(2)
    ball[1, 0, 30, 100] = 0.8
    player[1, 0, 10, 20], player[1, 0, 10, 21] = 0.9, 0.7    # the weaker neighbour is the same player
    box[1, :, 10, 20] = 0.5, 0.25, 12, 30
    box[1, :, 10, 21] = 0.5, 0.25, 12, 30
    player[1, 0, 40, 70] = 0.6
    box[1, :, 40, 70] = 0.0, 0.0, 10, 20
    nothing, found = decode(ball, player, box)
    assert nothing["ball"] is None and nothing["players"].shape == (0, 5)
    np.testing.assert_allclose(found["ball"], (402, 122, 0.8), atol=1e-4)
    np.testing.assert_allclose(found["players"], [[158, 67, 170, 97, 0.9], [555, 310, 565, 330, 0.6]], atol=1e-4)


def test_decode_reads_the_ball_between_cells():
    ball, player, box = heads()
    ball[0, 0, 30, 100] = ball[0, 0, 30, 101] = 0.6
    x, y, _ = decode(ball, player, box)[0]["ball"]
    assert abs(x - 404) < 0.01 and abs(y - 122) < 0.01


def test_overlapping_boxes_of_one_player_become_one():
    ball, player, box = heads()
    player[0, 0, 10, 20], player[0, 0, 12, 20] = 0.9, 0.8
    box[0, :, 10, 20] = 0, 0, 20, 60
    box[0, :, 12, 20] = 0, -1.5, 20, 60
    assert len(decode(ball, player, box)[0]["players"]) == 1


def test_smooth_ball_bridges_short_gaps_only():
    path = smooth_ball([seen(100, 50)] + [LOST] * 5 + [seen(160, 80)] + [LOST] * 10 + [seen(200, 80)])
    np.testing.assert_allclose(path[3], (130, 65, 0.45, 1), atol=1e-4)
    np.testing.assert_allclose(path[7:17], [(160, 80, 0, 0)] * 10)     # held at the last known place
    np.testing.assert_allclose(path[17], (200, 80, 0.9, 1), atol=1e-4)


def test_smooth_ball_drops_a_one_image_jump_but_follows_a_cut():
    path = smooth_ball([seen(100, 50), seen(104, 50), seen(500, 300), seen(112, 50), seen(116, 50)])
    np.testing.assert_allclose(path[2], (108, 50, 0.45, 1), atol=1e-4)
    path = smooth_ball([seen(100, 50), seen(104, 50), seen(500, 300), seen(505, 300)])
    np.testing.assert_allclose(path[2], (500, 300, 0.9, 1), atol=1e-4)


def test_smooth_ball_before_the_ball_is_ever_seen():
    path = smooth_ball([LOST, seen(10, 20)])
    np.testing.assert_allclose(path[0], (320, 180, 0, 0))
    assert smooth_ball([]).shape == (0, 4)


def test_smoothing_a_piece_equals_smoothing_everything():
    rng = np.random.default_rng(0)
    for chance in (0.2, 0.5, 0.9):
        dets = [seen(*(100, 100) if rng.random() < 0.6 else rng.uniform(0, 600, 2)) if rng.random() < chance else LOST
                for _ in range(1500)]
        whole = smooth_ball(dets)
        for a in range(50, 1400, 32):
            piece = smooth_ball(dets[a - MARGIN:a + 32 + MARGIN], start=whole[a - MARGIN - 1, :2])
            np.testing.assert_allclose(piece[MARGIN:MARGIN + 32], whole[a:a + 32])


def test_crops_stay_inside_the_image_and_keep_their_scale():
    image = np.random.default_rng(0).integers(0, 255, (360, 640, 3), np.uint8)
    crop, over = crops(image, (320.2, 180.4))
    assert crop.dtype == over.dtype == np.uint8 and over.shape == (112, 200, 3)
    np.testing.assert_array_equal(crop, image[116:244, 256:384])
    np.testing.assert_array_equal(crops(image, (-50, 1000))[0], image[232:, :128])
    np.testing.assert_array_equal(crops(image, (639, 0))[0], image[:128, 512:])
    assert crop.base is None                                 # a view would keep the whole image in memory
