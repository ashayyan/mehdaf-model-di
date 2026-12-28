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
    box[1, :, 10, 21] = 0.0, 0.25, 12, 30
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


def people(*rows, **asked):
    """What decode() makes of boxes given as x0, y0, x1, y1, sureness."""
    ball, player, box = heads()
    for x0, y0, x1, y1, sure in rows:
        c, r = int((x0 + x1) / 16), int((y0 + y1) / 16)
        player[0, 0, r, c] = sure
        box[0, :, r, c] = (x0 + x1) / 16 - c, (y0 + y1) / 16 - r, x1 - x0, y1 - y0
    found, = decode(ball, player, box, **asked)
    return found if asked else found["players"]


def test_a_big_player_seen_as_an_upper_and_a_lower_part_gets_one_whole_box():
    np.testing.assert_allclose(people((400, 100, 420, 152, .6), (402, 126, 422, 176, .5)), [(400, 100, 422, 176, .6)], atol=1e-4)


def test_two_players_one_behind_the_other_keep_their_boxes():
    assert len(people((400, 100, 414, 134, .6), (401, 116, 416, 152, .5))) == 2
    assert len(people((400, 100, 420, 152, .6), (412, 130, 432, 184, .5))) == 2


def crowd(*rows, size=(7, 18)):
    """The outputs for cells (row, column, heat, x and y of the middle in pixels) that show people of this size."""
    ball, player, box = heads()
    for r, c, heat, x, y in rows:
        player[0, 0, r, c] = heat
        box[0, :, r, c] = x / 8 - c, y / 8 - r, *size
    return ball, player, box


def test_small_players_side_by_side_are_all_found():
    row = crowd((17, 42, 0.62, 338, 140), (17, 43, 0.86, 347, 139), (17, 44, 0.6, 356, 140), (16, 44, 0.55, 357, 133),
                (17, 45, 0.45, 361, 140))
    found = decode(*row)[0]["players"]
    # the one above is the same person as the one below it, and what is not clearly seen is not a neighbour
    assert np.sort((found[:, 0] + found[:, 2]) / 2) == pytest.approx([338, 347, 356]) and found[0, 4] == pytest.approx(0.86)
    assert len(decode(*row, whole=False)[0]["players"]) == 1                       # version 1 stays as it was


def test_two_people_just_over_half_a_width_apart_are_two():
    """Boxes have the full width of a person: people this close stand beside each other."""
    row = crowd((17, 42, 0.86, 340, 140), (17, 43, 0.6, 348, 140), size=(14.5, 30))
    assert len(decode(*row)[0]["players"]) == 2


def test_who_stands_half_behind_another_is_told_as_a_second_one():
    """Their middles are too near for two people that a finder shows by itself. Who follows people may know better."""
    row = crowd((17, 42, 0.86, 342, 140), (17, 43, 0.6, 348, 140), (30, 60, 0.7, 484, 244), size=(14.5, 30))
    usual, = decode(*row)
    found, = decode(*row, second=True)
    assert "second" not in usual and len(usual["players"]) == 2
    np.testing.assert_array_equal(found["players"][:2], usual["players"])
    assert found["second"].tolist() == [False, False, True] and found["players"][2, 4] == pytest.approx(0.6)
    assert (found["players"][2, 0] + found["players"][2, 2]) / 2 == pytest.approx(348)


def test_another_box_of_the_same_person_is_no_second_one():
    row = crowd((17, 42, 0.86, 342, 140), (17, 43, 0.6, 345, 141), (18, 42, 0.55, 342, 144), size=(14.5, 30))
    assert decode(*row, second=True)[0]["second"].tolist() == [False]
    row = crowd((17, 42, 0.86, 342, 140), (17, 43, 0.6, 350, 140), (17, 44, 0.2, 353, 140), size=(14.5, 30))
    assert decode(*row, second=True)[0]["second"].tolist() == [False, False]      # nor is what the finder hardly sees
    big = crowd((17, 42, 0.86, 342, 140), (20, 42, 0.6, 342, 165), size=(20, 56))      # two parts of a big one: they share a third
    assert decode(*big, second=True)[0]["second"].tolist() == [False]


@pytest.mark.parametrize("away, sure, told", [(5.3, 0.42, True), (4.5, 0.42, False), (5.3, 0.38, False)])
def test_a_second_one_is_seen_rather_surely_and_shares_less_than_half(away, sure, told):
    row = crowd((17, 42, 0.86, 342, 140), (17, 43, sure, 342 + away, 140), size=(14.5, 30))
    assert decode(*row, second=True)[0]["second"].tolist() == [False, True][:1 + told]


def test_every_second_one_is_told_also_from_larger_pictures():
    two = (17, 42, 0.86, 342, 140), (17, 43, 0.6, 348, 140), (30, 60, 0.7, 484, 244), (30, 61, 0.5, 490, 244)
    ball, player, box = np.zeros((1, 1, 180, 320), np.float32), np.zeros((1, 1, 90, 160), np.float32), np.zeros((1, 4, 90, 160), np.float32)
    for (r, c, heat, x, y), column in zip(two, (84, 85, 120, 121)):
        player[0, 0, 2 * r, column] = heat
        box[0, :, 2 * r, column] = x / 4 - column, y / 4 - 2 * r, 29, 60
    for maps in (crowd(*two, size=(14.5, 30)), (ball, player, box)):
        found, = decode(*maps, second=True)
        more = found["players"][found["second"]]
        np.testing.assert_allclose((more[:, 0] + more[:, 2]) / 2, [348, 490], atol=1e-3)
        np.testing.assert_allclose(more[:, 3] - more[:, 1], 30, atol=1e-3)


def test_everybody_has_a_role_second_ones_too():
    row = crowd((17, 42, 0.86, 342, 140), (17, 43, 0.6, 348, 140), size=(14.5, 30))
    role = np.zeros((1, 4, 45, 80), np.float32)
    role[0, 0, 17, 42] = role[0, 2, 17, 43] = 1
    found, = decode(*row, None, role, second=True)
    assert found["kinds"].argmax(1).tolist() == [0, 2]


def standing(*feet):
    """Boxes for people(): whole people with their feet at these places, the taller the lower they stand."""
    return [(x - 0.2 * tall, y - tall, x + 0.2 * tall, y, 0.9) for x, y in feet for tall in [10 + y / 6]]


AROUND = standing((50, 90), (120, 100), (200, 95), (300, 120), (400, 150), (500, 180), (90, 220), (560, 300), (250, 330))
HALVES = (394, 198, 414, 228, .8), (395, 222, 417, 250, .7)


def test_the_upper_and_the_lower_half_of_a_player_are_one_player():
    """The others in the picture say how tall someone is who stands there: 52 pixels."""
    found = people(*AROUND, *HALVES)
    assert len(found) == len(AROUND) + 1
    assert found[np.isclose(found[:, 3], 250)][0] == pytest.approx([394, 198, 417, 250, 0.8])


def test_a_half_of_a_player_is_no_second_one():
    """35 pixels tall: neither half shares half of its box with the whole player."""
    halves = (443, 115, 457, 130, .8), (443.5, 129, 457.5, 150, .7)
    found = people(*AROUND, *halves, second=True)
    assert len(found["players"]) == len(AROUND) + 1 and not found["second"].any()


def test_a_player_right_behind_another_stays_a_player():
    assert len(people(*AROUND, *standing((404, 180), (406, 200)))) == len(AROUND) + 2     # both as tall as people are there


def test_two_people_close_behind_each_other_are_not_halves_though_their_boxes_are_a_bit_small():
    assert len(people(*AROUND, (391.3, 212.6, 412.7, 262, .9), (400.8, 224.5, 423.2, 276, .8))) == len(AROUND) + 2


def test_halves_stay_apart_where_too_few_people_say_how_tall_one_is():
    assert len(people(*AROUND[:4], *HALVES)) == 6


def test_a_big_player_that_fills_many_cells_is_still_one():
    ball, player, box = heads()
    for r in range(18, 22):
        for c in range(38, 41):
            player[0, 0, r, c] = 0.9 - 0.1 * abs(r - 20) - 0.12 * abs(c - 39)
            box[0, :, r, c] = 0.5, 0.5, 34, 90
    assert len(decode(ball, player, box)[0]["players"]) == 1


def test_a_finder_of_version_1_gives_the_same_boxes_as_ever():
    ball, player, box = heads()
    for r, sure in ((14, 0.6), (18, 0.5), (15, 0.4)):          # parts of one big player, and a box that is nearly the same
        player[0, 0, r, 20], box[0, :, r, 20] = sure, (0, 0, 20, 60)
    first, second = decode(ball, player, box, whole=False)[0]["players"]
    np.testing.assert_allclose([first, second], [(150, 82, 170, 142, .6), (150, 114, 170, 174, .5)], atol=1e-4)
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


class Pitch:
    """Five pixels are one metre, the middle of the picture is the middle of the pitch."""
    size, sure = (120.0, 68.0), 0.9

    def to_metres(self, xy):
        return (np.asarray(xy, float).reshape(-1, 2) - (320, 180)) * (0.2, -0.2)


def ball_on(pitches, *places):
    return smooth_ball([seen(*sorted(p, key=lambda b: -b[2])) for p in zip(*places)], pitches)


def share_at(path, place):
    return (path[:, 3].astype(bool) & (np.abs(path[:, :2] - place).max(1) < 1)).mean()


ARC, CORNER = (525, 158), (537, 79)      # where the arc at the box turns, and a corner of the box, for Pitch()


def test_a_ball_seen_faintly_wins_over_a_bend_of_a_line_that_looks_brighter():
    way = np.c_[np.linspace(100, 300, 120), np.full(120, 200.0)]
    ball, bend = [(*p, .3) for p in way], [(*ARC, .4)] * 120
    assert share_at(ball_on(None, ball, bend), way) < 0.1          # as long as nobody knows where the pitch lies
    assert share_at(ball_on([Pitch()] * 120, ball, bend), way) > 0.95


def test_a_spare_ball_behind_the_goal_loses_against_the_ball():
    way = np.c_[np.linspace(100, 300, 120), np.full(120, 200.0)]
    ball, spare = [(*p, .5) for p in way], [(320 + 5 * 66, 170, .9)] * 120
    assert share_at(ball_on([Pitch()] * 120, ball, spare), way) > 0.95


@pytest.mark.parametrize("place", [(320, 180), (400, 250), (320 + 5 * 49, 180), (320 + 5 * 60, 350), (537, 79),
                                   (320 + 5 * 54.5, 134), (300, 355)])
def test_a_ball_that_lies_still_for_a_kick_or_throw_is_kept(place):
    """Kick-off, free kick, penalty, corner, on a corner of the box, goal kick, throw-in just outside; for twenty seconds."""
    boots = [(150 + 3 * (i % 40), 220, .3) for i in range(250)]    # somebody runs about
    lies, then = [(*place, .85)] * 250, [(place[0] - 8 * i, place[1], .8) for i in range(1, 20)]
    path = ball_on([Pitch()] * 269, lies + then, boots + boots[:19])
    assert share_at(path, [(p[0], p[1]) for p in lies + then]) > 0.98


def test_a_doubtful_place_is_no_worse_without_a_pitch():
    rng = np.random.default_rng(0)
    dets = [seen(*[(*rng.uniform(0, 300, 2), rng.random()) for _ in range(rng.integers(0, 4))]) for _ in range(100)]
    np.testing.assert_array_equal(smooth_ball(dets), smooth_ball(dets, [None] * 100))


def test_a_pitch_that_is_hardly_known_changes_little():
    way = np.c_[np.linspace(100, 300, 120), np.full(120, 200.0)]
    ball, bend, vague = [(*p, .2) for p in way], [(*ARC, .6)] * 120, Pitch()
    vague.sure = 0.05
    assert share_at(ball_on([vague] * 120, ball, bend), ARC) > 0.95


@pytest.mark.parametrize("sure", [0.8, 0.6, 0.5])
def test_a_ball_high_in_the_air_is_not_a_ball_outside_the_pitch(sure):
    """In the picture it is above the far line, and even in the sky, but it moves."""
    class Low(Pitch):
        def to_metres(self, xy):
            return np.where(np.asarray(xy)[:, 1:] < 5, np.nan, super().to_metres(xy))
    rise = 180 * np.sin(np.linspace(0, np.pi, 25))
    way = np.c_[np.linspace(100, 460, 100), 182 - np.r_[np.zeros(40), rise, np.zeros(35)]]
    assert (way[:, 1] < 5).any() and share_at(ball_on([Low()] * 100, [(*p, sure) for p in way]), way) == 1


def test_everybody_gets_the_role_seen_at_the_middle_of_the_box():
    ball, player, box, role = (np.zeros((1, c, r, w), np.float32) for c, r, w in ((1, 90, 160), (1, 45, 80), (4, 45, 80), (4, 45, 80)))
    player[0, 0, 10, 20], player[0, 0, 30, 60] = 0.9, 0.8
    box[0, :, 10, 20] = box[0, :, 30, 60] = 0.5, 0.5, 12, 30
    role[0, 0], role[0, 0, 30, 60], role[0, 2, 30, 60] = 1, 0.25, 0.75
    found = decode(ball, player, box, None, role)[0]
    assert len(found["players"]) == 2
    assert np.allclose(found["kinds"], [(1, 0, 0, 0), (0.25, 0, 0.75, 0)])
    assert "kinds" not in decode(ball, player, box)[0]
    assert decode(ball, player * 0, box, None, role)[0]["kinds"].shape == (0, 4)


def test_a_finder_of_larger_pictures_answers_in_the_same_places():
    """Its maps have more cells, for pictures of 960 x 540. Everything after it goes on in pixels of 640 x 360."""
    ball, player, box, role = (np.zeros((1, c, r, w), np.float32) for c, r, w in ((1, 135, 240), (1, 68, 120), (4, 68, 120), (4, 68, 120)))
    ball[0, 0, 45, 150] = 0.8
    player[0, 0, 15, 30], player[0, 0, 67, 90] = 0.9, 0.6        # the last row is cut off half way by the picture
    box[0, :, 15, 30], box[0, :, 67, 90] = (0.5, 0.25, 18, 45), (0, 0, 15, 30)
    role[0, 0], role[0, 0, 15, 30], role[0, 1, 15, 30] = 1, 0, 1
    found = decode(ball, player, box, None, role)[0]
    np.testing.assert_allclose(found["ball"], [((150.5) * 4 / 1.5, 45.5 * 4 / 1.5, 0.8)], atol=1e-4)
    x, y, u, v = 30.5 * 8 / 1.5, 15.25 * 8 / 1.5, 90 * 8 / 1.5, 67 * 8 / 1.5
    np.testing.assert_allclose(found["players"], [[x - 6, y - 15, x + 6, y + 15, 0.9], [u - 5, v - 10, u + 5, v + 10, 0.6]], atol=1e-3)
    assert np.allclose(found["kinds"], [(0, 1, 0, 0), (1, 0, 0, 0)])
