import json

import numpy as np
import pytest

from onball import running as module
from onball.running import each, running, shown, smooth, stretches
from onball.schema import FPS, FRAME_H
from onball.shown import Shown

SIZE = (105.0, 68.0)


class Above:
    """The pitch seen from right above, ten pixels to a metre."""
    sure, size = 1.0, SIZE

    def to_metres(self, xy):
        return np.asarray(xy, float).reshape(-1, 2) / 10


def ahead(speeds_kmh, start=(-40.0, 0.0)):
    """Places (n, 2) of somebody who runs to the right, with this speed in each image."""
    x = np.cumsum(np.asarray(speeds_kmh, float) / 3.6 / FPS)
    return np.c_[start[0] + x - x[0], np.full(len(x), start[1])]


def on_the_pitch(places):
    """The same way, but turning round 50 metres from the middle."""
    return np.c_[50 - np.abs((places[:, 0] + 50) % 200 - 100), places[:, 1]]


def ramp(top, hold_s, base=5.0, rise_s=2.0):
    """Speeds from walking up to `top`, held for hold_s, and down again."""
    up = np.linspace(base, top, round(rise_s * FPS))
    return np.r_[np.full(20, base), up, np.full(round(hold_s * FPS), top), up[::-1], np.full(20, base)]


def film(men, cameras=None):
    """images, cameras and what people() says, from {id: (team, role, places)}; NaN: not seen in that image."""
    n = max(len(p) for *_, p in men.values())
    images, said = [], []
    for t in range(n):
        here = [(i, team, role, p[t]) for i, (team, role, p) in men.items() if t < len(p) and np.isfinite(p[t]).all()]
        feet = np.array([p for *_, p in here]).reshape(-1, 2) * 10
        images.append((np.array([i for i, *_ in here], int), np.c_[feet - (5, 30), feet + (5, 0), np.full(len(here), 0.8)]))
        said.append((np.array([r for *_, r, _ in here], "U8"), np.array([t for _, t, *_ in here], int),
                     np.zeros((len(here), 2))))
    return images, cameras or [Above()] * n, said


def test_even_speed_is_found_up_to_both_ends():
    _, speed = smooth(ahead(np.full(60, 18.0)))
    assert speed == pytest.approx(np.full(60, 5.0), abs=1e-6)


def test_shaking_boxes_do_not_add_much_distance():
    rng = np.random.default_rng(0)
    _, speed = smooth(ahead(np.full(1500, 7.0)) + rng.normal(0, 0.1, (1500, 2)))
    assert speed.sum() / FPS == pytest.approx(7 / 3.6 * 1500 / FPS, rel=0.03)


def test_who_stands_while_his_box_shakes_covers_little():
    rng = np.random.default_rng(1)
    _, speed = smooth(rng.normal(0, 0.12, (1500, 2)))
    assert speed.sum() / FPS < 2                           # in two minutes; with the shaking it would be nearly 8


def test_taking_the_shaking_out_leaves_runs_as_they_are(monkeypatch):
    rng = np.random.default_rng(2)
    places = ahead(np.r_[ramp(28, 1.5), ramp(22, 1.5), ramp(17, 5)])
    images, cameras, said = film({1: (0, "player", places + rng.normal(0, 0.05, places.shape))})
    without = running(images, cameras, said)["A"]
    monkeypatch.setattr(module, "SHAKE", 0)
    plain = running(images, cameras, said)["A"]
    assert without.pop("metres") < plain.pop("metres")
    assert without == plain and plain["fast_runs"] == 2


def test_distance_and_minutes_of_each_team():
    images, cameras, said = film({1: (0, "player", ahead(np.full(750, 9.0))),
                                  2: (0, "keeper", ahead(np.full(750, 3.0), (-50, 0))),
                                  3: (1, "player", ahead(np.full(375, 12.0)))})
    found = running(images, cameras, said)
    assert found["A"]["minutes"] == pytest.approx(2.0, abs=0.01)
    assert found["A"]["metres"] == pytest.approx(150 + 50, rel=0.01)
    assert found["B"]["minutes"] == pytest.approx(0.5, abs=0.01)
    assert found["B"]["metres"] == pytest.approx(100, rel=0.01)
    assert found["A"]["seen"] == pytest.approx(2.0, abs=0.01)
    assert found["B"]["seen"] == pytest.approx(0.5, abs=0.01)


def test_referees_and_people_beside_the_pitch_do_not_count():
    images, cameras, said = film({1: (-1, "referee", ahead(np.full(200, 9.0))),
                                  2: (-1, "outside", ahead(np.full(200, 9.0), (-40, -36))),
                                  3: (0, "player", ahead(np.full(200, 9.0), (-40, -40)))})      # warms up
    assert running(images, cameras, said) == {}


def test_a_fast_run_and_a_sprint():
    images, cameras, said = film({1: (0, "player", ahead(ramp(22, 1.5))), 2: (0, "player", ahead(ramp(28, 1.5))),
                                  3: (1, "player", ahead(ramp(18, 3)))})
    found = running(images, cameras, said)
    assert (found["A"]["fast_runs"], found["A"]["sprints"]) == (2, 1)            # a sprint is a fast run too
    assert (found["B"]["fast_runs"], found["B"]["sprints"]) == (0, 0)
    assert found["A"]["top_speed"] == pytest.approx(28, abs=0.7)
    assert found["B"]["top_speed"] == pytest.approx(18, abs=0.7)


def test_top_speed_is_what_he_keeps_up_for_a_second():
    images, cameras, said = film({1: (0, "player", ahead(ramp(33, 0.1, base=24)))})
    assert 29.5 < running(images, cameras, said)["A"]["top_speed"] < 31.5        # 33 for a moment only


def test_too_short_at_high_speed_is_no_run():
    images, cameras, said = film({1: (0, "player", ahead(ramp(21, 0.1)))})
    assert running(images, cameras, said)["A"]["fast_runs"] == 0


def test_a_fast_run_lasts_two_seconds_and_a_sprint_one():
    short, dash = ramp(24, 0.9, base=5, rise_s=0.6), ramp(27, 0.3, rise_s=2.5)
    images, cameras, said = film({1: (0, "player", ahead(short)), 2: (1, "player", ahead(dash))})
    found = running(images, cameras, said)
    assert found["A"]["fast_runs"] == 0                    # over 20 for long enough, but over 15 for less than 2 s
    assert (found["B"]["fast_runs"], found["B"]["sprints"]) == (1, 0)


def test_the_moments_around_a_jump_are_not_measured():
    """One that is too hard to be true although not too fast, and one that is too fast although not too hard."""
    turn = np.r_[np.full(60, 20.0), np.full(60, -20.0)]
    images, cameras, said = film({1: (0, "player", ahead(turn))})
    assert running(images, cameras, said)["A"]["minutes"] * 60 * FPS == pytest.approx(120 - 11 - 7, abs=4)
    images, cameras, said = film({1: (0, "player", ahead(ramp(40, 1.0, rise_s=3)))})
    found = running(images, cameras, said)["A"]
    assert found["sprints"] <= 2 and found["top_speed"] < 37.8


def test_a_number_that_jumps_to_somebody_else_is_no_sprint():
    places = np.r_[ahead(np.full(100, 6.0)), ahead(np.full(100, 6.0), (-20, 9))]
    images, cameras, said = film({1: (0, "player", places)})
    found = running(images, cameras, said)["A"]
    assert (found["fast_runs"], found["sprints"]) == (0, 0)
    assert found["top_speed"] < 8
    assert 0.8 < found["minutes"] / (200 / FPS / 60) < 0.95                      # the moment of the jump is left out
    assert found["metres"] / found["minutes"] == pytest.approx(100, rel=0.06)    # so the pace stays right


def test_a_short_gap_is_bridged_and_a_long_one_is_not():
    short, long = ahead(np.full(200, 9.0)), ahead(np.full(200, 9.0))
    short[100:104] = np.nan
    long[100:110] = np.nan
    one, _, _ = film({1: (0, "player", short)})
    pieces = stretches(np.ones(196, int), np.r_[0:100, 104:200], short[np.isfinite(short[:, 0])])
    assert [(p.first, len(p.speed)) for p in pieces] == [(0, 200)]
    images, cameras, said = film({1: (0, "player", long)})
    assert running(images, cameras, said)["A"]["minutes"] == pytest.approx(190 / FPS / 60, abs=0.001)


def test_nothing_is_measured_where_the_pitch_is_not_known():
    images, _, said = film({1: (0, "player", ahead(np.full(200, 9.0)))})
    class Doubtful(Above):
        sure = 0.1
    cameras = [Above()] * 100 + [None] * 50 + [Doubtful()] * 50
    found = running(images, cameras, said)["A"]
    assert found["minutes"] == pytest.approx(100 / FPS / 60, abs=0.001)
    assert found["seen"] == pytest.approx(0.5, abs=0.01)                         # of the whole film: half of it is missing
    assert running(images, [None] * 200, said) == {}


@pytest.mark.parametrize("sure, measured", [(0.35, False), (0.45, True)])
def test_how_sure_a_camera_must_be(sure, measured):
    images, cameras, said = film({1: (0, "player", ahead(np.full(100, 9.0)))})
    cameras[0].sure = sure
    assert bool(running(images, cameras[:1] * 100, said)) == measured


def test_a_place_that_the_camera_does_not_know_is_left_out():
    images, _, said = film({1: (0, "player", ahead(np.full(200, 9.0)))})

    class Sky(Above):
        def to_metres(self, xy):
            return np.full((len(xy), 2), np.nan)
    found = running(images, [Above()] * 100 + [Sky()] * 100, said)["A"]
    assert found["minutes"] == pytest.approx(100 / FPS / 60, abs=0.001)
    assert found["metres"] == pytest.approx(100 / FPS * 2.5, rel=0.01)


def test_the_feet_count_and_not_when_they_are_below_the_picture():
    images, cameras, said = film({1: (0, "player", np.tile([20.0, 10.0], (200, 1)))})
    for t, (_, boxes) in enumerate(images):
        boxes[:, 1] += 20 * np.sin(t / 5)                  # he lifts his arms, or the box shakes at its top
    assert running(images, cameras, said)["A"]["metres"] < 0.1
    for _, boxes in images[100:]:
        boxes[:, [1, 3]] += FRAME_H - 3 - boxes[:, 3:4]
    assert running(images, cameras, said)["A"]["minutes"] == pytest.approx(100 / FPS / 60, abs=0.001)


def test_the_team_is_what_the_man_is_called_most_of_the_time():
    images, cameras, said = film({1: (0, "player", ahead(np.full(200, 9.0)))})
    for t in range(0, 60):
        said[t][1][:] = 1
    found = running(images, cameras, said)
    assert list(found) == ["A"] and found["A"]["minutes"] == pytest.approx(200 / FPS / 60, abs=0.001)


def test_no_images_and_nobody_in_them():
    assert running([], [], []) == {}
    empty = (np.zeros(0, int), np.zeros((0, 5))), (np.zeros(0, "U8"), np.zeros(0, int), np.zeros((0, 2)))
    assert running([empty[0]] * 30, [Above()] * 30, [empty[1]] * 30) == {}
    images, cameras, said = film({1: (0, "player", ahead(np.full(3, 9.0)))})
    assert running(images, cameras, said) == {}


def test_what_is_shown_of_a_team():
    row = dict(minutes=200.0, metres=22000.0, seen=7.26, top_speed=31.44, fast_runs=12, sprints=3)
    assert shown(row) == [("km per player in 90 minutes", 9.9), ("top km/h held for a second", 31.4), ("fast runs seen", 12),
                          ("sprints seen", 3), ("players followed at a time", 7.3)]


def test_little_that_was_measured_gives_no_distance():
    row = dict(minutes=9.0, metres=900.0, seen=0.1, top_speed=20.0, fast_runs=1, sprints=0)
    assert shown(row)[0] == ("km per player in 90 minutes", None)
    assert shown(dict(row, minutes=11.0, metres=1100.0))[0][1] == 9.0


# ---- numbers for every single player

def crowd(minutes, n_each=6, kmh=9.0):
    """Two teams (0 to 5 are A, 6 to 11 B) who run in wide circles for so long: {number: (team, role, places)}."""
    angle = np.arange(round(minutes * 60 * FPS)) * kmh / 3.6 / FPS / 20
    circle = 20 * np.c_[np.cos(angle), np.sin(angle)]
    return {i: (i // n_each, "player", circle + (4 * i - 22, 0)) for i in range(2 * n_each)}


def hidden(man, *spells):
    """The same man, not seen in these minutes."""
    team, role, places = man
    places = places.copy()
    for a, b in spells:
        places[round(a * 60 * FPS):round(b * 60 * FPS)] = np.nan
    return team, role, places


def players(men, cameras=None, there=None):
    """What each() says if everybody has his number as his name."""
    images, cameras, said = film(men, cameras)
    who = Shown.of(images, said, cameras, [ids for ids, _ in images])
    return each(who, {i: dict(keeper=role == "keeper", there=(there or {}).get(i, (0, len(images))))
                      for i, (team, role, _) in men.items() if team >= 0})


def test_numbers_of_every_player():
    men = crowd(2)
    men[3] = (0, "keeper", ahead(np.full(1500, 3.0), (-50, 0)))
    men[8] = (1, "player", ahead(np.r_[ramp(28, 1.5), np.full(1500 - len(ramp(28, 1.5)), 5.0)], (-50, 20)))
    found = players(men)
    assert sorted(found) == list(range(12))
    assert found[0]["minutes"] == pytest.approx(2) and found[0]["seen"] == pytest.approx(2, abs=0.01)
    assert found[0]["metres"] == pytest.approx(300, rel=0.03) and found[3]["metres"] == pytest.approx(100, rel=0.01)
    assert found[0]["metres"] == pytest.approx(found[0]["metres_seen"], rel=0.01)
    assert (found[8]["fast_runs"], found[8]["sprints"]) == (1, 1) and found[8]["top_speed"] == pytest.approx(28, abs=0.7)
    assert (found[0]["fast_runs"], found[0]["sprints"]) == (0, 0)
    assert json.loads(json.dumps(found[3])) == found[3]                  # plain numbers, which a project file can keep


def test_out_of_the_picture_he_runs_as_the_others_do_then():
    """They walk in the first half and run in the second, in which he is not seen: he ran then too."""
    men = {i: (team, role, on_the_pitch(ahead(np.r_[np.full(1500, 3.0), np.full(1500, 9.0)], (-50, 4 * i - 22))))
           for i, (team, role, _) in crowd(4).items()}
    men[2] = hidden(men[2], (2, 4))
    men[3] = hidden(men[3], (0, 2))
    found = players(men)
    assert found[2]["seen"] == pytest.approx(2, abs=0.01) and found[2]["minutes"] == pytest.approx(4)
    assert found[2]["metres_seen"] == pytest.approx(100, rel=0.02)
    assert 330 < found[2]["metres"] < 400                                # 100 and 300; a little less, he is not where the ball is
    assert found[3]["metres_seen"] == pytest.approx(300, rel=0.02)
    assert 380 < found[3]["metres"] < 400


def test_in_a_short_gap_he_goes_on_as_at_its_ends():
    """He walks all the time but for a sprint, and just then he is out of the picture for two seconds."""
    men = crowd(1)
    speeds = np.full(750, 3.0)
    speeds[300:350] = 24
    places = ahead(speeds, (-50, 30))
    places[312:337] = np.nan
    men[2] = (0, "player", places)
    row = players(men)[2]
    assert row["metres"] - row["metres_seen"] == pytest.approx(25 / FPS * 24 / 3.6, rel=0.15)


def test_a_keeper_out_of_the_picture_runs_less_than_the_others():
    men = crowd(6)
    men[3] = hidden((0, "keeper", on_the_pitch(ahead(np.full(4500, 3.0), (-50, 0)))), (1, 5))
    row = players(men)[3]
    assert row["minutes"] == pytest.approx(6) and row["seen"] == pytest.approx(2, abs=0.01)
    assert 300 < row["metres"] < 420                                     # a field man: 900


def test_fast_runs_are_those_that_were_seen():
    men = crowd(4)
    fast = np.tile(np.r_[ramp(24, 2), np.full(100, 5.0)], 40)[:3000]
    men[2] = 0, "player", ahead(fast, (-50, 20))
    men[2][2][:, 0] = np.abs(men[2][2][:, 0] % 160 - 80) - 40
    whole, half = players(men)[2], players({**men, 2: hidden(men[2], (2, 4))})[2]
    assert 0 < half["fast_runs"] <= whole["fast_runs"] / 2 + 1
    assert half["metres"] > 1.5 * half["metres_seen"]


def test_he_may_be_farther_off_the_longer_he_was_not_seen():
    men = crowd(4)
    men[2] = hidden(men[2], (1, 2))
    men[3] = hidden(men[3], (1, 3))
    found = players(men)
    assert 0 < found[1]["off"] < found[2]["off"] < found[3]["off"] < found[3]["metres"]


def test_the_pause_is_nobodys_time():
    """Two halves of four minutes, and five between them in which one man walks over the pitch."""
    men = {i: hidden(man, (4, 9)) for i, man in crowd(13).items()}
    men[2] = hidden(crowd(13)[2])
    found = players(men)
    assert found[0]["minutes"] == pytest.approx(8, abs=0.1) and found[0]["metres"] == pytest.approx(1200, rel=0.03)
    assert found[2]["minutes"] == pytest.approx(8, abs=0.1) and found[2]["seen"] == pytest.approx(8, abs=0.1)


def test_a_minute_without_anybody_belongs_to_the_game():
    men = {i: hidden(man, (2, 3)) for i, man in crowd(6).items()}
    row = players(men)[0]
    assert row["minutes"] == pytest.approx(6) and row["seen"] == pytest.approx(5, abs=0.02)
    assert row["metres"] == pytest.approx(900, rel=0.05)


def test_a_man_takes_part_only_as_long_as_is_told():
    men = crowd(10)
    men[4], men[5] = hidden(men[4], (6, 10)), hidden(men[5], (0, 6.5))
    change = round(6 * 60 * FPS)
    found = players(men, there={4: (0, change), 5: (change, 10 ** 6)})
    assert found[4]["minutes"] == pytest.approx(6, abs=0.01) and found[5]["minutes"] == pytest.approx(4, abs=0.01)
    assert found[4]["metres"] == pytest.approx(900, rel=0.03) and found[5]["metres"] == pytest.approx(600, rel=0.04)
    assert found[0]["minutes"] == pytest.approx(10)


def test_boxes_outside_his_time_do_not_count():
    row = players(crowd(4), there={2: (0, 1500)})[2]
    assert row["seen"] == pytest.approx(2, abs=0.01) and row["metres_seen"] == pytest.approx(300, rel=0.02)
    assert 2 not in players({**crowd(4), 2: hidden(crowd(4)[2], (0, 2))}, there={2: (0, 1500)})


def test_where_the_pitch_is_not_found_he_may_have_been_in_the_picture():
    """So what he ran then is not what somebody far from the ball runs."""
    cameras = [Above()] * 3000
    cameras[1000:1750] = [None] * 750
    row = players(crowd(4), cameras)[0]
    assert row["seen"] == pytest.approx(3, abs=0.02) and row["metres"] == pytest.approx(600, rel=0.02)


def test_nobody_named_and_no_pitch():
    assert players(crowd(0.5), [None] * 375) == {}
    images, cameras, said = film(crowd(0.5))
    assert each(Shown.of(images, said, cameras), {}) == {}
    assert each(Shown.of(images, said, cameras), {3: dict(keeper=False, there=(0, 375))}) == {}
    assert each(Shown.of([], [], []), {}) == {}


def test_one_man_alone_and_a_keeper_alone():
    man = on_the_pitch(ahead(np.full(1500, 9.0), (-50, 0)))
    assert players({1: hidden((0, "player", man), (0.5, 1))})[1]["metres"] == pytest.approx(300, rel=0.1)
    assert players({1: (1, "keeper", man)})[1]["metres"] == pytest.approx(300, rel=0.02)
