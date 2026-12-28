import numpy as np
import pytest

from onball.running import running, shown, smooth, stretches
from onball.schema import FPS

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
    long[100:130] = np.nan
    one, _, _ = film({1: (0, "player", short)})
    pieces = stretches(np.ones(196, int), np.r_[0:100, 104:200], short[np.isfinite(short[:, 0])])
    assert [(p.first, len(p.speed)) for p in pieces] == [(0, 200)]
    images, cameras, said = film({1: (0, "player", long)})
    assert running(images, cameras, said)["A"]["minutes"] == pytest.approx(170 / FPS / 60, abs=0.001)


def test_nothing_is_measured_where_the_pitch_is_not_known():
    images, _, said = film({1: (0, "player", ahead(np.full(200, 9.0)))})
    class Doubtful(Above):
        sure = 0.1
    cameras = [Above()] * 100 + [None] * 50 + [Doubtful()] * 50
    found = running(images, cameras, said)["A"]
    assert found["minutes"] == pytest.approx(100 / FPS / 60, abs=0.001)
    assert found["seen"] == pytest.approx(1.0, abs=0.01)                         # of the images with a pitch
    assert running(images, [None] * 200, said) == {}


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
