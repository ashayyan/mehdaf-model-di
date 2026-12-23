import numpy as np

from onball.schema import ACTIONS, FPS
from onball.spot import pick


def table(length, **peaks):
    """Probabilities with a small bump per action: name=[(frame, prob), ...]."""
    p = np.zeros((length, len(ACTIONS) + 1), np.float32)
    for name, spots in peaks.items():
        for f, v in spots:
            for d, k in ((0, 1), (-1, 0.8), (1, 0.7)):
                if 0 <= f + d < length:
                    p[f + d, ACTIONS.index(name) + 1] = v * k
    p[:, 0] = 1 - p[:, 1:].sum(1)
    return p


HALF = dict.fromkeys(ACTIONS, 0.5)


def test_close_peaks_of_different_actions_are_both_kept():
    p = table(100, interception=[(40, 0.9)], shot=[(44, 0.8)])
    assert [(f, a) for f, _, a, _ in pick(p, np.zeros(100), HALF)] == [(40, "interception"), (44, "shot")]


def test_close_peaks_of_one_action_count_once():
    got = pick(table(100, **{"pass": [(40, 0.7), (44, 0.9), (60, 0.8)]}), np.zeros(100), HALF)
    assert [f for f, *_ in got] == [44, 60]


def test_one_kick_is_not_two_actions_but_winning_and_using_the_ball_are():
    low = dict.fromkeys(ACTIONS, 0.3)
    p = table(50, **{"pass": [(20, 0.45)], "clearance": [(21, 0.4)]})
    assert [a for _, _, a, _ in pick(p, np.zeros(50), low)] == ["pass"]
    p = table(50, **{"pass": [(20, 0.45)], "interception": [(20, 0.4)]})
    assert {a for _, _, a, _ in pick(p, np.zeros(50), low)} == {"pass", "interception"}


def test_offset_moves_the_time_and_threshold_is_per_action():
    offset = np.full(50, 0.04)
    p = table(50, **{"pass": [(20, 0.6)], "tackle": [(35, 0.6)]})
    (frame, time_s, action, prob), = pick(p, offset, HALF | {"tackle": 0.7})
    assert (frame, action) == (20, "pass") and abs(time_s - (20 / FPS + 0.04)) < 1e-6 and abs(prob - 0.6) < 1e-6


def test_peaks_at_the_ends_a_flat_top_and_nothing():
    p = table(30, shot=[(0, 0.9), (29, 0.9)])
    assert [f for f, *_ in pick(p, np.full(30, -0.5), HALF)] == [0, 29]
    assert pick(p, np.full(30, -0.5), HALF)[0][1] == 0       # never before the video starts
    flat = np.zeros((20, 9))
    flat[5:9, 1] = 0.9
    assert len(pick(flat, np.zeros(20), HALF)) == 1
    assert pick(np.zeros((0, 9)), np.zeros(0), HALF) == []
