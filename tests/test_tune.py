import numpy as np
import pytest

from training.tune import best_thresholds, temperature


def test_temperature_undoes_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, 20000)
    y = rng.random(20000) < 1 / (1 + np.exp(-z))
    assert temperature(3 * z, y) == pytest.approx(3, rel=0.1)
    p = np.stack([np.zeros_like(z), z], 1)
    assert temperature(2 * p, y.astype(int)) == pytest.approx(2, rel=0.1)


def test_unknown_answers_are_ignored_by_temperature():
    z = np.array([4.0, -4.0, 9.0])
    assert temperature(z, np.array([1, 0, -1])) == temperature(z[:2], np.array([1, 0]))


def test_threshold_separates_real_from_false():
    prob, offset = np.zeros((200, 9)), np.zeros(200)
    prob[[20, 60, 100, 140], 1] = .7      # real passes
    prob[[40, 80, 120], 1] = .45          # false ones
    truth = [dict(type="pass", time_s=f / 12.5) for f in (20, 60, 100, 140)]
    t = best_thresholds([(prob, offset, truth)])
    assert .45 < t["pass"] <= .7


def test_action_never_seen_keeps_a_cautious_default():
    assert best_thresholds([(np.zeros((50, 9)), np.zeros(50), [])])["save"] == 0.5


def test_of_nearly_equal_thresholds_the_one_that_counts_right_wins():
    prob, offset = np.zeros((600, 9)), np.zeros(600)
    frames = np.arange(20, 380, 20)
    prob[frames[:4], 1] = .8                    # 4 real
    prob[frames[4:7], 1] = .5                   # 3 real
    prob[frames[7:10], 1] = .5                  # 3 false: 10 found for 10 real, F1 0.70
    prob[frames[10:13], 1] = .2                 # 3 real
    prob[frames[13:], 1] = .2                   # 5 false: 18 found for 10 real, F1 0.71
    real = [*frames[:7], *frames[10:13]]
    t = best_thresholds([(prob, offset, [dict(type="pass", time_s=f / 12.5) for f in real])])
    assert .2 < t["pass"] <= .5
