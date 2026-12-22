import pytest

from training.evaluate import match_events, score


def test_each_truth_is_used_once():
    truth = [dict(type="pass", time_s=1.0)]
    pred = [dict(type="pass", time_s=0.9, p=.9), dict(type="pass", time_s=1.1, p=.8)]
    assert match_events(pred, truth, 1.0) == [(0, 0)]


def test_nearest_in_time_wins():
    truth = [dict(type="pass", time_s=1.0), dict(type="pass", time_s=1.8)]
    pred = [dict(type="pass", time_s=1.7), dict(type="pass", time_s=1.05)]
    assert sorted(match_events(pred, truth, 1.0)) == [(0, 1), (1, 0)]


def test_other_action_and_late_time_do_not_match():
    truth = [dict(type="pass", time_s=1.0)]
    assert match_events([dict(type="shot", time_s=1.0)], truth, 1.0) == []
    assert match_events([dict(type="pass", time_s=2.1)], truth, 1.0) == []


def test_precision_recall_f1_by_hand():
    truth = [dict(type="pass", time_s=t) for t in (1, 5, 9, 13)]
    pred = [dict(type="pass", time_s=t) for t in (1.2, 5.1, 7)]
    s = score(pred, truth, 1.0)["pass"]
    assert (s["precision"], s["recall"]) == pytest.approx((2 / 3, 0.5))
    assert s["f1"] == pytest.approx(4 / 7)
    assert (s["truth"], s["predicted"]) == (4, 3)
