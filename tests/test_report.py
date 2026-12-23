import pytest

from training.exam import exam


def truth(t, kind="pass", team=0, player=1, **k):
    return {**dict(type=kind, time_s=t, team=team, player=player, length="short", success=True, on_target=None,
                   setpiece=None), **k}


def guess(t, kind="pass", team="A", player="A-1", **k):
    return {**dict(type=kind, time_s=t, team=team, player=player, length="short", success=True, on_target=None,
                   setpiece=None), **k}


def test_answers_are_scored_only_on_found_actions_and_unsure_is_counted_apart():
    r = exam([([guess(1), guess(5, success=False), guess(9, success=None)],
               [truth(1), truth(5), truth(9), truth(13)])])
    assert r["actions"]["pass"]["recall"] == .75
    assert (r["answers"]["success"]["right"], r["answers"]["success"]["answered"]) == (.5, pytest.approx(2 / 3, abs=1e-3))


def test_baseline_is_the_most_common_answer():
    r = exam([([guess(t) for t in (1, 5, 9, 13)], [truth(1), truth(5), truth(9), truth(13, success=False)])])
    assert r["answers"]["success"]["always_most_common"] == .75
    assert r["answers"]["success"]["right"] == .75


def test_team_names_are_matched_to_the_better_order_per_match():
    swapped = [guess(1, team="B"), guess(5, team="B"), guess(9, team="A"), guess(13, team=None)]
    r = exam([(swapped, [truth(1), truth(5), truth(9, team=1), truth(13, team=1)])])
    assert (r["answers"]["team"]["right"], r["answers"]["team"]["answered"]) == (1.0, .75)


def test_the_team_baseline_may_also_choose_its_names_per_match():
    r = exam([([guess(1), guess(5)], [truth(1), truth(5)]), ([guess(1), guess(5)], [truth(1, team=1), truth(5, team=1)])])
    assert r["answers"]["team"]["always_most_common"] == 1


def test_a_start_that_the_truth_does_not_know_is_not_examined():
    r = exam([([guess(1), guess(5)], [truth(1, probs={"setpiece": 0.0}), truth(5, setpiece="corner")])])
    assert r["answers"]["setpiece"]["of"] == 1


def test_counts_are_compared_per_team():
    r = exam([([guess(1), guess(5), guess(9)], [truth(1), truth(5), truth(13, team=1)])])
    assert r["team_counts"]["pass"] == dict(truth=3, counted=3, off_by=2)
