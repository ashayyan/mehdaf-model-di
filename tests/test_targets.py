import numpy as np
import pytest

from onball.schema import ACTIONS, LENGTHS, RESTARTS
from onball.targets import event_targets
from training.prepare import frame_targets


def ev(kind, frame, **k):
    return {**dict(type=kind, frame=frame, length=None, success=None, on_target=None, setpiece=None), **k}


def test_contact_image_and_its_neighbours_are_labelled():
    t = event_targets([ev("pass", 10)], 30)
    assert list(np.nonzero(t["action"])[0]) == [9, 10, 11]
    assert t["action"][10] == 1 + ACTIONS.index("pass")
    assert t["offset"][[9, 10, 11]] == pytest.approx([0.08, 0, -0.08])


def test_events_one_image_apart_keep_their_own_image():
    t = event_targets([ev("interception", 10), ev("pass", 11)], 30)
    assert t["action"][10] == 1 + ACTIONS.index("interception")
    assert t["action"][11] == 1 + ACTIONS.index("pass")


def test_two_actions_on_one_image_are_both_kept():
    t = event_targets([ev("interception", 10), ev("pass", 10)], 30)
    assert {1 + ACTIONS.index("interception"), 1 + ACTIONS.index("pass")} <= set(t["action"].tolist())


def test_unknown_answers_are_marked_for_skipping():
    t = event_targets([ev("pass", 10, length="long", success=False, setpiece="corner"), ev("shot", 20, on_target=True)], 30)
    assert (t["length"][10], t["success"][10], t["on_target"][10]) == (LENGTHS.index("long"), 0, -1)
    assert t["restart"][10] == 1 + RESTARTS.index("corner")
    assert (t["length"][20], t["success"][20], t["on_target"][20], t["restart"][20]) == (-1, -1, 1, 0)
    assert t["restart"][15] == -1


def test_a_restart_that_nobody_knows_is_not_taught_as_open_play():
    events = [ev("pass", 10, probs={"setpiece": .35}), ev("pass", 20, probs={"setpiece": .9}), ev("shot", 30, probs={}),
              ev("pass", 40, setpiece="corner", probs={"setpiece": .35})]
    assert event_targets(events, 50)["restart"][[10, 20, 30, 40]].tolist() == [-1, 0, 0, 1 + RESTARTS.index("corner")]


def test_frame_facts_describe_the_player_at_the_ball():
    ball = np.array([[11.0, -3.6, 0.3]] * 3)
    players = np.full((3, 2, 11, 2), 40.0)
    players[:, 1, 4] = (11.5, -3.6)
    kits = dict(bgr=[(1, 1, 1), (255, 0, 51), (2, 2, 2), (3, 3, 3), (4, 4, 4)])
    t = frame_targets(ball, players, kits)
    assert t[1, :3] == pytest.approx([11 / 55, -3.6 / 36, 0.1], abs=1e-4)
    assert t[1, 4] == pytest.approx(0.1, abs=1e-4)          # half a metre away, out of five
    assert t[1, 5:8] == pytest.approx([1, 0, 0.2], abs=1e-3)


def test_window_stays_inside_the_picture():
    from training.prepare import window
    assert window(np.array([[300.4, 170], [5, 5], [639, 359]]), 192).tolist() == [[300, 170], [96, 96], [544, 264]]
