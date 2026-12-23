"""Ground-truth event rules, checked on small hand-made situations."""
import numpy as np
import pytest

from sim.events import derive_events

CONTROL, TRAP, SHORT, HIGH, SHOT, DEFLECT, INTERFERE, SLIDE = 2, 3, 4, 6, 8, 9, 11, 13
CORNER, THROW = 4, 5


class Scene:
    """A clip in which the ball moves in straight lines between key points."""

    def __init__(self, n=200):
        self.n, self.touches, self.path = n, [], []
        self.players = np.zeros((n, 2, 11, 2), np.float32) + 500.0    # far away unless placed
        self.mode, self.score = np.zeros(n, np.int8), np.zeros((n, 2), np.int16)

    def ball(self, frame, x, y=0.0, z=0.1):
        self.path.append((frame, x, y, z))
        return self

    def touch(self, frame, team, player, fn):
        self.touches.append((frame, team, player, fn, 0))
        return self

    def place(self, team, player, x, y):
        self.players[:, team, player] = (x, y)
        return self

    def events(self):
        p = np.array(self.path, float)
        t = np.arange(self.n)
        ball = np.stack([np.interp(t, p[:, 0], p[:, k]) for k in (1, 2, 3)], 1)
        return derive_events(dict(touches=np.array(self.touches, np.int32), ball=ball, players=self.players,
                                  mode=self.mode, score=self.score), fps=25)


def only(events, kind):
    found = [e for e in events if e["type"] == kind]
    assert len(found) == 1, events
    return found[0]


def test_pass_to_teammate_is_successful():
    s = Scene().ball(10, 0).ball(40, 10).touch(10, 0, 5, SHORT).touch(40, 0, 7, TRAP)
    e = only(s.events(), "pass")
    assert (e["frame"], e["team"], e["player"], e["success"]) == (10, 0, 5, True)


@pytest.mark.parametrize("metres,label", [(10, "short"), (20, "medium"), (35, "long")])
def test_pass_length_uses_distance_to_next_touch(metres, label):
    s = Scene().ball(10, -10).ball(50, -10 + metres).touch(10, 0, 5, SHORT).touch(50, 0, 7, TRAP)
    e = only(s.events(), "pass")
    assert e["length"] == label
    assert e["length_m"] == pytest.approx(metres, abs=0.5)


def test_pass_to_opponent_fails_and_opponent_gets_interception():
    s = Scene().ball(10, 0).ball(40, 12).touch(10, 0, 5, SHORT).touch(40, 1, 3, TRAP)
    ev = s.events()
    assert only(ev, "pass")["success"] is False
    i = only(ev, "interception")
    assert (i["frame"], i["team"], i["player"]) == (40, 1, 3)


def test_pass_out_of_play_fails_even_if_same_team_touches_next():
    s = Scene().ball(10, 0, 30).ball(40, 5, 40).ball(90, 5, 36).touch(10, 0, 5, SHORT).touch(100, 0, 7, SHORT)
    assert s.events()[0]["success"] is False


def test_shot_into_goal():
    s = Scene().ball(10, 40).ball(30, 57, 1.0, 1.0).touch(10, 0, 9, SHOT)
    e = only(s.events(), "shot")
    assert (e["outcome"], e["on_target"], e["success"]) == ("goal", True, True)


def test_shot_wide_is_off_target():
    s = Scene().ball(10, 40).ball(30, 57, 8.0, 1.0).touch(10, 0, 9, SHOT)
    e = only(s.events(), "shot")
    assert (e["outcome"], e["on_target"]) == ("off_target", False)


def test_shot_over_the_bar_is_off_target():
    s = Scene().ball(10, 40).ball(30, 57, 0.0, 4.0).touch(10, 0, 9, SHOT)
    assert only(s.events(), "shot")["outcome"] == "off_target"


def test_keeper_stops_shot_heading_for_goal():
    s = Scene().ball(10, 40).ball(24, 53, 1.0, 1.0).ball(30, 45, 5).touch(10, 0, 9, SHOT).touch(24, 1, 0, DEFLECT)
    ev = s.events()
    assert (only(ev, "shot")["outcome"], only(ev, "shot")["on_target"]) == ("saved", True)
    assert only(ev, "save")["player"] == 0
    assert not [e for e in ev if e["type"] == "interception"]


def test_shot_the_keeper_only_touches_is_a_goal():
    s = Scene().ball(10, 40).ball(20, 53.5).ball(23, 57, 1).touch(10, 0, 9, SHOT).touch(20, 1, 0, DEFLECT)
    ev = s.events()
    e = only(ev, "shot")
    assert (e["outcome"], e["on_target"], e["success"], e["end_frame"]) == ("goal", True, True, 22)
    assert not [e for e in ev if e["type"] == "save"]


def test_defender_blocks_shot():
    s = Scene().ball(10, 35).ball(16, 40).ball(30, 35, 9).touch(10, 0, 9, SHOT).touch(16, 1, 4, INTERFERE)
    ev = s.events()
    assert (only(ev, "shot")["outcome"], only(ev, "shot")["on_target"]) == ("blocked", False)
    assert only(ev, "block")["team"] == 1


def test_right_team_shoots_at_the_other_goal():
    s = Scene().ball(10, -40).ball(30, -57, 1.0, 1.0).touch(10, 1, 9, SHOT)
    assert only(s.events(), "shot")["outcome"] == "goal"


def test_pressed_high_kick_from_own_box_is_a_clearance():
    s = Scene().ball(10, -45).ball(60, -5).touch(10, 0, 4, HIGH).touch(60, 1, 6, TRAP).place(1, 9, -43, 0)
    ev = s.events()
    assert only(ev, "clearance")["frame"] == 10
    assert not [e for e in ev if e["type"] == "pass"]


def test_same_kick_without_pressure_is_a_pass():
    s = Scene().ball(10, -45).ball(60, -5).touch(10, 0, 4, HIGH).touch(60, 1, 6, TRAP)
    assert only(s.events(), "pass")["success"] is False


def test_long_kick_from_own_half_is_never_a_shot():
    s = Scene().ball(10, -45).ball(60, -5).touch(10, 0, 4, SHOT).touch(60, 1, 6, TRAP)
    assert [e["type"] for e in s.events() if e["frame"] == 10] == ["pass"]
    s.place(1, 9, -43, 0)
    ev = s.events()
    assert only(ev, "clearance")["frame"] == 10
    assert not [e for e in ev if e["type"] in ("shot", "block", "save")]


def test_carry_needs_five_metres():
    far = Scene().ball(10, 0).ball(60, 9).touch(10, 0, 8, TRAP).touch(35, 0, 8, CONTROL).touch(60, 0, 8, SHORT)
    near = Scene().ball(10, 0).ball(60, 3).touch(10, 0, 8, TRAP).touch(35, 0, 8, CONTROL).touch(60, 0, 8, SHORT)
    e = only(far.events(), "carry")
    assert (e["frame"], e["end_frame"], e["success"]) == (10, 60, True)
    assert not [e for e in near.events() if e["type"] == "carry"]


def test_winning_the_ball_from_a_dribbler_is_a_tackle():
    s = Scene().ball(10, 0).ball(60, 9).touch(10, 0, 8, TRAP).touch(40, 0, 8, CONTROL).touch(60, 1, 4, SLIDE)
    e = only(s.events(), "tackle")
    assert (e["frame"], e["team"], e["player"]) == (60, 1, 4)


def test_corner_is_attached_to_the_restart_kick():
    s = Scene().ball(30, 54, 35).ball(60, 45, 3).touch(30, 0, 7, HIGH).touch(60, 0, 9, SHOT)
    s.mode[5:30] = CORNER
    ev = s.events()
    assert ev[0]["type"] == "pass" and ev[0]["setpiece"] == "corner"
    assert only(ev, "shot")["setpiece"] is None


def test_a_held_ball_counts_as_one_touch():
    s = Scene().ball(10, -30).ball(30, -53).ball(80, -53).touch(10, 1, 9, SHORT)
    for f in range(30, 80):
        s.touch(f, 0, 0, DEFLECT)
    assert len([e for e in s.events() if e["team"] == 0]) == 1


def test_kick_smothered_at_once_is_not_a_pass():
    s = Scene().ball(10, 0).ball(12, 0.5).ball(40, 5).touch(10, 0, 5, SHORT).touch(12, 1, 3, TRAP)
    ev = s.events()
    assert not [e for e in ev if e["type"] in ("pass", "interception")]
    assert only(ev, "tackle")["team"] == 1


def test_one_two_metre_pass_to_a_teammate_still_counts():
    s = Scene().ball(10, 0).ball(16, 1.5).touch(10, 0, 5, SHORT).touch(16, 0, 7, TRAP)
    assert only(s.events(), "pass")["success"] is True


def test_the_first_kick_after_the_start_and_after_a_goal_has_no_known_start():
    m = Scene().ball(0, -10).ball(100, 30)
    for i, frame in enumerate((10, 30, 50, 70)):
        m.touch(frame, 0, 3 + i, SHORT)
    m.score[60:, 1] = 1
    unknown = [e.get("probs") for e in m.events() if e["type"] == "pass"]
    assert unknown == [{"setpiece": 0.0}, None, None, {"setpiece": 0.0}]
