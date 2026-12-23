import numpy as np

from onball.who import RULE, STEPS, near_ball, who_acts
from onball.who import RULES as PLAIN


class Kits:
    """Shirts whose lightness says the team: 0 is A, 1 is B, 0.5 is anybody."""
    def chances(self, colour):
        return np.zeros(2) if colour is None else np.array([1 - colour[0], colour[0]])


RULES = {"who": {k: np.full((len(STEPS), 2), 1.0).tolist() for k in ("kick", "carry", "win")}, "next": {}}


def match(*players, n=60, seen=True):
    """near[t] for players given as (number, shirt, distance from the ball in body heights)."""
    boxes = np.array([(100 + 20 * d, 80, 110 + 20 * d, 100) for _, _, d in players], float).reshape(-1, 4)
    ids, shirts = [p[0] for p in players], np.array([[p[1]] * 3 for p in players], float).reshape(-1, 3)
    one = near_ball((105, 98), boxes, ids, shirts) if seen else near_ball(None, boxes, ids, shirts)
    return [one] * n


def event(type, time, success=None):
    return dict(type=type, contact=time, success=success)


def test_the_closest_player_acts():
    (team, player, sure), = who_acts([event("pass", 30)], match((7, 0, 0.1), (9, 1, 1.8)), Kits(), RULES)
    assert (team, player) == ("A", 7) and sure > 0.9


def test_two_teams_equally_close_stay_unknown():
    (team, player, sure), = who_acts([event("tackle", 30)], match((7, 0, 0.2), (9, 1, 0.2)), Kits(), RULES)
    assert team is player is None and 0.45 < sure < 0.6


def test_two_team_mates_equally_close_give_the_team_but_no_player():
    (team, player, sure), = who_acts([event("pass", 30)], match((7, 1, 0.2), (9, 1, 0.2)), Kits(), RULES)
    assert team == "B" and player is None and sure > 0.9


def test_nobody_near_or_no_ball_means_unknown():
    for near in (match((7, 0, 9)), match(), match((7, 0, 0.1), seen=False)):
        assert who_acts([event("pass", 30)], near, Kits(), RULES)[0][:2] == (None, None)


def test_the_next_action_helps_and_a_long_gap_does_not():
    rules = dict(RULES, next={"pass ok other": 0.9, "pass lost other": 0.1})
    near = match((7, 0, 0.1)) + match((7, 0, 0.2), (9, 1, 0.2))
    for success, team in ((True, "A"), (False, "B"), (None, None)):
        first, second = who_acts([event("pass", 50, success), event("pass", 75)], near, Kits(), rules)
        assert first[0] == "A" and second[0] == team, success
    far = near[:60] + match(n=200) + near[60:]
    assert who_acts([event("pass", 50, True), event("pass", 290)], far, Kits(), rules)[1][0] is None


def test_a_later_action_explains_an_earlier_one():
    near = match((7, 0, 0.2), (9, 1, 0.2)) + match((7, 0, 0.1))
    rules = dict(RULES, next={"pass ok other": 0.9})
    first, second = who_acts([event("pass", 50, True), event("pass", 75)], near, Kits(), rules)
    assert first[:2] == ("A", 7) and second[0] == "A"


def test_a_player_of_the_other_team_is_not_named_for_the_team():
    """The neighbours say A, the only player at the ball wears B: somebody of A did it, but not this one."""
    near = match((1, 0, 0.1)) + match((7, 0.9, 0.1)) + match((2, 0, 0.1))
    rules = dict(RULES, next={"pass ok other": 0.97, "carry ok other": 0.97})
    said = who_acts([event("pass", 50, True), event("carry", 80, True), event("pass", 130)], near, Kits(), rules)
    assert said[1][:2] == ("A", None)


def test_nobody_is_named_when_a_stranger_most_likely_acts():
    class WithKeeper(Kits):
        def chances(self, colour):
            return np.zeros(2) if colour is None or colour[0] == 5 else super().chances(colour)
    (_, player, _), = who_acts([event("save", 30)], match((1, 5, 0.1), (9, 0, 0.35)), WithKeeper(), RULES)
    assert player is None


def test_someone_seen_only_long_after_the_kick_is_not_the_kicker():
    near = match(n=36) + match((9, 1, 1.9))
    assert who_acts([event("pass", 30)], near, Kits(), PLAIN)[0][:2] == (None, None)


def test_an_empty_list_and_the_ends_of_the_video():
    assert who_acts([], [], Kits(), RULES) == []
    near = match((7, 0, 0.1), n=3)
    assert [w[0] for w in who_acts([event("pass", 0), event("shot", 2)], near, Kits(), RULES)] == ["A", "A"]
    assert set(RULE.values()) == {"kick", "carry"}
