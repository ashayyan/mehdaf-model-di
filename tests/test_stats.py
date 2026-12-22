from onball.stats import count_events


def ev(kind, team="A", player=None, **k):
    return dict(type=kind, team=team, player=player, **k)


def test_counts_are_split_by_team():
    c = count_events([ev("pass"), ev("pass"), ev("pass", "B"), ev("shot", "B")])
    assert c["teams"]["A"]["pass"]["total"] == 2
    assert c["teams"]["B"]["pass"]["total"] == 1
    assert c["teams"]["B"]["shot"]["total"] == 1


def test_success_and_length_are_counted():
    c = count_events([ev("pass", success=True, length="long"), ev("pass", success=False, length="short"), ev("pass")])
    p = c["teams"]["A"]["pass"]
    assert (p["successful"], p["unsuccessful"], p["long"], p["short"], p["medium"]) == (1, 1, 1, 1, 0)


def test_shots_on_and_off_target_and_goals():
    c = count_events([ev("shot", on_target=True, outcome="goal"), ev("shot", on_target=True, outcome="saved"),
                      ev("shot", on_target=False, outcome="off_target")])
    s = c["teams"]["A"]["shot"]
    assert (s["total"], s["on_target"], s["off_target"], s["goal"]) == (3, 2, 1, 1)


def test_corners_are_counted_from_the_restart():
    c = count_events([ev("pass", setpiece="corner"), ev("shot", setpiece="corner"), ev("pass", setpiece="throw_in")])
    assert c["teams"]["A"]["setpieces"] == {"corner": 2, "throw_in": 1}


def test_players_are_counted_within_their_team():
    c = count_events([ev("pass", "A", "7"), ev("pass", "A", "7"), ev("pass", "B", "7"), ev("pass", "A")])
    assert c["players"][("A", "7")]["pass"]["total"] == 2
    assert c["players"][("B", "7")]["pass"]["total"] == 1
    assert c["players"][("A", None)]["pass"]["total"] == 1


def test_event_without_a_team_is_reported_not_dropped():
    assert count_events([ev("pass", None)])["teams"][None]["pass"]["total"] == 1
