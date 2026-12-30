import pytest

from onball.schema import length_label, new_event, automatic


def test_unanswered_questions_are_none():
    e = new_event("pass", 12.5)
    assert (e["type"], e["time_s"], e["source"], e["probs"]) == ("pass", 12.5, "user", {})
    assert all(e[k] is None for k in ("team", "player", "length", "success", "on_target", "setpiece", "outcome",
                                        "role", "x_m", "y_m"))


@pytest.mark.parametrize("bad", [dict(type="dribble"), dict(type="pass", length="huge"), dict(type="pass", colour="red"),
                                 dict(type="pass", setpiece="kick"), dict(type="shot", outcome="lost"),
                                 dict(type="save", role="referee")])
def test_values_outside_the_schema_are_refused(bad):
    with pytest.raises(ValueError):
        new_event(time_s=1.0, **bad)


def test_events_do_not_share_their_probabilities():
    a, b = new_event("pass", 1), new_event("pass", 2)
    a["probs"]["pass"] = 0.9
    assert b["probs"] == {}


@pytest.mark.parametrize("metres,label", [(14.9, "short"), (15, "medium"), (29.9, "medium"), (30, "long")])
def test_length_limits(metres, label):
    assert length_label(metres) == label


def test_which_names_the_app_gave():
    assert automatic("A-7") and automatic("B-12")
    assert not any(automatic(x) for x in (None, "", "7", "A-", "A-7b", "C-7", "Ali", "a-7", "A-7 "))
