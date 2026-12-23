from training.exam import exam, together


def event(kind, s, **more):
    return dict(dict(type=kind, time_s=s, team=0, length=None, success=None, on_target=None, setpiece=None, probs={}), **more)


def test_the_exam_shows_what_chance_would_get():
    truth = [event("pass", s) for s in range(2, 200, 4)]
    right = [event("pass", s, team="A") for s in range(2, 200, 4)]
    close, wide = together([(right, truth)], 0.5), together([(right, truth)], 1.0)
    assert close["f1"] == wide["f1"] == 1 and close["chance_f1"] < 0.6
    assert exam([(right, truth)])["all_within_0.5_s"] == close


def test_the_exam_says_how_many_guesses_were_not_judged():
    truth = [event("pass", 5), event("carry", 20, unclear=True)]
    got = exam([([event("pass", 5, team="A"), event("carry", 20.2, team="A")], truth)])
    assert got["skipped_as_unclear"] == {"carry": 1} and got["all_within_1_s"]["f1"] == 1
