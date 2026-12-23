import numpy as np

from training.people_exam import LONG, WINDOWS, count, pieces, table, truth


class Flat:
    """A pitch seen from right above: ten pixels are one metre, the middle of the pitch is the middle of the image."""
    size = (100.0, 60.0)

    def __init__(self, metres, team, keeper):
        self.people = np.array(metres, float), None, np.array(team), np.array(keeper, bool), None

    def standing(self, i):
        return self.people

    def metres(self, i, xy):
        return np.asarray(xy, float) / 10


def box(x, y, sure=0.7):
    """Somebody who stands there."""
    return [x * 10 - 3, y * 10 - 20, x * 10 + 3, y * 10, sure]


def test_pieces_follow_each_other_and_lie_inside_the_half():
    p = pieces(20000)
    assert p.shape == (WINDOWS, LONG) and p.min() > 0 and p.max() < 20000
    assert (np.diff(p, axis=1) == 1).all() and (np.diff(p[:, 0]) > LONG).all()


def test_every_box_gets_the_person_who_stands_there():
    scene = Flat([(0, 0), (10, 5), (-48, 0), (20, 0), (20.8, 0)], [0, 1, 0, 0, 1], [0, 0, 1, 0, 0])
    boxes = np.array([box(0.5, 0.4), box(10, 5), box(-47, 0), box(-20, 10), box(5, 33), box(50.5, 3.7, 0.4),
                      box(2.9, 2.6), box(20.4, 0), box(-9, -1, 0.4), box(-9, -1), box(-30, 25, 0.4), box(-30, 25)])
    kind, team = truth(scene, 0, boxes)
    assert kind.tolist() == ["player", "player", "keeper", "referee", "outside", "thing", "", "",
                             "thing", "referee", "outside", ""]
    assert team.tolist()[:6] == [0, 1, 0, -1, -1, -1]
    assert truth(scene, 0, np.zeros((0, 5)))[0].tolist() == []


def test_published_places_that_all_lie_off_are_shifted_back():
    metres = np.array([(0, 0), (4, 6), (-8, 3), (12, -9), (20, 0), (-20, 14)], float) + (30, -25)
    boxes = np.array([box(x + 3, y + 1) for x, y in metres] + [box(27, -24)])
    kind, team = truth(Flat(metres, [0, 1, 0, 1, 0, 1], [0] * 6), 0, boxes)
    assert kind.tolist() == ["player"] * 6 + [""] and team.tolist()[:6] == [0, 1, 0, 1, 0, 1]


def test_the_count_does_not_depend_on_which_team_is_called_a():
    true = [(np.array(["player"] * 5 + ["keeper", "referee", "outside", "thing", ""]), np.array([0, 0, 0, 1, 1, 1, -1, -1, -1, -1]))]
    role = np.array(["player", "player", "referee", "player", "player", "keeper", "player", "outside", "nobody", "player"])
    for letter in ([1, 1, -1, 0, 1, 0, 1, -1, -1, 0], [0, 0, -1, 1, 0, 1, 0, -1, -1, 0]):
        c = count(true, [(role, np.array(letter), np.ones(10))])
        assert (c["player"]["n"], c["player"]["right"], c["player"]["wrong"], c["player"]["other"]) == (5, 3, 1, 1)
        assert c["keeper"]["role"] == c["keeper"]["right"] == c["referee"]["in a team"] == 1
        assert c["referee"]["role"] == c["outside"]["in a team"] == 0 and c["outside"]["role"] == c["thing"]["role"] == 1
    assert table({"0850": c, "0851": c}).splitlines()[-1].split()[2:5] == ["10", "60.0", "20.0"]
