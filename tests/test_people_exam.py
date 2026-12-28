from pathlib import Path

import numpy as np
import pytest

from onball.pitch import EVERY, POINTS, Camera
from training import people_exam
from training.people_exam import LONG, WINDOWS, count, pieces, table, truth, whole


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


def test_where_no_places_are_published_nothing_is_said_about_the_boxes():
    kind, team = truth(Flat(np.zeros((0, 2)), [], []), 0, np.array([box(0, 0), box(5, 33)]))
    assert kind.tolist() == ["", ""] and team.tolist() == [-1, -1]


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
    linesman = count([(np.array(["outside", "player"]), np.array([-1, 0]))], [(np.array(["referee", "player"]), np.array([-1, 0]), 0)])
    assert linesman["outside"]["role"] == 1                                     # the lists do not tell who is one
    assert table({"0850": c, "0851": c}).splitlines()[-1].split()[2:5] == ["10", "60.0", "20.0"]


@pytest.mark.parametrize("closer", (False, True))
def test_a_whole_half_goes_through_the_engine_without_a_break(tmp_path, monkeypatch, closer):
    class Video:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def frames(self, size, closer=None):
            small, large = np.full((360, 640, 3), (60, 120, 50), np.uint8), np.zeros((720, 1280, 3), np.uint8)
            if closer:
                assert closer[1](1280, 720) == (1280, 720)
                return ((k / 12.5, small, None if k % closer[0] else large) for k in range(19))
            return ((k / 12.5, small) for k in range(19))

    class Pitch:
        """Knows the camera from the second look on, and three images late."""
        seen = said = 0

        def __init__(self, ground):
            assert ground == "ground of v.mp4"

        def add(self, heats, images, cuts):
            assert not any(cuts)
            self.seen += len(images)
            return self.finish(self.seen - 3)

        def finish(self, until=19):
            out = [Camera(np.r_[1, np.zeros(3), 1, np.zeros(5), 105, 68], 0.5) if k > 3 else None for k in range(self.said, until)]
            self.said = until
            return out

    def net(x):
        n = len(x["image"])
        player, box = np.zeros((n, 1, 45, 80), np.float32), np.full((n, 4, 45, 80), 20, np.float32)
        player[:, 0, 10, 10] = 0.9
        kinds = [np.zeros((n, 4, 45, 80), np.float32)] if closer else []
        return [np.zeros((n, 1, 90, 160), np.float32), player, box, np.zeros((-(-n // EVERY), POINTS, 45, 80), np.float32), *kinds]
    net.picture = 640, 360
    if closer:
        (tmp_path / "closer.onnx").touch()

    def look(x):
        return [np.tile(np.float32([0, 0, 1, 0]), (len(x["person"]), 1))]
    monkeypatch.setattr(people_exam, "load", lambda path, *a, **k: look if Path(path).name == "closer.onnx" else net)
    monkeypatch.setattr(people_exam.engine, "closer_file", lambda models: tmp_path / "closer.onnx" if closer else None)
    monkeypatch.setattr(people_exam, "VideoReader", Video)
    monkeypatch.setattr(people_exam.engine, "PitchPath", Pitch)
    monkeypatch.setattr(people_exam.engine, "look_around", lambda video, locator: "ground of " + video)
    first = whole("v.mp4", "l.onnx", tmp_path / "s.npz")
    monkeypatch.setattr(people_exam, "load", None)                 # the second time it is only read
    for seen, found in (first, whole("v.mp4", "l.onnx", tmp_path / "s.npz")):
        assert len(seen) == len(found) == 19 and [c is None for c in found] == [True] * 4 + [False] * 15
        assert {int(i) for ids, *_ in seen for i in ids} == {0} and seen[3][1].shape == (1, 5) and seen[3][2].shape == (1, 10)
        assert found[5].sure == 0.5 and found[5].size == (105, 68)
        if closer:                                                 # as in the app, every sixth picture
            assert [np.isfinite(s[4]).all() for s in seen] == [k % 6 == 0 for k in range(19)]
