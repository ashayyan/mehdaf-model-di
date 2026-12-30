import errno
from types import SimpleNamespace

import numpy as np
import pytest

from onball import shown
from onball.shown import Shown, on_pitch


def camera(sure=0.9):
    """Straight above the pitch, ten pixels to a metre."""
    return SimpleNamespace(sure=sure, size=(100.0, 64.0),
                           to_metres=lambda xy: (np.asarray(xy, float).reshape(-1, 2) - (320, 180)) * (0.1, -0.1))


def image(*people):
    """The box of each one, and what people() said of them: (x, y of the feet, role, team)."""
    boxes = np.array([(x - 5.03, y - 20.51, x + 5.03, y, 0.8) for x, y, _, _ in people], np.float32).reshape(-1, 5)
    said = np.array([p[2] for p in people], "U8"), np.array([p[3] for p in people], int), np.zeros((len(people), 2))
    return (np.arange(len(people)), boxes), said


def film(cameras, *images):
    boxes, said = zip(*images)
    return Shown.of(boxes, said, cameras)


@pytest.fixture
def made():
    return film([camera(), None, camera(0.3), camera()],
                image((320, 180, "player", 0), (420, 80, "keeper", 1), (100, 90, "nobody", -1), (321, 200, "", -1)),
                image((50, 60, "referee", -1)), image((50, 60, "outside", -1)), image())


def same(a, b):
    assert len(a) == len(b)
    for one, other in zip((a.at(i) for i in range(len(a))), (b.at(i) for i in range(len(b)))):
        assert one.roles == other.roles and one.teams == other.teams and one.pitch == other.pitch
        assert one.names == other.names
        np.testing.assert_array_equal(one.boxes, other.boxes)
        np.testing.assert_array_equal(one.places, other.places)


def test_everybody_but_nobody_is_there_in_each_image(made):
    assert len(made) == 4
    first, second, third, last = (made.at(i) for i in range(4))
    assert first.roles == ["player", "keeper", "player"] and first.teams == [0, 1, -1] and first.pitch
    np.testing.assert_allclose(first.boxes[0], (314.97, 159.49, 325.03, 180), atol=1 / 32)
    np.testing.assert_allclose(first.places, [(0, 0), (10, 10), (0.1, -2)], atol=0.005)
    assert second.roles == ["referee"] and not second.pitch and np.isnan(second.places).all()
    assert third.roles == ["outside"] and not third.pitch and np.isnan(third.places).all()       # the camera is not sure
    assert last.roles == [] and last.boxes.shape == (0, 4) and last.pitch


def test_outside_the_film_there_is_nobody(made):
    for i in (-1, 4, 10**6):
        assert made.at(i).roles == [] and not made.at(i).pitch
    assert len(Shown.of([], [], [])) == 0 and Shown.of([], [], []).at(0).roles == []


def test_a_box_that_leaves_the_picture_is_kept_as_it_is():
    a = film([None], image((-3, 12, "player", 0), (643, 380, "player", 1)))
    np.testing.assert_allclose(a.at(0).boxes[:, :2], [(-8.03, -8.51), (637.97, 359.49)], atol=1 / 32)


def test_a_place_far_from_the_pitch_or_below_the_picture_is_not_known():
    at = on_pitch(camera(), [(320, 180), (320, -170), (320, -190), (-300, 180)])
    np.testing.assert_array_equal(np.isfinite(at).all(1), [True, True, False, False])
    assert np.isnan(on_pitch(None, [(320, 180)])).all() and np.isnan(on_pitch(camera(0.39), [(320, 180)])).all()
    who = film([camera()], image((320, 355, "player", 0), (320, 358, "player", 0))).at(0)
    np.testing.assert_array_equal(np.isfinite(who.places).all(1), [True, False])                 # nobody sees his feet


def test_there_and_back(made, tmp_path):
    path = tmp_path / "new" / "7.who.npz"
    made.save(path)
    same(made, Shown.load(path))
    empty = film([None, camera()], image(), image())
    empty.save(path)
    same(empty, Shown.load(path))
    assert [f.name for f in path.parent.iterdir()] == ["7.who.npz"]


def test_names_are_kept(tmp_path):
    boxes, said = zip(image((320, 180, "player", 0), (100, 90, "nobody", -1), (420, 80, "keeper", 1)), image((50, 60, "referee", -1)))
    who = Shown.of(boxes, said, [camera(), camera()], [np.array([3, -1, 12]), np.array([-1])])
    assert who.at(0).names == [3, 12] and who.at(1).names == [-1] and who.at(2).names == []
    who.save(tmp_path / "7.who.npz")
    same(who, Shown.load(tmp_path / "7.who.npz"))


def test_a_file_of_version_1_has_no_names(made, tmp_path):
    path = tmp_path / "7.who.npz"
    np.savez_compressed(path, layout=1, **{k: getattr(made, k) for k in ("count", "pitch", "box", "role", "team", "place")})
    same(made, Shown.load(path))
    assert Shown.load(path).at(0).names == [-1, -1, -1]


def test_a_file_that_is_no_use_gives_nothing(made, tmp_path, monkeypatch):
    path = tmp_path / "7.who.npz"
    assert Shown.load(path) is None
    made.save(path)
    whole = path.read_bytes()
    for content in (b"", b"half a file", whole[:len(whole) // 2], whole[:-1]):
        path.write_bytes(content)
        assert Shown.load(path) is None
    for i in range(0, len(whole), 7):                      # damaged anywhere: nothing, or what was stored, but never an error
        path.write_bytes(whole[:i] + bytes([whole[i] ^ 0xFF]) + whole[i + 1:])
        Shown.load(path)
    np.save(open(path, "wb"), np.zeros(3))
    assert Shown.load(path) is None
    np.savez(path, features=np.zeros(3))
    assert Shown.load(path) is None
    monkeypatch.setattr(shown, "LAYOUTS", (99,))
    path.write_bytes(whole)
    assert Shown.load(path) is None


def test_numbers_that_do_not_fit_together_give_nothing(made, tmp_path):
    path = tmp_path / "7.who.npz"
    made.count = made.count + 1
    made.save(path)
    assert Shown.load(path) is None


def test_a_full_disk_leaves_the_old_file_and_no_half_one(made, tmp_path, monkeypatch):
    path = tmp_path / "7.who.npz"
    path.write_bytes(b"old")

    def full(file, **_):
        file.write(b"half")
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(shown.np, "savez_compressed", full)
    with pytest.raises(OSError):
        made.save(path)
    assert path.read_bytes() == b"old" and len(list(tmp_path.iterdir())) == 1
