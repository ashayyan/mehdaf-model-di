import io
import pickle
import zipfile

import numpy as np
import pytest

from training.soccertrack import answers, camera_path, follow, read_events, read_table


def action(label, ms, player, team="left"):
    return dict(label=label, position=str(ms), player_id=player, team=team, gameTime="1 - 0:00")


def entry(ms, player, kinds, to=None):
    x, y = to or ("", "")
    return dict(event_time=str(ms + 1000), player_id=player, event_types=kinds, x="0.5", y="0.5", relative_x=str(x), relative_y=str(y))


ACTIONS = [action("PASS", 0, "7"), action("DRIVE", 2000, "8"), action("PASS", 4000, "8"), action("HIGH PASS", 6000, "20", "right"),
           action("DRIVE", 8000, "21", "right"), action("SHOT", 9000, "21", "right"), action("CROSS", 20000, "21", "right"),
           action("GOAL", 21000, "20", "right"), action("PASS", 60000, "7")]
ENTRIES = [entry(0, "7", "passSucceeded shortPassSucceeded", (0.55, 0.5)), entry(4000, "8", "passFailed", (0.8, 0.5)),
           entry(6000, "20", "intercept clearance", (0.9, 0.5)), entry(9000, "21", "shot shotOnTarget"), entry(9700, "1", "saveDiving"),
           entry(15000, "1", "saveByCatching"), entry(17000, "8", "tackleFailed groundDuelFailed"),
           entry(20000, "21", "crossSucceeded cornerKick", (0.6, 0.9)), entry(21000, "20", "goal header"),
           entry(60000, "7", "passSucceeded", (0.5, 0.6))]
BALL = np.zeros((2000, 2))
BALL[100:] = (20, 0)          # the ball moved 20 metres between 2 and 4 s


def events():
    side = [action("PASS", 55000, "1")]
    return read_events(ACTIONS + side, ENTRIES, BALL)


def test_events_get_the_facts_of_both_files():
    found, unclear = events()
    by = {(e["type"], round(e["time_s"])): e for e in found}
    first = by["pass", 0]
    assert (first["length"], first["success"], first["setpiece"], first["team"]) == ("short", True, "kickoff", 0)
    lost = by["pass", 4]
    assert (lost["length"], lost["success"], lost["setpiece"]) == ("long", False, None)
    assert by["interception", 6]["team"] == by["clearance", 6]["team"] == 1 and ("pass", 6) not in by
    assert by["shot", 9]["on_target"] is True and by["shot", 21]["on_target"] is True
    assert by["pass", 20]["setpiece"] == "corner"
    assert by["tackle", 17]["success"] is False and by["tackle", 17]["team"] == 0
    assert first["frame"] == 0 and lost["frame"] == 50


def test_a_catch_long_after_the_shot_is_no_save():
    found, _ = events()
    assert [round(e["time_s"], 1) for e in found if e["type"] == "save"] == [9.7]


def test_only_a_run_of_five_metres_is_a_carry_and_shorter_ones_are_left_open():
    found, unclear = events()
    assert [e["time_s"] for e in found if e["type"] == "carry"] == [2.0]
    assert [e["time_s"] for e in unclear] == [8.0]
    t = answers(found, unclear, 1000)
    assert (t["action"][99:102] == -1).all() and t["action"][25] == 6 and t["action"][500] == 0


def test_the_path_follows_the_ball_and_not_a_brighter_thing_far_from_the_hint():
    n = 30
    ball = np.c_[np.linspace(100, 400, n), np.full(n, 200.)]
    places = [np.array([[*b, 0.3], [900, 200, 0.9]]) for b in ball]
    places[10] = places[10][1:]
    path = follow(places, ball + 25, np.full(n, 50.))
    assert np.isnan(path[10]).all()
    keep = np.arange(n) != 10
    assert np.allclose(path[keep], ball[keep])
    assert follow([], np.zeros((0, 2)), np.zeros(0)).shape == (0, 2)


def test_the_window_stays_in_the_picture_and_keeps_the_ball():
    rng = np.random.default_rng(0)
    ball = np.c_[np.repeat([50, 3900, 2000], 200), np.repeat([1000, 100, 500], 200)].astype(float)
    tall = np.repeat([90., 30., 50.], 200)
    x, y, w = camera_path(ball, np.tile([2000., 400.], (600, 1)), tall, (4096, 1080), rng).T
    h = w * 9 / 16
    assert (x >= 0).all() and (y >= 0).all() and (x + w <= 4096.01).all() and (y + h <= 1080.01).all()
    assert (ball[:, 0] > x).all() and (ball[:, 0] < x + w).all() and (ball[:, 1] > y).all() and (ball[:, 1] < y + h).all()
    assert 640 <= w.min() and w.max() <= 1600
    assert np.median(w[:150]) > 2 * np.median(w[250:350])        # closer in where the players are small


class Evil:
    def __reduce__(self):
        return print, ("this must not run",)


def save(path, value):
    f = io.BytesIO()
    np.lib.format.write_array(f, value, allow_pickle=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("a.npy", f.getvalue())


def test_a_table_may_hold_arrays_but_no_program(tmp_path, capsys):
    good, bad = np.empty(1, object), np.empty(1, object)
    good[0], bad[0] = np.arange(3.), Evil()
    save(tmp_path / "good.npz", good)
    save(tmp_path / "bad.npz", bad)
    assert read_table(tmp_path / "good.npz")["a"][0].tolist() == [0, 1, 2]
    with pytest.raises((ValueError, pickle.UnpicklingError)):
        read_table(tmp_path / "bad.npz")
    assert "must not run" not in capsys.readouterr().out
