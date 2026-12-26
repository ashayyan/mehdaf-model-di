import io
import pickle
import zipfile

import numpy as np
import pytest

from training import soccertrack
from training.soccertrack import answers, as_engine, camera_path, follow, nudge, read_events, read_table, straighten


def action(label, ms, player, team="left"):
    return dict(label=label, position=str(ms), player_id=player, team=team, gameTime="1 - 0:00")


def entry(ms, player, kinds, to=None):
    """to: metres across and along the pitch. The export's x runs across the pitch and its y along it."""
    x, y = (0.5 + to[0] / 68, 0.5 + to[1] / 105) if to else ("", "")
    return dict(event_time=str(ms + 1000), player_id=player, event_types=kinds, x="0.5", y="0.5", relative_x=str(x), relative_y=str(y))


ACTIONS = [action("PASS", 0, "7"), action("DRIVE", 2000, "8"), action("PASS", 4000, "8"), action("HIGH PASS", 6000, "20", "right"),
           action("DRIVE", 8000, "21", "right"), action("SHOT", 9000, "21", "right"), action("CROSS", 20000, "21", "right"),
           action("GOAL", 21000, "20", "right"), action("PASS", 60000, "7")]
ENTRIES = [entry(0, "7", "passSucceeded shortPassSucceeded", (0, 14)), entry(4000, "8", "passFailed", (0, 31)),
           entry(6000, "20", "intercept clearance", (0, 40)), entry(9000, "21", "shot shotOnTarget"), entry(9700, "1", "saveDiving"),
           entry(15000, "1", "saveByCatching"), entry(17000, "8", "tackleFailed groundDuelFailed"),
           entry(20000, "21", "crossSucceeded cornerKick", (16, 0)), entry(21000, "20", "goal header"),
           entry(60000, "7", "passSucceeded", (5, 0))]
BALL = np.zeros((2000, 2))
BALL[50:1500] = (20, 0)          # the ball moved 20 metres while it was carried between 2 and 4 s
BALL[50:52] = 0


def events():
    side = [action("PASS", 55000, "1")]
    return read_events(ACTIONS + side, ENTRIES, BALL)


def found(actions, entries, ball=BALL):
    """(kind, second, team, success) of the events. A pass by player 7 of the left team at 0 s gives the clock."""
    got, unclear = read_events([action("PASS", 0, "7"), *actions], [entry(0, "7", "passSucceeded"), *entries], ball)
    return [(e["type"], e["time_s"], e["team"], e["success"]) for e in got if e["time_s"]], unclear


def test_events_get_the_facts_of_both_files():
    got, unclear = events()
    by = {(e["type"], round(e["time_s"])): e for e in got}
    first = by["pass", 0]
    assert (first["length"], first["success"], first["setpiece"], first["team"]) == ("short", True, "kickoff", 0)
    lost = by["pass", 4]
    assert (lost["length"], lost["success"], lost["setpiece"]) == ("long", False, None)
    assert by["interception", 6]["team"] == by["clearance", 6]["team"] == 1 and ("pass", 6) not in by
    assert by["shot", 9]["on_target"] is True and by["shot", 21]["on_target"] is True
    assert by["pass", 20]["setpiece"] == "corner" and by["pass", 20]["length"] == "medium"
    assert by["tackle", 17]["success"] is False and by["tackle", 17]["team"] == 0
    assert first["frame"] == 0 and lost["frame"] == 50


def test_a_catch_long_after_the_shot_is_no_save():
    got, _ = events()
    assert [round(e["time_s"], 1) for e in got if e["type"] == "save"] == [9.7]


def test_only_a_run_of_five_metres_is_a_carry_and_shorter_ones_are_left_open():
    got, unclear = events()
    assert [e["time_s"] for e in got if e["type"] == "carry"] == [2.0]
    assert [e["time_s"] for e in unclear] == [8.0]
    t = answers(got, unclear, 1000)
    assert (t["action"][99:102] == -1).all() and t["action"][25] == 6 and t["action"][500] == 0


def test_a_ball_taken_from_a_player_who_had_it_is_a_tackle_and_a_caught_pass_an_interception():
    taken, _ = found([action("DRIVE", 10000, "7"), action("PASS", 12000, "20", "right")], [entry(12000, "20", "cutoff passSucceeded")])
    assert ("tackle", 12, 1, True) in taken and "interception" not in [e[0] for e in taken]
    caught, _ = found([action("PASS", 10000, "7"), action("PASS", 12000, "20", "right")], [entry(12000, "20", "cutoff passSucceeded")])
    assert ("interception", 12, 1, True) in caught and "tackle" not in [e[0] for e in caught]
    won, _ = found([action("DRIVE", 9000, "7"), action("PLAYER SUCCESSFUL TACKLE", 10000, "20", "right")],
                   [entry(10000, "20", "groundDuelSucceeded cutoff")])
    assert [e for e in won if e[0] != "carry"] == [("tackle", 10, 1, True)]


def test_actions_of_the_player_who_lost_the_duel_are_not_his():
    got, _ = found([action("SHOT", 10000, "20", "right"), action("SHOT", 10000, "7"), action("PASS", 20000, "20", "right"),
                    action("PASS", 20000, "8"), action("PASS", 25000, "8"), action("PLAYER SUCCESSFUL TACKLE", 30000, "20", "right")],
                   [entry(10000, "20", "aerialDuelFailed"), entry(10000, "7", "shot shotMissed"),
                    entry(20000, "20", "groundDuelFailed"), entry(20000, "8", "passSucceeded"), entry(25000, "8", "passSucceeded"),
                    entry(30000, "20", "groundDuelFailed"), entry(30000, "7", "tackleSucceeded groundDuelSucceeded")])
    assert got == [("shot", 10, 0, None), ("pass", 20, 0, True), ("pass", 25, 0, True), ("tackle", 30, 0, True)]


def test_a_block_belongs_to_the_player_whose_body_it_was():
    side = action("PASS", 40000, "20", "right"), entry(40000, "20", "passSucceeded")
    nameless = dict(action("BALL PLAYER BLOCK", 10000, None), player_id=None)
    got, _ = found([action("PASS", 9000, "7"), nameless, side[0]], [entry(10000, "20", "block"), side[1]])
    assert [e for e in got if e[0] == "block"] == [("block", 10, 1, True)]
    got, _ = found([action("PASS", 9000, "7"), nameless, side[0]], [side[1]])
    assert [e for e in got if e[0] == "block"] == [("block", 10, 1, True)]


def test_a_carry_over_the_line_is_lost():
    def carry(team):
        got, _ = found([action("DRIVE", 2000, "7"), action("OUT", 4000, None, team)], [])
        return [e[3] for e in got if e[0] == "carry"]
    assert carry("left") == [False] and carry("right") == [None]


def test_the_first_touch_after_a_lost_pass_is_an_interception():
    after = action("PASS", 14000, "20", "right"), entry(14000, "20", "passSucceeded")
    got, _ = found([action("PASS", 10000, "7"), after[0]], [entry(10000, "7", "passFailed"), entry(12000, "20", "possession"), after[1]])
    assert ("interception", 12, 1, True) in got
    out, _ = found([action("PASS", 10000, "7"), action("OUT", 11000, None), after[0]], [entry(10000, "7", "passFailed"), after[1]])
    assert "interception" not in [e[0] for e in out]
    cleared, unclear = found([action("PASS", 10000, "7"), after[0]], [entry(10000, "7", "clearance"), after[1]])
    assert "interception" not in [e[0] for e in cleared] and [(e["type"], e["time_s"]) for e in unclear] == [("interception", 14)]


def test_a_catch_is_no_clearance_and_a_kickoff_is_at_the_centre_spot():
    got, _ = found([action("PASS", 10000, "20", "right")], [entry(10000, "20", "aerialClearanceSucceeded intercept aerialClearanceSucceededByCatch")])
    assert "clearance" not in [e[0] for e in got] and ("interception", 10, 1, True) in got
    far = read_events([action("PASS", 0, "7")], [entry(0, "7", "passSucceeded")], np.full((99, 2), 10.0))[0]
    assert far[0]["setpiece"] is None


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


def test_a_bent_ball_track_is_laid_over_the_players_who_had_the_ball():
    rng = np.random.default_rng(1)
    true = np.c_[rng.uniform(-50, 50, 900), rng.uniform(-32, 32, 900)]
    bent = np.c_[true[:, 0], true[:, 1] - 4 - 0.12 * true[:, 1]]
    at = np.arange(0, 900, 3)
    player = true[at] + rng.normal(0, 0.8, (300, 2))
    player[::9] += 25                                     # somebody else
    assert np.median(np.linalg.norm(straighten(bent, at, player)(bent) - true, axis=1)) < 0.5
    assert straighten(true, at, player)(true) is true           # a good track stays as it is
    with pytest.raises(ValueError):
        straighten(true, at, rng.permutation(player))


def test_a_wrong_camera_is_corrected_by_the_players_around():
    frame = np.repeat(np.arange(100), 8)
    placed = np.tile(np.c_[np.arange(8) * 100.0, np.full(8, 300.0)], (100, 1))
    feet = placed + [-10, 30]
    feet[::8] += 500
    hint = np.full((100, 2), 350.0)
    assert np.allclose(nudge(hint, frame, placed, feet), hint + [-10, 30], atol=1)


def test_a_lost_ball_is_stored_as_the_engine_gives_it():
    xy = np.full((40, 2), np.nan)
    xy[2:5], xy[8], xy[30:] = (100, 50), (140, 90), (300, 200)
    got, seen = as_engine(xy)
    assert np.allclose(got[6], (120, 70)) and seen[5:8].all()                       # a short gap: a straight line
    assert (got[9:30] == (140, 90)).all() and not seen[9:30].any()                  # a long one: it stays
    assert (got[:2] == (320, 180)).all() and not seen[:2].any() and seen[30:].all()


def test_the_finder_gets_red_green_blue(monkeypatch):
    shown = []

    def net(x):
        shown.append(x["image"])
        return np.zeros((8, 1, 90, 160)), np.zeros((8, 1, 45, 80)), np.zeros((8, 4, 45, 80))
    net.picture = 640, 360
    img = np.zeros((400, 800, 3), np.uint8)
    img[..., 2] = 255                                     # red as OpenCV reads it
    soccertrack._look(net, [img], np.array([[400.0, 200.0]]), 640)
    assert shown[0][0, 0].min() > shown[0][0, 2].max()


def test_the_length_of_a_kick_is_corrected_with_the_track():
    kick = [entry(0, "7", "passSucceeded", (0, 20))]
    lengths = [read_events([action("PASS", 0, "7", team)], kick, BALL, bend)[0][0]["length"]
               for team in ("left", "right") for bend in (lambda xy: xy, lambda xy: xy * [0.5, 1], lambda xy: xy * [1, 0.5])]
    assert lengths == ["medium", "short", "medium"] * 2


def carries(actions, entries, ball=BALL, **more):
    got, unclear = read_events([action("PASS", 0, "7"), action("PASS", 90000, "20", "right"), *actions],
                               [entry(0, "7", "passSucceeded"), entry(90000, "20", "passSucceeded"), *entries], ball, **more)
    return [(e["time_s"], e["team"], e["success"]) for e in got if e["type"] == "carry"], \
        [(e["type"], e["time_s"]) for e in unclear]


RUN = np.c_[np.arange(3000) * 0.2, np.zeros(3000)]         # the ball moves five metres each second


def test_a_run_after_a_won_ball_is_a_carry_although_the_list_is_silent():
    kick = action("PASS", 13000, "20", "right"), entry(13000, "20", "passSucceeded")
    for gain in ("possession", "tackleSucceeded groundDuelSucceeded", "intercept"):
        assert carries([kick[0]], [entry(10000, "20", gain), kick[1]], RUN) == ([(10, 1, True)], [])
    assert carries([kick[0]], [entry(12600, "20", "possession"), kick[1]], RUN) == ([], [("carry", 12.6)])
    assert carries([kick[0], action("OUT", 11000, None)], [entry(10000, "20", "possession"), kick[1]], RUN)[0] == []
    assert carries([kick[0]], [entry(10000, "20", "possession"), entry(11000, "7", "cutoff"), kick[1]], RUN)[0] == []


def test_a_run_with_a_push_on_the_way_is_one_carry():
    way = [action("DRIVE", 10000, "7"), action("DRIVE", 12000, "7"), action("PASS", 14000, "7")]
    rows = [entry(10000, "7", "passReceived"), entry(12000, "7", "dribbleToSpace"), entry(14000, "7", "passSucceeded")]
    assert carries(way, rows, RUN)[0] == [(10, 0, True)]
    assert carries(way, [*rows, entry(11000, "20", "cutoff")], RUN)[0] == [(10, 0, True), (12, 0, True)]


def test_a_ball_that_rolls_on_alone_is_no_carry():
    way = [action("DRIVE", 10000, "7"), action("PASS", 13000, "8")], [entry(13000, "8", "passSucceeded")]
    assert carries(*way, RUN)[0] == [(10, 0, True)]
    stands = carries(*way, RUN, where=lambda player, ms: np.zeros(2))
    assert stands == ([], [("carry", 10)])
    assert carries(*way, RUN, where=lambda player, ms: np.array([ms / 200, 0]))[0] == [(10, 0, True)]


def test_the_raw_export_knows_who_a_nameless_action_was():
    side = [action("PASS", 40000, "20", "right"), action("PASS", 50000, "8")], \
        [entry(40000, "20", "passSucceeded"), entry(50000, "8", "passSucceeded")]
    nameless = action("PASS", 10000, None)
    got, _ = found([nameless, *side[0]], [entry(10000, "20", "intercept passSucceeded"), *side[1]])
    assert [e for e in got if e[1] == 10] == [("interception", 10, 1, True), ("pass", 10, 1, True)]
    got, _ = found([nameless, *side[0]], [entry(10000, "20", "clearance"), *side[1]])
    assert [e for e in got if e[1] == 10] == [("clearance", 10, 1, None)]
    lost, _ = found([action("PASS", 10000, "7"), *side[0]], [entry(10000, "7", "aerialDuelFailed"),
                                                           entry(10000, "20", "aerialDuelSucceeded passSucceeded"), *side[1]])
    assert [e for e in lost if e[1] == 10] == [("pass", 10, 1, True)]
    shot, _ = found([action("SHOT", 10000, "7"), *side[0]], [entry(10000, "7", "aerialDuelFailed"),
                                                           entry(10000, "20", "aerialDuelSucceeded shotOnTarget"), *side[1]])
    assert [e[:3] for e in shot if e[1] == 10] == [("shot", 10, 1)]


def test_who_had_the_ball_is_read_from_the_raw_export():
    side = [action("PASS", 40000, "20", "right"), action("PASS", 50000, "8")], \
        [entry(40000, "20", "passSucceeded"), entry(50000, "8", "passSucceeded")]
    got, _ = found(side[0], [entry(10000, "7", "possession dribbleFailed"), entry(10200, "20", "cutoff"), *side[1]])
    assert ("tackle", 10.2, 1, True) in got and "interception" not in [e[0] for e in got]
    got, _ = found([action("PASS", 10000, "7"), action("OUT", 12000, None), *side[0]],
                   [entry(10000, "7", "passFailed"), entry(11000, "20", "possession"), *side[1]])
    assert ("interception", 11, 1, True) in got
    _, unclear = found(side[0], [entry(10000, "7", "possession"), entry(11000, "20", "possession"), *side[1]])
    assert ("tackle", 11) in [(e["type"], e["time_s"]) for e in unclear]


def test_a_clearance_gets_its_length_from_the_ball():
    def length(after):
        got = read_events([action("PASS", 0, "7"), action("PASS", 10000, "7"), after],
                          [entry(0, "7", "passSucceeded"), entry(10000, "7", "clearance"),
                           *([entry(int(after["position"]), "20", "passSucceeded")] if after["player_id"] else [])], RUN)[0]
        return next(e["length"] for e in got if e["type"] == "clearance")
    assert length(action("PASS", 12000, "20", "right")) == "short" and length(action("PASS", 14000, "20", "right")) == "medium"
    assert length(action("PASS", 16000, "20", "right")) is None and length(action("OUT", 12000, None)) is None


def test_exchanged_player_numbers_are_found():
    events = [1, 2, 3, 1, 2] * 20
    swapped = [{1: 2, 2: 1}.get(e, e) if i % 9 else 3 for i, e in enumerate(events)]
    assert soccertrack.same_people(events, swapped)[1:] in (({1: 2, 2: 1}, {}), ({}, {1: 2, 2: 1}), ({1: 2, 2: 1},) * 2)
    k, before, after = soccertrack.same_people(events, swapped[:60] + events[60:])
    assert (before, after) == ({1: 2, 2: 1}, {}) and abs(k - 60) <= 5
    assert soccertrack.same_people(events, events) == (0, {}, {})
    assert soccertrack.same_people(events, [2] * 100) == (0, {}, {})       # everybody near number 2 is no exchange


def test_a_spot_that_always_fires_is_not_the_ball():
    hint = np.full((1000, 2), 900.0)
    line = [np.array([[1000.0, 700, 0.6], [800 + i % 90, 900 + i % 70, 0.5]]) if i % 3 == 0 else np.zeros((0, 3)) for i in range(1000)]
    got = soccertrack.not_the_ball([line, line], hint)
    assert [len(g) for g in got] == [1000, 1000] and all(len(f) == (i % 3 == 0) for i, f in enumerate(got[0]))
    seldom = [f if i < 60 else f[:0] for i, f in enumerate(line)]
    assert sum(map(len, soccertrack.not_the_ball([seldom, seldom], hint)[0])) == 40    # a ball at rest for some seconds stays
