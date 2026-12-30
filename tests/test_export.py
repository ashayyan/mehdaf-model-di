import csv
import json
import sys
import types

import numpy as np
import pytest

from onball import export
from onball.export import stats_to_csv, to_csv, to_json
from onball.schema import new_event
from onball.stats import count_events


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_csv_has_every_column(tmp_path):
    path = tmp_path / "أحداث المباراة.csv"
    to_csv([new_event("pass", 754.26, team="A", player="محمد, صلاح", length="long", success=False, setpiece="corner",
                      probs={"pass": 0.87654}, source="model"),
            new_event("shot", 5, on_target=True, outcome="goal")], path)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    first, second = rows(path)
    assert first == {"time": "12:34.3", "seconds": "754.26", "team": "A", "player": "محمد, صلاح", "action": "pass",
                     "length": "long", "successful": "no", "on target": "", "outcome": "", "restart": "corner",
                     "confidence": "0.877", "source": "model", "role": "", "metres along": "", "metres across": ""}
    assert (second["time"], second["successful"], second["on target"]) == ("0:05.0", "", "yes")
    assert second["outcome"] == "goal"
    assert (second["team"], second["player"], second["confidence"]) == ("", "", "")


def test_places_and_keepers_are_written(tmp_path):
    to_csv([new_event("save", 1, role="keeper", x_m=-48.2, y_m=1.5)], tmp_path / "e.csv")
    row, = rows(tmp_path / "e.csv")
    assert (row["role"], row["metres along"], row["metres across"]) == ("keeper", "-48.2", "1.5")


def test_answers_that_do_not_apply_to_the_action_are_blank(tmp_path):
    """A pass corrected to a shot can still carry the pass's length."""
    to_csv([new_event("shot", 1, length="long", success=True, on_target=False, outcome="off_target"),
            new_event("pass", 2, length="long", success=True, on_target=True, outcome="goal")], tmp_path / "e.csv")
    keys = "length", "successful", "on target", "outcome"
    assert [[r[k] for k in keys] for r in rows(tmp_path / "e.csv")] == [
        ["", "", "no", "off_target"], ["long", "yes", "", ""]]


def test_time_rounds_up_to_the_next_minute(tmp_path):
    to_csv([new_event("pass", 59.96), new_event("pass", 5400)], tmp_path / "e.csv")
    assert [r["time"] for r in rows(tmp_path / "e.csv")] == ["1:00.0", "90:00.0"]


def test_json_round_trip(tmp_path):
    path = tmp_path / "e.json"
    event = new_event("pass", 1.5, player="محمد", probs={"pass": np.float32(0.5)})
    to_json([event], path)
    assert json.loads(path.read_text(encoding="utf-8")) == [event]
    assert "محمد" in path.read_text(encoding="utf-8")


def test_counts_table(tmp_path):
    events = [new_event("pass", 1, team="A", player="10", length="long", success=True, setpiece="corner"),
              new_event("pass", 2, team="A", player="7", length="short"),
              new_event("shot", 3, team="A", on_target=True, outcome="goal"),
              new_event("tackle", 4)]
    path = tmp_path / "counts.csv"
    stats_to_csv(count_events(events), path)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    table = {(r["team"], r["player"], r["counted"]): r for r in rows(path)}
    team = table["A", "all", "pass"]
    assert [team[k] for k in ("total", "successful", "unsuccessful", "short", "medium", "long", "on target")] == [
        "2", "1", "0", "1", "0", "1", ""]
    shot = table["A", "all", "shot"]
    assert [shot[k] for k in ("total", "successful", "on target", "off target", "goal")] == ["1", "", "1", "0", "1"]
    assert table["A", "all", "restart: corner"]["total"] == "1"
    assert table["A", "unknown", "shot"]["total"] == "1"
    assert table["unknown", "all", "tackle"]["total"] == "1"
    assert [k[:2] for k in table] == [("A", "all")] * 3 + [("A", "7"), ("A", "10"), ("A", "10"), ("A", "unknown"),
                                                          ("unknown", "all"), ("unknown", "unknown")]


def test_what_a_team_ran_stands_under_its_totals(tmp_path):
    ran = dict(minutes=200.0, metres=22000.0, seen=7.0, top_speed=31.0, fast_runs=12, sprints=3)
    stats_to_csv(count_events([new_event("pass", 1, team="A", player="10")]), tmp_path / "c.csv", {"A": ran, "B": ran})
    table = [(r["team"], r["player"], r["counted"], r["total"]) for r in rows(tmp_path / "c.csv")]
    assert table[:3] == [("A", "all", "pass", "1"), ("A", "all", "running: km per player in 90 minutes", "9.9"),
                         ("A", "all", "running: top km/h held for a second", "31.0")]
    assert ("A", "10", "pass", "1") in table and ("B", "all", "running: sprints seen", "3") in table     # B did nothing else
    assert len(table) == 2 + 5 + 5
    stats_to_csv(count_events([]), tmp_path / "d.csv", {"A": dict(ran, minutes=1.0)})
    assert rows(tmp_path / "d.csv")[0]["total"] == ""      # too little for a distance


def test_what_a_player_ran_stands_under_what_he_did(tmp_path):
    def row(team, label, metres=5000.0):
        return dict(team=team, label=label, keeper=False, minutes=45.0, seen=20.0, metres=metres, metres_seen=2500.0,
                    off=metres and 400.0, top_speed=29.0, fast_runs=7, sprints=2)
    events = [new_event("pass", 1, team="A", player="10"), new_event("pass", 2, team="A")]
    stats_to_csv(count_events(events), tmp_path / "c.csv", players=[row("A", "10"), row("A", "A-2", None), row("B", "B-1")])
    table = [(r["team"], r["player"], r["counted"], r["total"]) for r in rows(tmp_path / "c.csv")]
    assert table[0] == ("A", "all", "pass", "2")
    ten = [r for r in table if r[:2] == ("A", "10")]
    assert ten[:3] == [("A", "10", "pass", "1"), ("A", "10", "running: minutes", "45"), ("A", "10", "running: km", "5.0")]
    assert ("A", "A-2", "running: km", "") in table and ("B", "B-1", "running: sprints seen", "2") in table
    assert table.index(("A", "unknown", "pass", "1")) > table.index(("A", "A-2", "running: km", ""))
    assert table.index(("B", "B-1", "running: minutes", "45")) > table.index(("A", "unknown", "pass", "1"))


@pytest.mark.parametrize("kept, first", [
    ({"sList": ";", "sDecimal": ","}, "0:02.5;2,5;;10;pass;;;;;;0,5;model;;30,1;-4,0"),
    ({"sList": ",", "sDecimal": "."}, "0:02.5,2.5,,10,pass,,,,,,0.5,model,,30.1,-4.0"),
    ({}, "0:02.5,2.5,,10,pass,,,,,,0.5,model,,30.1,-4.0")])
def test_excel_gets_the_signs_of_this_windows(tmp_path, monkeypatch, kept, first):
    class Key:
        __enter__ = lambda self: self
        __exit__ = lambda self, *_: None

    def value(key, name):
        if name not in kept:
            raise FileNotFoundError(name)
        return kept[name], 1
    monkeypatch.setitem(sys.modules, "winreg", types.SimpleNamespace(
        HKEY_CURRENT_USER=1, OpenKey=lambda root, path: Key(), QueryValueEx=value))
    monkeypatch.setattr(export, "sys", types.SimpleNamespace(platform="win32"), raising=False)
    event = new_event("pass", 2.5, player="10", probs={"type": 0.5}, source="model", x_m=30.1, y_m=-4.0)
    to_csv([event], tmp_path / "e.csv")
    assert (tmp_path / "e.csv").read_text("utf-8-sig").splitlines()[1] == first
    stats_to_csv(count_events([event]), tmp_path / "c.csv")
    assert (tmp_path / "c.csv").read_text("utf-8-sig").splitlines()[1].count(first[6]) == 13
