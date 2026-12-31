import json

import numpy as np
import pytest

from onball.running import each, shown as shown_of
from onball.schema import FPS
from onball.shown import Shown
from onball.squad import Squad, told

from test_running import crowd, film, hidden


def there(first, end, team="A", half=1, keeper=False, sure=0.8):
    return dict(team=team, keeper=keeper, half=half, there=(first, end), sure=sure)


def match(minutes=6, men=None, keepers=()):
    """Twelve players who run in circles, 0 to 5 in team A and 6 to 11 in team B, everybody with his number as his name."""
    said = crowd(minutes)
    for i in keepers:
        said[i] = (said[i][0], "keeper", said[i][2])
    images, cameras, who = film(said)
    shown = Shown.of(images, who, cameras, [ids for ids, _ in images])
    men = men or {i: there(0, len(images), "AB"[said[i][0]], keeper=i in keepers) for i in said}
    return shown, men


@pytest.fixture(scope="module")
def made():
    who, men = match()
    return who, men, Squad.of(who, men)


def test_labels_count_through_the_match_with_the_keeper_first():
    men = {0: there(0, 100), 1: there(0, 100, keeper=True), 2: there(0, 100, "B"), 3: there(100, 200, half=2),
           4: there(100, 200, half=2, keeper=True)}
    who = Shown.of([], [], [])
    assert {i: m["label"] for i, m in Squad.of(who, men).men.items()} == {1: "A-1", 0: "A-2", 2: "B-1", 4: "A-3", 3: "A-4"}


def test_everybody_has_what_he_ran(made):
    who, men, squad = made
    ran = each(who, men)
    rows = squad.rows()
    assert len(rows) == len(crowd(1)) and {r["team"] for r in rows} == {"A", "B"}
    for i, man in squad.men.items():
        row = next(r for r in rows if r["label"] == man["label"])
        assert row["metres"] == ran[i]["metres"] and row["minutes"] == ran[i]["minutes"] and row["seen"] == ran[i]["seen"]


def test_who_was_never_seen_has_no_row():
    who, men = match(men={0: there(0, 4500), 77: there(0, 4500)})
    assert [r["label"] for r in Squad.of(who, men).rows()] == ["A-1"]


def test_of_a_keeper_the_metres_are_not_told():
    who, men = match(keepers=(0,))
    rows = {r["keeper"]: r for r in Squad.of(who, men).rows()}
    assert rows[True]["metres"] is rows[True]["off"] is None and rows[True]["minutes"] == pytest.approx(6)
    assert rows[False]["metres"] > 0


def test_who_was_hardly_seen_gets_no_metres():
    said = crowd(10)
    said[1] = hidden(said[1], (0.5, 10))
    images, cameras, who = film(said)
    shown = Shown.of(images, who, cameras, [ids for ids, _ in images])
    rows = {r["label"]: r for r in Squad.of(shown, {i: there(0, len(images)) for i in said}).rows()}
    assert rows["A-2"]["metres"] is None and rows["A-2"]["minutes"] == pytest.approx(10)
    assert rows["A-1"]["metres"] > 0


def test_one_name_in_both_halves_is_one_row():
    who, _ = match(6)
    men = {0: there(0, 2000), 1: there(2000, 4500, half=2), 6: there(0, 4500, "B")}
    squad = Squad.of(who, men)
    first, second = (r for r in squad.rows() if r["team"] == "A")
    new = squad.named([("A", "A-1"), ("A", "A-2")], "Salem")
    row, = (r for r in new.rows() if r["label"] == "Salem")
    for key in ("minutes", "metres", "seen", "fast_runs", "sprints", "off"):
        assert row[key] == pytest.approx(first[key] + second[key])
    assert row["top_speed"] == max(first["top_speed"], second["top_speed"])
    assert [r["label"] for r in squad.rows()] == ["A-1", "A-2", "B-1"]            # the old one is as it was


def test_a_name_is_only_given_in_the_team_that_was_picked(made):
    _, _, squad = made
    new = squad.named([("B", "B-1"), (None, "A-1"), ("A", "nobody")], "10")
    assert [r["label"] for r in new.rows() if r["label"] == "10"] == ["10"]
    assert next(r for r in new.rows() if r["label"] == "10")["team"] == "B"


def test_who_went_off_ends_there_and_another_goes_on(made):
    who, _, squad = made
    old = next(r for r in squad.rows() if r["label"] == "A-1")
    new, label = squad.went_off(who, "A", "A-1", 3000)
    rows = {r["label"]: r for r in new.rows()}
    assert label not in {r["label"] for r in squad.rows()} and label.startswith("A-")
    assert rows["A-1"]["minutes"] == pytest.approx(4, abs=0.01) and rows[label]["minutes"] == pytest.approx(2, abs=0.01)
    assert rows["A-1"]["metres"] + rows[label]["metres"] == pytest.approx(old["metres"], rel=0.02)
    man = next(i for i, m in squad.men.items() if m["label"] == "A-1")
    assert new.labels(2999, [man]) == ["A-1"] and new.labels(3000, [man]) == [label] and squad.labels(3000, [man]) == ["A-1"]


def test_a_cut_at_the_wrong_minute_is_undone_by_the_same_name(made):
    who, _, squad = made
    old = next(r for r in squad.rows() if r["label"] == "A-1")
    new, label = squad.went_off(who, "A", "A-1", 3000)
    again = new.named([("A", label)], "A-1")
    row = next(r for r in again.rows() if r["label"] == "A-1")
    assert row["minutes"] == pytest.approx(old["minutes"]) and row["metres"] == pytest.approx(old["metres"], rel=0.02)
    third, label = again.went_off(who, "A", "A-1", 3750)
    rows = {r["label"]: r for r in third.rows()}
    assert rows["A-1"]["minutes"] == pytest.approx(5, abs=0.01) and rows[label]["minutes"] == pytest.approx(1, abs=0.01)


def test_nobody_goes_off_when_he_does_not_play(made):
    who, _, squad = made
    for label, image in (("A-1", 0), ("A-1", len(who)), ("A-1", 10 ** 6), ("no such", 3000)):
        with pytest.raises(ValueError):
            squad.went_off(who, "A", label, image)


def test_who_goes_off_does_not_come_back_after_the_break():
    """Both halves have one name. Who came in has the rest of the first half, and the second."""
    who, _ = match()
    men = {0: there(0, 2000), 1: there(2000, 4500, half=2), 6: there(0, 4500, "B")}
    squad = Squad.of(who, men).named([("A", "A-1"), ("A", "A-2")], "Salem")
    new, label = squad.went_off(who, "A", "Salem", 1500)
    assert {(m["there"], m["label"]) for m in new.men.values()} == {
        ((0, 1500), "Salem"), ((1500, 2000), label), ((2000, 4500), label), ((0, 4500), "B-1")}
    in_the_break, label = squad.went_off(who, "A", "Salem", 2000)
    assert {(m["there"], m["label"]) for m in in_the_break.men.values()} == {
        ((0, 2000), "Salem"), ((2000, 4500), label), ((0, 4500), "B-1")}
    assert label not in ("Salem", "B-1") and squad.men[1]["label"] == "Salem"


def test_what_a_new_analysis_cannot_keep(made):
    who, _, squad = made
    cut, _ = squad.went_off(who, "A", "A-1", 3000)
    assert cut.changed and not squad.changed


def test_two_at_the_same_time_with_one_name(made):
    _, _, squad = made
    assert squad.named([("A", "A-1"), ("A", "A-2")], "7").twice("A", "7") and not squad.twice("A", "A-1")


def test_labels_of_an_image(made):
    who, _, squad = made
    assert squad.labels(10, [-1, 0, 99]) == ["", squad.men[0]["label"], ""]


def test_a_moment_in_which_he_is_seen_well():
    said = crowd(1)
    said[0] = hidden(said[0], (0, 0.5))
    images, cameras, who = film(said)
    for t in range(500, 520):                              # nearer to the camera there
        images[t][1][images[t][0] == 0, 1] -= 20
    shown = Shown.of(images, who, cameras, [ids for ids, _ in images])
    squad = Squad.of(shown, {i: there(0, 750) for i in said})
    label = squad.men[0]["label"]
    assert 500 <= squad.best_view(shown, "A", label) < 520
    assert squad.best_view(shown, "A", "no such") is None


def again(who, name, images=None):
    """The same film analysed once more: with other names, and maybe only so many images of it."""
    n = images or len(who)
    k = int(who.count[:n].sum())
    return Shown(who.count[:n], who.pitch[:n], who.box[:k], who.role[:k], who.team[:k], who.place[:k], name[:k].astype(np.int16))


def test_the_same_analysis_again_keeps_all_that_the_user_said(made):
    who, men, squad = made
    old, label = squad.named([("B", "B-2")], "Ali").went_off(who, "A", "A-1", 3000)
    new = Squad.of(again(who, who.name), men)
    assert new.carry(who, old, who).men == old.men and new.carry(who, None, None) is new
    man = next(m for m in squad.men.values() if m["label"] == "A-1")["was"]
    events = [dict(time_s=t, team=team, player=p) for t, team, p in
              ((100, "A", "A-1"), (300, "A", "A-1"), (300, "B", "B-2"), (300, "A", None), (300, None, None), (9999, "A", "A-1"))]
    new.relabel(events, new.carry(who, old, who))
    assert [e["player"] for e in events] == ["A-1", label, "Ali", None, None, "A-1"]
    assert man in new.men


def test_names_go_over_to_another_analysis_by_the_boxes(made):
    who, men, squad = made
    old = squad.named([("A", "A-1"), ("B", "B-2")], "Ali")
    other = (who.name + 3) % 12                            # everybody has another number now
    later = again(who, other, 3000)
    later.box[:, [0, 2]] += 3                              # a fifth of a pixel
    new = Squad.of(later, {i: there(0, 3000, "A" if (i - 3) % 12 < 6 else "B") for i in range(12)})
    carried = new.carry(later, old, who)
    first, second = (next(m["was"] for m in squad.men.values() if m["label"] == label) for label in ("A-1", "B-2"))
    assert {i for i, m in carried.men.items() if m["label"] == "Ali"} == {(first + 3) % 12, (second + 3) % 12}
    assert sum(m["label"] == new.men[i]["label"] for i, m in carried.men.items()) == 10
    assert new.carry(later, old, Shown.of([], [], [])).men == new.men


def test_a_name_does_not_go_over_to_two_who_play_at_the_same_time(made):
    """The first analysis took two men for one."""
    who, men, _ = made
    one = np.where(who.name == 1, 0, who.name)
    one[: int(who.ends[999])] = who.name[: int(who.ends[999])]                # the longer part of the boxes is that of man 0
    before = again(who, one)
    old = Squad.of(before, men).named([("A", "A-1")], "Ali")
    carried = Squad.of(again(who, who.name), men).carry(who, old, before)
    assert [i for i, m in carried.men.items() if m["label"] == "Ali"] == [0] and not carried.twice("A", "Ali")
    assert carried.men[1]["label"] == "A-2"


def test_two_halves_made_one_stay_one_in_another_analysis():
    who, _ = match()
    men = {0: there(0, 2000), 1: there(0, 2000), 2: there(2000, 4500, half=2), 3: there(2000, 4500, half=2)}
    name = np.where(np.isin(who.name, (0, 2)), who.name, -1)
    old = Squad.of(again(who, name), men).named([("A", "A-1"), ("A", "A-3")], "A-3")         # the name that the app gave him
    new = Squad.of(again(who, np.where(name >= 0, name + 1, -1)), {i + 1: m for i, m in men.items()})
    carried = new.carry(again(who, np.where(name >= 0, name + 1, -1)), old, again(who, name))
    assert carried.men[1]["label"] == carried.men[3]["label"] and not carried.twice("A", carried.men[1]["label"])
    assert len({m["label"] for m in carried.men.values()}) == 3


def test_what_an_action_is_called_after_another_analysis(made):
    who, men, squad = made
    other = again(who, (who.name + 3) % 12)
    new = Squad.of(other, {i: there(0, len(who), "A" if (i - 3) % 12 < 6 else "B") for i in range(12)})
    called = new.now_called(other, squad, who)
    assert called("A", "A-1", 100.0) == new.men[3]["label"] and called("B", "B-2", 5.0) == new.men[(7 + 3) % 12]["label"]
    assert called("A", "no such", 100.0) is None and called("A", "A-1", 9999.0) is None
    assert new.now_called(other, None, None)("A", "A-1", 100.0) is None


def test_names_that_the_actions_brought_make_no_two_men_one():
    who, _ = match(6)
    men = {0: there(0, 2000), 1: there(0, 2000), 2: there(2000, 4500, half=2), 6: there(0, 4500, "B")}
    squad = Squad.of(who, men)
    new = squad.with_names({("A", "A-2"): "Ali", ("A", "A-1"): "Ali", ("A", "A-3"): "Ali", ("B", "B-9"): "Omar"})
    assert [m["label"] for m in new.men.values()] == ["A-1", "Ali", "B-1", "Ali"]       # the first two play at the same time


def test_there_and_back(made, tmp_path):
    who, _, squad = made
    path = tmp_path / "new" / "7.who.json"
    squad = squad.named([("A", "A-1")], "سالم")
    squad.save(path)
    back = Squad.load(path, who)
    assert back.men == squad.men and back.rows() == squad.rows()
    assert [f.name for f in path.parent.iterdir()] == ["7.who.json"]


def test_a_file_that_is_no_use_gives_nothing(made, tmp_path):
    who, _, squad = made
    path = tmp_path / "7.who.json"
    assert Squad.load(path, who) is None
    squad.save(path)
    assert Squad.load(path, None) is None
    other, _ = match(1)
    assert Squad.load(path, other) is None                 # of another analysis
    whole = path.read_text("utf-8")
    broken = json.loads(whole)
    broken["men"][0].pop("label")
    for text in ("", whole[:len(whole) // 2], "[]", "{}", "7", json.dumps(broken)):
        path.write_text(text, "utf-8")
        assert Squad.load(path, who) is None, text[:20]


def test_what_is_told_of_a_player():
    row = dict(team="A", label="A-7", keeper=False, minutes=45.04, seen=22.5, metres=5230.0, metres_seen=3000.0, off=420.0,
               top_speed=29.08, fast_runs=12, sprints=3)
    assert told(row) == [("minutes", 45), ("km", 5.23), ("km may be off by", 0.42), ("km in 90 minutes", 10.5), ("top km/h", 29.1),
                         ("fast runs seen", 12), ("sprints seen", 3), ("% of the time in view", 50)]
    assert [value for _, value in told(dict(row, metres=None, off=None))][1:4] == [None] * 3


def test_numbers_can_be_written_as_json(made):
    json.dumps(made[2].rows())
    assert FPS == 12.5


def test_short_ways_have_two_decimals():
    """Else a player of a short clip "may be off by 0.0"."""
    row = dict(metres=403.0, off=35.0, minutes=5.1, seen=4.0, top_speed=20.9, fast_runs=2, sprints=0)
    assert dict(told(row))["km"] == 0.4 and dict(told(row))["km may be off by"] == 0.04
    assert dict(told(dict(row, metres=5230.0, minutes=45, off=380.0)))["km may be off by"] == 0.38


# ---- when the match was played

def slow_then_fast():
    """Twelve players who stroll for five minutes, play for ten, stroll through a break of five, and play ten more."""
    pace = np.r_[tuple(np.full(round(m * 60 * FPS), v) for m, v in ((5, 3.0), (10, 9.0), (5, 3.0), (10, 9.0)))]
    angle = np.cumsum(pace) / 3.6 / FPS / 20
    circle = 20 * np.c_[np.cos(angle), np.sin(angle)]
    images, cameras, who = film({i: (i // 6, "player", circle + (4 * i - 22, 0)) for i in range(12)})
    shown = Shown.of(images, who, cameras, [ids for ids, _ in images])
    return shown, {i: there(0, len(images), "AB"[i // 6]) for i in range(12)}


PLAY = (3750, 11250), (15000, 22500)


@pytest.fixture(scope="module")
def strolled():
    who, men = slow_then_fast()
    return who, Squad.of(who, men)


def test_only_the_match_counts_once_its_times_are_known(strolled):
    who, squad = strolled
    assert squad.play == () and squad.rows()[0]["minutes"] == pytest.approx(30)
    new = squad.during(who, PLAY)
    assert new.play == PLAY and squad.play == ()
    for row in new.rows():
        assert row["minutes"] == pytest.approx(20, abs=0.05) and row["metres"] == pytest.approx(3000, rel=0.02)
    assert len(new.rows()) == 12 and new.during(who, ()).rows() == squad.rows()


def test_the_teams_ran_what_their_players_did_in_the_match(strolled):
    who, squad = strolled
    assert squad.teams() is None                           # what the engine measured of the team counts
    teams = squad.during(who, PLAY).teams()
    assert set(teams) == {"A", "B"} and teams["A"]["minutes"] == pytest.approx(120, rel=0.01)
    told_of_it = dict(shown_of(teams["A"]))
    assert told_of_it["km per player in 90 minutes"] == pytest.approx(13.5, abs=0.2)
    assert told_of_it["players followed at a time"] == pytest.approx(6, abs=0.1)


def test_the_times_of_the_match_stay(strolled, tmp_path):
    who, squad = strolled
    new = squad.during(who, PLAY)
    new.save(tmp_path / "who.json")
    assert Squad.load(tmp_path / "who.json", who).play == PLAY
    assert new.named([("A", "A-1")], "7").play == PLAY and new.with_names({("A", "A-1"): "7"}).play == PLAY
    off, label = new.went_off(who, "A", "A-1", 7500)
    rows = {r["label"]: r for r in off.rows()}
    assert off.play == PLAY and rows["A-1"]["minutes"] == pytest.approx(5, abs=0.05)
    assert rows[label]["minutes"] == pytest.approx(15, abs=0.05)


@pytest.mark.parametrize("other_names", [False, True])
def test_a_new_analysis_keeps_the_times_of_the_match(strolled, other_names):
    who, squad = strolled
    old = squad.during(who, PLAY)
    now = again(who, (who.name + 5) if other_names else who.name)
    men = {i + 5 * other_names: there(0, len(who), "AB"[i // 6]) for i in range(12)}
    new = Squad.of(now, men).carry(now, old, who)
    assert new.play == PLAY and all(r["minutes"] == pytest.approx(20, abs=0.05) for r in new.rows())


def test_a_file_from_before_there_were_match_times(strolled, tmp_path):
    who, squad = strolled
    squad.save(tmp_path / "who.json")
    kept = json.loads((tmp_path / "who.json").read_text("utf-8"))
    kept.pop("play")
    (tmp_path / "who.json").write_text(json.dumps(kept), "utf-8")
    assert Squad.load(tmp_path / "who.json", who).play == ()
