import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from onball import project as project_module
from onball.project import Project, confidence
from onball.schema import new_event


def candidate(time_s, type="pass", prob=0.5, **fields):
    return new_event(type, time_s, source="model", probs={type: prob}, **fields)


def times(events):
    return [e["time_s"] for e in events]


@pytest.fixture
def file(tmp_path):
    return tmp_path / "مشروع 1" / "my labels.onball"


@pytest.fixture
def project(file):
    p = Project(file)
    yield p
    p.close()


@pytest.fixture
def video(project):
    return project.add_video("match.mp4")


def test_same_video_is_added_once_and_keeps_its_path(project, tmp_path):
    path = tmp_path / "مباراة 1.mp4"
    first = project.add_video(path)
    assert project.add_video(str(path)) == first
    assert project.videos() == [{"id": first, "path": str(path)}]


def test_moved_video_keeps_its_labels(project, video, tmp_path):
    project.save_label(None, video, new_event("shot", 3))
    project.set_video_path(video, tmp_path / "new.mp4")
    assert project.add_video(tmp_path / "new.mp4") == video
    assert times(project.events(video)) == [3]


def test_moved_video_takes_the_place_of_a_match_without_answers(project, video, tmp_path):
    """The user opened the renamed file as a new match before telling where the old one is."""
    project.save_label(None, video, new_event("shot", 3))
    other = project.add_video(tmp_path / "renamed.mp4")
    project.add_events(other, [candidate(1)])
    project.set_video_path(video, tmp_path / "renamed.mp4")
    assert project.videos() == [{"id": video, "path": str(tmp_path / "renamed.mp4")}]
    assert times(project.events(video)) == [3] and project.events(other) == []
    assert project.add_video(tmp_path / "next.mp4") > other        # what is kept elsewhere under the id is not its own


@pytest.mark.parametrize("answer", [
    lambda p, v: p.save_label(None, v, new_event("pass", 1)), lambda p, v: p.reject(p.events(v)[0]["id"]),
    lambda p, v: p.set_player(p.events(v)[0]["id"], "9"), lambda p, v: p.set_reviewed(v, 0, 3),
    lambda p, v: p.mark_ball(v, 1, 5, 5)])
def test_a_match_with_answers_is_never_replaced(project, video, tmp_path, answer):
    other = project.add_video(tmp_path / "b.mp4")
    project.add_events(other, [candidate(1)])
    answer(project, other)
    with pytest.raises(ValueError, match="b.mp4"):
        project.set_video_path(video, tmp_path / "b.mp4")
    assert len(project.videos()) == 2 and times(project.events(other))[0] == 1


def test_wrong_video_changes_are_refused(project, video, tmp_path):
    project.save_label(None, project.add_video(tmp_path / "b.mp4"), new_event("pass", 1))
    with pytest.raises(ValueError, match="b.mp4"):
        project.set_video_path(video, tmp_path / "b.mp4")
    with pytest.raises(ValueError, match="99"):
        project.set_video_path(99, tmp_path / "c.mp4")
    with pytest.raises(ValueError, match="99"):
        project.save_label(None, 99, new_event("pass", 1))
    with pytest.raises(ValueError, match="99"):
        project.add_events(99, [candidate(1)])


def test_events_come_back_whole_and_in_time_order(project, video):
    e = candidate(9.52, "shot", 0.7, team="A", player="7", on_target=True, outcome="saved", x=1.5, end_s=10.5)
    project.add_events(video, [e, candidate(2)])
    first, second = project.events(video)
    assert first["time_s"] == 2
    assert second == dict(e, id=second["id"], status="candidate")


def test_events_of_an_older_version_get_the_new_fields(project, video):
    """Projects from before the pitch was found know nothing about places and roles."""
    project.add_events(video, [new_event("pass", 1, x=5.0)])
    with project._lock, project._db:
        project._db.execute("UPDATE event SET body=json_remove(body, '$.x_m', '$.y_m', '$.role')")
    event, = project.events(video)
    assert event["x"] == 5 and event["x_m"] is event["y_m"] is event["role"] is None
    project.save_label(event["id"], video, event)
    assert project.events(video, "confirmed")[0]["x_m"] is None


def test_numpy_values_can_be_stored(project, video):
    project.add_events(video, [new_event("pass", np.float32(2.5), success=np.bool_(True), x=np.float32(3),
                                         probs={"pass": np.float32(0.5)})])
    e = project.events(video)[0]
    assert (e["success"], e["x"], e["probs"]) == (True, 3.0, {"pass": 0.5})
    assert e["success"] is True


def test_labelling_confirms_and_keeps_the_id(project, video):
    project.add_events(video, [candidate(1), candidate(2)])
    e = project.events(video)[0]
    e["length"] = "long"
    assert project.save_label(e["id"], video, e) == e["id"]
    assert [x["length"] for x in project.events(video, "confirmed")] == ["long"]
    assert times(project.events(video, "candidate")) == [2]


def test_values_outside_the_schema_are_not_stored(project, video):
    with pytest.raises(ValueError):
        project.save_label(None, video, dict(new_event("pass", 1), length="huge"))
    with pytest.raises(ValueError):
        project.add_events(video, [candidate(1), dict(candidate(2), type="dribble")])
    assert project.events(video) == []


def test_unknown_status_is_refused(project, video):
    with pytest.raises(ValueError, match="done"):
        project.events(video, "done")


def test_label_cannot_move_to_another_match(project, video):
    other = project.add_video("other.mp4")
    label = project.save_label(None, video, new_event("pass", 1))
    with pytest.raises(ValueError):
        project.save_label(label, other, new_event("pass", 1))
    assert times(project.events(video)) == [1]


def test_every_change_survives_a_killed_program(file):
    code = """
import os, sys
from onball.project import Project
from onball.schema import new_event
p = Project(sys.argv[1])
v = p.add_video("m.mp4")
p.add_events(v, [new_event("pass", 1), new_event("pass", 5), new_event("pass", 9)])
a, b, c = p.events(v)
p.save_label(a["id"], v, a)
p.reject(b["id"])
p.set_player(c["id"], "محمد")
p.save_label(None, v, new_event("shot", 20))
p.set_reviewed(v, 0, 12)
os._exit(1)
"""
    subprocess.run([sys.executable, "-c", code, str(file)], check=False, cwd=Path(__file__).parent.parent)
    p = Project(file)
    video = p.videos()[0]["id"]
    assert [(e["time_s"], e["status"], e["player"]) for e in p.events(video)] == [
        (1, "confirmed", None), (5, "rejected", None), (9, "candidate", "محمد"), (20, "confirmed", None)]
    assert p.reviewed(video) == [(0, 12)]
    p.close()


def test_undo_goes_back_one_change_at_a_time(project, video):
    project.add_events(video, [candidate(1), candidate(5)])
    start = project.events(video)
    a, b = start
    project.save_label(a["id"], video, dict(a, type="shot"))
    project.save_label(a["id"], video, dict(a, type="block"))
    project.reject(b["id"])
    project.save_label(None, video, new_event("save", 7))
    project.set_player(b["id"], "9")

    assert project.undo()
    assert project.events(video, "rejected")[0]["player"] is None
    assert project.undo()
    assert times(project.events(video)) == [1, 5]
    assert project.undo()
    assert times(project.events(video, "candidate")) == [5]
    assert project.undo()
    assert project.events(video)[0]["type"] == "shot"
    assert project.undo()
    assert project.events(video) == start
    assert not project.undo()
    assert project.events(video) == start


def test_undo_after_new_analysis_only_touches_the_users_label(project, video):
    label = project.save_label(None, video, new_event("shot", 50))
    project.add_events(video, [candidate(1), candidate(5)])
    assert project.undo()
    assert times(project.events(video)) == [1, 5]
    assert label not in [e["id"] for e in project.events(video)]


def test_new_analysis_replaces_only_candidates(project, video):
    other = project.add_video("other.mp4")
    project.add_events(other, [candidate(1)])
    project.add_events(video, [candidate(10), candidate(20), candidate(30), candidate(40)])
    a, b, c, _ = project.events(video)
    project.save_label(a["id"], video, dict(a, type="shot"))
    project.reject(b["id"])
    project.set_player(c["id"], "8")
    project.add_events(video, [candidate(60)])
    assert [(e["time_s"], e["status"]) for e in project.events(video)] == [
        (10, "confirmed"), (20, "rejected"), (60, "candidate")]
    assert times(project.events(other)) == [1]


def test_named_players_stay_named_but_their_old_guesses_do_not_stay(project, video):
    def found(time_s, type="pass", player="A-7"):
        return candidate(time_s, type, team="A", player=player)

    def shown():
        return [(e["time_s"], e["type"], e["player"]) for e in project.events(video)]
    project.add_events(video, [found(2), found(6), found(9, player="A-3"), found(12)])
    for e in project.events(video):
        if e["player"] == "A-7":
            project.set_player(e["id"], "10")
    project.reject(project.events(video)[3]["id"])
    again = [found(2.1), found(2.3, "shot"), found(8, "carry"), found(9.1, player="A-3"), found(12.1)]
    kept = [(2.1, "pass", "10"), (2.3, "shot", "10"), (8, "carry", "10"), (9.1, "pass", "A-3"), (12, "pass", "10")]
    for _ in range(2):                                     # the second time, only names that were carried over help
        project.add_events(video, again)
        assert shown() == kept
    project.add_events(video, [found(8.1, "carry")])
    assert shown() == [(8.1, "carry", "10"), (12, "pass", "10")]


def test_the_new_analysis_is_told_which_names_went_over(project, video):
    project.add_events(video, [candidate(t, team="A", player=p) for t, p in ((2, "A-7"), (6, "A-7"), (9, "A-3"))])
    for e in project.events(video)[:2]:
        project.set_player(e["id"], "Salem")
    again = [candidate(t, team="A", player=p) for t, p in ((2, "A-1"), (6, "A-1"), (9, "A-7"))]
    assert project.add_events(video, again) == {("A", "A-1"): "Salem"}
    assert project.add_events(video, again) == {("A", "A-1"): "Salem"}


def test_a_label_of_the_app_is_no_name_of_the_user(project, video):
    """After "went off" the app gives "A-23" to the later moments. In another analysis that is somebody else."""
    project.add_events(video, [candidate(2, team="A", player="A-7"), candidate(6, team="A", player="A-7")])
    for e in project.events(video):
        project.set_player(e["id"], "A-23")
    assert project.add_events(video, [candidate(t, team="A", player="A-4") for t in (2, 6)]) == {}
    assert [e["player"] for e in project.events(video)] == ["A-4", "A-4"]


def test_an_answered_moment_gets_the_new_label_but_never_loses_a_name(project, video):
    """"A-7" is another player after another analysis. What the user wrote stays."""
    project.add_events(video, [candidate(t, team="A", player="A-7") for t in (10, 20, 30, 40, 50)])
    a, b, c, d, e = project.events(video)
    project.save_label(a["id"], video, a)
    project.save_label(b["id"], video, dict(b, player="Salem"))
    project.save_label(c["id"], video, dict(c, team="B"))
    project.save_label(d["id"], video, dict(d, player=None))
    project.save_label(e["id"], video, e)
    project.add_events(video, [candidate(t, team="A", player="A-2") for t in (10, 20, 30, 40)])
    assert [x["player"] for x in project.events(video)] == ["A-2", "Salem", "A-7", None, "A-7"]


def test_an_answered_moment_does_not_count_for_somebody_else(project, video):
    """No proposal is there now, and "A-2" is another man."""
    project.add_events(video, [candidate(t, team="A", player="A-2") for t in (5, 7, 9)])
    for e in project.events(video)[:2]:
        project.save_label(e["id"], video, e)
    asked = []

    def called(team, player, time_s):
        asked.append((team, player, time_s))
        return "A-5" if time_s == 5 else None
    project.add_events(video, [candidate(7, team="A", player=None), candidate(9, team="A", player="A-2")], called=called)
    assert [e["player"] for e in project.events(video)] == ["A-5", None, "A-2"]
    assert asked == [("A", "A-2", 5.0), ("A", "A-2", 7.0)]


def test_answered_moments_get_the_name_that_went_over(project, video):
    project.add_events(video, [candidate(t, team="A", player=p) for t, p in ((5, "A-5"), (15, "A-9"), (25, "A-5"))])
    events = project.events(video)
    project.save_label(events[1]["id"], video, events[1])
    for e in (events[0], events[2]):
        project.set_player(e["id"], "Ali")
    project.add_events(video, [candidate(t, team="A", player="A-3") for t in (5, 15, 25)])
    assert [e["player"] for e in project.events(video)] == ["Ali"] * 3


def test_a_name_goes_over_if_all_moments_are_answered(project, video):
    project.add_events(video, [candidate(5, team="A", player="A-5")])
    e, = project.events(video)
    project.set_player(e["id"], "Ali")
    project.save_label(e["id"], video, dict(e, player="Ali"))
    assert project.add_events(video, [candidate(5, team="A", player="A-3")]) == {("A", "A-3"): "Ali"}


def test_a_name_that_does_not_fit_is_not_given_to_the_moments(project, video):
    """Ali plays at the same time as A-2 does."""
    project.add_events(video, [candidate(t, team="A", player="A-5") for t in (5, 10, 15)])
    for e in project.events(video):
        project.set_player(e["id"], "Ali")
    asked = []

    def fits(who, name):
        asked.append((who, name))
        return who == ("A", "A-1")
    gave = project.add_events(video, [candidate(t, team="A", player=p) for t, p in
                                      ((5, "A-1"), (10, "A-1"), (15, "A-2"), (20, "A-2"))], fits=fits)
    assert gave == {("A", "A-1"): "Ali"} and asked == [(("A", "A-1"), "Ali"), (("A", "A-2"), "Ali")]        # who has most first
    assert [e["player"] for e in project.events(video)] == ["Ali", "Ali", "Ali", "A-2"]     # the user named the third


def test_changes_can_be_taken_off_the_list_of_what_can_be_undone(project, video):
    project.add_events(video, [candidate(t, team="A", player="A-5") for t in (5, 10, 15)])
    a, b, c = project.events(video)
    project.save_label(a["id"], video, a)
    project.set_player(b["id"], "Ali")
    project.set_player(c["id"], "Ali")
    project.save_label(c["id"], video, c)
    project.forget_undo(after=1, count=2)
    assert [project.undo(), project.undo(), project.undo()] == [True, True, False]
    assert [e["player"] for e in project.events(video)] == ["A-5", "Ali", "Ali"]
    assert {e["status"] for e in project.events(video)} == {"candidate"}


def test_one_moment_that_moved_to_another_player_does_not_rename_that_player(project, video):
    def found(time_s, player):
        return candidate(time_s, team="A", player=player)
    project.add_events(video, [found(1, "A-7"), found(5, "A-7"), found(10, "A-4"), found(15, "A-4"), found(20, "A-4")])
    for e in project.events(video)[:2]:
        project.set_player(e["id"], "10")
    project.add_events(video, [found(1, "A-7"), *(found(t, "A-4") for t in (5, 10, 15, 20, 25)), found(30, "A-7")])
    assert [(e["time_s"], e["player"]) for e in project.events(video)] == [
        (1, "10"), (5, "10"), (10, "A-4"), (15, "A-4"), (20, "A-4"), (25, "A-4"), (30, "10")]


def test_a_named_player_is_also_known_by_moments_in_watched_seconds(project, video):
    project.add_events(video, [candidate(3, team="A", player="A-7")])
    e, = project.events(video)
    project.set_player(e["id"], "10")
    project.save_label(e["id"], video, dict(e, player="10"))
    project.set_reviewed(video, 2, 5)
    project.add_events(video, [candidate(3, team="A", player="A-9"), candidate(8, team="A", player="A-9")])
    assert [(e["time_s"], e["player"]) for e in project.events(video)] == [(3, "10"), (8, "10")]


def test_undoing_a_name_does_not_bring_back_an_old_guess(project, video):
    project.add_events(video, [candidate(1, player="A-1"), candidate(5, player="A-2")])
    a, b = project.events(video)
    project.set_player(a["id"], "9")
    project.set_player(b["id"], "10")
    project.add_events(video, [candidate(1.2, player="A-1")])
    assert project.undo() and project.undo()
    assert [(e["time_s"], e["player"]) for e in project.events(video)] == [(1.2, "A-1")]


def test_new_analysis_adds_nothing_where_the_user_saw_everything(project, video):
    project.save_label(None, video, new_event("pass", 2))
    project.add_events(video, [candidate(3)])
    project.set_reviewed(video, 2, 5)
    project.add_events(video, [candidate(t, "carry") for t in (1.9, 2.4, 3, 4.4, 4.6, 5.1)])
    assert times(project.events(video, "candidate")) == [1.9, 2.4, 4.6, 5.1]     # near the ends nobody can be sure


def test_new_analysis_does_not_ask_again_about_an_answered_moment(project, video):
    project.add_events(video, [candidate(10), candidate(20), candidate(30)])
    a, b, _ = project.events(video)
    project.save_label(a["id"], video, dict(a, type="shot", time_s=11.0))
    project.reject(b["id"])
    project.add_events(video, [candidate(10.1), candidate(11.1, "shot"), candidate(20.1), candidate(20.1, "tackle")])
    assert [(e["time_s"], e["type"], e["status"]) for e in project.events(video)] == [
        (11, "shot", "confirmed"), (20, "pass", "rejected"), (20.1, "tackle", "candidate")]


def test_label_is_kept_when_analysis_replaces_the_shown_candidate(project, video):
    project.add_events(video, [candidate(10), candidate(20)])
    a, b = project.events(video)
    project.add_events(video, [candidate(10.1)])
    project.save_label(a["id"], video, a)
    project.save_label(b["id"], video, b)
    assert [(e["id"], e["time_s"], e["status"]) for e in project.events(video)] == [
        (a["id"], 10, "confirmed"), (b["id"], 20, "confirmed")]


def test_rejecting_an_event_that_is_gone_changes_nothing(project, video):
    project.reject(5)
    project.set_player(5, "9")
    assert project.events(video) == [] and not project.undo()


def test_queue_is_unsure_first_with_one_in_five_random(project, video):
    probs = np.random.default_rng(0).permutation(100) / 100
    project.add_events(video, [candidate(i, prob=p) for i, p in enumerate(probs)])
    got = [confidence(e) for e in project.queue(video)]
    assert sorted(got) == sorted(probs)
    ordered = [p for i, p in enumerate(got) if i % 5 != 4]
    assert ordered == sorted(ordered)
    assert got[4::5] != sorted(got[4::5])
    assert [confidence(e) for e in project.queue(video)] == got


def test_random_events_come_up_when_only_the_first_is_taken(project, video):
    project.add_events(video, [candidate(i, prob=i / 100) for i in range(100)])
    taken = []
    for _ in range(20):
        first = project.queue(video)[0]
        taken.append(confidence(first))
        project.reject(first["id"])
    ordered = [p for i, p in enumerate(taken) if i % 5 != 4]
    assert ordered == sorted(ordered) and max(ordered) < 0.25
    assert max(taken[4::5]) > 0.3


def test_queue_holds_only_candidates_and_starts_with_unknown_confidence(project, video):
    project.add_events(video, [candidate(1, prob=0.2), new_event("pass", 2, source="model"), candidate(3)])
    project.reject(project.events(video)[2]["id"])
    assert times(project.queue(video)) == [2, 1]


def test_reviewed_ranges_are_merged(project, video):
    for start, end in [(10, 20), (40, 50), (15, 25), (25, 30), (0, 2)]:
        project.set_reviewed(video, start, end)
    assert project.reviewed(video) == [(0, 2), (10, 30), (40, 50)]
    assert project.reviewed(project.add_video("other.mp4")) == []
    with pytest.raises(ValueError):
        project.set_reviewed(video, 5, 4)


def test_undo_restores_the_reviewed_ranges(project, video):
    project.set_reviewed(video, 0, 2)
    project.set_reviewed(video, 8, 9)
    project.set_reviewed(video, 1, 8.5)
    assert project.reviewed(video) == [(0, 9)]
    assert project.undo() and project.reviewed(video) == [(0, 2), (8, 9)]
    assert project.undo() and project.undo() and project.reviewed(video) == []
    assert not project.undo()


def test_labelling_while_another_thread_adds_events(project, video):
    errors = []

    def work():
        try:
            for i in range(30):
                project.add_events(video, [candidate(1000 + i + k) for k in range(20)])
        except Exception as e:
            errors.append(e)

    worker = threading.Thread(target=work)
    worker.start()
    for i in range(60):
        project.save_label(None, video, new_event("pass", i))
        project.save_label(None, video, new_event("shot", i))
        project.undo()
        project.queue(video)
    worker.join()
    assert errors == []
    assert times(project.events(video, "confirmed")) == list(range(60))
    assert len(project.events(video, "candidate")) == 20


def test_nobody_sees_or_commits_half_an_analysis(project, video, monkeypatch):
    halfway, write_body = threading.Event(), project_module._body

    def slow_body(event):
        if event["time_s"] == 2:
            halfway.set()
            time.sleep(0.2)
        return write_body(event)

    monkeypatch.setattr(project_module, "_body", slow_body)
    worker = threading.Thread(target=project.add_events, args=(video, [candidate(1), candidate(2), candidate(3)]))
    worker.start()
    assert halfway.wait(5)
    seen = times(project.events(video))
    worker.join()
    assert seen == [1, 2, 3]


def test_same_player_is_stored_one_way(project, video):
    project.add_events(video, [candidate(1, player=7), candidate(2), candidate(3), candidate(4)])
    a, b, c, d = project.events(video)
    project.set_player(b["id"], " 7 ")
    project.save_label(c["id"], video, dict(c, player=np.int64(7)))
    project.set_player(d["id"], " ")
    assert [e["player"] for e in project.events(video)] == ["7", "7", "7", None]


def test_new_analysis_of_a_long_match_does_not_block_labelling(project, video):
    project.add_events(video, [candidate(i * 2) for i in range(2500)])
    start = time.process_time()
    project.add_events(video, [candidate(i * 2 + 1) for i in range(2500)])
    assert time.process_time() - start < 1
    assert len(project.events(video)) == 2500


def test_match_window_reaches_half_a_second_both_ways(project, video):
    for t in (10, 20, 30, 40):
        project.save_label(None, video, new_event("pass", t))
    project.add_events(video, [candidate(9.5), candidate(20.5), candidate(29.4), candidate(40.6)])
    assert times(project.events(video, "candidate")) == [29.4, 40.6]


def test_ball_marks_are_kept_and_a_second_click_on_the_same_image_replaces_the_first(file):
    p = Project(file)
    v = p.add_video("a.mp4")
    p.mark_ball(v, 2.0, 100, 50)
    p.mark_ball(v, 1.0, 10, 20)
    p.mark_ball(v, 2.01, 300, 200)
    assert p.ball_marks(v) == [(1.0, 10.0, 20.0), (2.01, 300.0, 200.0)]
    p.unmark_ball(v, 1.5)
    assert len(p.ball_marks(v)) == 2
    p.unmark_ball(v, 1.01)
    assert p.ball_marks(v) == [(2.01, 300.0, 200.0)]
    p.mark_ball(v, 1.0, 10, 20)
    p.close()
    again = Project(file)
    assert len(again.ball_marks(v)) == 2
    again.close()


def test_new_analysis_gives_answered_moments_their_place(project, video):
    project.add_events(video, [candidate(t, team="A") for t in (10, 20, 30, 40)])          # by a version without a pitch
    a, b, c, d = project.events(video)
    project.save_label(a["id"], video, dict(a, type="shot", success=None))
    project.save_label(b["id"], video, dict(b, team="B"))
    project.reject(c["id"])
    project.save_label(d["id"], video, dict(d, x_m=1.0, y_m=2.0))
    project.set_reviewed(video, 5, 15)
    project.add_events(video, [candidate(t, team="A", x_m=-40.0, y_m=20.0, role="keeper") for t in (10.1, 20.1, 30.1, 40.1)])
    now = project.events(video)
    assert [e["status"] for e in now] == ["confirmed", "confirmed", "rejected", "confirmed"]
    assert [(e["x_m"], e["y_m"], e["role"]) for e in now] == [
        (-40, 20, "keeper"), (-40, 20, None), (-40, 20, "keeper"), (1, 2, "keeper")]       # another team is another man
    assert [(e["time_s"], e["type"], e["team"]) for e in now[:2]] == [(10, "shot", "A"), (20, "pass", "B")]
