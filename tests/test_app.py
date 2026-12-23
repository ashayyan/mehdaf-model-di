import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
import types
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import av
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from onball.app import main_window, workers
from onball.app.main_window import MainWindow
from onball.engine import Analysis
from onball.project import Project
from onball.schema import FPS, new_event

ROOT = Path(__file__).parents[1]
CTRL, SHIFT = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier


def level(k):
    """Brightness of picture number k in the test clip."""
    return 40 + 10 * (k % 20)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """12 seconds at 50 pictures a second. Every picture has its own brightness, so tests can read its number."""
    path = tmp_path_factory.mktemp("مباراة نهائية") / "مباراة 1.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=50)
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt, coder.bit_rate, coder.thread_count = 160, 90, "yuv420p", 10**6, 1
        for k in range(600):
            picture = np.full((90, 160, 3), level(k), np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        out.mux(stream.encode())
    return path


def wait(condition, seconds=10):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()                           # what a thread sent before the condition came true


def guess(kind, time_s, sure=0.5, **fields):
    return new_event(kind, time_s, source="model", probs={"type": sure}, **fields)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    mistakes = []                                          # errors in the window's own code do not reach a test
    monkeypatch.setattr(sys, "excepthook", lambda *e: mistakes.append("".join(traceback.format_exception(*e))))
    w = MainWindow(tmp_path / "data", tmp_path / "models")
    w.resize(1366, 768)
    w.show()
    yield w
    w.close()
    w.deleteLater()
    assert mistakes == []


def open_match(window, path):
    window.open_video(path)
    wait(lambda: window.video is not None)


@pytest.fixture
def ready(window, clip):
    """The clip is open and three moments wait, the least sure one first."""
    open_match(window, clip)
    window.project.add_events(window.video, [guess("pass", 2.0, 0.3, x=320.0, y=180.0), guess("shot", 5.0, 0.4),
                                             guess("carry", 8.0, 0.9, team="A", player="A-3")])
    window.reload()
    wait(lambda: window.view.clip and window.view.clip.done)
    return window


def press(window, *keys, modifier=Qt.KeyboardModifier.NoModifier):
    for key in keys:
        QTest.keyClick(window.windowHandle(), getattr(Qt.Key, f"Key_{key}"), modifier)


def confirmed(window):
    return window.project.events(window.video, "confirmed")


def test_keys_store_a_pass_and_move_on(ready):
    assert ready.current["type"] == "pass"
    press(ready, "P", "2", "Y", "A", "Return")
    e, = confirmed(ready)
    assert (e["type"], e["length"], e["success"], e["team"], e["time_s"]) == ("pass", "medium", True, "A", 2.0)
    assert (e["x"], e["y"]) == (320, 180) and e["source"] == "user"
    assert ready.current["type"] == "shot"
    assert ready.moments.rowCount() == 2


def test_x_rejects_and_ctrl_z_takes_back(ready):
    press(ready, "X")
    assert [e["type"] for e in ready.project.events(ready.video, "rejected")] == ["pass"]
    press(ready, "Return")
    assert [e["type"] for e in confirmed(ready)] == ["shot"]
    press(ready, "Z", modifier=CTRL)
    assert confirmed(ready) == [] and ready.current["type"] == "shot"
    press(ready, "Z", modifier=CTRL)
    assert ready.current["type"] == "pass" and ready.project.events(ready.video, "rejected") == []
    press(ready, "Z", modifier=CTRL)                       # nothing left: says so, breaks nothing
    assert "undo" in ready.banner.text().lower()


def test_only_questions_that_apply_are_asked_and_stored(ready):
    panel = ready.panel

    def asked():
        return {name for name, box in panel.boxes.items() if box.isVisible()}
    assert asked() == {"type", "length", "success", "setpiece", "team"}
    press(ready, "3", "Y", "S")
    assert asked() == {"type", "on_target", "outcome", "setpiece", "team"}
    press(ready, "2", "G", "4", "B", "Return")             # 2 is no answer here; a goal is on target
    e, = confirmed(ready)
    assert (e["type"], e["length"], e["success"], e["on_target"], e["outcome"], e["setpiece"], e["team"]) == \
        ("shot", None, None, True, "goal", "corner", "B")
    assert e["probs"] == {}                                # those belonged to the pass
    press(ready, "T")
    assert asked() == {"type", "success", "team"}


def test_an_unsure_start_is_not_shown_as_a_guess(ready):
    event, button = ready.current, ready.panel.buttons["setpiece", None]
    for sure, state in ((0.9, "guess"), (0.4, "")):
        ready.show_event(dict(event, probs={"type": 0.5, "setpiece": sure}))
        assert button.property("state") == state
    press(ready, "0")
    assert button.property("state") == "mine"


def test_an_answer_can_be_taken_away_again(ready):
    press(ready, "Y", "Y", "A", "A", "Return")
    e, = confirmed(ready)
    assert e["success"] is None and e["team"] is None


def test_on_target_and_outcome_cannot_contradict(ready):
    press(ready, "S", "G", "N", "Return")
    e, = confirmed(ready)
    assert e["on_target"] is False and e["outcome"] is None


def test_number_for_the_player(ready):
    press(ready, "A", "W")
    assert ready.panel.player.hasFocus()
    press(ready, "1", "0", "Return")
    e, = confirmed(ready)
    assert e["player"] == "10" and e["length"] is None     # 1 went to the name, not to "short"
    assert not ready.panel.player.hasFocus()


def test_another_team_drops_the_guessed_player(ready):
    ready.show_event(ready.project.events(ready.video)[2])
    assert ready.panel.player.text() == "A-3"
    press(ready, "B", "Return")
    e, = confirmed(ready)
    assert e["team"] == "B" and e["player"] is None


def test_holding_enter_saves_once(ready):
    window = ready.windowHandle()
    for repeat in (False, True, True):
        QApplication.sendEvent(window, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return,
                                                 Qt.KeyboardModifier.NoModifier, "\r", repeat))
    assert len(confirmed(ready)) == 1


def test_picture_is_the_one_at_that_time(ready):
    """Pictures are analysed 12.5 times a second; the clip has 50, so the moment at 2 s is its picture 100."""
    def shown():
        return ready.view.picture.image.pixelColor(80, 45).red()
    assert abs(shown() - level(100)) <= 4
    assert ready.view.picture.ball is not None
    press(ready, "Right")
    assert ready.view.time_s == pytest.approx(2.24) and abs(shown() - level(112)) <= 4
    assert ready.view.picture.ball is None                 # the mark is only true for the moment itself
    press(ready, "Left")
    press(ready, "Left")                                   # goes on into the seconds before
    wait(lambda: ready.view.clip.done)
    assert ready.view.time_s < 2
    press(ready, "Home")
    assert ready.view.time_s == pytest.approx(2.0)


def test_play_loops_and_plus_shows_five_seconds(ready):
    view = ready.view
    assert len(view.strip.shown) == 12 and view.clip.span == 3
    press(ready, "Space")
    wait(lambda: view.index > 1)
    press(ready, "Space")
    stopped = view.index
    QTest.qWait(200)
    assert view.index == stopped
    press(ready, "Plus")
    wait(lambda: view.clip.done)
    assert view.clip.span == 5 and len(view.strip.shown) == 12


def test_insert_adds_a_missed_action_at_the_time_shown(ready):
    press(ready, "Right", "Insert")
    assert ready.panel.draft
    press(ready, "Return")                                 # not possible before the action is named
    assert confirmed(ready) == []
    press(ready, "K", "B", "Return")
    e, = confirmed(ready)
    assert (e["type"], e["team"], e["source"]) == ("block", "B", "user") and e["time_s"] == pytest.approx(2.24)
    assert ready.current["type"] == "pass"                 # back to where the user was
    press(ready, "Insert", "X")
    assert not ready.panel.draft and len(ready.project.events(ready.video)) == 4


def test_shift_enter_marks_the_seconds_as_complete(ready):
    press(ready, "Return", modifier=SHIFT)
    assert len(confirmed(ready)) == 1
    (start, end), = ready.project.reviewed(ready.video)
    assert start == pytest.approx(2.0) and end == pytest.approx(5.0)

def reanalyse(window, *events):
    """A new analysis is stored, and the window does not know it yet: the shirt colours are still being looked up."""
    window.project.add_events(window.video, events)


def test_no_action_counts_even_if_a_new_analysis_dropped_the_guess(ready):
    press(ready, "P", "Y", "Return")
    reanalyse(ready, guess("save", 11.0))
    press(ready, "X")
    assert [(e["type"], e["time_s"]) for e in ready.project.events(ready.video, "rejected")] == [("shot", 5.0)]
    press(ready, "Z", modifier=CTRL)                       # takes back the "no action", not the pass before it
    assert [e["type"] for e in confirmed(ready)] == ["pass"]
    assert ready.project.events(ready.video, "rejected") == []


def test_a_click_elsewhere_ends_typing(ready):
    def click(widget):
        QTest.mouseClick(ready.windowHandle(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         widget.mapTo(ready, widget.rect().center()))
    press(ready, "W", "1", "0")
    click(ready.panel.player)                              # still typing
    assert ready.panel.player.hasFocus()
    click(ready.panel.buttons["success", True])
    press(ready, "B")                                      # the team, not a part of the name
    assert ready.panel.player.text() == "10" and ready.panel.answers["team"] == "B"
    ready.team_edits["A"].setFocus()
    press(ready, "R")
    click(ready.view.picture)
    press(ready, "2", "Return")
    e, = confirmed(ready)
    assert (e["player"], e["success"], e["team"], e["length"]) == ("10", True, "B", "medium")
    assert ready.names["A"].lower() == "r"


def test_shift_enter_in_the_player_field_marks_the_seconds_too(ready):
    press(ready, "W", "7")
    press(ready, "Return", modifier=SHIFT)
    assert confirmed(ready)[0]["player"] == "7" and ready.project.reviewed(ready.video) == [(2.0, 5.0)]


def test_only_the_seconds_on_screen_are_marked_as_complete(ready):
    press(ready, "Right", "Right", "Right", "Right", "Insert", "K")
    press(ready, "Return", modifier=SHIFT)
    assert confirmed(ready)[0]["time_s"] == pytest.approx(3.0, abs=0.05)
    assert ready.project.reviewed(ready.video) == [(2.0, 5.0)]      # nobody has seen what comes after 5 s


def test_a_new_action_is_not_stored_twice_when_the_disk_is_full(ready, monkeypatch):
    press(ready, "Insert", "K")
    with monkeypatch.context() as m:
        def full(*_):
            raise sqlite3.OperationalError("database or disk is full")
        m.setattr(ready.project, "set_reviewed", full)
        press(ready, "Return", modifier=SHIFT)
    assert "NOT saved" in ready.banner.text()
    press(ready, "Return", modifier=SHIFT)
    assert len(confirmed(ready)) == 1


def test_a_half_done_renaming_is_taken_back_alone(ready, monkeypatch):
    press(ready, "P", "Return")
    ready.project.add_events(ready.video, [guess("carry", t, team="A", player="A-1") for t in (4, 6, 8)])
    ready.reload()
    rename, calls = ready.project.set_player, []

    def fills_up(*a):
        calls.append(a)
        if len(calls) == 3:
            raise sqlite3.OperationalError("database or disk is full")
        rename(*a)
    monkeypatch.setattr(ready.project, "set_player", fills_up)
    ready.rename_players([("A", "A-1")], "10")
    assert "NOT saved" in ready.banner.text()
    ready.undo()
    assert [e["player"] for e in ready.project.events(ready.video)] == [None, "A-1", "A-1", "A-1"]
    assert len(confirmed(ready)) == 1


def test_letters_work_on_an_arabic_keyboard(ready, monkeypatch):
    monkeypatch.setattr(main_window, "sys", types.SimpleNamespace(platform="win32"))
    for key, code, text in ((0x0649, ord("N"), "ى"), (0x0634, ord("A"), "ش")):
        QApplication.sendEvent(ready.windowHandle(), QKeyEvent(QEvent.Type.KeyPress, key,
                                                               Qt.KeyboardModifier.NoModifier, 0, code, 0, text))
    assert ready.panel.answers["success"] is False and ready.panel.answers["team"] == "A"


def test_the_picture_of_the_last_match_does_not_stay(window, clip, tmp_path):
    path = tmp_path / "large.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=25)
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt = 1280, 720, "yuv420p"
        for _ in range(10):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((720, 1280, 3), 230, np.uint8), format="rgb24")))
        out.mux(stream.encode())
    open_match(window, path)
    wait(lambda: window.view.picture.image and window.view.picture.image.width() == 1280)
    open_match(window, clip)
    wait(lambda: window.view.clip.done)
    assert abs(window.view.picture.image.pixelColor(80, 45).red() - level(0)) <= 4


@pytest.mark.parametrize("error", [av.error.ExternalError(1, "strange"), RuntimeError("strange")])
def test_any_trouble_with_a_file_is_told(window, clip, monkeypatch, error):
    def fail(path):
        raise error
    monkeypatch.setattr(workers, "VideoReader", fail)
    window.open_video(clip)
    wait(lambda: window.banner.isVisible())
    assert "strange" in window.banner.text()


def test_a_path_the_system_refuses_is_told(window):
    window.open_video("x" * 300 + ".mp4")                  # as a network drive that asks for a password
    assert "no such file" in window.banner.text()


def test_broken_video_shows_a_message(window, tmp_path):
    bad = tmp_path / "broken match.mp4"
    bad.write_bytes(b"not a video" * 100)
    window.open_video(bad)
    wait(lambda: window.banner.isVisible())
    assert "broken match.mp4" in window.banner.text() and window.project.videos() == []
    assert not window.analyse_button.isEnabled()
    window.open_video(tmp_path / "gone.mp4")
    assert "gone.mp4" in window.banner.text()


def test_missing_models_are_explained(ready):
    ready.start_analysis()
    assert ready.work is None and str(ready.models) in ready.banner.text()


@pytest.fixture
def slow_engine(monkeypatch):
    """Stands in for the engine: finds one pass and works until it is stopped or told to finish."""
    control = types.SimpleNamespace(started=threading.Event(), finish=threading.Event(), done_s=4.0,
                                    events=[guess("pass", 1.0)], error=None)

    def analyse(path, models, device, on_progress, cancelled, cache):
        control.device = device
        control.started.set()
        while not cancelled() and not control.finish.wait(0.01):
            on_progress(3.0, 12.0)
        if isinstance(control.error, Exception):
            raise control.error
        return Analysis(control.events, control.done_s, control.error, "cpu", 1.0)
    monkeypatch.setattr(workers, "analyse", analyse)
    monkeypatch.setattr(main_window, "missing_models", lambda folder: [])
    return control


def test_analysis_with_the_real_engine(window, tmp_path):
    from test_engine import SECONDS, draw, make_models
    path = tmp_path / "game.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=Fraction(FPS))
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt, coder.bit_rate = 640, 360, "yuv420p", 4 * 10**6
        for k in range(round(SECONDS * FPS)):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(draw(k), format="rgb24")))
        out.mux(stream.encode())
    window.models = make_models(tmp_path / "models")
    open_match(window, path)
    window.which.setCurrentIndex(1)
    window.start_analysis()
    wait(lambda: window.work is None, 30)
    assert [e["type"] for e in window.listed] == ["pass", "pass", "shot", "pass", "pass"]
    red, blue = (QColor(window.colours[e["team"]]) for e in (window.listed[0], window.listed[2]))
    assert red.red() > 150 > red.blue() and blue.blue() > 150 > blue.red()
    wait(lambda: window.view.clip.done)
    x0, y0, x1, y1 = window.view.picture.player            # the red player at the ball, as drawn in the clip
    assert abs((x0 + x1) / 2 - 156) < 12 and abs((y0 + y1) / 2 - 164) < 8
    assert (window.folder / "cache" / f"{window.video}.npz").is_file()


def test_closing_during_analysis_keeps_labels(ready, slow_engine):
    ready.start_analysis()
    wait(slow_engine.started.is_set)
    press(ready, "P", "Y", "Return")
    folder, video, work = ready.folder, ready.video, ready.work
    ready.close()
    QApplication.processEvents()                           # what the thread still had to say comes too late
    assert work.isFinished()
    project = Project(folder / workers.PROJECT)
    e, = project.events(video, "confirmed")
    assert e["success"] is True
    project.close()


def test_a_finished_analysis_does_not_disturb_answers(ready, slow_engine):
    ready.start_analysis()
    wait(slow_engine.started.is_set)
    press(ready, "S", "Y")                                 # half way through the pass at 2 s, which is then replaced
    slow_engine.finish.set()
    wait(lambda: ready.work is None)
    assert ready.moments.rowCount() == 1 and ready.panel.answers["on_target"] is True
    press(ready, "Return")
    e, = confirmed(ready)
    assert (e["type"], e["time_s"], e["on_target"]) == ("shot", 2.0, True)
    assert ready.current["time_s"] == 1.0


def test_a_label_that_cannot_be_stored_is_not_passed_over(ready, monkeypatch):
    def full(*_):
        raise sqlite3.OperationalError("database or disk is full")
    monkeypatch.setattr(ready.project, "save_label", full)
    press(ready, "P", "Y", "Return")
    assert "NOT saved" in ready.banner.text() and ready.current["time_s"] == 2.0
    assert ready.panel.answers["success"] is True          # still there to try again


def test_a_stopped_analysis_does_not_replace_a_longer_one(window, clip, slow_engine):
    open_match(window, clip)
    slow_engine.done_s, slow_engine.events = 12.0, [guess("pass", 1.0), guess("shot", 9.0)]
    slow_engine.finish.set()
    window.start_analysis()
    wait(lambda: window.work is None)
    assert window.moments.rowCount() == 2
    slow_engine.done_s, slow_engine.events = 4.0, [guess("save", 3.0)]
    slow_engine.finish.clear()
    window.start_analysis()
    window.stop_work()
    wait(lambda: window.work is None)
    assert {e["type"] for e in window.project.events(window.video)} == {"pass", "shot"}
    assert "earlier" in window.banner.text()

def test_a_stopped_analysis_keeps_unanswered_moments_it_did_not_reach(ready, slow_engine):
    """Nobody noted how far the earlier analysis got, as when the app was closed right after it."""
    ready.start_analysis()
    ready.stop_work()
    wait(lambda: ready.work is None)
    assert [e["time_s"] for e in ready.project.events(ready.video)] == [2.0, 5.0, 8.0]
    assert "earlier" in ready.banner.text()


def test_a_note_about_the_video_does_not_hide_that_moments_were_not_stored(ready, slow_engine):
    slow_engine.error = "x.mp4 is damaged near 3.0 s"
    ready.start_analysis()
    ready.stop_work()
    wait(lambda: ready.work is None)
    assert "earlier" in ready.banner.text() and "damaged near" in ready.banner.text()


def test_moments_count_even_if_the_shirt_colours_cannot_be_read(window, clip, slow_engine, monkeypatch):
    def fail(*_):
        raise RuntimeError("no picture")
    monkeypatch.setattr(workers, "team_colours", fail)
    open_match(window, clip)
    slow_engine.finish.set()
    window.start_analysis()
    wait(lambda: window.work is None)
    assert window.moments.rowCount() == 1 and not window.banner_box.isVisible()


def test_auto_remembers_the_device_and_a_failure_is_shown(window, clip, slow_engine):
    open_match(window, clip)
    slow_engine.finish.set()
    window.start_analysis()
    wait(lambda: window.work is None)
    assert slow_engine.device == "auto"
    window.start_analysis()
    wait(lambda: window.work is None)
    assert slow_engine.device == "cpu"
    slow_engine.error = RuntimeError("the driver stopped")
    window.start_analysis()
    wait(lambda: window.work is None)
    assert "the driver stopped" in window.banner.text() and window.analyse_button.isEnabled()


def test_damage_in_the_video_is_a_note(window, clip, slow_engine):
    open_match(window, clip)
    slow_engine.finish.set()
    slow_engine.error = "x.mp4 is damaged near 3.0 s"
    window.start_analysis()
    wait(lambda: window.work is None)
    assert window.moments.rowCount() == 1 and "damaged near" in window.banner.text()


def test_counts_leave_out_rejected_and_use_team_names(ready, tmp_path):
    ready.team_edits["A"].setText("الهلال")
    ready.team_edits["A"].editingFinished.emit()
    press(ready, "P", "3", "Y", "A", "Return")
    press(ready, "X")
    ready.tabs.setCurrentWidget(ready.stats)
    table = ready.stats.teams
    rows = {table.item(r, 0).text().strip(): r for r in range(table.rowCount())}
    assert table.horizontalHeaderItem(1).text() == "الهلال"
    assert table.item(rows["Passes"], 1).text() == "1" and table.item(rows["Shots"], 1).text() == "0"
    assert table.item(rows["Carries"], 1).text() == "1"
    ready.stats.which.setCurrentIndex(1)                   # only what the user checked
    assert table.item(rows["Carries"], 1).text() == "0"
    ready.stats.which.setCurrentIndex(0)
    for kind in ("counts", "moments", "json"):
        assert ready.stats.write(kind, tmp_path / f"نتائج {kind}.txt")
    counts = (tmp_path / "نتائج counts.txt").read_text("utf-8-sig")
    assert "الهلال" in counts and "shot" not in counts
    assert not ready.stats.write("counts", tmp_path / "no folder" / "x.csv")
    assert ready.banner.isVisible()


def test_players_can_be_renamed_together(ready):
    ready.project.add_events(ready.video, [guess("pass", t, team="A", player=p)
                                           for t, p in ((1, "A-1"), (2, "A-1"), (3, "A-9"), (4, None))])
    ready.reload()
    ready.rename_players([("A", "A-1"), ("A", "A-9")], "10")
    assert [e["player"] for e in ready.project.events(ready.video)] == ["10", "10", "10", None]
    ready.undo()
    assert [e["player"] for e in ready.project.events(ready.video)] == ["A-1", "A-1", "A-9", None]


def test_training_without_the_add_on_says_how_to_get_it(ready, monkeypatch):
    monkeypatch.setitem(sys.modules, "onball.train", None)
    ready.tabs.setCurrentWidget(ready.training)
    ready.start_training()
    wait(lambda: ready.work is None)
    assert ready.training.add_on.isVisible() and "training add-on" in ready.training.add_on.text()


def test_training_shows_before_and_after(ready, monkeypatch):
    def quick(project, caches, models_dir, out_dir, on_progress=None, cancelled=None):
        assert project is ready.project and caches == {} and out_dir != models_dir
        on_progress(1, 2)
        return {"old": {"pass": dict(matched=60, truth=90, predicted=80),
                        "save": dict(matched=0, truth=0, predicted=2)},
                "new": {"pass": dict(matched=72, truth=90, predicted=80)}}
    monkeypatch.setitem(sys.modules, "onball.train", types.SimpleNamespace(quick=quick))
    ready.tabs.setCurrentWidget(ready.training)
    ready.start_training()
    wait(lambda: ready.work is None)
    text = ready.training.summary.text()
    assert "72 of 90" in text and "60" in text and ready.training.use.isVisible()
    assert ready.training.table.rowCount() == 3            # passes, saves that were only reported before, and the sum


def test_a_click_marks_the_ball_in_the_picture_on_screen(ready):
    picture, view = ready.view.picture, ready.view
    press(ready, "Right")
    area = picture.area()
    assert abs(area.width() / area.height() - 16 / 9) < 0.01
    spot = area.topLeft() + QPointF(area.width() * 0.25, area.height() * 0.5)
    QTest.mouseClick(picture, Qt.MouseButton.LeftButton, pos=spot.toPoint())
    (time_s, x, y), = ready.project.ball_marks(ready.video)
    assert round(time_s * FPS) == view.number and view.index > 0
    assert abs(x - 160) < 2 and abs(y - 180) < 2 and picture.mark == (x, y)
    press(ready, "Right")
    assert picture.mark is None                            # the mark belongs to its own picture
    press(ready, "Left")
    assert picture.mark == (x, y)
    QTest.mouseClick(picture, Qt.MouseButton.RightButton, pos=spot.toPoint())
    assert ready.project.ball_marks(ready.video) == [] and picture.mark is None
    outside = QPoint(2, 2)
    if not area.contains(QPointF(outside)):
        QTest.mouseClick(picture, Qt.MouseButton.LeftButton, pos=outside)
        assert ready.project.ball_marks(ready.video) == []


def test_full_training_is_offered_and_counts_the_ball_marks(ready, monkeypatch):
    called = []

    def full(project, caches, models_dir, out_dir, on_progress=None, cancelled=None):
        called.append(out_dir)
        row = {"pass": dict(matched=1, truth=2, predicted=2)}
        return {"old": row, "new": row}
    monkeypatch.setitem(sys.modules, "onball.adapt", types.SimpleNamespace(full=full))
    press(ready, "Return")
    ready.project.mark_ball(ready.video, 1.0, 5, 5)
    ready.tabs.setCurrentWidget(ready.training)
    assert "ball in 1 picture" in ready.training.have.text()
    ready.training.full_button.click()
    wait(lambda: ready.work is None)
    assert called == [ready.trained] and ready.training.use.isVisible()


def test_too_few_labels_is_said_plainly(ready, monkeypatch):
    def quick(*_, **__):
        raise ValueError("20 labels are needed, there are 3")
    monkeypatch.setitem(sys.modules, "onball.train", types.SimpleNamespace(quick=quick))
    ready.start_training()
    wait(lambda: ready.work is None)
    assert "20 labels are needed" in ready.banner.text()


def test_the_last_match_opens_again_and_a_moved_one_can_be_found(app, tmp_path, clip):
    w = MainWindow(tmp_path / "data", tmp_path / "models")
    open_match(w, clip)
    video = w.video
    w.close()
    w = MainWindow(tmp_path / "data", tmp_path / "models")
    wait(lambda: w.video == video)
    w.project.set_video_path(video, tmp_path / "old place.mp4")
    w.open_known(video, find=lambda: str(clip))
    wait(lambda: w.video == video)
    assert Path(w.project.videos()[0]["path"]) == clip
    w.close()

def test_which_version_is_used(app, tmp_path, monkeypatch):
    for name in ("trained", "asked for", "came with it", "came with the update"):
        (tmp_path / name).mkdir()
        for file in workers.MODEL_FILES:
            (tmp_path / name / file).touch()

    def start(models=None):
        w = MainWindow(tmp_path / "data", models)
        w.close()
        return w
    monkeypatch.setattr(main_window, "models_folder", lambda: tmp_path / "came with it")
    w = start()
    w._use_models(tmp_path / "trained")
    assert start().models == tmp_path / "trained"
    assert start(tmp_path / "asked for").models == tmp_path / "asked for"
    w._use_models(w.original_models)
    monkeypatch.setattr(main_window, "models_folder", lambda: tmp_path / "came with the update")
    assert start().models == tmp_path / "came with the update"


def run(*args):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", OMP_WAIT_POLICY="PASSIVE")
    return subprocess.run([sys.executable, "-m", "onball.app", *map(str, args)], cwd=ROOT, env=env, timeout=60,
                          capture_output=True, text=True, encoding="utf-8")


def test_self_test_runs_everything(tmp_path):
    from test_engine import make_models
    r = run("--self-test", "--models", make_models(tmp_path / "models"))
    answer = json.loads(r.stdout)
    assert r.returncode == 0, r.stderr
    assert answer["ok"] and answer["picture"] and answer["device"] == "cpu"
    assert answer["analysed_s"] == pytest.approx(5, abs=0.1)


def test_self_test_without_models_fails_clearly(tmp_path):
    r = run("--self-test", "--models", tmp_path / "none")
    assert r.returncode == 1 and "none" in json.loads(r.stdout)["error"]


def test_app_does_not_load_torch():
    code = "import sys, onball.app.main_window; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0
