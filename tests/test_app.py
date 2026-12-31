import json
import os
import shutil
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
from PySide6.QtGui import QColor, QImage, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from onball.app import look, main_window, stats_view, train_view, workers
from onball.app.main_window import MainWindow
from onball.app.pitch_map import GRASS, Field
from onball.app.strip import Picture
from onball.engine import Analysis
from onball.project import Project
from onball.schema import FPS, new_event
from onball.shown import Seen, Shown

from onball.squad import Squad

from test_shown import camera, film, image
from test_squad import again, match, there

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
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "meta.json").touch()
    w = MainWindow(tmp_path / "data", tmp_path / "models")
    w.resize(1366, 768)
    w.show()
    yield w
    w.panel.touched = False                                # answers that are not saved keep the window open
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


def test_only_an_answered_start_is_stored_as_sure(ready):
    """Open play and "not known" are both None. The app's low probability tells them apart, for the training."""
    unsure = guess("pass", 2.0)
    unsure["probs"]["setpiece"] = 0.35
    ready.project.add_events(ready.video, [unsure])

    def saved(*keys, show="candidate"):
        ready.show_event(ready.project.events(ready.video, show)[0])
        press(ready, *keys, "Return")
        e, = confirmed(ready)
        return e["type"], e["setpiece"], e["probs"].get("setpiece")
    assert saved() == ("pass", None, 0.35)
    assert saved(show="confirmed") == ("pass", None, 0.35)           # looking at it again is no answer
    assert saved("S", show="confirmed") == ("shot", None, 0.35)      # nor is another action
    assert saved("0", show="confirmed") == ("shot", None, None)
    assert saved("4", show="confirmed") == ("shot", "corner", None)


def test_a_guessed_start_that_was_taken_away_is_not_open_play(ready):
    corner = guess("pass", 2.0, setpiece="corner")
    corner["probs"]["setpiece"] = 0.8
    ready.project.add_events(ready.video, [corner])
    ready.reload()
    ready._select(next(r for r, e in enumerate(ready.listed) if e["setpiece"]))
    press(ready, "4", "4")                                 # yes, and then: no, I do not know
    assert ready.panel.buttons["setpiece", None].property("state") == ""
    press(ready, "Return")
    e, = confirmed(ready)
    assert e["setpiece"] is None and e["probs"]["setpiece"] < 0.6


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


def test_undo_takes_back_the_complete_seconds_too(ready):
    press(ready, "Return", modifier=SHIFT)
    press(ready, "Z", modifier=CTRL)
    assert confirmed(ready) == [] and ready.project.reviewed(ready.video) == []
    press(ready, "Z", modifier=CTRL)
    assert "nothing to undo" in ready.banner.text()


def test_seconds_that_were_stored_without_the_label_can_be_undone(ready, monkeypatch):
    press(ready, "X")
    with monkeypatch.context() as m:
        def full(*_):
            raise sqlite3.OperationalError("database or disk is full")
        m.setattr(ready.project, "save_label", full)
        press(ready, "Return", modifier=SHIFT)
    assert "NOT saved" in ready.banner.text() and len(ready.project.reviewed(ready.video)) == 1
    press(ready, "Z", modifier=CTRL)
    assert ready.project.reviewed(ready.video) == []
    assert len(ready.project.events(ready.video, "rejected")) == 1
    press(ready, "Z", modifier=CTRL)
    assert ready.project.events(ready.video, "rejected") == []


@pytest.mark.parametrize("which", [0, 1, 3])
def test_nothing_else_happens_answers_the_other_guesses_there(ready, which):
    ready.project.add_events(ready.video, [guess("pass", 2.0, 0.3), guess("carry", 3.5, 0.1), guess("block", 4.8),
                                           guess("shot", 7.0)])
    ready.which.setCurrentIndex(which)
    ready.reload()
    if which == 3:
        press(ready, "Insert", "P")
    else:
        ready._select(next(r for r, e in enumerate(ready.listed) if e["time_s"] == 2.0))
    press(ready, "Return", modifier=SHIFT)
    assert [e["type"] for e in ready.project.events(ready.video, "rejected")] == ["carry"]
    shown = {e["time_s"] for e in ready.listed}
    assert shown == ({3.5} if which == 3 else {4.8, 7.0}) and ready.moments.rowCount() == len(shown)
    assert ready.current["time_s"] in shown
    press(ready, "Z", modifier=CTRL)
    assert len(ready.project.events(ready.video, "candidate")) == 4 and confirmed(ready) == []


def test_answers_that_were_not_saved_are_not_lost_in_silence(ready):
    press(ready, "Insert", "S", "Y", "B", "Down")
    assert "0:02.0 were not saved" in ready.banner.text() and not ready.panel.draft
    ready.banner_action.click()
    panel = ready.panel
    assert panel.draft and (panel.answers["type"], panel.answers["on_target"], panel.answers["team"]) == \
        ("shot", True, "B")
    press(ready, "Return")
    e, = confirmed(ready)
    assert (e["type"], e["on_target"], e["team"], e["time_s"]) == ("shot", True, "B", 2.0)
    assert not ready.banner_box.isVisible()

    ready._select(2)
    assert ready.current["player"] == "A-3"
    press(ready, "B", "Up")
    assert "0:08.0 were not saved" in ready.banner.text() and ready.current["time_s"] == 5.0
    press(ready, "Y")                                      # and now an answer for this one
    ready.banner_action.click()
    assert ready.current["time_s"] == 8.0 and ready.panel.player.text() == ""
    assert "0:05.0 were not saved" in ready.banner.text()
    press(ready, "Return")
    assert confirmed(ready)[1]["team"] == "B"
    press(ready, "Down", "Up")
    assert not ready.banner_box.isVisible()                # nothing was answered


def test_new_action_after_an_answer_that_was_not_saved(ready):
    press(ready, "Y", "Insert")
    assert ready.panel.draft and "were not saved" in ready.banner.text()
    ready.banner_action.click()
    assert not ready.panel.draft and ready.panel.answers["success"] is True


def test_answers_that_were_not_saved_hold_the_match_and_the_window(ready, clip, tmp_path):
    other, video = shutil.copy(clip, tmp_path / "other.mp4"), ready.video
    press(ready, "Y")
    ready.tabs.setCurrentWidget(ready.stats)
    ready.open_video(other)
    assert ready.video == video and "not saved yet" in ready.banner.text()
    press(ready, "Return")
    assert confirmed(ready)[0]["success"] is True
    press(ready, "Y")
    ready.open_video(other)
    ready.banner_action.click()                            # go on without them
    wait(lambda: ready.video not in (None, video))
    press(ready, "Insert", "S")
    assert not ready.close() and ready.isVisible()
    ready.banner_action.click()
    assert not ready.isVisible()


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
                                    events=[guess("pass", 1.0)], error=None, pitch=None, running={}, shown=None, squad=None, shirts={},
                                    devices=dict.fromkeys(("locator", "encoder", "temporal"), "cpu"))

    def analyse(path, models, device, on_progress, cancelled, cache):
        control.device = device
        control.started.set()
        while not cancelled() and not control.finish.wait(0.01):
            on_progress(3.0, 12.0)
        if isinstance(control.error, Exception):
            raise control.error
        result = Analysis(control.events, control.done_s, control.error, control.devices["locator"], 1.0)
        result.devices, result.pitch, result.running = control.devices, control.pitch, control.running
        result.shown, result.squad, result.shirts = control.shown, control.squad, control.shirts
        return result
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
    window.models = make_models(tmp_path / "real models")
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
    before = [e["time_s"] for e in window.listed]
    window.start_analysis()                                # now with the remembered devices
    assert window.work.device == dict.fromkeys(("locator", "encoder", "temporal"), "cpu")
    wait(lambda: window.work is None, 30)
    assert [e["time_s"] for e in window.listed] == before and not window.banner_box.isVisible()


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
    wait(slow_engine.started.is_set)
    ready.stop_work()
    wait(lambda: ready.work is None)
    assert "earlier" in ready.banner.text() and "damaged near" in ready.banner.text()


def test_a_video_that_breaks_off_does_not_replace_a_longer_analysis(window, clip, slow_engine):
    open_match(window, clip)
    slow_engine.finish.set()

    def analysed(done_s, error, *events):
        slow_engine.done_s, slow_engine.error, slow_engine.events = done_s, error, events
        window.start_analysis()
        wait(lambda: window.work is None)
        return [e["time_s"] for e in window.project.events(window.video)], window.banner.text()
    assert analysed(12.0, None, guess("pass", 1.0), guess("shot", 11.0))[0] == [1.0, 11.0]
    times, text = analysed(2.0, "m.mp4 can only be read up to 2.0 s of 12.0 s", guess("save", 1.5))
    assert times == [1.0, 11.0] and float(window._kept("reached_s")) == 12.0
    assert "earlier" in text and "only be read" in text and "stopped" not in text
    assert analysed(12.0, "m.mp4 is damaged near 3.0 s", guess("save", 1.5))[0] == [1.5]     # as far as before


def test_colours_of_the_teams_are_kept_apart():
    """The boxes of who is who tell the teams apart by these colours alone."""
    def light(name):
        return QColor(name).lightnessF()
    white, green = workers.team_colours({"A": (58, 2, -7), "B": (24, -1, 0)}).values()       # white and dark green at dusk
    assert light(white) > 0.8 and light(green) < 0.15
    pale, navy = workers.team_colours({"A": (41, -1, -18), "B": (30, 6, -24)}).values()      # both blue
    assert light(pale) - light(navy) > 0.4 and all(QColor(c).blue() > QColor(c).red() for c in (pale, navy))
    assert workers.team_colours({"A": (30, 6, -24), "B": (41, -1, -18)}) == {"A": navy, "B": pale}
    red, blue = workers.team_colours({"A": (45, 40, 25), "B": (35, 10, -40)}).values()       # clear as they are
    assert QColor(red).red() > 150 > QColor(red).blue() and QColor(blue).blue() > 100 > QColor(blue).red()
    assert workers.team_colours({}) == {} and list(workers.team_colours({"B": (50, 0, 0)})) == ["B"]


def test_a_new_analysis_brings_new_colours_but_not_in_place_of_those_the_user_chose(window, clip, slow_engine, monkeypatch):
    open_match(window, clip)
    slow_engine.finish.set()

    def after(**shirts):
        slow_engine.shirts = shirts
        window.start_analysis()
        wait(lambda: window.work is None)
        return dict(window.colours)
    first, second = after(A=(90, 0, 0), B=(20, 0, 0)), after(A=(45, 60, 40), B=(30, 10, -50))
    assert None not in first.values() and first["A"] != second["A"] and first["B"] != second["B"]
    assert after() == second                               # nobody was seen clearly this time
    monkeypatch.setattr(main_window.QColorDialog, "getColor", lambda *_: QColor("#aa00ff"))
    window._ask_colour("A")
    assert after(A=(90, 0, 0), B=(20, 0, 0)) == {"A": "#aa00ff", "B": first["B"]}
    window._show_match()
    assert window.colours == {"A": "#aa00ff", "B": first["B"]}


def test_auto_remembers_the_device_of_every_network(window, clip, slow_engine, monkeypatch, tmp_path):
    """A network that is wrong or slow on the graphics card must stay on the processor."""
    monkeypatch.setattr(main_window.runtime, "available", lambda: ["directml", "cpu"])
    slow_engine.devices = {"locator": "directml", "encoder": "directml", "temporal": "cpu"}
    open_match(window, clip)
    slow_engine.finish.set()

    def used():
        window.start_analysis()
        wait(lambda: window.work is None)
        return slow_engine.device
    assert [used(), used()] == ["auto", slow_engine.devices]
    trained = tmp_path / "trained"
    trained.mkdir()
    (trained / "meta.json").touch()
    os.utime(trained / "meta.json", (1, 1))
    window._use_models(trained)                            # other networks: nobody has tried them here
    assert [used(), used()] == ["auto", slow_engine.devices]
    slow_engine.error = RuntimeError("the driver stopped")
    used()
    assert window.banner_action.isVisible() and "processor" in window.banner_action.text()
    slow_engine.error = None
    assert used() == "auto"


def test_auto_remembers_the_device_and_a_failure_is_shown(window, clip, slow_engine):
    open_match(window, clip)
    slow_engine.finish.set()
    window.start_analysis()
    wait(lambda: window.work is None)
    assert slow_engine.device == "auto"
    window.start_analysis()
    wait(lambda: window.work is None)
    assert slow_engine.device == slow_engine.devices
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


@pytest.fixture
def mapped(ready):
    """Four moments, three of them with a place on the pitch."""
    ready.project.add_events(ready.video, [
        guess("pass", 2.0, 0.3, team="A", x_m=-40.0, y_m=20.0), guess("shot", 5.0, 0.4, team="B", x_m=45.0, y_m=-3.0),
        guess("save", 5.4, 0.5, x_m=45.5, y_m=-3.0, role="keeper"), guess("carry", 8.0, 0.9, team="A")])
    ready.colours = {"A": "#cc2233", "B": "#2244cc"}
    ready.reload()
    QApplication.processEvents()
    return ready


def click(field, x_m, y_m):
    QTest.mouseClick(field, Qt.MouseButton.LeftButton, pos=field.at(x_m, y_m).toPoint())


def test_the_map_shows_the_moments_in_the_colours_of_the_teams(mapped):
    field = mapped.map.field
    assert field.isVisible() and len(field.events) == 3 and "not known" not in mapped.map.note.text()
    assert field.at(-40, 20).y() < field.at(-40, -20).y() and field.at(-40, 0).x() < field.at(40, 0).x()
    shown = field.grab().toImage()
    ratio = shown.width() / field.width()

    def colour(x_m, y_m):
        return QColor(shown.pixel((field.at(x_m, y_m) * ratio).toPoint()))
    assert colour(-40, 20).red() > 150 and colour(45, -3).blue() > 150


def test_a_click_on_the_map_selects_the_moment(mapped):
    assert mapped.current["type"] == "pass"
    click(mapped.map.field, 44, -3)
    assert mapped.current["type"] == "shot" and mapped.moments.selectionModel().selectedRows()[0].row() == 1
    click(mapped.map.field, 44, -3)                        # the same place again: the other one there
    assert mapped.current["type"] == "save"
    click(mapped.map.field, 0, 0)
    assert mapped.current["type"] == "save"


def test_a_click_on_the_moment_that_is_open_keeps_the_answers(mapped):
    press(mapped, "P", "3")
    before = mapped.panel.result()
    assert mapped.panel.touched and before["length"] == "long"
    click(mapped.map.field, -40, 20)
    assert mapped.panel.touched and mapped.panel.result() == before


def test_a_click_on_a_checked_moment_opens_its_list(mapped):
    press(mapped, "Return")
    assert mapped.current["type"] == "shot"
    e, = confirmed(mapped)
    assert (e["x_m"], e["y_m"]) == (-40, 20)
    click(mapped.map.field, -40, 20)
    assert mapped.current["id"] == e["id"] and mapped.which.currentIndex() == 2


def test_a_rejected_moment_leaves_the_map(mapped):
    press(mapped, "X")
    assert [e["type"] for e in mapped.map.field.events] == ["shot", "save"]


def test_a_place_that_is_not_known_is_said_plainly(mapped, clip):
    mapped._select(3)
    assert mapped.current["type"] == "carry" and "not known" in mapped.map.note.text() and mapped.map.note.isVisible()
    mapped.project.add_events(mapped.video, [guess("pass", 2.0, 0.3)])
    mapped.reload()
    assert not mapped.map.field.isVisible() and "not known in this match" in mapped.map.note.text()


def test_another_team_is_another_man_so_no_keeper(mapped):
    mapped._select(2)
    assert mapped.panel.result()["role"] == "keeper"
    press(mapped, "B")
    assert mapped.panel.result()["role"] is None and mapped.panel.result()["x_m"] == 45.5


def test_the_size_of_the_pitch_is_kept(ready, slow_engine):
    slow_engine.events, slow_engine.pitch = [guess("pass", 1.0, x_m=1.0, y_m=2.0)], (100.0, 64.0)
    ready.start_analysis()
    slow_engine.finish.set()
    wait(lambda: ready.work is None)
    assert ready.map.field.size_m == (100, 64)


CROWD = ((100, 150, "player", 0), (200, 150, "player", 1), (300, 150, "keeper", 1), (400, 150, "referee", -1),
         (500, 150, "outside", -1), (600, 150, "player", -1), (100, 300, "player", 0))


def crowd(images=150):
    """Seven people, of every kind in odd images, where the pitch is known; only the first of them in even ones."""
    return film([camera() if i % 2 else None for i in range(images)],
                *(image(*CROWD) if i % 2 else image(*CROWD[:1]) for i in range(images)))


@pytest.fixture
def named(ready):
    """The match with somebody of every kind, and with colours for the teams."""
    crowd().save(ready._who_file(ready.video))
    for team, colour in (("A", "#cc2233"), ("B", "#2244cc")):
        ready._keep(f"{team}/colour", colour)
    ready._show_match()
    wait(lambda: ready.view.clip and ready.view.clip.done)
    return ready


def drawn(widget, point, colour):
    """Whether this colour is seen within three pixels of a point of the widget."""
    shown = widget.grab().toImage()
    ratio, colour = shown.width() / widget.width(), QColor(colour)
    x, y = (round(v * ratio) for v in (point.x(), point.y()))
    pixels = [shown.pixelColor(x + i, y + j) for i in range(-3, 4) for j in range(-3, 4)]
    return min(abs(p.red() - colour.red()) + abs(p.green() - colour.green()) + abs(p.blue() - colour.blue()) for p in pixels) < 60


def on_picture(window, x, y):
    area = window.view.picture.area()
    return area.topLeft() + QPointF(x, y) * (area.width() / 640)


LEFT = 5                                                   # from the feet to the left side of a box in crowd()


@pytest.mark.parametrize("size", [(1366, 768), (1900, 700), (1200, 1000)])
def test_everybody_has_a_box_in_the_colour_of_his_team(named, size):
    named.resize(*size)
    QApplication.processEvents()
    for x, colour in ((100, "#cc2233"), (200, "#2244cc"), (300, "#2244cc"), (400, look.REFEREE), (500, look.BESIDE),
                      (600, look.STRANGER)):
        assert drawn(named.view.picture, on_picture(named, x - LEFT, 135), colour), x
    clean = named.view.strip.grab().toImage()
    press(named, "E")
    assert not named.view.who_button.isChecked() and named.view.strip.grab().toImage() == clean
    for x, colour in ((100, "#cc2233"), (200, "#2244cc"), (300, "#2244cc"), (400, look.REFEREE)):
        assert not drawn(named.view.picture, on_picture(named, x - LEFT, 135), colour), x


def test_the_ball_stays_on_top_of_the_boxes(named):
    named.project.mark_ball(named.video, 2.0, 395, 140)
    named.view.set_marks(named.project.ball_marks(named.video))
    assert drawn(named.view.picture, on_picture(named, 385, 140), look.BALL)


LAWN = "#6fae60"
SHIRTS = {"A": "#cc2233", "B": "#f0f0f0"}


def pictured(*people, colours=SHIRTS, player=None):
    """The large picture, one pixel for each of the 640 x 360, with the people that image() makes. player: the acting one."""
    grass = QImage(640, 360, QImage.Format.Format_RGB32)
    grass.fill(QColor(LAWN))
    picture = Picture()
    picture.resize(640, 360)
    picture.colours = colours
    picture.show_image(grass, player=player, people=film([camera()], image(*people)).at(0))
    return picture.grab().toImage()


def mapped_alone(role=None, team=-1, colours=SHIRTS, events=(), people=True):
    """The map with one person, whose place is the middle of pixel (80, 50)."""
    field = Field()
    field.resize(226, 152)
    scale = field.at(1, 0).x() - field.at(0, 0).x()
    place = (80.5 - 113) / scale, (76 - 50.5) / scale
    field.events = [dict(id=1, team=team, x_m=place[0], y_m=place[1]) for team in events]
    who = ([role], [team], np.array([place])) if role else ([], [], np.zeros((0, 2)))
    field.colours, field.people = colours, Seen(np.zeros((0, 4)), *who, True) if people else None
    return field.grab().toImage()


def away(picture, x, y, colour):
    """How far the pixel is from a colour: 0 is the same, 765 is black from white."""
    a, b = picture.pixelColor(x, y), QColor(colour)
    return abs(a.red() - b.red()) + abs(a.green() - b.green()) + abs(a.blue() - b.blue())


@pytest.mark.parametrize("colour", ["#f0f0f0", "#cc2233", "#101018", "#20306a", "#7a1022"])
def test_a_keeper_has_two_boxes_that_can_be_told_apart(app, colour):
    for role, lines in (("player", 1), ("keeper", 2)):
        picture = pictured((100, 150, role, 0), colours={"A": colour, "B": None})
        side = "".join("#" if away(picture, x, 140, colour) < 200 else " " for x in range(80, 97))
        assert len(side.split()) == lines, (role, side)


def test_a_box_has_an_edge_that_is_dark_around_light_colours_and_light_around_dark_ones(app):
    light, dark = ([pictured((100, 150, "player", 0), colours={"A": colour, "B": None}).pixelColor(x, 140).lightness()
                    for x in (91, 92)] for colour in ("#f0f0f0", "#101018"))
    assert min(light) < QColor(LAWN).lightness() - 30 and max(dark) > QColor(LAWN).lightness() + 25


def test_only_a_player_without_a_team_is_dashed(app):
    for team, gaps in ((1, False), (-1, True)):
        picture = pictured((100, 150, "player", team))
        side = [away(picture, 93, y, "#ffffff") for y in range(131, 148)]
        assert min(side) < 60 and (max(side) > 300) == gaps


def test_a_letter_says_what_the_colour_does_not(app):
    def tag(picture, colour):                              # every font has other lines, some too thin for the full colour
        inside = [(away(picture, x, y, "#000000"), away(picture, x, y, colour)) for x in range(95, 104) for y in range(116, 125)]
        return any(black < 120 for black, _ in inside) and any(ink < black for black, ink in inside)
    assert tag(pictured((100, 150, "referee", -1)), look.REFEREE)
    assert not tag(pictured((100, 150, "player", 0)), "#cc2233")
    assert tag(pictured((100, 150, "player", 0), colours={"A": None, "B": None}), look.SHIRTS[0])


def test_who_lies_on_top_where_boxes_cross(app):
    referee, player = (100, 150, "referee", -1), (105, 140, "player", 0)          # a side of his box is in the letter
    assert pictured(referee, player) == pictured(player, referee)
    acting = pictured((100, 150, "player", 0), (95, 165, "player", 1), player=(95, 129.5, 105, 150))
    assert away(acting, 91, 142, look.ACCENT) < 30


def test_the_map_tells_people_apart_without_letters(app):
    yellow = {"A": look.REFEREE, "B": None}
    player, keeper, referee = (mapped_alone(role, 0, yellow) for role in ("player", "keeper", "referee"))
    assert player != referee and all(away(one, 80, 50, look.REFEREE) < 30 for one in (player, keeper, referee))
    assert min(away(keeper, x, 50, look.REFEREE) for x in (86, 87)) < 150 < away(player, 86, 50, look.REFEREE)
    assert away(mapped_alone("player", -1), 80, 50, GRASS) < 30


def test_moments_are_faint_under_the_people_but_seen(app):
    strong, faint = (away(mapped_alone(events="A", people=people), 80, 50, GRASS) for people in (False, True))
    assert 60 < faint < strong / 2


def test_one_line_says_who_is_there(named):
    line = named.view.line
    assert line.text() == "2 and 1 players, 1 player of an unknown team, 1 goalkeeper, 1 referee, 1 beside the pitch. " \
                          "Pitch found."
    named.view.slider.setValue(30)
    assert line.text() == "1 and 0 players. Pitch not found."
    wait(lambda: named.view.clip.done)
    press(named, "Space")
    heard = set()
    wait(lambda: heard.add(line.text()) or len(heard) == 2)
    press(named, "Space", "E")
    assert line.text() == ""


def test_who_is_who_is_on_at_first_and_remembered(named, app, clip):
    assert named.view.who_button.isChecked()
    press(named, "E")
    named.settings.sync()
    w = MainWindow(named.folder, named.models)
    wait(lambda: w.video is not None)
    assert w.view.who_button.isEnabled() and not w.view.who_button.isChecked()
    w.close()


def test_saved_is_still_the_answer_of_its_key(named):
    press(named, "S", "H")
    assert named.panel.answers["outcome"] == "saved" and named.view.who_button.isChecked()


def test_where_the_analysis_did_not_get_nobody_is_made_up(named):
    crowd(40).save(named._who_file(named.video))
    named._show_match()
    named.view.slider.setValue(100)
    assert named.view.line.text() == "The analysis did not get this far."
    assert named.map.field.people.roles == []


def test_a_video_that_is_shorter_than_what_was_kept(named):
    crowd(400).save(named._who_file(named.video))
    named._show_match()
    named.view.go(named.view.last + 20)
    wait(lambda: named.view.clip.done)
    assert named.view.picture.image is None and named.view.line.text() == "" and named.map.field.people is None


def test_another_colour_for_a_team_reaches_picture_and_map(named, monkeypatch):
    monkeypatch.setattr(main_window.QColorDialog, "getColor", lambda *_: QColor("#aa00ff"))
    named._ask_colour("A")
    assert drawn(named.view.picture, on_picture(named, 100 - LEFT, 135), "#aa00ff")
    assert drawn(named.map.field, named.map.field.at(-22, 3), "#aa00ff")


def test_teams_can_be_told_apart_before_their_colours_are_known(named):
    named.settings.remove(f"video{named.video}/A/colour")
    named.settings.remove(f"video{named.video}/B/colour")
    named._show_match()
    one, other = (look.of_whom("player", team, named.colours) for team in (0, 1))
    assert one != other and drawn(named.view.picture, on_picture(named, 100 - LEFT, 135), one)


def test_the_map_shows_everybody_whose_place_is_known(named):
    field = named.map.field
    assert field.isVisible()                               # though no moment here has a place
    for x, colour in ((100, "#cc2233"), (200, "#2244cc"), (400, look.REFEREE)):
        assert drawn(field, field.at((x - 320) / 10, 3), colour), x
    named.view.slider.setValue(30)
    assert not drawn(field, field.at(-22, 3), "#cc2233")   # the pitch is not known in this image
    named.view.slider.setValue(31)
    assert drawn(field, field.at(-22, 3), "#cc2233")
    press(named, "E")
    assert not field.isVisible() and "not known in this match" in named.map.note.text()


def test_where_the_pitch_was_never_found_the_map_says_so(named):
    film([None] * 150, *[image(*CROWD)] * 150).save(named._who_file(named.video))
    named._show_match()
    assert named.view.line.text().endswith("1 beside the pitch. Pitch not found.")
    assert not named.map.field.isVisible() and "not known in this match" in named.map.note.text()


def test_the_moments_on_the_map_are_drawn_once_and_again_when_they_change(mapped):
    crowd().save(mapped._who_file(mapped.video))
    mapped._show_match()
    field, seen = mapped.map.field, []

    def renewed():
        field.grab()
        seen.append(field.still)
        return len(seen) > 1 and seen[-1] is not seen[-2]
    renewed()
    mapped.view.slider.setValue(61)
    assert not renewed()
    for change in (lambda: mapped._select(1), lambda: press(mapped, "X"), lambda: field.resize(field.width() - 9, field.height()),
                   lambda: press(mapped, "E"), lambda: press(mapped, "E")):
        change()
        assert renewed()


def test_moments_on_the_map_can_be_clicked_among_the_people(mapped):
    crowd().save(mapped._who_file(mapped.video))
    mapped._show_match()
    assert mapped.map.field.people.roles
    click(mapped.map.field, 44, -3)
    assert mapped.current["type"] == "shot"


def test_a_match_without_who_is_who_says_how_to_get_it(ready):
    button, line = ready.view.who_button, ready.view.line
    assert not button.isEnabled() and "After the analysis" in line.text()
    ready._keep("reached_s", 12.0)                         # by an earlier version of the app
    ready._show_match()
    assert not button.isEnabled() and not button.isChecked() and line.text() == "Press Analyse again to see who is who."
    press(ready, "E")
    assert not button.isChecked() and ready.settings.value("who_is_who", True, type=bool)
    ready._close_video()
    assert line.text() == ""


def analysed(window, engine):
    """Analyse to the end of what the engine gives. Returns the message."""
    engine.finish.set()
    window.start_analysis()
    wait(lambda: window.work is None)
    return window.banner.text() if window.banner_box.isVisible() else ""


def test_an_analysis_keeps_who_is_who_and_a_shorter_one_changes_nothing(window, clip, slow_engine):
    open_match(window, clip)
    slow_engine.done_s, slow_engine.shown = 12.0, crowd()
    assert analysed(window, slow_engine) == "" and len(window.view.who) == 150 and window.view.who_button.isChecked()
    slow_engine.done_s, slow_engine.shown = 4.0, crowd(50)
    slow_engine.finish.clear()
    window.start_analysis()
    assert len(window.view.who) == 150 and window.view.line.text()          # the earlier one stays on screen meanwhile
    before = window.view.who
    window.stop_work()
    wait(lambda: window.work is None)
    assert window.view.who is before and len(Shown.load(window._who_file(window.video))) == 150
    slow_engine.done_s, slow_engine.shown = 12.0, crowd(149)
    assert analysed(window, slow_engine) == "" and len(window.view.who) == 149


def test_a_stopped_run_does_not_shorten_what_was_kept_when_the_window_was_closed(window, clip, slow_engine):
    open_match(window, clip)
    crowd().save(window._who_file(window.video))           # the window was closed before it could note how far that was
    slow_engine.done_s, slow_engine.shown = 4.0, crowd(50)
    window.start_analysis()
    window.stop_work()
    wait(lambda: window.work is None)
    assert len(window.view.who) == len(Shown.load(window._who_file(window.video))) == 150


def test_nobody_is_told_to_analyse_again_while_that_is_done(ready, slow_engine):
    line = ready.view.line
    ready._keep("reached_s", 12.0)                         # by an earlier version of the app
    ready._show_match()
    ready.start_analysis()
    assert line.text() == "After the analysis you see here who is who."
    slow_engine.error = ValueError("no")
    slow_engine.finish.set()
    wait(lambda: ready.work is None)
    assert line.text() == "Press Analyse again to see who is who."


def test_the_match_on_screen_does_not_get_the_people_of_another(window, clip, tmp_path, slow_engine):
    open_match(window, clip)
    first = window.video
    slow_engine.shown = crowd()
    window.start_analysis()
    window.open_video(shutil.copy(clip, tmp_path / "second.mp4"))
    wait(lambda: window.video not in (None, first))
    slow_engine.finish.set()
    wait(lambda: window.work is None)
    assert window.view.who is None and len(Shown.load(window._who_file(first))) == 150


def test_a_full_disk_costs_who_is_who_but_not_the_moments(window, clip, slow_engine, monkeypatch):
    open_match(window, clip)
    slow_engine.done_s, slow_engine.shown = 12.0, crowd()
    analysed(window, slow_engine)

    def full(*_):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(Shown, "save", full)
    slow_engine.events = [guess("shot", 3.0)]
    text = analysed(window, slow_engine)
    assert "who is who could not be stored" in text and "No space left on device" in text
    assert [e["type"] for e in window.listed] == ["shot"]
    assert window.view.who is None and window.view.line.text() == "Press Analyse again to see who is who."


def test_a_version_that_does_not_see_the_pitch_is_not_asked_again(window, clip, slow_engine):
    open_match(window, clip)
    slow_engine.done_s, slow_engine.shown = 12.0, crowd()
    analysed(window, slow_engine)
    slow_engine.shown = None
    analysed(window, slow_engine)
    assert window.view.who is None and not window._who_file(window.video).exists()
    assert window.view.line.text() == "The version that analysed this match cannot tell who is who."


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


def test_what_the_teams_ran_is_kept_and_shown(ready, slow_engine, tmp_path):
    def shown():
        table = ready.stats.teams
        return {table.item(r, 0).text().strip(): [table.item(r, c).text() for c in range(1, table.columnCount())]
                for r in range(table.rowCount())}
    ready.tabs.setCurrentWidget(ready.stats)
    assert not any("km" in text for text in shown())       # no analysis yet
    ran = dict(minutes=200.0, metres=22000.0, seen=7.0, top_speed=31.4, fast_runs=12, sprints=3)
    slow_engine.events, slow_engine.running = [], {"A": dict(ran, metres=20000.0)}
    ready.start_analysis()
    slow_engine.finish.set()
    wait(lambda: ready.work is None)
    assert list(shown())[0] == "km per player in 90 minutes" and "Passes" in shown()        # seen without scrolling
    assert shown()["km per player in 90 minutes"][:2] == ["9.0", "–"] and shown()["sprints seen"][:2] == ["3", "–"]
    assert ready.stats.save_buttons[0].isEnabled() and not ready.stats.save_buttons[1].isEnabled()      # nothing else was found
    assert ready.stats.teams.item(0, 2).textAlignment() == ready.stats.teams.item(0, 1).textAlignment()
    ready.team_edits["A"].setText("Al Hilal")
    ready.team_edits["A"].editingFinished.emit()
    ready._refresh_tab()
    assert ready.stats.write("counts", tmp_path / "c.csv")
    assert "Al Hilal,all,running: fast runs seen,12" in (tmp_path / "c.csv").read_text("utf-8-sig")


def test_players_can_be_renamed_together(ready):
    ready.project.add_events(ready.video, [guess("pass", t, team="A", player=p)
                                           for t, p in ((1, "A-1"), (2, "A-1"), (3, "A-9"), (4, None))])
    ready.reload()
    ready.rename_players([("A", "A-1"), ("A", "A-9")], "10")
    assert [e["player"] for e in ready.project.events(ready.video)] == ["10", "10", "10", None]
    ready.undo()
    assert [e["player"] for e in ready.project.events(ready.video)] == ["A-1", "A-1", "A-9", None]


@pytest.fixture(scope="module")
def sheet():
    """Twelve players for six minutes, one half each side of the third."""
    who, _ = match()
    men = {i: there(*((0, 2250) if i % 2 else (2250, 4500)), "AB"[i // 6], 1 + (i % 2 == 0)) for i in range(12)}
    return who, men, Squad.of(who, men)


@pytest.fixture
def played(ready, sheet):
    """The match with a table of what everybody ran. A-1 also has three actions, A-4 one."""
    who, _, squad = sheet
    who.save(ready._who_file(ready.video))
    squad.save(ready._squad_file(ready.video))
    ready.project.add_events(ready.video, [guess("pass", t, team="A", player=p)
                                           for t, p in ((2, "A-1"), (5, "A-1"), (9, "A-1"), (11, "A-4"))])
    ready._show_match()
    ready.tabs.setCurrentWidget(ready.stats)
    ready.stats.view.setCurrentIndex(1)
    return ready


def cells(table):
    """{player: [the other cells]} as they are shown."""
    return {table.item(r, 0).text(): [table.item(r, c).text() for c in range(1, table.columnCount())]
            for r in range(table.rowCount())}


def pick(window, *players):
    table = window.stats.players
    table.clearSelection()
    for r in range(table.rowCount()):
        if table.item(r, 0).text() in players:
            for c in range(table.columnCount()):
                table.item(r, c).setSelected(True)


def test_the_counts_show_what_every_player_ran(played, sheet):
    shown, rows = cells(played.stats.players), sheet[2].rows()
    assert len(shown) == 12 and played.stats.players.horizontalHeaderItem(3).text() == "km"
    row = next(r for r in rows if r["label"] == "A-1")
    assert shown["A-1"][:4] == ["Team A", "3", f"{row['metres'] / 1000:.2f}", f"{row['off'] / 1000:.2f}"]
    order = [float(played.stats.players.item(r, 3).text()) for r in range(12)]
    assert order == sorted(order, reverse=True)
    played.stats.view.setCurrentIndex(0)
    assert played.stats.players.horizontalHeaderItem(2).text() == "Passes" and cells(played.stats.players)["A-1"][1] == "3"


def test_who_has_no_kilometres_stands_last(played, sheet):
    who, men, _ = sheet
    keeper = Squad.of(who, {i: dict(m, keeper=i == 1) for i, m in men.items()})
    keeper.save(played._squad_file(played.video))
    played._show_match()
    table = played.stats.players
    assert cells(table)["A-1"][2:5] == ["–"] * 3 and table.item(11, 0).text() == "A-1"
    table.sortByColumn(3, Qt.SortOrder.AscendingOrder)
    assert table.item(0, 0).text() == "A-1"


def test_a_name_reaches_the_actions_and_the_kilometres_and_can_be_undone(played):
    pick(played, "A-1", "A-4")                             # one in each half
    assert played.stats.name_button.isEnabled() and not played.stats.off_button.isEnabled()
    played.rename_players([("A", "A-1"), ("A", "A-4")], "Salem")
    assert cells(played.stats.players)["Salem"][1] == "6" and "A-1" not in cells(played.stats.players)
    assert {e["player"] for e in played.project.events(played.video)} == {"Salem"}
    assert Squad.load(played._squad_file(played.video), played.view.who).rows() == played.squad.rows()
    assert not played.banner.isVisible()
    played.undo()
    assert cells(played.stats.players)["A-1"][1] == "3" and "Salem" not in cells(played.stats.players)
    assert {e["player"] for e in played.project.events(played.video)} == {"A-1", "A-4"}


def test_a_player_without_actions_can_be_named_too(played):
    played.rename_players([("A", "A-2")], "7")
    assert "7" in cells(played.stats.players)
    played.undo()
    assert "7" not in cells(played.stats.players)


def test_two_who_play_at_the_same_time_with_one_name_are_told(played):
    played.rename_players([("A", "A-1"), ("A", "A-2")], "7")
    assert played.banner.isVisible() and "same time" in played.banner.text()


def test_who_went_off_ends_there(played, monkeypatch):
    asked = []
    monkeypatch.setattr(stats_view.QInputDialog, "getText", lambda *a, **k: asked.append(k["text"]) or ("0:06", True))
    pick(played, "A-1")
    assert played.stats.off_button.isEnabled() and played.stats.find_button.isEnabled()
    played.stats.off_button.click()
    wait(lambda: played.work is None)
    assert asked == ["0:02"]                               # the time on screen
    shown = cells(played.stats.players)
    assert "A-13" not in shown and shown["A-7"][1] == "3" and shown["A-1"][1] == "0"
    events = played.project.events(played.video)
    assert [e["player"] for e in events] == ["A-1", "A-1", "A-7", "A-4"]
    played.undo()
    assert cells(played.stats.players)["A-1"][1] == "3" and "A-7" not in cells(played.stats.players)
    assert [e["player"] for e in played.project.events(played.video)] == ["A-1"] * 3 + ["A-4"]


@pytest.mark.parametrize("text, said", [("", None), ("abc", "minute"), ("3:75", "minute"), ("5", "does not play"), ("0", "does not play")])
def test_a_minute_at_which_nobody_can_go_off(played, monkeypatch, text, said):
    monkeypatch.setattr(stats_view.QInputDialog, "getText", lambda *a, **k: (text, True))
    before = cells(played.stats.players)
    pick(played, "A-1")
    played.stats.off_button.click()
    wait(lambda: played.work is None)
    assert cells(played.stats.players) == before and played.banner.isVisible() == bool(said)
    assert not said or said in played.banner.text()


@pytest.mark.parametrize("text, seconds", [("63", 3780), ("63:20", 3800), (" 1:03:20 ", 3800), ("٦٣", 3780), ("0:06", 6),
                                           ("", None), ("x", None), ("-3", None), ("3:60", None), ("1.5", None), ("1:2:3:4", None)])
def test_reading_a_minute(text, seconds):
    assert stats_view.seconds(text) == seconds


def test_a_player_is_shown_in_the_video(played):
    pick(played, "B-1")
    played.stats.find_button.click()
    assert played.tabs.currentWidget() is played.check and played.view.who_button.isChecked()
    image = played.squad.best_view(played.view.who, "B", "B-1")
    assert played.view.number == image and played.view.sought == ("B", "B-1")
    seen = played.view.picture.people
    assert seen.labels == played.squad.labels(image, seen.names) and "B-1" in seen.labels
    played._select(0)
    assert played.view.sought is None


@pytest.fixture
def unlike(played, sheet):
    """The same, but no two ran as far, so the table by kilometres has another order than the players."""
    men = {i: dict(m, metres=1000.0 + 370 * (i * 5 % 12)) for i, m in sheet[2].men.items()}
    Squad(men, sheet[2].stamp).save(played._squad_file(played.video))
    played._show_match()
    return played


@pytest.mark.parametrize("ran", [0, 1])
def test_the_same_players_stay_selected(unlike, ran):
    """Else a name goes to somebody else: look who he is in the video, come back, name him."""
    unlike.stats.view.setCurrentIndex(ran)
    who = ("A-1", "A-4") if not ran else ("A-1", "B-3")
    pick(unlike, *who)
    chosen = set(unlike.stats.picked)
    assert {player for _, player in chosen} == set(who)
    unlike.tabs.setCurrentWidget(unlike.check)
    unlike.tabs.setCurrentWidget(unlike.stats)
    assert set(unlike.stats.picked) == chosen and unlike.stats.name_button.isEnabled()
    unlike.stats.which.setCurrentIndex(1)
    unlike.stats.which.setCurrentIndex(0)
    if ran:
        assert set(unlike.stats.picked) == chosen


def test_who_got_a_name_stays_selected_under_it(unlike, monkeypatch):
    monkeypatch.setattr(stats_view.QInputDialog, "getText", lambda *a, **k: ("Salem", True))
    pick(unlike, "A-1")
    unlike.stats.name_button.click()
    assert unlike.stats.picked == [("Team A", "Salem")]
    unlike.names["A"] = "Hilal"
    unlike._refresh_tab()
    assert unlike.stats.picked == [("Hilal", "Salem")]


def test_went_off_that_was_not_stored_is_not_called_done(played, monkeypatch):
    def full(*_):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(Squad, "save", full)
    before = cells(played.stats.players)
    played.player_went_off("A", "A-1", 6)
    wait(lambda: played.work is None)
    assert "NOT saved" in played.banner.text() and cells(played.stats.players) == before and not played.undos
    played.rename_players([("A", "A-1"), ("A", "A-2")], "7")
    assert "NOT saved" in played.banner.text()


@pytest.mark.parametrize("what", ["off", "name"])
def test_answers_that_are_not_saved_stay_while_players_change(played, what):
    played.tabs.setCurrentWidget(played.check)
    played._select(next(i for i, e in enumerate(played.listed) if e["time_s"] == 9))
    played.panel.answer("type", "shot")
    if what == "off":
        played.player_went_off("A", "A-1", 6)
        wait(lambda: played.work is None)
        new = "A-7"
    else:
        played.rename_players([("A", "A-1")], "Salem")
        new = "Salem"
    assert played.panel.touched and played.panel.answers["type"] == "shot"
    assert played.panel.player.text() == new               # else saving would bring the old name back
    played.save(False)
    assert [(e["type"], e["player"]) for e in played.project.events(played.video) if e["time_s"] == 9] == [("shot", new)]


def test_a_missed_action_that_is_being_added_stays_while_players_change(played):
    played.tabs.setCurrentWidget(played.check)
    wait(lambda: played.view.clip)
    played.add_missed()
    played.panel.answer("type", "shot")
    played.rename_players([("A", "A-1")], "Salem")
    assert played.panel.draft and played.panel.answers["type"] == "shot"


def test_undo_works_on_the_page_of_the_counts(played):
    before = cells(played.stats.players)
    played.rename_players([("A", "A-1"), ("A", "A-2")], "7")
    assert "Ctrl+Z" in played.banner.text()
    press(played, "Z", modifier=CTRL)
    assert cells(played.stats.players) == before and not played.undos
    press(played, "P")                            # an answer: only on the other page
    assert not played.panel.touched


def test_names_are_not_changed_while_somebody_goes_off(played):
    """What is being worked out would be lost."""
    played.rename_players([("B", "B-2")], "Omar")
    played.player_went_off("A", "A-1", 6)
    played.rename_players([("B", "B-1")], "Ali")
    assert "moment" in played.banner.text()
    played.undo()
    wait(lambda: played.work is None)
    shown = cells(played.stats.players)
    assert "A-7" in shown and "Omar" in shown and "Ali" not in shown


def test_a_new_analysis_ends_what_can_be_undone_about_players(played, slow_engine, sheet):
    """Their old labels may be those of other men now. Answers can still be taken back."""
    who, men, _ = sheet
    first = played.project.events(played.video)[0]
    played.project.save_label(first["id"], played.video, first)
    played.undos.append((played.video, first["id"], 1, None))
    played.rename_players([("A", "A-1")], "Salem")
    slow_engine.events = [guess("pass", t, team="A", player="A-1") for t in (2, 5, 9)]
    slow_engine.shown, slow_engine.squad, slow_engine.done_s = who, Squad.of(who, men), 12.0
    played.start_analysis()
    slow_engine.finish.set()
    wait(lambda: played.work is None)
    played.undo()
    events = played.project.events(played.video)
    assert [e["status"] for e in events][0] == "candidate" and {e["player"] for e in events[1:]} == {"Salem"}
    played.undo()
    assert "nothing to undo" in played.banner.text()


def test_without_a_pitch_the_table_says_so(played, sheet):
    who = sheet[0]
    nobody = Shown(who.count, who.pitch, who.box, who.role, who.team, who.place, np.full_like(who.name, -1))
    nobody.save(played._who_file(played.video))
    Squad.of(nobody, {}).save(played._squad_file(played.video))
    played._show_match()
    assert "pitch" in played.stats.why.text() and "again" not in played.stats.why.text() and played.stats.why.isVisible()


def test_names_outlive_an_analysis_that_could_not_be_stored(played, slow_engine, sheet, monkeypatch):
    who, men, _ = sheet
    played.rename_players([("A", "A-2")], "Ali")
    played.player_went_off("A", "A-1", 6)
    wait(lambda: played.work is None)
    saving = Shown.save

    def full(*_):
        raise OSError(28, "No space left on device")
    for save in (full, saving):
        monkeypatch.setattr(Shown, "save", save)
        slow_engine.events, slow_engine.shown, slow_engine.squad, slow_engine.done_s = [], who, Squad.of(who, men), 12.0
        slow_engine.finish.clear()
        played.start_analysis()
        slow_engine.finish.set()
        wait(lambda: played.work is None)
        assert ("could not be stored" in played.banner.text()) == (save is full)
    assert {"Ali", "A-7"} <= set(cells(played.stats.players))
    assert len(list(played._who_file(played.video).parent.glob(f"{played.video}.who*"))) == 2


def test_who_comes_in_after_the_break_has_the_actions_of_the_second_half(played):
    played.rename_players([("A", "A-1"), ("A", "A-4")], "Salem")
    end = max(m["there"][0] for m in played.squad.men.values() if m["label"] == "Salem") / 12.5
    played.player_went_off("A", "Salem", round(end))
    wait(lambda: played.work is None)
    assert "Salem went off" in played.banner.text() and "A-7" in cells(played.stats.players)
    assert cells(played.stats.players)["Salem"][1] == "3"


def test_the_name_of_who_stands_at_the_top_is_seen(played):
    """The tag stands over the box, but there it would be outside of the picture."""
    picture = played.view.picture
    played.tabs.setCurrentWidget(played.check)

    def orange(top):
        picture.people = Seen(np.array([[300.0, top, 312.0, top + 30]]), ["player"], [0], [None], True, [0], ["A-7"])
        picture.sought = ("A", "A-7")
        image = picture.grab().toImage()
        return sum(image.pixelColor(x, y).name() == look.WARN.lower() for x in range(0, image.width(), 1)
                   for y in range(0, image.height(), 2))
    wait(lambda: picture.image is not None)
    assert orange(2.0) > 0.7 * orange(150.0) > 0


@pytest.mark.parametrize("away", [-40.0, 2.0, 252.0, -5000.0])
def test_the_time_under_the_picture_fits(played, away, monkeypatch):
    """Also late in a long match. A player is often shown far from the moment that is being answered."""
    view = played.view
    monkeypatch.setattr(type(view), "number", property(lambda self: round((7000 + away) * FPS)))
    view.last, view.moment = round(7300 * FPS), {"time_s": 7000.0}
    view._make_room()
    text = view._where()
    assert view.when.fontMetrics().horizontalAdvance(text) <= view.when.width(), text
    assert ("the moment" in text) == (abs(away) < 60)


def test_a_match_analysed_before_there_were_names_says_so(named):
    named.tabs.setCurrentWidget(named.stats)
    named.stats.view.setCurrentIndex(1)
    assert named.stats.players.rowCount() == 0 and "Analyse again" in named.stats.why.text() and named.stats.why.isVisible()
    assert not named.stats.off_button.isEnabled()
    named.stats.view.setCurrentIndex(0)
    assert not named.stats.why.isVisible()


def test_an_analysis_brings_the_players_and_keeps_what_the_user_said(played, slow_engine, sheet):
    who, men, squad = sheet
    played.rename_players([("A", "A-1")], "Salem")
    slow_engine.events = [guess("pass", t, team="A", player=p) for t, p in ((2, "A-1"), (5, "A-1"), (11, "A-4"))]
    slow_engine.shown, slow_engine.squad = again(who, who.name), Squad.of(who, men)
    played.start_analysis()
    slow_engine.finish.set()
    wait(lambda: played.work is None)
    assert "Salem" in cells(played.stats.players) and "A-1" not in cells(played.stats.players)
    assert [e["player"] for e in played.project.events(played.video)] == ["Salem", "Salem", "A-4"]
    played.undo()                                          # what was undone before the analysis is about other names
    assert "Salem" in cells(played.stats.players)


def test_a_new_analysis_says_when_who_went_off_is_lost(played, slow_engine, sheet):
    who, men, _ = sheet
    played.player_went_off("A", "A-1", 6)
    wait(lambda: played.work is None)
    other = again(who, (who.name + 2) % 12)
    slow_engine.events, slow_engine.shown = [], other
    slow_engine.squad = Squad.of(other, {(i + 2) % 12: dict(m, team="AB"[(i + 2) % 12 // 6]) for i, m in men.items()})
    slow_engine.done_s = 12.0
    played.start_analysis()
    slow_engine.finish.set()
    wait(lambda: played.work is None)
    assert "went off" in played.banner.text() and played.banner.isVisible()


def test_names_given_to_actions_before_there_were_players_reach_the_table(ready, slow_engine, sheet):
    who, men, squad = sheet
    ready.project.add_events(ready.video, [guess("pass", t, team="A", player="A-9") for t in (2, 5)])
    ready.rename_players([("A", "A-9")], "Salem")
    slow_engine.events = [guess("pass", t, team="A", player="A-1") for t in (2, 5)]
    slow_engine.shown, slow_engine.squad = who, squad
    ready.start_analysis()
    slow_engine.finish.set()
    wait(lambda: ready.work is None)
    assert "Salem" in {r["label"] for r in ready.squad.rows()}


def test_players_go_when_an_analysis_knows_none(played, slow_engine):
    slow_engine.done_s = 400.0
    played.start_analysis()
    slow_engine.finish.set()
    wait(lambda: played.work is None)
    assert played.squad is None and not played._squad_file(played.video).exists()


def test_when_all_is_read_the_app_says_what_it_does_now(ready, slow_engine):
    ready.start_analysis()
    wait(lambda: "Finding moments" in ready.doing.text())
    ready._progressed(12.0, 12.0)
    assert "who is who" in ready.doing.text() and ready.progress.maximum() == 0
    slow_engine.finish.set()
    wait(lambda: ready.work is None)


def test_the_labels_are_drawn_at_the_boxes(app):
    seen = film([camera()], image((100, 150, "player", 0))).at(0)
    pictures = []
    for labels, sought in (([], None), (["A-7"], None), (["A-7"], ("A", "A-7"))):
        picture = Picture()
        picture.resize(640, 360)
        picture.colours, seen.labels, picture.sought = SHIRTS, labels, sought
        picture.show_image(QImage(640, 360, QImage.Format.Format_RGB32), people=seen)
        pictures.append(picture.grab().toImage())
    assert pictures[0] != pictures[1] != pictures[2]

    def orange(picture):                                   # around the letters, which every font has elsewhere
        return sum(away(picture, x, y, look.WARN) < 30 for x in range(80, 121) for y in range(100, 134))
    assert orange(pictures[2]) > 40 and not orange(pictures[1])


def test_training_without_the_add_on_says_how_to_get_it(ready, monkeypatch):
    monkeypatch.setitem(sys.modules, "onball.train", None)
    ready.tabs.setCurrentWidget(ready.training)
    ready.start_training()
    wait(lambda: ready.work is None)
    assert ready.training.add_on.isVisible() and "training add-on" in ready.training.add_on.text()


def test_the_command_for_the_add_on_can_be_pasted():
    go, install = [line for line in train_view.GET_IT.splitlines() if "pushd" in line or "pip" in line]
    assert go == f'pushd "{Path(sys.executable).parent}"'
    program, rest = install.split(" ", 1)                  # no quotes and no pythonw: both fail in a Windows terminal
    assert (Path(sys.executable).parent / program).is_file() and "pythonw" not in program
    assert rest == "-m pip install torch timm onnx"


def test_only_confirmed_actions_count_for_the_training(ready):
    press(ready, "Return", "X")
    ready.tabs.setCurrentWidget(ready.training)
    assert "confirmed 1 action in 1 match" in ready.training.have.text()
    press(ready, "Z", modifier=CTRL)
    ready.tabs.setCurrentWidget(ready.check)
    press(ready, "Z", modifier=CTRL)
    press(ready, "Z", modifier=CTRL)
    press(ready, "X")
    ready.tabs.setCurrentWidget(ready.training)
    assert "confirmed 0 actions in 0 matches" in ready.training.have.text()
    assert not ready.training.train_button.isEnabled()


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


@pytest.fixture
def renamed(window, clip, tmp_path):
    """A match with one label whose file got another name. Returns (its id, the new path)."""
    old, new = tmp_path / "old.mp4", tmp_path / "renamed.mp4"
    shutil.copy(clip, old)
    open_match(window, old)
    window.project.save_label(None, window.video, new_event("shot", 3))
    video = window.video
    window._close_video()
    old.rename(new)
    return video, new


def test_a_renamed_match_gets_its_answers_back_after_it_was_opened_as_new(window, renamed):
    video, new = renamed
    open_match(window, new)
    other = window.video
    assert other != video and "another name" in window.banner.text()
    window._keep("A/name", "Reds")
    window._cache(other).parent.mkdir(parents=True)
    window._cache(other).touch()
    window._who_file(other).touch()
    window.open_known(video, find=lambda: str(new))
    wait(lambda: window.video == video)
    assert window.project.videos() == [{"id": video, "path": str(new)}] and len(confirmed(window)) == 1
    assert not window._cache(other).exists() and not window._who_file(other).exists()
    assert window.settings.value(f"video{other}/A/name") is None


def test_a_new_match_is_not_questioned_when_nothing_is_missing(window, clip, tmp_path):
    open_match(window, clip)
    window.project.save_label(None, window.video, new_event("shot", 3))
    open_match(window, shutil.copy(clip, tmp_path / "second.mp4"))
    assert not window.banner_box.isVisible()


def test_two_matches_with_answers_are_not_joined(window, renamed):
    video, new = renamed
    open_match(window, new)
    window.project.save_label(None, window.video, new_event("pass", 1))
    window.open_known(video, find=lambda: str(new))
    wait(lambda: "already uses" in window.banner.text())
    assert len(window.project.videos()) == 2 and window.video is None


def test_a_wrong_answer_to_where_a_match_is_can_be_corrected(window, renamed, clip, tmp_path):
    video, new = renamed
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video" * 100)
    answers = [str(bad), "", str(clip), "", str(new)]
    asked = []

    def find():
        asked.append(answers[len(asked)])
        return asked[-1]

    def stored():
        return Path(window.project.videos()[0]["path"]).name
    window.open_known(video, find)
    wait(lambda: "could not be opened" in window.banner.text())
    assert stored() == "old.mp4"
    window.open_known(video, find)
    window.open_known(video, find)                         # a video, but of another match
    wait(lambda: window.video == video)
    assert stored() == clip.name and "old.mp4" in window.banner.text()
    window.banner_action.click()                           # the wrong file. Asked again, but the user gives up
    assert len(asked) == 4 and window.video is None and stored() == "old.mp4"
    window.open_known(video, find)
    wait(lambda: window.video == video)
    assert stored() == "renamed.mp4" and len(confirmed(window)) == 1


def test_an_analysed_match_is_not_given_up_without_asking(window, renamed):
    video, new = renamed
    open_match(window, new)
    other = window.video
    window.project.add_events(other, [guess("pass", 1.0)])
    window.open_known(video, find=lambda: str(new))
    assert window.video == other and len(window.project.events(other)) == 1 and "guesses" in window.banner.text()
    window.banner_action.click()
    wait(lambda: window.video == video)
    assert len(window.project.videos()) == 1 and len(confirmed(window)) == 1


def test_a_file_is_not_joined_while_it_is_analysed(window, renamed, slow_engine):
    video, new = renamed
    open_match(window, new)
    other = window.video
    window.start_analysis()
    window.open_known(video, find=lambda: str(new))
    assert "analysis" in window.banner.text() and window.video == other
    window.stop_work()
    wait(lambda: window.work is None)
    assert len(window.project.videos()) == 2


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
    assert answer["players"] == 22                         # nobody plays in the clip, so this is tried apart


def test_self_test_without_models_fails_clearly(tmp_path):
    r = run("--self-test", "--models", tmp_path / "none")
    assert r.returncode == 1 and "none" in json.loads(r.stdout)["error"]


def test_app_does_not_load_torch():
    code = "import sys, onball.app.main_window; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


def test_a_training_that_cannot_be_compared_says_so_instead_of_giving_a_verdict(app):
    view = train_view.TrainView()
    note = "The old and the new version cannot be compared."
    view.show_result({}, {}, note)
    assert view.summary.text().endswith(note) and "about as good" not in view.summary.text()
    assert view.table.isHidden() and view.about.isHidden() and not view.use.isHidden() and not view.keep.isHidden()
    row = {"pass": dict(matched=3, truth=4, predicted=4)}
    view.show_result(row, row, "Left out, because the video was not found: a.mp4.")
    assert "3 of 4" in view.summary.text() and "a.mp4" in view.summary.text() and not view.table.isHidden()


# ---- when the match was played

def times(monkeypatch, *texts, ok=True):
    """The user writes these texts in the fields for the times of the match, from top to bottom. Returns what they showed before."""
    seen = []

    def answer(dialog):
        seen.append([f.text() for f in dialog.fields])
        for field, text in zip(dialog.fields, texts):
            field.setText(text)
        if ok:
            dialog.accept()
        seen.append(dialog.problem.text())
        return dialog.result()
    monkeypatch.setattr(stats_view.MatchTimes, "exec", answer)
    return seen


def test_only_the_match_counts_after_its_times_are_told(played, monkeypatch):
    seen = times(monkeypatch, "0:30", "2:30", "3:10", "5:40")
    before = cells(played.stats.players)
    assert before["A-1"][1] == "3" and not played.stats.times_button.isHidden()
    played.stats.times_button.click()
    wait(lambda: played.work is None)
    shown = cells(played.stats.players)
    assert seen[0] == [""] * 6 and shown["A-1"][1] == "2" and float(shown["A-1"][2]) < float(before["A-1"][2])
    assert played.squad.play == ((375, 1875), (2375, 4250))
    assert "0:30 to 2:30" in played.stats.counted.text() and "3:10 to 5:40" in played.stats.counted.text()
    assert Squad.load(played._squad_file(played.video), played.view.who).play == played.squad.play
    teams = {played.stats.teams.item(r, 0).text(): played.stats.teams.item(r, 1).text() for r in range(played.stats.teams.rowCount())}
    assert teams["players followed at a time"] == str(round(played.squad.teams()["A"]["seen"], 1))
    seen.clear()
    played.stats.times_button.click()                      # they are there to be corrected
    wait(lambda: played.work is None)
    assert seen[0] == ["0:30", "2:30", "3:10", "5:40", "", ""]
    played.undo()
    assert cells(played.stats.players) == before and played.squad.play == ()


def test_without_any_time_the_whole_film_counts_again(played, monkeypatch):
    before = cells(played.stats.players)
    played.set_match_times([(30, 150)])
    wait(lambda: played.work is None)
    times(monkeypatch, "", "", "", "")
    played.stats.times_button.click()
    wait(lambda: played.work is None)
    assert played.squad.play == () and cells(played.stats.players) == before


@pytest.mark.parametrize("texts, said", [
    (("abc", "2:00"), "not a minute"), (("0:30", ""), "both"), (("2:00", "1:00"), "later"), (("0:30", "3:00", "2:00", "5:00"), "later"),
    (("0:30", "2:00", "99", "120"), "longer")])
def test_times_of_the_match_that_cannot_be(played, monkeypatch, texts, said):
    seen = times(monkeypatch, *texts)
    played.stats.times_button.click()
    assert said in seen[1] and played.work is None and played.squad.play == ()


def test_a_long_film_without_match_times_says_what_that_means(played, monkeypatch):
    assert played.stats.counted.isHidden()                 # six minutes have no break
    monkeypatch.setattr("onball.app.stats_view.HALF_S", 300)
    played._refresh_tab()
    assert "break" in played.stats.counted.text() and not played.stats.counted.isHidden()
    played.set_match_times([(0, 360)])
    wait(lambda: played.work is None)
    assert "break" not in played.stats.counted.text()
    played.stats.view.setCurrentIndex(0)
    assert played.stats.counted.isHidden() and played.stats.times_button.isHidden()


def test_match_times_that_were_not_stored_are_not_shown(played, monkeypatch):
    def full(*_):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(Squad, "save", full)
    before = cells(played.stats.players)
    played.set_match_times([(30, 150)])
    wait(lambda: played.work is None)
    assert "NOT saved" in played.banner.text() and cells(played.stats.players) == before and not played.undos


def test_a_match_without_players_has_no_times_to_tell(ready):
    ready.tabs.setCurrentWidget(ready.stats)
    ready.stats.view.setCurrentIndex(1)
    assert not ready.stats.times_button.isEnabled()


def test_match_times_told_too_late_change_nothing(played):
    """An analysis that did not see the pitch was stored while the user wrote them."""
    played.squad = None
    played.set_match_times([(30, 150)])
    assert played.work is None and played.banner.isVisible()
