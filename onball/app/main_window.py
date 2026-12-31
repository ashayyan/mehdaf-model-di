"""The main window: open a match, find its moments, check them, count, train."""
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

from PySide6.QtCore import QEvent, QSettings, QStandardPaths, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QApplication, QColorDialog, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QMainWindow, QMenu, QProgressBar, QPushButton, QTableWidgetItem,
                               QTabWidget, QToolButton, QVBoxLayout, QWidget)

from onball import runtime
from onball.export import clock
from onball.project import SAME_S, Project, confidence
from onball.schema import FPS, new_event
from onball.shown import Shown
from onball.squad import Squad

from . import look
from .label_panel import LabelPanel
from .pitch_map import PitchMap
from .stats_view import StatsView, table
from .strip import MomentView
from .train_view import TrainView
from .workers import PROJECT, Analyse, Pictures, Played, Train, WentOff, missing_models, models_folder

VIDEOS = "Videos (*.mp4 *.mkv *.mov *.avi *.ts *.m2ts *.mts *.webm *.flv *.wmv *.m4v *.mpg);;All files (*)"
# What the list shows: text, status of the events, least sure first.
LISTS = (("To check, least sure first", "candidate", True), ("To check, in match order", "candidate", False),
         ("Checked by you", "confirmed", False), ("No action", "rejected", False))


def data_folder():
    """Where labels, settings and trained models are kept."""
    return Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))


class MainWindow(QMainWindow):
    def __init__(self, folder=None, models=None):
        super().__init__()
        self.folder = Path(folder or data_folder())
        self.project = Project(self.folder / PROJECT)
        self.settings = QSettings(str(self.folder / "settings.ini"), QSettings.Format.IniFormat)
        self.original_models = Path(models or models_folder())
        chosen = None if models else self.settings.value("models")
        self.models = Path(chosen) if chosen and not missing_models(chosen) else self.original_models
        self.video = self.path = self.pictures = self.work = self.current = self.moved = None
        self.squad = None                        # the players of the open match by name
        self.undos = []                          # (video, event to show again, how many changes it was, the players before or None)
        self.names = {"A": "Team A", "B": "Team B"}
        self.colours = {"A": None, "B": None}
        self.setWindowTitle("OnBall")
        self.setMinimumSize(1200, 640)
        self.resize(1366, 768)
        look.dress(QApplication.instance())
        self._build()
        self.keys = {
            Qt.Key.Key_Return: lambda: self.save(False), Qt.Key.Key_Enter: lambda: self.save(False),
            Qt.Key.Key_X: self.reject, Qt.Key.Key_Insert: self.add_missed, Qt.Key.Key_Escape: self._leave_draft,
            Qt.Key.Key_Space: self.view.toggle_play, Qt.Key.Key_Plus: self.view.toggle_span,
            Qt.Key.Key_Equal: self.view.toggle_span, Qt.Key.Key_Home: self.view.back,
            Qt.Key.Key_W: self._name_player, Qt.Key.Key_E: self.view.who_button.click}
        self.walking = {Qt.Key.Key_Left: lambda: self.view.step(-1), Qt.Key.Key_Right: lambda: self.view.step(1),
                        Qt.Key.Key_Up: lambda: self._walk(-1), Qt.Key.Key_Down: lambda: self._walk(1)}
        self.winId()                             # creates the window that receives the keys
        self.windowHandle().installEventFilter(self)
        self._show_match()
        last = self.settings.value("last_video", type=int)
        if any(v["id"] == last and os.path.isfile(v["path"]) for v in self.project.videos()):
            self.open_known(last)

    # Building

    def _build(self):
        self.open_button = QToolButton()
        self.open_button.setText("Open match…")
        self.open_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.open_button.clicked.connect(self._ask_video)
        self.recent = QMenu(self)
        self.recent.aboutToShow.connect(self._fill_recent)
        self.open_button.setMenu(self.recent)
        self.match_name = QLabel()
        self.analyse_button = look.mark(QPushButton("Analyse"), main=True)
        self.analyse_button.clicked.connect(self.start_analysis)
        self.device = QComboBox()
        self.device.addItems(["Auto (fastest)", "Graphics card (GPU)", "Processor (CPU)"])
        self.device.setToolTip("What does the work. Auto tries them once and takes the fastest that is right.")
        if runtime.available() == ["cpu"]:
            self.device.model().item(1).setEnabled(False)
            self.device.setItemText(1, "Graphics card (none found)")
        chosen = self.settings.value("device", 0, type=int)
        self.device.setCurrentIndex(chosen if self.device.model().item(chosen).isEnabled() else 0)
        self.device.currentIndexChanged.connect(lambda i: self.settings.setValue("device", i))
        bar = QHBoxLayout()
        bar.setContentsMargins(10, 8, 10, 4)
        bar.setSpacing(8)
        for widget in (self.open_button, self.analyse_button, QLabel("Work on"), self.device):
            bar.addWidget(widget)
        bar.addSpacing(10)
        bar.addWidget(self.match_name, 1)
        self.team_edits, self.swatches = {}, {}
        for team in "AB":
            swatch, edit = QPushButton(), QLineEdit()
            swatch.setToolTip("Shirt colour. Click to change it.")
            swatch.setFixedWidth(34)
            swatch.setStyleSheet("padding: 2px;")
            swatch.clicked.connect(lambda _=False, t=team: self._ask_colour(t))
            edit.setPlaceholderText(f"Name of team {team}")
            edit.setFixedWidth(140)
            edit.editingFinished.connect(lambda t=team: self._team_named(t))
            self.swatches[team], self.team_edits[team] = swatch, edit
            bar.addWidget(swatch)
            bar.addWidget(edit)

        self.banner_box = QFrame()
        self.banner_box.setObjectName("banner")
        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.banner_action = QPushButton()
        self.banner_action.clicked.connect(self._banner_clicked)
        close = QPushButton("Close")
        close.clicked.connect(self.banner_box.hide)
        row = QHBoxLayout(self.banner_box)
        row.setContentsMargins(10, 6, 6, 6)
        row.addWidget(self.banner, 1)
        row.addWidget(self.banner_action)
        row.addWidget(close)
        self.banner_box.hide()
        hold = QHBoxLayout()
        hold.setContentsMargins(10, 0, 10, 0)
        hold.addWidget(self.banner_box)

        self.which = QComboBox()
        self.which.addItems([text for text, _, _ in LISTS])
        self.which.currentIndexChanged.connect(lambda _: self.reload())
        self.moments = table(3)
        self.moments.setHorizontalHeaderLabels(["Time", "Action", ""])
        self.moments.setSelectionMode(self.moments.SelectionMode.SingleSelection)
        header = self.moments.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.resizeSection(0, 58)
        header.resizeSection(2, 24)
        self.moments.itemSelectionChanged.connect(self._picked)
        self.empty = look.mark(QLabel(), soft=True)
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignTop)
        left = QVBoxLayout()
        left.setSpacing(6)
        left.addWidget(self.which)
        left.addWidget(self.empty)
        left.addWidget(self.moments, 1)
        self.legend = look.mark(QLabel(f"?  the app is less than {look.UNSURE:.0%} sure"), warn=True)
        left.addWidget(self.legend)
        self.map = PitchMap()
        self.map.picked.connect(self._find)
        left.addWidget(self.map)
        side = QWidget()
        side.setLayout(left)
        side.setFixedWidth(226)
        left.setContentsMargins(0, 0, 0, 0)

        self.view, self.panel = MomentView(), LabelPanel()
        self.view.add.connect(self.add_missed)
        self.view.ball_marked.connect(self.mark_ball)
        self.view.wanted = self.settings.value("who_is_who", True, type=bool)
        self.view.who_wanted.connect(lambda on: self.settings.setValue("who_is_who", on))
        self.view.seen.connect(self.map.show_people)
        self.panel.save.connect(self.save)
        self.panel.reject.connect(self.reject)
        self.panel.undo.connect(self.undo)
        self.check = QWidget()
        page = QHBoxLayout(self.check)
        page.setContentsMargins(10, 8, 10, 4)
        page.setSpacing(10)
        page.addWidget(side)
        page.addWidget(self.view, 1)
        page.addWidget(self.panel)

        self.stats, self.training = StatsView(), TrainView()
        self.stats.rename.connect(self.rename_players)
        self.stats.problem.connect(self.tell)
        self.stats.went_off.connect(self.player_went_off)
        self.stats.find.connect(self.show_player)
        self.stats.match_times.connect(self.set_match_times)
        self.training.start.connect(lambda: self.start_training())
        self.training.start_full.connect(lambda: self.start_training(full=True))
        self.training.use_new.connect(lambda: self._use_models(self.trained))
        self.training.use_original.connect(lambda: self._use_models(self.original_models))
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for tab, text in ((self.check, "Check moments"), (self.stats, "Counts"), (self.training, "Training")):
            self.tabs.addTab(tab, text)
        self.tabs.currentChanged.connect(lambda _: self._refresh_tab())

        self.doing, self.checked = QLabel(), look.mark(QLabel(), soft=True)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(260)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_work)
        foot = QHBoxLayout()
        foot.setContentsMargins(10, 2, 10, 8)
        foot.addWidget(self.progress)
        foot.addWidget(self.doing, 1)
        foot.addWidget(self.stop_button)
        foot.addWidget(self.checked)

        for button in (self.open_button, self.analyse_button, self.device, self.which, self.moments, self.stop_button,
                       *self.swatches.values()):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)        # keys always belong to the questions
        for edit in self.team_edits.values():
            edit.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            edit.returnPressed.connect(edit.clearFocus)
        whole = QWidget()
        column = QVBoxLayout(whole)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        column.addLayout(bar)
        column.addLayout(hold)
        column.addWidget(self.tabs, 1)
        column.addLayout(foot)
        self.setCentralWidget(whole)
        self._working(None)

    # Messages and keys

    def tell(self, text, button=None, action=None):
        """Show a message above the page until it is closed or replaced."""
        self.banner.setText(text)
        self.banner_action.setVisible(button is not None)
        self.banner_action.setText(button or "")
        self.after_banner = action
        self.banner_box.show()

    def _banner_clicked(self):
        self.banner_box.hide()
        self.after_banner()

    def eventFilter(self, _, event):
        typing = QApplication.focusWidget()
        if not isinstance(typing, QLineEdit):
            typing = None
        if typing and event.type() == QEvent.Type.MouseButtonPress and \
                not typing.rect().contains(typing.mapFromGlobal(event.globalPosition().toPoint())):
            typing.clearFocus()                  # a click elsewhere: the next keys are answers again
        if event.type() != QEvent.Type.KeyPress or self.tabs.currentWidget() is self.training or QApplication.activeModalWidget():
            return False
        key, plain = event.key(), not event.modifiers() & ~(Qt.KeyboardModifier.ShiftModifier |
                                                            Qt.KeyboardModifier.KeypadModifier)
        if sys.platform == "win32" and 0x30 <= event.nativeVirtualKey() <= 0x5A:
            key = event.nativeVirtualKey()       # the same key on an Arabic, Greek or French keyboard
        if typing and not (typing is self.panel.player and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter)):
            if key != Qt.Key.Key_Escape:
                return False
            typing.clearFocus()
            return True
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier and key == Qt.Key.Key_Z:
            self.undo()
        elif not plain or self.tabs.currentWidget() is not self.check:
            return False
        elif key in self.walking:
            self.walking[key]()
        elif event.isAutoRepeat():
            pass                                 # a key held down must not answer the next moment too
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.save(True)
        elif key in self.keys:
            self.keys[key]()
        elif not (0x30 <= key <= 0x5A and self.panel.press(chr(key))):
            return False
        return True

    # Opening a match

    def _ask_video(self):
        start = str(Path(self.path).parent) if self.path else ""
        path, _ = QFileDialog.getOpenFileName(self, "Open a match", start, VIDEOS)
        if path:
            self.open_video(path)

    def _fill_recent(self):
        self.recent.clear()
        for v in reversed(self.project.videos()[-15:]):
            self.recent.addAction(Path(v["path"]).name, lambda i=v["id"]: self.open_known(i))

    def open_known(self, video, find=None):
        """Open a match of this project. If its file has moved, ask where it is now (find() -> path or "")."""
        path = Path(next(v["path"] for v in self.project.videos() if v["id"] == video))
        if not os.path.isfile(path):             # unlike Path.is_file, never fails on a network drive
            found = find() if find else QFileDialog.getOpenFileName(self, f"{path.name} has moved. Where is it now?",
                                                                    str(path.parent), VIDEOS)[0]
            if not found:
                return
            found = Path(found).absolute()
            if isinstance(self.work, Analyse) and found == self.work.path:
                self.tell("Wait until the analysis of this file is done, or stop it.")
                return

            def go_on():
                self.open_video(found, (video, path, find))
            other = next((v["id"] for v in self.project.videos() if Path(v["path"]) == found), None)
            if other and self.project.events(other) and not self.project.has_answers(other):
                self.tell(f"{found.name} was already analysed as a match of its own. If it is the same match as "
                          f"{path.name}, the guesses of that analysis are removed and your answers stay.",
                          "It is the same match", go_on)
            else:
                go_on()
        else:
            self.open_video(path)

    def open_video(self, path, moved=None):
        """moved: (match, its old path, find), when this is the new place of a match."""
        path = Path(path).absolute()
        if not os.path.isfile(path):
            self.tell(f"There is no such file: {path}")
            return
        if self._unsaved(lambda: self.open_video(path, moved)):
            return
        self.banner_box.hide()
        self._close_video()
        self.moved = moved
        self.pictures = Pictures(path, self.models)
        self.pictures.opened.connect(self._opened)
        self.pictures.refused.connect(self._refused)
        self.pictures.failed.connect(self.tell)
        self.view.picture.say(f"Opening {path.name}")
        self.pictures.start()

    def _opened(self, pictures):
        """The file is a readable video: it becomes a match of this project."""
        if pictures is not self.pictures:        # one that was replaced meanwhile
            return
        known = self.project.videos()
        if self.moved:                           # only now, because the user can pick a file that is no video
            try:
                self._join(self.moved[0], pictures.path)
            except ValueError as e:
                self._refused(pictures, str(e))
                return
        self.path, self.video = pictures.path, self.project.add_video(pictures.path)
        self.settings.setValue("last_video", self.video)
        self.view.set_pictures(pictures)
        self._show_match()
        if self.moved:
            video, old, find = self.moved

            def wrong():
                self.panel.touched = False
                self._close_video()
                self.project.set_video_path(video, old)
                self.open_known(video, find)
            self.tell(f"Your answers for {old.name} are now shown with {self.path}.", "This is the wrong file", wrong)
        elif all(v["id"] != self.video for v in known) and \
                any(self.project.has_answers(v["id"]) and not os.path.isfile(v["path"]) for v in known):
            self.tell("This is a new match. If you checked it before under another name or in another folder, choose "
                      "its old name in the menu beside Open match, and then this file.")

    def _join(self, video, path):
        """This is the new place of the match. If the file was opened as a new match before, that one goes away."""
        gone = self.project.set_video_path(video, path)
        if gone is not None:
            self.settings.remove(f"video{gone}")
            for file in (self._cache(gone), self._who_file(gone), self._squad_file(gone)):
                try:
                    file.unlink(missing_ok=True)
                except OSError:                  # in use; nothing will read it again
                    pass

    def _refused(self, pictures, why):
        if pictures is self.pictures:
            self._close_video()
            self.tell(why)

    def _close_video(self):
        if self.pictures:
            self.pictures.stop()
        self.pictures = self.path = self.video = None
        self.undos.clear()
        self.view.set_pictures(None)
        self._show_match()

    def _show_match(self):
        """Everything that depends on which match is open."""
        self.match_name.setText(self.path.name if self.path else "")
        self.match_name.setToolTip(str(self.path or ""))
        for team in "AB":
            self.team_edits[team].setText(self._kept(f"{team}/name") or "")
            self.colours[team] = self._kept(f"{team}/chosen") or self._kept(f"{team}/colour")
            self.team_edits[team].setEnabled(self.video is not None)
            self.swatches[team].setEnabled(self.video is not None)
        self._teams_changed()
        self.view.set_marks(self.project.ball_marks(self.video) if self.video is not None else [])
        self._show_who()
        self._working(self.work)
        if self.video is None:
            self.view.picture.say("Open a match video to begin.")
        self.reload()

    def _show_who(self):
        """Who is who in the match that is open, or why that is not known."""
        busy = isinstance(self.work, Analyse) and self.work.video == self.video
        why = "" if self.video is None else \
            "After the analysis you see here who is who." if busy or not self._kept("reached_s") else \
            "The version that analysed this match cannot tell who is who." if self._kept("who") == "cannot" else \
            "Press Analyse again to see who is who."
        who = None if self.video is None else Shown.load(self._who_file(self.video))
        self.squad = who and Squad.load(self._squad_file(self.video), who)
        self.view.set_who(who, why, self.squad)
        self._refresh_tab()

    def _kept(self, name):
        return self.settings.value(f"video{self.video}/{name}")

    def _keep(self, name, value, video=None):
        self.settings.setValue(f"video{video or self.video}/{name}", value)

    # Teams

    def _team_named(self, team):
        name = self.team_edits[team].text().strip()
        if name != (self._kept(f"{team}/name") or ""):
            self._keep(f"{team}/name", name)
            self._teams_changed()
            self.reload_list_texts()

    def _ask_colour(self, team):
        now = QColor(self.colours[team] or look.LINE)
        colour = QColorDialog.getColor(now, self, f"Shirt colour of {self.names[team]}")
        if colour.isValid():
            self._keep(f"{team}/chosen", colour.name())
            self.colours[team] = colour.name()
            self._teams_changed()
            self.reload_list_texts()

    def _teams_changed(self):
        self.names = {t: self.team_edits[t].text().strip() or f"Team {t}" for t in "AB"}
        if self.names["A"] == self.names["B"]:
            self.names = {t: f"{name} ({t})" for t, name in self.names.items()}
        for team, button in self.swatches.items():
            button.setIcon(look.swatch(self.colours[team], team))
        self.panel.set_teams(self.names, self.colours)
        self.view.picture.colours = self.colours
        self.view.picture.update()
        self._refresh_tab()

    # The list of moments

    def reload(self, show=None, quiet=False):
        """Read the list again. Shows the event with the id `show`, else the one on screen, else the first.

        quiet: leave the questions alone, because the user is answering them.
        """
        _, status, unsure_first = LISTS[self.which.currentIndex()]
        events = [] if self.video is None else self.project.queue(self.video) if unsure_first else \
            self.project.events(self.video, status)
        show = show or (self.current and self.current["id"])
        self.moments.blockSignals(True)
        self.moments.setRowCount(0)
        self.moments.setRowCount(len(events))
        self.listed = events
        for row, event in enumerate(events):
            self._fill_row(row, event)
        row = next((row for row, e in enumerate(events) if e["id"] == show), None)
        if quiet and row is not None:
            self.moments.selectRow(row)
        self.moments.blockSignals(False)
        if not quiet:
            self._select(row or 0)
        self._show_empty()
        self._overview()

    def reload_list_texts(self):
        for row, event in enumerate(self.listed):
            self._fill_row(row, event)
        self._overview()

    def _fill_row(self, row, event):
        sure = confidence(event) if event["status"] == "candidate" else None
        unsure = event["status"] == "candidate" and (sure is None or sure < look.UNSURE)
        action = QTableWidgetItem(look.ACTIONS[event["type"]])
        team = event["team"]
        action.setIcon(look.swatch(self.colours[team], team) if team else look.no_swatch())
        sign = QTableWidgetItem("?" if unsure else "")
        sign.setForeground(QColor(look.WARN))
        sign.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        tip = ", ".join(filter(None, (look.ACTIONS[event["type"]], look.percent(sure), self.names.get(event["team"]), event["role"],
                                      event["player"] and f"player {event['player']}")))
        for column, item in enumerate((QTableWidgetItem(clock(event["time_s"])), action, sign)):
            item.setToolTip(tip)
            self.moments.setItem(row, column, item)

    def _find(self, event_id):
        """Show an event that was clicked on the map, in another list if it is not in this one."""
        if self.panel.moment and self.panel.moment["id"] == event_id:
            return                                     # it is open already: keep what was answered
        row = next((row for row, e in enumerate(self.listed) if e["id"] == event_id), None)
        if row is not None:
            self._select(row)
            return
        status = next((e["status"] for e in self.project.events(self.video) if e["id"] == event_id), None)
        if status:
            self.which.blockSignals(True)
            self.which.setCurrentIndex(next(i for i, (_, s, _) in enumerate(LISTS) if s == status))
            self.which.blockSignals(False)
            self.reload(event_id)

    def _select(self, row):
        """Show the event in this row, or that there is none."""
        self.moments.blockSignals(True)
        self.moments.clearSelection()
        if 0 <= row < len(self.listed):
            self.moments.selectRow(row)
        self.moments.blockSignals(False)
        self._picked()

    def _tell_unsaved(self):
        """The questions are about to show something else. Say so if answers get lost by that, and keep them."""
        if not self.panel.touched:
            return
        moment, draft, *answers = self.panel.unsaved()

        def back():
            row = next((row for row, e in enumerate(self.listed) if e["id"] == moment["id"]), None)
            self.tabs.setCurrentWidget(self.check)
            if row is not None:
                self._select(row)
            else:
                self._tell_unsaved()
                self.view.show_moment(moment)
                self.current = self.current if draft else moment
            self.panel.restore(moment if row is None else self.listed[row], draft, *answers)
        self.tell(f"Your answers for the moment at {clock(moment['time_s'])} were not saved. Press Enter to save "
                  f"before you move on.", "Bring them back", back)

    def _unsaved(self, go_on):
        """True if there are answers that are not saved. Asks what to do; without them, go_on() comes next."""
        if not self.panel.touched:
            return False

        def drop():
            self.panel.touched = False
            go_on()
        self.tabs.setCurrentWidget(self.check)
        self.tell(f"Your answers for the moment at {clock(self.panel.moment['time_s'])} are not saved yet. Press Enter "
                  f"to save them.", "Go on without them", drop)
        return True

    def _picked(self):
        self._tell_unsaved()
        rows = self.moments.selectionModel().selectedRows()
        row = rows[0].row() if rows else None
        after = self.listed[row + 1] if row is not None and row + 1 < len(self.listed) else None
        self.show_event(self.listed[row] if row is not None else None, after)
        self._show_empty()

    def _show_empty(self):
        self.empty.setText("" if self.listed else self._why_empty())
        self.empty.setVisible(not self.listed)
        self.moments.setVisible(bool(self.listed))
        self.legend.setVisible(bool(self.listed) and self.which.currentIndex() < 2)

    def _why_empty(self):
        if self.video is None:
            return "The moments of a match appear here."
        if self.which.currentIndex() >= 2:
            return "None yet."
        if self.project.events(self.video):
            return "All moments are checked.\n\nLook at the Counts, or add missed actions with the Insert key."
        return "No moments yet.\n\nPress Analyse to find them. You can also look through the match yourself and add " \
               "actions with the Insert key."

    def _walk(self, by):
        rows = self.moments.selectionModel().selectedRows()
        if rows and 0 <= rows[0].row() + by < len(self.listed):
            self._select(rows[0].row() + by)

    def show_event(self, event, after=None):
        self.current = event
        self.panel.show_event(event)
        self.map.select(event)
        self.view.picture.colour = (event and self.colours.get(event["team"])) or look.ACCENT
        self.view.show_moment(event, after)

    def _overview(self):
        """The map, and how much is done."""
        events = self.project.events(self.video) if self.video else []
        listed = {e["id"] for e in self.listed}
        size = self._kept("pitch")
        self.map.show_events([e for e in events if e["status"] != "rejected" or e["id"] in listed], self.colours,
                             json.loads(size) if size else None)
        done = sum(e["status"] != "candidate" for e in events)
        self.checked.setText(f"{done} of {len(events)} moments checked" if events else "")

    # Answers

    def _change(self, change):
        """Make a change to the project. False, with a message, if it could not be stored."""
        try:
            change()
        except (sqlite3.Error, OSError) as e:
            self.tell(f"This was NOT saved: {e}. Check that the disk is not full, then try again.")
            return False
        return True

    def save(self, complete):
        """Store the answers. complete: the user saw that nothing else happens in the seconds shown."""
        event = self.panel.moment
        if event is None:
            return
        if self.panel.answers["type"] is None:
            self.tell("Choose first what happened.")
            return
        done, others = [], []                    # ids of the changed events; guesses that the user ruled out by this

        def change():                            # the label last: a second try must not store it twice
            if complete:
                start = self.view.clip.first / FPS
                end = start + self.view.span
                self.project.set_reviewed(self.video, start, end)
                done.append(event["id"])
                for e in self.project.events(self.video, "candidate"):
                    if e["id"] != event["id"] and start + SAME_S < e["time_s"] < end - SAME_S:
                        self.project.reject(e["id"])
                        others.append(e["id"])
                        done.append(event["id"])
            done.append(self.project.save_label(event["id"], self.video, self.panel.result()))
        added = self.panel.draft
        fine = self._change(change)
        if done:
            self.undos.append((self.video, done[-1], len(done), None))
        if not fine:
            self.reload(quiet=True)
        elif added:
            self._leave_draft()
        else:
            self._go_on(event["id"], "confirmed", others)

    def reject(self):
        if self.panel.draft:
            self._leave_draft()
            return
        event, done = self.current, []
        if event is None:
            return

        def change():
            if all(e["id"] != event["id"] for e in self.project.events(self.video)):
                self.project.save_label(event["id"], self.video, event)      # a new analysis has just removed it
                done.append(1)
            self.project.reject(event["id"])
            done.append(1)
        fine = self._change(change)
        if done:
            self.undos.append((self.video, event["id"], len(done), None))
        if fine:
            self._go_on(event["id"], "rejected")

    def _go_on(self, event_id, status, others=()):
        """After an answer: on to the next moment. The event leaves the list if it no longer belongs there.

        others: guesses near it that became "no action" by the same answer.
        """
        self.panel.touched = False
        self.banner_box.hide()
        shown = LISTS[self.which.currentIndex()][1]
        row = next((r for r, e in enumerate(self.listed) if e["id"] == event_id), None)
        if row is None:                          # a new analysis has replaced the list meanwhile
            self.reload()
        elif shown == status or others and shown == "rejected":
            self.reload(self.listed[min(row + 1, len(self.listed) - 1)]["id"])
        else:
            self.moments.blockSignals(True)
            for r in reversed(range(len(self.listed))):
                if self.listed[r]["id"] in (event_id, *others):
                    del self.listed[r]
                    self.moments.removeRow(r)
                    row -= r < row
            self.moments.blockSignals(False)
            self._select(min(row, len(self.listed) - 1))
            self._overview()

    def mark_ball(self, time_s, spot):
        """Where the user saw the ball; None takes the mark away."""
        if self.video is None:
            return
        try:
            if spot is None:
                self.project.unmark_ball(self.video, time_s)
            else:
                self.project.mark_ball(self.video, time_s, *spot)
        except (sqlite3.Error, OSError) as e:
            self.tell(f"The mark could NOT be saved: {e}")
        self.view.set_marks(self.project.ball_marks(self.video))

    def add_missed(self):
        """Start a new action at the time on screen."""
        if self.view.clip:
            self.view.pause()
            self._tell_unsaved()
            self.panel.show_event(new_event("pass", self.view.time_s) | {"type": None}, draft=True)

    def _leave_draft(self):
        if self.panel.draft:
            self.panel.touched = False
            self.banner_box.hide()
            self.reload()

    def _name_player(self):
        if self.panel.moment:
            self.panel.player.setFocus()
            self.panel.player.selectAll()

    def undo(self):
        counts = self.tabs.currentWidget() is self.stats          # the questions are not on screen, so they stay as they are
        if self.panel.draft and not counts:
            self._leave_draft()
            return
        if not self.undos:
            self.tell("There is nothing to undo.")
            return
        if self.undos[-1][1] is None and self._late():
            return
        video, event_id, count, squad = self.undos.pop()
        done = []

        def change():
            if squad:
                self._keep_squad(squad)
            for _ in range(count):
                done.append(self.project.undo())
        fine = self._change(change)
        if not fine:
            self.undos.append((video, event_id, count - len(done), squad))
        else:
            self.banner_box.hide()
            if counts and (self.panel.draft or self.panel.touched):
                self._reload_around()
            else:
                self.panel.touched = False
                self.reload(event_id)
            self._refresh_tab()

    def _reload_around(self):
        """Read the list again, but leave answers that are not saved yet; only the player's name in them may be another one."""
        answering = self.panel.draft or self.panel.touched
        self.reload(quiet=answering)
        now = next((e for e in self.listed if self.panel.moment and e["id"] == self.panel.moment.get("id")), None)
        if answering and now and not self.panel.draft:
            self.panel.player_is_now(now["player"])

    def rename_players(self, players, name):
        """Give all these (team, player) the same name in this match."""
        same = [e["id"] for e in self.project.events(self.video)
                if (e["team"], e["player"]) in players and e["status"] != "rejected"]
        if self._late():
            return
        if not self._rename(self.squad and self.squad.named(players, name), {i: name for i in same}):
            return
        for team in {team for team, _ in players} if self.squad else ():
            if self.squad.twice(team, name):
                self.tell(f"Two players of {self.names[team]} who play at the same time are both called {name} now. "
                          f"Press Ctrl+Z if this was a mistake.")

    def _rename(self, squad, given):
        """Store a new Squad, and names for actions: {event id: name}. One undo takes back both. False if not all could be stored."""
        before, done = self.squad, []
        self.banner_box.hide()

        def change():
            if squad:
                self._keep_squad(squad)
            for i, name in given.items():
                done.append(self.project.set_player(i, name))
        fine = self._change(change)
        if done or self.squad is not before:     # some may be stored even if the disk filled up on the way
            self.undos.append((self.video, None, len(done), before if self.squad is not before else None))
            self._reload_around()
            self._refresh_tab()
        return fine

    def _keep_squad(self, squad):
        squad.save(self._squad_file(self.video))
        self.squad = self.view.squad = squad

    def _late(self):
        """True, with a message, while a new analysis is being stored, or it is worked out what the players ran: that
        has already read what the user said."""
        late = isinstance(self.work, Analyse) and self.work.video == self.video and self.work.storing
        off = isinstance(self.work, (WentOff, Played)) and self.work.squad is self.squad
        if late or off:
            self.tell("The analysis has just finished and is being stored. Try this again in a moment." if late else
                      "The app is still working out what the players ran. Try this again in a moment.")
        return late or off

    def player_went_off(self, team, player, second):
        """This player went off then. From there on it is another one, with a name of his own."""
        if self.work:
            self.tell("Wait until the work below is done, or stop it.")
            return
        work = WentOff(self.squad, self.view.who, team, player, second * FPS)
        work.ready.connect(lambda squad, new: self._went_off(squad, team, player, second, new))
        self._start(work, "Working out what the two players ran")

    def _went_off(self, squad, team, player, second, new):
        if not self.work or self.work.stopping:
            return
        if self.work.squad is not self.squad:
            self.tell(f"Another match was opened, so it was not stored that {player} went off. Please say it again there.")
            return
        end = max(m["there"][1] for m in squad.men.values() if (m["team"], m["label"]) == (team, new)) / FPS
        fine = self._rename(squad, {e["id"]: new for e in self.project.events(self.video) if (e["team"], e["player"]) == (team, player)
                             and second <= e["time_s"] < end and e["status"] != "rejected"})
        if fine:
            seen = any((row["team"], row["label"]) == (team, new) for row in squad.rows())
            self.tell(f"At {clock(second)[:-2]} {player} went off. " + (
                f"Who came in is called {new} until you give another name." if seen else "Nobody was seen in that place after it."))

    def set_match_times(self, spans):
        """Only these times of the video, [(from, to)] in seconds, are the match. Without any all of it is."""
        if self.work:
            self.tell("Wait until the work below is done, or stop it.")
            return
        if not self.squad:
            self.tell("The players of this match are not known any more, so the match times were not stored.")
            return
        play = tuple((round(a * FPS), round(b * FPS)) for a, b in spans)
        if play == self.squad.play:
            return
        work = Played(self.squad, self.view.who, play)
        work.ready.connect(self._played)
        self._start(work, "Working out what the players ran in the match")

    def _played(self, squad):
        if not self.work or self.work.stopping:
            return
        if self.work.squad is not self.squad:
            self.tell("Another match was opened, so the match times were not stored. Please say them again there.")
            return
        self._rename(squad, {})

    def show_player(self, team, player):
        """Show this player at a moment with a good view."""
        number = self.squad and self.squad.best_view(self.view.who, team, player)
        if number is not None and not self._unsaved(lambda: self.show_player(team, player)):
            self.tabs.setCurrentWidget(self.check)
            self.view.show_player(team, player, number)

    # The other tabs

    def _refresh_tab(self):
        if self.tabs.currentWidget() is self.stats:
            events = [e for e in self.project.events(self.video) if e["status"] != "rejected"] if self.video else []
            running = self.squad and self.squad.teams() or json.loads(self._kept("running") or "{}")
            why = self.view.why if self.view.who is None else \
                "The pitch was not recognised in this video, so it is not known what the single players ran." if self.squad else \
                "What the single players ran is not known yet for this match. Press Analyse again to see it."
            self.stats.show_events(events, self.names, self.path.parent if self.path else Path.home(), running,
                                   self.squad.rows() if self.squad else [], why, self.view.time_s if self.view.clip else 0.0,
                                   [(a / FPS, b / FPS) for a, b in self.squad.play] if self.squad else [],
                                   len(self.view.who) / FPS if self.view.who else 0.0)
        elif self.tabs.currentWidget() is self.training:
            videos = [v["id"] for v in self.project.videos()]
            answers = [len(self.project.events(v, "confirmed")) for v in videos]
            quiet = sum(end - start for v in videos for start, end in self.project.reviewed(v))
            self.training.show_state(sum(answers), sum(n > 0 for n in answers), quiet,
                                     self.models == self.original_models,
                                     sum(len(self.project.ball_marks(v)) for v in videos))

    def _use_models(self, folder):
        self.models = Path(folder)
        if self.models == self.original_models:
            self.settings.remove("models")       # an update of the app brings a newer one, in another place
        else:
            self.settings.setValue("models", str(folder))
        self.training.clear()
        self._refresh_tab()
        self.tell("This version is used from now on. Analyse a match again to get its guesses. Your answers stay.")

    # Long work

    def _cache(self, video):
        return self.folder / "cache" / f"{video}.npz"

    def _who_file(self, video):
        """Where who is who of a match is kept: see onball.shown."""
        return self._cache(video).with_suffix(".who.npz")

    def _squad_file(self, video):
        """Where the players of a match are kept: see onball.squad."""
        return self._cache(video).with_suffix(".who.json")

    def _device(self):
        """The device to use, and the note under which an automatic choice is remembered.

        The automatic choice is one device per network: {"locator", "encoder", "temporal"} -> device.
        """
        choice, known = self.device.currentIndex(), runtime.available()
        if choice == 2 or known == ["cpu"] and choice == 1:
            return "cpu", None
        if choice == 1:
            return next(d for d in known if d != "cpu"), None
        # Other networks have to be tried again. Their time stamp also changes when an update replaces them.
        note = f"fastest/{'-'.join(known)}/{os.path.getmtime(self.models / 'meta.json'):.0f}"
        chosen = self.settings.value(note)
        return json.loads(chosen) if chosen else "auto", note

    def start_analysis(self):
        missing = missing_models(self.models)
        if missing:
            self.tell(f"The app cannot find moments by itself: its models are missing. It looked for "
                      f"{', '.join(missing)} in {self.models}. You can still add actions yourself with the Insert key.")
            return
        if self.work or self.video is None:
            return
        device, note = self._device()
        work = Analyse(self.project, self.video, self.path, self.models, device, note, self._cache(self.video),
                       self._who_file(self.video), float(self._kept("reached_s") or 0))
        work.ready.connect(self._analysed)
        self._start(work, "Preparing the analysis")

    def _analysed(self, result, stored, colours):
        if not self.work:                        # the window was closed meanwhile
            return
        video = self.work.video
        if self.work.note:
            self.settings.setValue(self.work.note, json.dumps(result.devices))
        reached = f"The analysis {'was stopped at' if self.work.stopping else 'only got to'} {clock(result.done_s)}"
        if stored:
            self._keep("reached_s", result.done_s, video)
            if result.pitch:
                self._keep("pitch", json.dumps(result.pitch), video)
            self._keep("running", json.dumps(result.running), video)
            self._forget_names(video)
            self._keep("who", "cannot" if result.shown is None and result.done_s else "", video)
            for team, colour in colours.items():
                self._keep(f"{team}/colour", colour, video)
        if self.video == video:
            for team in "AB":
                self.colours[team] = self._kept(f"{team}/chosen") or self._kept(f"{team}/colour")
            self._teams_changed()
            if stored:
                self._show_who()
            self.reload(quiet=self.panel.draft or self.panel.touched)
        news = []
        if not stored:
            news.append(f"{reached}. The moments from an earlier, longer analysis were kept.")
        elif self.work.stopping:
            news.append(f"{reached}. The moments up to there are in the list.")
        elif not result.events:
            news.append("No moments were found in this video. You can add actions yourself with the Insert key.")
        elif result.error:
            news.append(f"The moments up to {clock(result.done_s)} are in the list.")
        if stored and self.work.lost:
            news.append("This analysis differs from the one before, so please tell again under Counts who went off, and when.")
        if result.error:
            news.append(f"Please note: {result.error}")
        if news:
            self.tell(" ".join(news))

    def _forget_names(self, video):
        """The players are new, and their old labels may be those of others. So what was said of them can not be undone any more."""
        kept, after = [], 0
        for undo in reversed(self.undos):
            if undo[0] == video and undo[1] is None:
                self.project.forget_undo(after, undo[2])
            else:
                kept.append(undo)
                after += undo[2]
        self.undos = kept[::-1]

    def start_training(self, full=False):
        if self.work:
            self.tell("Wait until the work below is done, or stop it.")
            return
        caches = {v["id"]: self._cache(v["id"]) for v in self.project.videos() if self._cache(v["id"]).is_file()}
        self.trained = self.folder / "models" / time.strftime("%Y-%m-%d %H%M%S")
        self.training.clear()
        self.training.add_on.hide()
        work = Train(self.project, caches, self.models, self.trained, full)
        work.ready.connect(self._train_done)
        work.no_add_on.connect(self.training.add_on.show)
        self._start(work, "Training")

    def _train_done(self, result):
        if not self.work:                        # the window was closed meanwhile
            return
        if self.work.stopping:
            self.tell("The training was stopped. Nothing was changed.")
        else:
            self.training.show_result(result["old"], result["new"], result.get("note", ""))

    def _start(self, work, text):
        self.banner_box.hide()
        self.began, self.work = time.monotonic(), work
        work.progress.connect(self._progressed)
        work.failed.connect(self._work_failed)
        work.finished.connect(self._work_over)
        self._working(work)
        self.doing.setText(text)
        work.start(work.Priority.LowPriority)

    def _working(self, work):
        if self.view.who is None:                # what the line says instead depends on the work
            self._show_who()
        for widget in (self.progress, self.stop_button, self.doing):
            widget.setVisible(work is not None)
        self.progress.setRange(0, 0)
        self.stop_button.setEnabled(True)
        self.analyse_button.setEnabled(work is None and self.video is not None)
        self.analyse_button.setText("Analyse again" if self.video and self._kept("reached_s") else "Analyse")
        self.device.setEnabled(work is None)
        self.training.busy = work is not None
        for button in (self.training.train_button, self.training.full_button):
            button.setEnabled(work is None)

    def _progressed(self, done, total):
        if not self.work or self.work.stopping:
            return
        if isinstance(self.work, Analyse) and done >= total > 0:
            self.progress.setRange(0, 0)
            self.doing.setText("Everything is read. Now working out who is who and what each player ran: a few minutes for a whole match")
            return
        self.progress.setRange(0, 1000)
        share = min(done / total, 1) if total else 0
        self.progress.setValue(round(share * 1000))
        took = time.monotonic() - self.began
        left = ""
        if share > 0.02 and took > 5:
            minutes = took * (1 - share) / share / 60
            left = f", about {minutes:.0f} min left" if minutes >= 1.5 else ", nearly done"
        if isinstance(self.work, Analyse):
            self.doing.setText(f"Finding moments: {clock(done)[:-2]} of {clock(total)[:-2]}{left}")
        else:
            self.doing.setText(f"Training: {share:.0%}{left}")

    def stop_work(self):
        if self.work:
            self.work.stopping = True
            self.stop_button.setEnabled(False)
            self.doing.setText("Stopping. What was found so far is put in order first, which can take a few minutes."
                               if isinstance(self.work, Analyse) else "Stopping")

    def _work_failed(self, text):
        if not self.work:                        # the window was closed meanwhile
            return
        if isinstance(self.work, Analyse) and self.work.note:
            self.settings.remove(self.work.note)                 # choose again next time
        used = getattr(self.work, "device", None)
        used = set(used.values()) if isinstance(used, dict) else {used}
        if isinstance(self.work, Analyse) and used != {"cpu"} and runtime.available() != ["cpu"]:
            def again():
                self.device.setCurrentIndex(2)
                self.start_analysis()
            self.tell(f"The analysis failed: {text}. It may work on the processor, more slowly.",
                      "Try on the processor", again)
        elif isinstance(self.work, Analyse):
            self.tell(f"The analysis failed: {text}. Your answers are safe.")
        elif isinstance(self.work, WentOff):
            self.tell("He does not play at that minute, so nothing was changed. The minute is that of the video, not of the match.")
        else:
            self.tell(f"The training could not be done: {text}")

    def _work_over(self):
        if not self.work:                        # the window was closed meanwhile
            return
        self.work = None
        self._working(None)
        self._refresh_tab()

    def closeEvent(self, event):
        """Stop the threads before the project closes. Every saved answer is already on disk."""
        if self._unsaved(self.close):
            event.ignore()
            return
        self.hide()
        if self.pictures:
            self.pictures.stop()
            self.pictures = None                 # what it still had to say comes too late
        if self.work:
            self.work.stopping = True
            self.work.wait()
            self.work = None
        self.settings.sync()
        self.project.close()
        event.accept()
