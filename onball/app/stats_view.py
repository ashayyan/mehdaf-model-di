"""Counts per team and per player, and saving them."""
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QInputDialog,
                               QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from onball.export import stats_to_csv, to_csv, to_json
from onball.running import shown
from onball.stats import count_events

from . import look

# Rows of the team table: text, action, and what is counted (None: a restart of the game).
TEAM_ROWS = (
    ("Passes", "pass", "total"), ("successful", "pass", "successful"), ("not successful", "pass", "unsuccessful"),
    ("success not known", "pass", "no success"), ("short", "pass", "short"), ("medium", "pass", "medium"),
    ("long", "pass", "long"), ("length not known", "pass", "no length"),
    ("Shots", "shot", "total"), ("on target", "shot", "on_target"), ("not on target", "shot", "off_target"),
    ("on target not known", "shot", "no target"), ("goals", "shot", "goal"), ("saved", "shot", "saved"),
    ("blocked", "shot", "blocked"),
    ("Clearances", "clearance", "total"), ("Interceptions", "interception", "total"), ("Tackles", "tackle", "total"),
    ("Carries", "carry", "total"), ("Blocks", "block", "total"), ("Saves", "save", "total"),
    ("Corners", "corner", None), ("Throw-ins", "throw_in", None), ("Free kicks", "free_kick", None),
    ("Goal kicks", "goal_kick", None), ("Penalties", "penalty", None), ("Kick-offs", "kickoff", None))
PLAYER_COLUMNS = (
    ("Passes", "pass", "total"), ("Success-\nful", "pass", "successful"), ("Long", "pass", "long"),
    ("Shots", "shot", "total"), ("On\ntarget", "shot", "on_target"), ("Goals", "shot", "goal"),
    ("Clear-\nances", "clearance", "total"), ("Inter-\nceptions", "interception", "total"),
    ("Tackles", "tackle", "total"), ("Carries", "carry", "total"), ("Blocks", "block", "total"),
    ("Saves", "save", "total"))
LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
FILES = {"counts": ("counts.csv", "Excel table (*.csv)"), "moments": ("moments.csv", "Excel table (*.csv)"),
         "json": ("moments.json", "Data for other programs (*.json)")}


def _value(counts, action, key):
    if key is None:
        return counts["setpieces"].get(action, 0)
    row = counts.get(action)
    if row is None:
        return 0
    known = {"no success": ("successful", "unsuccessful"), "no length": ("short", "medium", "long"),
             "no target": ("on_target", "off_target")}.get(key)
    return row["total"] - sum(row[k] for k in known) if known else row[key]


def _cell(value, bold=False):
    item = QTableWidgetItem()
    item.setData(Qt.ItemDataRole.DisplayRole, value)
    if not isinstance(value, str):
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    if bold:
        font = QFont()
        font.setBold(True)
        item.setFont(font)
    return item


def table(columns=0):
    """A read-only table in the style of the app."""
    t = QTableWidget(0, columns)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setAlternatingRowColors(True)
    t.setShowGrid(False)
    t.verticalHeader().hide()
    t.verticalHeader().setDefaultSectionSize(24)
    t.horizontalHeader().setHighlightSections(False)
    return t


class StatsView(QWidget):
    rename = Signal(list, str)       # [(team, player)], new name
    problem = Signal(str)

    def __init__(self):
        super().__init__()
        self.events, self.names, self.folder = [], {"A": "Team A", "B": "Team B"}, Path.home()
        self.running = {}
        self.which = QComboBox()
        self.which.addItems(["Everything found, without what you rejected", "Only the moments you checked"])
        self.which.currentIndexChanged.connect(self.refresh)
        self.note = QLabel()
        self.teams, self.players = table(), table(2 + len(PLAYER_COLUMNS))
        self.teams.verticalHeader().setMinimumSectionSize(20)
        self.teams.verticalHeader().setDefaultSectionSize(20)        # all rows fit on a small screen
        self.teams.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.players.setHorizontalHeaderLabels(["Player", "Team", *(c[0] for c in PLAYER_COLUMNS)])
        for column in (0, 1):
            self.players.horizontalHeaderItem(column).setTextAlignment(LEFT)
        self.players.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.players.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for column in (0, 1):
            self.players.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.players.sortByColumn(2, Qt.SortOrder.DescendingOrder)
        self.players.itemSelectionChanged.connect(self._selected)
        self.name_button = QPushButton("Name the selected player…")
        self.name_button.clicked.connect(self._ask_name)
        top = QHBoxLayout()
        top.addWidget(QLabel("Count"))
        top.addWidget(self.which)
        top.addWidget(self.note, 1)
        self.save_buttons = [QPushButton("Save counts for Excel…"), QPushButton("Save all moments for Excel…"),
                             QPushButton("Save for other programs…")]
        for button, kind in zip(self.save_buttons, FILES):
            button.clicked.connect(lambda _=False, k=kind: self._ask_file(k))
            top.addWidget(button)
        right = QVBoxLayout()
        line = QHBoxLayout()
        line.addWidget(look.mark(QLabel("Players"), big=True))
        hint = QLabel("One player can have several names here. Hold Ctrl to select them all and give them one name.")
        line.addWidget(look.mark(hint, soft=True), 1)
        line.addWidget(self.name_button)
        right.addLayout(line)
        right.addWidget(self.players)
        left = QVBoxLayout()
        title = look.mark(QLabel("Teams"), big=True)
        title.setFixedHeight(self.name_button.sizeHint().height())       # level with the title of the players
        left.addWidget(title)
        left.addWidget(self.teams)
        self.teams.setFixedWidth(400)
        both = QHBoxLayout()
        both.setSpacing(12)
        both.addLayout(left)
        both.addLayout(right, 1)
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 10, 10, 6)
        column.addLayout(top)
        column.addLayout(both, 1)
        self.refresh()

    def show_events(self, events, names, folder, running=None):
        """events without the rejected ones; names = {"A": text, "B": text}; folder to offer for saving; running as from
        running.running()."""
        self.events, self.names, self.folder, self.running = events, names, Path(folder), running or {}
        self.refresh()

    def chosen(self):
        """The events to count, with the team's name in place of its letter."""
        only_checked = self.which.currentIndex() == 1
        return [dict(e, team=self.names.get(e["team"])) for e in self.events
                if not only_checked or e["status"] == "confirmed"]

    def refresh(self):
        counts = count_events(self.chosen())
        open_ones = sum(e["status"] == "candidate" for e in self.events)
        self.note.setText(f"{open_ones} of {len(self.events)} are guesses nobody has checked yet" if open_ones else "")
        look.mark(self.note, warn=bool(open_ones) and self.which.currentIndex() == 0,
                  soft=self.which.currentIndex() == 1)
        self._fill_teams(counts["teams"])
        self._fill_players(counts["players"])
        for button, any_of_it in zip(self.save_buttons, (self.events or self.running, self.events, self.events)):
            button.setEnabled(bool(any_of_it))
        self._selected()

    def _fill_teams(self, teams):
        columns = [self.names["A"], self.names["B"], *([None] if None in teams else [])]
        nothing = {"setpieces": {}}
        rows = [(text, action, key, [_value(teams.get(c, nothing), action, key) for c in columns])
                for text, action, key in TEAM_ROWS]
        rows = [r for r in rows if "not known" not in r[0] or any(r[3])]
        ran = {self.names[t]: dict(shown(row)) for t, row in self.running.items()}
        rows = [(text, None, "total", ["–" if (v := ran.get(c, {}).get(text)) is None else str(v) for c in columns])
                for text in next(iter(ran.values()), ())] + rows              # first: seen without scrolling
        self.teams.setColumnCount(1 + len(columns))
        self.teams.setHorizontalHeaderLabels(["", *(c or "Team not\nknown" for c in columns)])
        self.teams.setRowCount(len(rows))
        for r, (text, _, key, values) in enumerate(rows):
            main = key in ("total", None)
            self.teams.setItem(r, 0, _cell(text if main else f"      {text}", main))
            for c, value in enumerate(values, 1):
                self.teams.setItem(r, c, _cell(value, main))
                self.teams.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        header = self.teams.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)

    def _fill_players(self, players):
        self.players.setSortingEnabled(False)        # rows must not move while they are filled
        self.players.setRowCount(len(players))
        for r, ((team, player), counts) in enumerate(players.items()):
            name = _cell(player or "Not known")
            name.setData(Qt.ItemDataRole.UserRole, (team, player))
            self.players.setItem(r, 0, name)
            self.players.setItem(r, 1, _cell(team or "Not known"))
            for c, (_, action, key) in enumerate(PLAYER_COLUMNS, 2):
                self.players.setItem(r, c, _cell(_value(counts, action, key)))
        self.players.setSortingEnabled(True)

    def _selected(self):
        found = [self.players.item(i.row(), 0).data(Qt.ItemDataRole.UserRole)
                 for i in self.players.selectionModel().selectedRows()]
        self.picked = [tuple(p) for p in found if p[1] is not None]      # "not known" is many people
        self.name_button.setEnabled(bool(self.picked))
        self.name_button.setText(f"Give {len(self.picked)} players one name…" if len(self.picked) > 1
                                 else "Name the selected player…")

    def _ask_name(self):
        name, fine = QInputDialog.getText(self, "Name", "Shirt number or name:", text=self.picked[0][1])
        if fine and name.strip():
            letters = {name: letter for letter, name in self.names.items()}
            self.rename.emit([(letters.get(team), player) for team, player in self.picked], name.strip())

    def _ask_file(self, kind):
        name, kinds = FILES[kind]
        path, _ = QFileDialog.getSaveFileName(self, "Save", str(self.folder / name), kinds)
        if path:
            self.write(kind, path)

    def write(self, kind, path):
        """Save what is shown. False if the file could not be written."""
        try:
            if kind == "counts":
                stats_to_csv(count_events(self.chosen()), path, {self.names[t]: row for t, row in self.running.items()})
            else:
                (to_csv if kind == "moments" else to_json)(self.chosen(), path)
        except OSError as e:
            self.problem.emit(f"{Path(path).name} could not be saved. If it is open in Excel, close it there and try "
                              f"again. ({e.strerror or e})")
            return False
        return True
