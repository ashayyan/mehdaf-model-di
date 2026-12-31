"""Counts per team and per player, what they ran, and saving it all."""
from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QHBoxLayout,
                               QHeaderView, QInputDialog, QLabel, QLineEdit, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from onball.export import clock, stats_to_csv, to_csv, to_json
from onball.running import shown
from onball.squad import told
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
# What told() says of a player, and the title of the column.
RUNNING_COLUMNS = {"minutes": "Min-\nutes", "km": "km", "km may be off by": "may be\noff by", "km in 90 minutes": "km in\n90 min",
                   "top km/h": "Top\nkm/h", "fast runs seen": "Fast\nruns", "sprints seen": "Sprints",
                   "% of the time in view": "In view\n%"}
RUNNING_TIP = ("What a player ran while out of view is estimated from the others at that moment; \"may be off by\" says how much "
               "that can matter.\nFast runs are above 20 km/h, sprints above 25 km/h, and only those in view are counted.\n"
               "No kilometres: goalkeepers and players who were hardly in view.")
FAR = RUNNING_COLUMNS["km"], RUNNING_COLUMNS["km may be off by"]                # with two decimals
HALF_S = 50 * 60                 # a film longer than this has a break in it
PERIODS = "First half", "Second half", "Extra time"
BY_BALL, BY_KM = 0, 1            # the two tables of the players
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


def seconds(text):
    """"63", "63:20" or "1:03:20" as seconds; None if it is something else. The first is minutes."""
    parts = [p.strip() for p in text.split(":")]
    if not 1 <= len(parts) <= 3 or not all(p.isdecimal() for p in parts):
        return None
    numbers = [int(p) for p in parts]
    if len(numbers) == 1:
        return numbers[0] * 60
    hours, minutes, rest = ([0] + numbers)[-3:]
    return None if rest > 59 or len(numbers) == 3 and minutes > 59 else hours * 3600 + minutes * 60 + rest


class _Number(QTableWidgetItem):
    """A number, or None if it is not known: that is less than any number."""

    def __init__(self, value, decimals=None):
        super().__init__("–" if value is None else str(value) if decimals is None else f"{value:.{decimals}f}")
        self.value = -1 if value is None else value

    def __lt__(self, other):
        return self.value < other.value


def _cell(value, bold=False):
    item = QTableWidgetItem() if isinstance(value, str) else _Number(value)
    if isinstance(value, str):
        item.setText(value)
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


class MatchTimes(QDialog):
    """Asks when the match was played. spans: [(from, to)] in seconds of the video, as they are known and then as they were told."""

    def __init__(self, parent, spans, long_s):
        super().__init__(parent)
        self.setWindowTitle("Match times")
        self.spans, self.long_s = list(spans), long_s
        text = QLabel("At which minutes of the video did play start and stop? For example 5:30 and 53:10. Then the warm-up and the "
                      "break do not count as playing time.\nLeave everything empty to count the whole video.")
        text.setWordWrap(True)
        grid, self.fields = QGridLayout(), []
        for row, name in enumerate(PERIODS):
            for column, (word, at) in enumerate(((f"{name} from", 0), ("to", 1))):
                field = QLineEdit(clock(spans[row][at])[:-2] if row < len(spans) else "")
                self.fields.append(field)
                grid.addWidget(QLabel(word), row, 2 * column)
                grid.addWidget(field, row, 2 * column + 1)
        self.problem = look.mark(QLabel(), warn=True)
        self.problem.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        column = QVBoxLayout(self)
        for part in (text, self.problem, buttons):
            column.addWidget(part)
        column.insertLayout(1, grid)

    def accept(self):
        texts = [f.text().strip() for f in self.fields]
        spans, last = [], 0
        for a, b in zip(texts[::2], texts[1::2]):
            if not a and not b:
                continue
            told = [seconds(t) for t in (a, b) if t]
            wrong = f"This is not a minute: {next(t for t in (a, b) if t and seconds(t) is None)}. Write it as 63 or 63:20." \
                if None in told else "Please give both times, from and to." if len(told) < 2 else \
                "Each time must be later than the one before it." if told[0] < last or told[1] <= told[0] else \
                f"The video is not longer than {clock(self.long_s)[:-2]}." if told[1] > self.long_s + 1 else ""
            if wrong:
                self.problem.setText(wrong)
                return
            spans.append(tuple(told))
            last = told[1]
        self.spans = spans
        super().accept()


class StatsView(QWidget):
    rename = Signal(list, str)       # [(team, player)], new name
    problem = Signal(str)
    went_off = Signal(str, str, int)             # team, player, second of the video
    find = Signal(str, str)                      # team, player to show in the video
    match_times = Signal(list)                   # [(from, to)] in seconds of the video

    def __init__(self):
        super().__init__()
        self.picked, self.marked = [], []        # the selected players: (name of the team, player), and with its letter
        self.events, self.names, self.folder = [], {"A": "Team A", "B": "Team B"}, Path.home()
        self.running, self.squad, self.now_s, self.why_none = {}, [], 0.0, ""
        self.play, self.long_s = [], 0.0         # when the match was played, and how long the video is
        self.which = QComboBox()
        self.which.addItems(["Everything found, without what you rejected", "Only the moments you checked"])
        self.which.currentIndexChanged.connect(self.refresh)
        self.note = QLabel()
        self.teams, self.players = table(), table()
        self.teams.verticalHeader().setMinimumSectionSize(20)
        self.teams.verticalHeader().setDefaultSectionSize(20)        # all rows fit on a small screen
        self.teams.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.players.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.players.itemSelectionChanged.connect(self._selected)
        self.view = QComboBox()
        self.view.addItems(["On the ball", "Running"])
        self.view.currentIndexChanged.connect(self._turn)
        self.off_button, self.find_button = QPushButton("Went off…"), QPushButton("Show in the video")
        self.off_button.setToolTip("Replaced or sent off. From that minute on it is another player, with another name.")
        self.off_button.clicked.connect(self._ask_minute)
        self.find_button.clicked.connect(lambda: self.find.emit(*self._letters()[0]))
        self.times_button = QPushButton("Match times…")
        self.times_button.setToolTip("When each half starts and ends, so that the warm-up and the break do not count.")
        self.times_button.clicked.connect(self._ask_times)
        self.counted = QLabel()
        self.counted.setWordWrap(True)
        self.why = look.mark(QLabel(), soft=True)
        self.why.setWordWrap(True)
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
        line.addWidget(self.view)
        line.addStretch(1)
        for button in (self.times_button, self.find_button, self.off_button, self.name_button):
            line.addWidget(button)
        hint = QLabel("A player has another name in each half. Hold Ctrl to select both and give them one name: then it is one line "
                      "for the whole match.")
        hint.setWordWrap(True)
        right.addLayout(line)
        right.addWidget(look.mark(hint, soft=True))
        right.addWidget(self.counted)
        right.addWidget(self.why)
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
        self._turn()

    def show_events(self, events, names, folder, running=None, squad=(), why_none="", now_s=0.0, play=(),
                    long_s=0.0):
        """events without the rejected ones; names = {"A": text, "B": text}; folder to offer for saving; running as from
        running.running(); squad: rows as from Squad.rows(), or why_none; now_s: the time of the video that is on screen;
        play: [(from, to)] in seconds of the video, or empty if nobody told when the match was played;
        long_s: the length of the video."""
        self.events, self.names, self.folder, self.running = events, names, Path(folder), running or {}
        self.squad, self.why_none, self.now_s = [dict(row, team=names[row["team"]]) for row in squad], why_none, now_s
        self.play, self.long_s = list(play), long_s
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
        for button, any_of_it in zip(self.save_buttons, (self.events or self.running or self.squad, self.events, self.events)):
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

    def _turn(self):
        """The other table of the players."""
        ran = self.view.currentIndex() == BY_KM
        marked = self.marked
        titles = ["Player", "Team", *(RUNNING_COLUMNS.values() if ran else (c[0] for c in PLAYER_COLUMNS))]
        self.players.setRowCount(0)
        self.players.setColumnCount(len(titles))
        self.players.setHorizontalHeaderLabels(titles)
        header = self.players.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setToolTip(RUNNING_TIP if ran else "")
        for column in (0, 1):
            self.players.horizontalHeaderItem(column).setTextAlignment(LEFT)
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.players.sortByColumn(3 if ran else 2, Qt.SortOrder.DescendingOrder)
        for button in (self.times_button, self.off_button, self.find_button):
            button.setVisible(ran)
        self.marked = marked
        self.refresh()

    def _fill_players(self, players):
        ran = self.view.currentIndex() == BY_KM
        self.why.setText(self.why_none)
        self.why.setVisible(ran and not self.squad and bool(self.why_none))
        self.times_button.setEnabled(bool(self.squad or self.play))
        self.counted.setText("Only the match counts: " + ", ".join(f"{clock(a)[:-2]} to {clock(b)[:-2]}" for a, b in self.play) + "."
                             if self.play else "The warm-up and the break may count as playing time, so minutes and kilometres can be "
                             "too high. Press Match times… and say when each half starts and ends.")
        look.mark(self.counted, warn=not self.play, soft=bool(self.play))
        self.counted.setVisible(ran and bool(self.play or self.squad and self.long_s > HALF_S))
        rows = [((row["team"], row["label"]), [value for _, value in told(row)]) for row in self.squad] if ran else \
            [(who, [_value(counts, action, key) for _, action, key in PLAYER_COLUMNS]) for who, counts in players.items()]
        marked, letters = self.marked, {name: letter for letter, name in self.names.items()}
        self.players.clearSelection()                # it would stay with the row, and so go over to somebody else
        self.players.setSortingEnabled(False)        # rows must not move while they are filled
        self.players.setRowCount(len(rows))
        for r, ((team, player), values) in enumerate(rows):
            name = _cell(player or "Not known")
            name.setData(Qt.ItemDataRole.UserRole, (team, player))
            self.players.setItem(r, 0, name)
            self.players.setItem(r, 1, _cell(team or "Not known"))
            for c, value in enumerate(values, 2):
                far = ran and self.players.horizontalHeaderItem(c).text() in FAR
                self.players.setItem(r, c, _Number(value, 2) if far else _cell(value))
                self.players.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.players.setSortingEnabled(True)
        for r in range(len(rows)):
            team, player = self.players.item(r, 0).data(Qt.ItemDataRole.UserRole)
            if (letters.get(team), player) in marked:
                self.players.selectionModel().select(self.players.model().index(r, 0), QItemSelectionModel.SelectionFlag.Select
                                                     | QItemSelectionModel.SelectionFlag.Rows)

    def _selected(self):
        found = [self.players.item(i.row(), 0).data(Qt.ItemDataRole.UserRole)
                 for i in self.players.selectionModel().selectedRows()]
        self.picked = [tuple(p) for p in found if p[1] is not None]      # "not known" is many people
        self.marked = self._letters()
        self.name_button.setEnabled(bool(self.picked))
        for button in (self.off_button, self.find_button):
            button.setEnabled(len(self.picked) == 1)
        self.name_button.setText(f"Give {len(self.picked)} players one name…" if len(self.picked) > 1
                                 else "Name the selected player…")

    def _letters(self):
        """The selected players with the letter of their team."""
        letters = {name: letter for letter, name in self.names.items()}
        return [(letters.get(team), player) for team, player in self.picked]

    def _ask_minute(self):
        (team, player), = self._letters()
        text, fine = QInputDialog.getText(self, "Went off", f"At which minute of the video did {player} go off? For example 63 or 63:20",
                                          text=clock(self.now_s)[:-2])
        if fine and text.strip():
            second = seconds(text)
            if second is None:
                self.problem.emit(f"This is not a minute: {text.strip()}. Write it as 63 or 63:20.")
            else:
                self.went_off.emit(team, player, second)

    def _ask_times(self):
        asked = MatchTimes(self, self.play, self.long_s)
        if asked.exec():
            self.match_times.emit(asked.spans)

    def _ask_name(self):
        name, fine = QInputDialog.getText(self, "Name", "Shirt number or name:", text=self.picked[0][1])
        if fine and name.strip():
            players, name = self._letters(), name.strip()
            self.marked = [(team, name) for team, _ in players]          # they stay selected
            self.rename.emit(players, name)

    def _ask_file(self, kind):
        name, kinds = FILES[kind]
        path, _ = QFileDialog.getSaveFileName(self, "Save", str(self.folder / name), kinds)
        if path:
            self.write(kind, path)

    def write(self, kind, path):
        """Save what is shown. False if the file could not be written."""
        try:
            if kind == "counts":
                stats_to_csv(count_events(self.chosen()), path, {self.names[t]: row for t, row in self.running.items()},
                             self.squad)
            else:
                (to_csv if kind == "moments" else to_json)(self.chosen(), path)
        except OSError as e:
            self.problem.emit(f"{Path(path).name} could not be saved. If it is open in Excel, close it there and try "
                              f"again. ({e.strerror or e})")
            return False
        return True
