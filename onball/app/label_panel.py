"""The questions about one moment, as large buttons with their keys."""
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

from onball.export import clock
from onball.project import confidence
from onball.schema import HAS_LENGTH, HAS_RESTART, HAS_SUCCESS, HAS_TARGET, LONG_M, MEDIUM_M, new_event

from . import look

# Question: title, actions it applies to (None: all), columns, answers as (value, text, key, explanation).
QUESTIONS = {
    "type": ("What happened?", None, 3, (
        ("pass", "Pass", "P", "Played to a teammate, or meant to be"),
        ("shot", "Shot", "S", "A try to score"),
        ("clearance", "Clearance", "C", "Kicked away under pressure, to nobody in particular"),
        ("interception", "Interception", "I", "Caught a pass of the other team"),
        ("tackle", "Tackle", "T", "Won the ball from an opponent who had it"),
        ("carry", "Carry", "D", "Ran with the ball for 5 metres or more"),
        ("block", "Block", "K", "Stopped a shot or a pass with the body"),
        ("save", "Save", "V", "The keeper stopped a shot"))),
    "length": ("How far did it go?", HAS_LENGTH, 3, (
        ("short", "Short", "1", f"Under {MEDIUM_M:.0f} metres"),
        ("medium", "Medium", "2", f"{MEDIUM_M:.0f} to {LONG_M:.0f} metres"),
        ("long", "Long", "3", f"{LONG_M:.0f} metres or more"))),
    "success": ("Did it work?", HAS_SUCCESS, 2, (
        (True, "Yes", "Y", "The team kept the ball"), (False, "No", "N", "The team lost the ball"))),
    "on_target": ("Was it on target?", HAS_TARGET, 2, (
        (True, "Yes", "Y", "A goal, or the keeper stopped a ball that was going in"), (False, "No", "N", ""))),
    "outcome": ("How did the shot end?", HAS_TARGET, 4, (
        ("goal", "Goal", "G", ""), ("saved", "Saved", "H", "The keeper stopped it"),
        ("blocked", "Blocked", "J", "Another player stopped it"), ("off_target", "Wide", "O", "Missed the goal"))),
    "setpiece": ("How did it start?", HAS_RESTART, 4, (
        (None, "Open play", "0", "The game was running"), ("corner", "Corner", "4", ""),
        ("throw_in", "Throw-in", "5", ""), ("free_kick", "Free kick", "6", ""), ("goal_kick", "Goal kick", "7", ""),
        ("penalty", "Penalty", "8", ""), ("kickoff", "Kick-off", "9", ""))),
    "team": ("Which team, and who?", None, 3, (("A", "Team A", "A", ""), ("B", "Team B", "B", ""))),
}
ENDS_ON_TARGET = {"goal": True, "saved": True, "blocked": False, "off_target": False}


class LabelPanel(QWidget):
    save = Signal(bool)          # true: nothing else happens in the seconds shown
    reject = Signal()
    undo = Signal()

    def __init__(self):
        super().__init__()
        self.moment, self.draft, self.answers, self.mine, self.touched = None, False, {}, set(), False
        self.setFixedWidth(366)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        self.title = look.mark(QLabel(), big=True)
        self.sure = QLabel()
        head = QHBoxLayout()
        head.addWidget(self.title, 1)
        head.addWidget(self.sure)
        column.addLayout(head)
        self.boxes, self.buttons = {}, {}
        self.questions = QWidget()
        inside = QVBoxLayout(self.questions)
        inside.setContentsMargins(0, 0, 0, 0)
        inside.setSpacing(6)
        for name, (title, _, columns, answers) in QUESTIONS.items():
            inside.addWidget(self._question(name, title, columns, answers))
        inside.addStretch(1)
        scroll = QScrollArea()                   # only scrolls in a very low window
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setWidget(self.questions)
        column.addWidget(scroll, 1)
        self.player.textEdited.connect(self._named)
        legend = look.mark(QLabel("Dashed: the app's guess.   Filled: your answer."), soft=True)
        legend.setToolTip("Press the same answer again to clear it. Enter saves guesses and answers together.")
        column.addWidget(legend)
        self.save_button = look.mark(self._button("Save and go on  (Enter)", lambda: self.save.emit(False)), main=True)
        self.complete_button = self._button("Save, and nothing else happens here  (Shift+Enter)",
                                            lambda: self.save.emit(True))
        self.complete_button.setToolTip("You watched all the seconds shown and there is no other action in them.\n"
                                        "The app also learns from moments in which nothing happens.")
        self.undo_button = self._button("Undo  (Ctrl+Z)", self.undo.emit)
        first = QHBoxLayout()
        first.addWidget(self.save_button, 1)
        first.addWidget(self.undo_button)
        column.addLayout(first)
        column.addWidget(self.complete_button)
        self.show_event(None)

    @staticmethod
    def _button(text, action):
        button = QPushButton(text)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(lambda: action())
        return button

    def _question(self, name, title, columns, answers):
        box = QWidget()
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        grid.addWidget(look.mark(QLabel(title), soft=True), 0, 0, 1, columns)
        for i, (value, text, key, tip) in enumerate(answers):
            button = self._button(text, lambda v=value: self.answer(name, v))
            button.setIcon(look.key_icon(key))
            button.setIconSize(QSize(18, 18))
            button.setToolTip(tip)
            grid.addWidget(look.mark(button, answer=True, tight=columns == 4), 1 + i // columns, i % columns)
            self.buttons[name, value] = button
        for i in range(columns):
            grid.setColumnStretch(i, 1)
        if name == "type":
            self.reject_button = look.mark(self._button("No action", self.reject.emit), answer=True)
            self.reject_button.setIcon(look.key_icon("X"))
            self.reject_button.setIconSize(QSize(18, 18))
            self.reject_button.setToolTip("Nothing happens here")
            grid.addWidget(self.reject_button, 3, 2)
        if name == "team":
            self.player = QLineEdit()
            self.player.setPlaceholderText("Number")
            self.player.setToolTip("Shirt number or name")
            self.player.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            key = QLabel()
            key.setPixmap(look.key_icon("W").pixmap(18, 18))
            who = QHBoxLayout()
            who.setSpacing(4)
            who.addWidget(key)
            who.addWidget(self.player)
            grid.addLayout(who, 1, 2)
        self.boxes[name] = box
        return box

    def set_teams(self, names, colours):
        for team in "AB":
            button = self.buttons["team", team]
            button.setText(button.fontMetrics().elidedText(names[team], Qt.TextElideMode.ElideRight, 82))
            button.setToolTip(names[team])
            button.setIcon(look.swatch(colours[team], team))

    def show_event(self, event, draft=False):
        """Show the answers so far. None empties the panel; a draft is a new action that is not stored yet."""
        self.moment, self.draft, self.mine, self.touched = event, draft, set(), False
        self.answers = {name: event[name] if event else None for name in QUESTIONS}
        if event and event.get("status") == "confirmed":
            self.mine = {name for name in QUESTIONS if event[name] is not None}
            if event["probs"].get("setpiece", 1) >= look.UNSURE:
                self.mine.add("setpiece")        # open play; a low probability means that nobody answered it
        self.player.setText((event and event["player"]) or "")
        self.player.clearFocus()
        self.questions.setEnabled(event is not None)
        self._refresh()

    def unsaved(self):
        """What restore() needs to bring these answers back."""
        typed = self.player.text() if self.moment and self.player.text() != (self.moment["player"] or "") else None
        return self.moment, self.draft, self.answers, self.mine, typed

    def restore(self, moment, draft, answers, mine, player):
        self.show_event(moment, draft)
        self.answers, self.mine, self.touched = answers, mine, True
        if player is not None:
            self.player.setText(player)
        self._refresh()

    def player_is_now(self, player):
        """The player of this moment has another name, while the user is answering. What the user wrote stays."""
        if self.player.text() == (self.moment["player"] or "") and "player" not in self.mine:
            self.player.setText(player or "")
        self.moment = dict(self.moment, player=player)

    def answer(self, name, value):
        """Take the user's answer. The same answer again clears it."""
        if self.moment is None:
            return
        self.touched = True
        if name == "type" or value is None or self.answers[name] != value or name not in self.mine:
            self.answers[name] = value
            self.mine.add(name)
        else:
            self.answers[name] = None
            self.mine.discard(name)
        if name == "outcome" and self.answers["outcome"]:
            self.answers["on_target"] = ENDS_ON_TARGET[value]
            self.mine.add("on_target")
        if name == "on_target" and ENDS_ON_TARGET.get(self.answers["outcome"]) != self.answers["on_target"]:
            self.answers["outcome"] = None
        if name == "team" and "player" not in self.mine and self.answers["team"] != self.moment["team"]:
            self.player.clear()          # the guessed player belongs to the other team
        self._refresh()

    def _named(self, _):
        self.touched = True
        self.mine.add("player")

    def press(self, key):
        """Answer with a key. False if no question on screen has it."""
        for name, (_, _, _, answers) in QUESTIONS.items():
            for value, _, its_key, _ in answers:
                if key == its_key and self._applies(name):
                    self.answer(name, value)
                    return True
        return False

    def _applies(self, name):
        kinds = QUESTIONS[name][1]
        return kinds is None or self.answers["type"] in kinds

    def _refresh(self):
        for name, box in self.boxes.items():
            box.setVisible(self._applies(name))
        for (name, value), button in self.buttons.items():
            chosen = self.moment is not None and self.answers[name] == value
            if chosen and name == "setpiece" and value is None and name not in self.mine:
                # None can also mean: not known, or a guess that the user took away
                chosen = self.moment[name] is None and self.moment["probs"].get(name, 1) >= look.UNSURE
            state = "mine" if chosen and name in self.mine else "guess" if chosen else ""
            if button.property("state") != state:
                look.mark(button, state=state)
        self.save_button.setEnabled(self.answers["type"] is not None)
        self.complete_button.setEnabled(self.answers["type"] is not None)
        self.reject_button.setText("Cancel" if self.draft else "No action")
        self._head()

    def _head(self):
        sure = confidence(self.moment) if self.moment and not self.draft else None
        if self.moment is None:
            self.title.setText("No moment selected")
        elif self.draft:
            self.title.setText(f"New action at {clock(self.moment['time_s'])}")
        elif self.moment["status"] == "confirmed":
            self.title.setText(f"You said: {look.ACTIONS[self.moment['type']]}")
            sure = None
        elif self.moment["status"] == "rejected":
            self.title.setText("You said: no action")
            sure = None
        else:
            self.title.setText(f"The app's guess: {look.ACTIONS[self.moment['type']]}")
        self.sure.setText(look.percent(sure))
        look.mark(self.sure, warn=sure is not None and sure < look.UNSURE, soft=sure is not None)

    def result(self):
        """The event with the user's answers. Questions that do not apply stay unanswered."""
        old = self.moment
        found = {name: self.answers[name] if self._applies(name) else None for name in QUESTIONS if name != "type"}
        new = dict(found, type=self.answers["type"], player=self.player.text().strip() or None)
        same = new["type"] == old["type"]    # how sure the app was, for the guesses that the user kept
        probs = {k: p for k, p in old["probs"].items()
                 if (same or k == "setpiece") and (k not in new or new[k] == old[k])}
        if "setpiece" in self.mine or not self._applies("setpiece"):
            probs.pop("setpiece", None)      # its answer None is open play, but not known if this is low
        elif old["setpiece"] and not new["setpiece"]:
            probs["setpiece"] = 0.0          # the user took the guess away
        role = old["role"] if new["team"] == old["team"] else None      # somebody else did it
        return new_event(time_s=old["time_s"], end_s=old["end_s"], x=old["x"], y=old["y"], x_m=old["x_m"], y_m=old["y_m"],
                         role=role, probs=probs, source="user", **new)
