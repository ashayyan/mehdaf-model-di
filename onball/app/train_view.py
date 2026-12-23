"""Training on the user's answers, and what it changed, in plain words."""
import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QHeaderView, QLabel, QPushButton, QVBoxLayout, QWidget

from . import look
from .stats_view import _cell, table

# For both terminals of Windows: a path in quotes is no command in PowerShell, and pythonw, which runs the app, shows
# nothing.
_PYTHON = Path(sys.executable).with_stem("python") if sys.platform == "win32" else Path(sys.executable)
GET_IT = "This download of the app comes without it. The README explains under Training how to install it." \
    if getattr(sys, "frozen", False) else \
    f"To install it (a large download), close the app and run these two lines in a terminal:\n\n" \
    f"pushd \"{_PYTHON.parent}\"\n.{os.sep}{_PYTHON.name} -m pip install torch timm onnx\n\nThen start the app again."


def _sum(scores):
    return {k: sum(row[k] for row in scores.values()) for k in ("matched", "truth", "predicted")}


def _share(part, whole):
    return f"{part} of {whole}" + (f"  ({part / whole:.0%})" if whole else "")


class TrainView(QWidget):
    """scores are {action: {"matched", "truth", "predicted"}} on moments that were kept out of the training."""
    start = Signal()
    start_full = Signal()
    use_new = Signal()
    use_original = Signal()

    def __init__(self):
        super().__init__()
        self.busy = False
        self.have = QLabel()
        self.train_button = look.mark(QPushButton("Train on my answers"), main=True)
        self.train_button.clicked.connect(self.start)
        self.full_button = QPushButton("Full training (for a graphics card)")
        self.full_button.setToolTip("Also learns what your matches look like, and where you marked the ball. "
                                    "It can take hours without a graphics card.")
        self.full_button.clicked.connect(self.start_full)
        self.original = QPushButton("Go back to the version that came with the app")
        self.original.clicked.connect(self.use_original)
        self.add_on = QLabel(f"Training needs the training add-on. Everything else works without it.\n\n{GET_IT}")
        self.add_on.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        look.mark(self.add_on, warn=True)
        self.summary = look.mark(QLabel(), big=True)
        self.table = table(5)
        self.table.setHorizontalHeaderLabels(["", "Found before", "Found now", "Wrong before", "Wrong now"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.about = look.mark(QLabel(
            "Found: how many of the real actions the app sees. Wrong: how many of its guesses were no such action. "
            "Both are measured on moments that were kept out of the training."), soft=True)
        self.use = look.mark(QPushButton("Use the new version"), main=True)
        self.keep = QPushButton("Keep the old version")
        self.use.clicked.connect(self.use_new)
        self.keep.clicked.connect(self.clear)
        why = QLabel("The app can learn from your answers, so that it fits your matches better. The more moments you "
                     "check, the more it learns; moments where nothing happens (Shift+Enter) help too. The version you "
                     "use now is kept.\n\nFull training also learns how your matches look, and to find the ball where "
                     "you clicked on it in the large picture. Mark it in 20 pictures or more, best where the circle is "
                     "wrong. Afterwards analyse your matches again before the next training.")
        for text in (self.have, self.add_on, self.summary, self.about, why):
            text.setWordWrap(True)
        card, inside = QFrame(), QVBoxLayout()
        card.setObjectName("card")
        card.setLayout(inside)
        inside.setContentsMargins(18, 16, 18, 16)
        inside.setSpacing(12)
        inside.addWidget(look.mark(QLabel("Train the app on your answers"), big=True))
        inside.addWidget(look.mark(why, soft=True))
        inside.addWidget(self.have)
        for buttons in ((self.train_button, self.full_button, self.original), (self.use, self.keep)):
            row = QHBoxLayout()
            for button in buttons:
                row.addWidget(button)
            row.addStretch(1)
            if buttons[0] is self.use:
                for widget in (self.add_on, self.summary, self.table, self.about):
                    inside.addWidget(widget)
            inside.addLayout(row)
        card.setMaximumWidth(900)
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 12, 10, 6)
        column.addWidget(card)
        column.addStretch(1)
        self.add_on.hide()
        self.clear()

    def clear(self):
        """Take away the result of a training."""
        for widget in (self.summary, self.table, self.about, self.use, self.keep):
            widget.hide()

    def show_state(self, answers, matches, quiet_s, original, marks=0):
        """What there is to learn from; original: the version that came with the app is in use."""
        self.have.setText(f"You have confirmed {answers} action{'' if answers == 1 else 's'} in "
                          f"{matches} match{'' if matches == 1 else 'es'}, and "
                          f"marked {int(quiet_s) // 60} min {int(quiet_s) % 60} s as complete and the ball in "
                          f"{marks} picture{'' if marks == 1 else 's'}.")
        self.train_button.setEnabled(answers > 0 and not self.busy)
        self.full_button.setEnabled(answers > 0 and not self.busy)
        self.original.setVisible(not original)

    def show_result(self, old, new, note=""):
        """note is for the user; without scores it says why there are none."""
        before, now = _sum(old), _sum(new)
        better = self._quality(now) - self._quality(before)
        verdict = "The new version is better." if better > 0.005 else \
            "The new version is worse. Keep the old one." if better < -0.005 else "The new version is about as good."
        text = f"{verdict} It found {now['matched']} of {now['truth']} actions; before it was {before['matched']}." \
            if new else "The new version is ready."
        self.summary.setText(f"{text}\n\n{note}".strip())
        nothing = dict(matched=0, truth=0, predicted=0)
        rows = [*sorted({**old, **new}, key=lambda k: -new.get(k, nothing)["truth"]), None]
        self.table.setRowCount(len(rows))
        for r, kind in enumerate(rows):
            a, b = (before, now) if kind is None else (old.get(kind, nothing), new.get(kind, nothing))
            self.table.setItem(r, 0, _cell("All together" if kind is None else look.ACTIONS[kind], kind is None))
            for c, (row, wrong) in enumerate(((a, False), (b, False), (a, True), (b, True)), 1):
                part = row["predicted"] - row["matched"] if wrong else row["matched"]
                item = _cell(_share(part, row["predicted" if wrong else "truth"]), kind is None)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(r, c, item)
        self.table.setFixedHeight(34 + 24 * len(rows))
        look.mark(self.use, main=better > 0)
        look.mark(self.keep, main=better <= 0)
        for widget in (self.summary, self.use, self.keep):
            widget.show()
        self.table.setVisible(bool(new))
        self.about.setVisible(bool(new))

    @staticmethod
    def _quality(row):
        """One number for found and wrong together (F1)."""
        return 2 * row["matched"] / max(row["truth"] + row["predicted"], 1)
