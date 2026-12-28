"""A small map of the pitch with the moments of the match, and everybody who is on it now."""
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QToolTip, QVBoxLayout, QWidget

from onball.export import clock
from onball.pitch import SIZE

from . import look

GRASS, PAINT = "#1f4a35", "#86a896"
AROUND = 5.0                     # metres shown beside the pitch
DOT, REACH = 3.5, 8.0            # pixels: size of a moment, and how near to it a click must be
FAINT = 0.35                     # how strong moments are drawn while people are shown


class Field(QWidget):
    """The drawing. As in the picture, the side far from the camera is on top."""
    picked = Signal(int)         # id of the event that was clicked

    def __init__(self):
        super().__init__()
        self.events, self.colours, self.size_m, self.current, self.people = [], {}, SIZE, None, None
        self.still = None        # the pitch and the moments, drawn; None if they have changed since
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

    def sizeHint(self):
        return QSize(226, 152)

    def at(self, x_m, y_m):
        """Where a place in metres from the middle of the pitch is drawn."""
        long, wide = (s + 2 * AROUND for s in self.size_m)
        scale = min(self.width() / long, self.height() / wide)
        return QPointF(self.width() / 2 + x_m * scale, self.height() / 2 - y_m * scale)

    def near(self, point):
        """The moments near this point, the nearest first."""
        away = [((self.at(e["x_m"], e["y_m"]) - point).manhattanLength(), i) for i, e in enumerate(self.events)]
        return [self.events[i] for d, i in sorted(away) if d <= REACH]

    def mousePressEvent(self, event):
        found = [e["id"] for e in self.near(event.position())]
        if event.button() == Qt.MouseButton.LeftButton and found:       # the same place again: the next one there
            self.picked.emit(found[(found.index(self.current) + 1) % len(found) if self.current in found else 0])

    def mouseMoveEvent(self, event):
        lines = [f"{clock(e['time_s'])}  {look.ACTIONS[e['type']]}" for e in self.near(event.position())]
        QToolTip.showText(event.globalPosition().toPoint(), "\n".join(lines[:6]), self)

    def renew(self):
        """Draw everything again, not only the people."""
        self.still = None
        self.update()

    def resizeEvent(self, _):
        self.still = None

    def paintEvent(self, _):
        ratio = self.devicePixelRatioF()
        if self.still is None or self.still.devicePixelRatio() != ratio:         # for a long match too slow for every image
            self.still = QPixmap(self.size() * ratio)
            self.still.setDevicePixelRatio(ratio)
            self.still.fill(QColor(GRASS))
            self._draw_still(QPainter(self.still))
        p = QPainter(self)
        p.drawPixmap(0, 0, self.still)
        if self.people:
            self._draw_people(p)

    def _draw_still(self, p):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(PAINT), 1))
        long, wide = (s / 2 for s in self.size_m)

        def box(x0, y0, x1, y1):
            p.drawRect(QRectF(self.at(x0, y0), self.at(x1, y1)).normalized())
        box(-long, -wide, long, wide)
        p.drawLine(self.at(0, -wide), self.at(0, wide))
        p.drawEllipse(QRectF(self.at(-9.15, 9.15), self.at(9.15, -9.15)))
        for side in (-1, 1):
            for deep, half in ((16.5, 20.16), (5.5, 9.16), (-1.5, 3.66)):       # the areas and the goal
                box(side * long, -half, side * (long - deep), half)
        p.setOpacity(1 if self.people is None else FAINT)
        for e in sorted(self.events, key=lambda e: e["id"] == self.current):     # the one on screen on top
            place, colour = self.at(e["x_m"], e["y_m"]), QColor(self.colours.get(e["team"]) or look.LINE)
            if e["id"] == self.current:
                p.setPen(QPen(QColor(look.TEXT), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(place, DOT + 4, DOT + 4)
            p.setPen(QPen(QColor(look.TEXT if colour.lightnessF() < 0.55 else look.ON_ACCENT), 1))
            p.setBrush(colour if e["team"] else Qt.BrushStyle.NoBrush)           # hollow: the team is not known
            p.drawEllipse(place, DOT, DOT)
        p.end()

    def _draw_people(self, p):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for role, team, (x_m, y_m) in zip(self.people.roles, self.people.teams, self.people.places.tolist()):
            if x_m != x_m:                                                       # NaN: not known
                continue
            colour, hollow = look.of_whom(role, team, self.colours), look.no_team(role, team)      # hollow as for the moments
            edge = look.edge(colour)
            p.setPen(QPen(QColor(colour if hollow else edge), 1))
            p.setBrush(Qt.BrushStyle.NoBrush if hollow else QColor(colour))
            place = self.at(x_m, y_m)
            if role == "referee":                                                # another shape: a team may play in yellow
                p.drawPolygon([place + QPointF(*tip) * (DOT + 2) for tip in ((0, -1), (1, 0), (0, 1), (-1, 0))])
            else:
                p.drawEllipse(place, DOT, DOT)
            if role == "keeper":
                p.setPen(QPen(QColor(colour if edge == look.DARK else edge), 1.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(place, DOT + 3, DOT + 3)


class PitchMap(QWidget):
    """The drawing, and in words what it cannot show."""

    def __init__(self):
        super().__init__()
        self.field, self.note = Field(), look.mark(QLabel(), soft=True)
        self.note.setWordWrap(True)
        self.picked = self.field.picked
        self.any = False                         # whether there are moments at all
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        column.addWidget(self.field)
        column.addWidget(self.note)
        self.setToolTip("The far side is on top, as in the picture. Click a moment to see it. A hollow dot: the team is "
                        "not known.\nWith Who is who: everybody at the time of the picture, a goalkeeper with a ring, a "
                        "referee as a yellow diamond, and the moments faint.")
        self.select(None)

    def show_events(self, events, colours, size=None):
        """colours: {team: shirt colour or None}. size: length and width of the pitch in metres."""
        self.any = bool(events)
        self.field.events = [e for e in events if e["x_m"] is not None and e["y_m"] is not None]
        self.field.colours, self.field.size_m = colours, tuple(size or SIZE)
        self.select(self.chosen)

    def show_people(self, people):
        """people: the shown.Seen of the picture on screen, or None to show the moments alone."""
        switched = (people is None) != (self.field.people is None)
        self.field.people = people
        if switched:
            self.select(self.chosen)
        elif people:
            self.field.update()

    def select(self, event):
        """Mark the event that is on screen."""
        self.chosen, drawn = event, bool(self.field.events) or self.field.people is not None
        self.field.current = event["id"] if event else None
        self.field.setVisible(drawn)
        self.note.setText("" if not self.any and not drawn else "The places on the pitch are not known in this match."
                          if not drawn else "This moment: place not known."
                          if event and event["x_m"] is None else "The far side is on top.")
        self.note.setVisible(bool(self.note.text()))
        self.field.renew()
