"""The large picture of a moment, the pictures after it, and moving through the match."""
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget

from onball.export import clock
from onball.schema import FPS, FRAME_H, FRAME_W

from . import look
from .workers import Clip

COUNT = 12                       # pictures in the strip
SPANS = 3, 5                     # seconds it covers
LONGEST = 12                     # letters of a name that are drawn at a box


def steps(span):
    """Which pictures of a clip are in the strip."""
    return [round(i * span * FPS / COUNT) for i in range(COUNT)]


def in_words(seen):
    """One line about everybody in an image."""
    playing = [team for role, team in zip(seen.roles, seen.teams) if role == "player"]
    a, b, strangers = (playing.count(team) for team in (0, 1, -1))
    parts = [f"{a} and {b} players"] if a or b else []
    for count, one, more in ((strangers, "player of an unknown team", "players of an unknown team"),
                             (seen.roles.count("keeper"), "goalkeeper", "goalkeepers"),
                             (seen.roles.count("referee"), "referee", "referees"),
                             (seen.roles.count("outside"), "beside the pitch", "beside the pitch")):
        if count:
            parts.append(f"{count} {one if count == 1 else more}")
    return f"{', '.join(parts) or 'Nobody found'}. Pitch {'found' if seen.pitch else 'not found'}."


class Picture(QWidget):
    """One large picture with the ball and the player at it marked, and everybody else if wanted."""
    pointed = Signal(object)     # where the user says the ball is, in the 640 x 360 image; None takes it back

    def __init__(self):
        super().__init__()
        self.image = self.ball = self.player = self.mark = self.people = None
        self.colour, self.colours, self.text = look.ACCENT, {}, ""
        self.sought = None                       # (team, label) of a player who is looked for
        self.setMinimumSize(480, 200)
        self.setToolTip("Circle: the ball. Thick box: the player nearest to it. Thin boxes: see the button Who is who.\n"
                        "Is the ball somewhere else? Click on it, and the training learns to find it.\n"
                        "Right click takes your mark away.")
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def show_image(self, image, ball=None, player=None, mark=None, people=None):
        """mark: the ball as the user marked it, which is shown in place of the guess. people: a shown.Seen, or None."""
        self.image, self.ball, self.player, self.mark, self.people = image, ball, player, mark, people
        self.update()

    def say(self, text):
        """Text in place of a picture."""
        self.text = text
        self.update()

    def area(self):
        """The part of the widget that the picture covers."""
        size = QSize(16, 9).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        area = QRectF(0, 0, size.width(), size.height())
        area.moveTo((self.width() - size.width()) // 2, (self.height() - size.height()) // 2)       # whole pixels: sharp
        return area

    def mousePressEvent(self, event):
        area = self.area()
        if self.image is None or not area.contains(event.position()):
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.pointed.emit(None)
        elif event.button() == Qt.MouseButton.LeftButton:
            at = (event.position() - area.topLeft()) * (FRAME_W / area.width())
            self.pointed.emit((at.x(), at.y()))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(look.PANEL))
        if self.image is None:
            p.setPen(QColor(look.SOFT))
            p.drawText(self.rect().adjusted(40, 0, -40, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       self.text)
            return
        area = self.area()
        p.drawImage(area, self.image)
        p.translate(area.topLeft())
        scale = area.width() / FRAME_W
        if self.people:
            self._draw_people(p, scale)
        if self.player:
            x0, y0, x1, y1 = (v * scale for v in self.player)
            box = QRectF(x0 - 4, y0 - 4, x1 - x0 + 8, y1 - y0 + 8)
            self._outline(p, self.colour, lambda: p.drawRoundedRect(box, 4, 4))
        if self.mark:
            x, y = (v * scale for v in self.mark)
            self._outline(p, look.BALL, lambda: [p.drawLine(QPointF(x + a * 6, y + b * 6), QPointF(x + a * 17, y + b * 17))
                                                 for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1))])
        elif self.ball:
            centre = QPointF(self.ball[0] * scale, self.ball[1] * scale)
            self._outline(p, look.BALL, lambda: p.drawEllipse(centre, 13, 13))

    def _draw_people(self, p, scale):
        """Thin boxes: double for a keeper, dashed if the team is not known. A letter says what the colour alone does not."""
        font = QFont(p.font())
        font.setPixelSize(10)
        font.setBold(True)
        p.setFont(font)
        labels = self.people.labels or [""] * len(self.people.roles)
        people = zip(self.people.boxes * scale, self.people.roles, self.people.teams, labels)
        order = ("outside", "player", "keeper", "referee").index                   # the last ones on top, with their letter
        for (x0, y0, x1, y1), role, team, label in sorted(people, key=lambda one: order(one[1])):
            colour = look.of_whom(role, team, self.colours)
            edge = look.edge(colour)
            wide, more, apart = (1.2, 1.4, 3) if role == "outside" else (1.5, 2, 3)
            if edge != look.DARK:                      # a dark colour needs more of itself, or it looks as light as its edge
                wide, more, apart = 2.5, 1.2, 5
            box = QRectF(round(x0) - 1.5, round(y0) - 1.5, round(x1 - x0) + 3, round(y1 - y0) + 3)     # on whole pixels: sharp
            boxes = [box, box.adjusted(-apart, -apart, apart, apart)] if role == "keeper" else [box]
            pen = QPen(QColor(colour), wide)
            if look.no_team(role, team):
                pen.setDashPattern([3, 2])
            around = QColor(edge)
            around.setAlphaF(1 if edge == look.DARK else 0.7)          # or thin dark lines look light from afar
            for ink in (QPen(around, wide + more), pen):
                p.setPen(ink)
                p.drawRects(boxes)
            letter = "R" if role == "referee" else label if label else \
                "AB"[team] if team >= 0 and not self.colours.get("AB"[team]) else ""
            if letter:
                found = bool(label) and team >= 0 and self.sought == ("AB"[team], label)
                letter = letter if len(letter) <= LONGEST else f"{letter[:LONGEST - 1]}…"
                wide = max(p.fontMetrics().horizontalAdvance(letter) + 4, 11)
                above = y0 - 15 if y0 >= 15 else y1 + 3           # below who stands at the upper edge of the picture
                tag = QRectF(x0 - 1 if wide == 11 else round((x0 + x1 - wide) / 2), above, wide, 12)
                p.fillRect(tag, QColor(look.WARN) if found else QColor(0, 0, 0, 190))
                p.setPen(QColor(look.DARK) if found else pen)
                p.drawText(tag, Qt.AlignmentFlag.AlignCenter, letter)

    @staticmethod
    def _outline(p, colour, draw):
        """A coloured line on a dark one, to be seen on grass and on snow."""
        for ink, width in (("#000000", 5), (colour, 2.5)):
            p.setPen(QPen(QColor(ink), width))
            draw()


class Strip(QWidget):
    """Two rows of small pictures. Click one to see it large."""
    clicked = Signal(int)
    COLUMNS, GAP = 6, 4

    def __init__(self):
        super().__init__()
        self.shown, self.labels, self.current, self.small = [], [], None, {}
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def show_images(self, images, labels, current):
        """images may hold None for pictures that are still being read."""
        for i, image in enumerate(images):
            if i >= len(self.shown) or image is not self.shown[i]:
                self.small.pop(i, None)
        self.shown, self.labels, self.current = images, labels, current
        self.update()

    def resizeEvent(self, _):
        self.small.clear()

    def _place(self, i):
        height = (self.height() - self.GAP) / 2
        width = min((self.width() - self.GAP * (self.COLUMNS - 1)) / self.COLUMNS, height * 16 / 9)
        left = (self.width() - width * self.COLUMNS - self.GAP * (self.COLUMNS - 1)) / 2
        row, column = divmod(i, self.COLUMNS)
        return QRectF(left + column * (width + self.GAP), row * (height + self.GAP), width, height)

    def paintEvent(self, _):
        p = QPainter(self)
        for i, (image, label) in enumerate(zip(self.shown, self.labels)):
            place = self._place(i)
            p.fillRect(place, QColor(look.PANEL))
            if image is not None:
                if i not in self.small:
                    self.small[i] = image.scaled(place.size().toSize() * 2, Qt.AspectRatioMode.KeepAspectRatio,
                                                 Qt.TransformationMode.SmoothTransformation)
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                size = QSize(16, 9).scaled(place.size().toSize(), Qt.AspectRatioMode.KeepAspectRatio)
                inner = QRectF(0, 0, size.width(), size.height())
                inner.moveCenter(place.center())
                p.drawImage(inner, self.small[i])
            tag = QRectF(place.left(), place.bottom() - 16, p.fontMetrics().horizontalAdvance(label) + 8, 16)
            p.fillRect(tag, QColor(0, 0, 0, 170))
            p.setPen(QColor(look.TEXT))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)
            if i == self.current:
                p.setPen(QPen(QColor(look.ACCENT), 3))
                p.drawRect(place.adjusted(1.5, 1.5, -1.5, -1.5))

    def mousePressEvent(self, event):
        for i in range(len(self.shown)):
            if self._place(i).contains(event.position()):
                self.clicked.emit(i)


class MomentView(QWidget):
    """Shows clips that a Pictures thread reads."""
    add = Signal()
    ball_marked = Signal(float, object)          # time, (x, y) or None
    seen = Signal(object)                        # the shown.Seen of the picture on screen, None if not wanted or without places
    who_wanted = Signal(bool)                    # the user pressed Who is who

    def __init__(self):
        super().__init__()
        self.marks = {}                          # {number of a picture: where the user marked the ball}
        self.pictures = self.clip = self.moment = self.after = self.sharp = None
        self.index, self.span, self.last, self.jump_to_end = 0, SPANS[0], 0, False
        self.who, self.why, self.wanted = None, "", True      # who is who: a Shown, or why there is none; whether to show it
        self.squad = self.sought = None          # the players by name: a Squad; (team, label) of the one to be shown
        self.placed = False                      # whether the pitch is known anywhere in this match
        self.picture, self.strip = Picture(), Strip()
        self.when = look.mark(QLabel(), soft=True)
        self.back_button = self._button("Back  (Home)", self.back)
        self.back_button.setToolTip("Back to the moment that is selected in the list")
        self.play_button = self._button("Play  (Space)", self.toggle_play)
        self.more_button = self._button("Show 5 seconds  (+)", self.toggle_span)
        self.add_button = self._button("Add missed action  (Insert)", self.add.emit)
        self.add_button.setToolTip("Adds an action at the time that is shown now")
        self.who_button = self._button("Who is who  (E)", self._who_pressed)
        self.who_button.setCheckable(True)
        self.who_button.setToolTip("Everybody that the app sees, and what it takes them for.\n"
                                   "Box in the colour of the shirt: a player. Double box: a goalkeeper. Yellow with R: a referee.\n"
                                   "White and dashed: a player whose team is not known. Grey: somebody beside the pitch.\n"
                                   "A-7: the name of a player in the table under Counts, where you can change it.")
        self.line = look.mark(QLabel(), soft=True)
        self.line.setWordWrap(True)
        self.line.setFixedHeight(34)             # two lines: the picture must not jump with the length of the text
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.setToolTip("The whole match. Drag to look at any time.")
        self.slider.valueChanged.connect(self._slid)
        people = QHBoxLayout()
        people.setSpacing(8)
        people.addWidget(self.who_button)
        people.addWidget(self.line, 1)
        row = QHBoxLayout()
        row.setSpacing(6)
        for widget in (self.play_button, self.more_button, self.add_button, self.back_button):
            row.addWidget(widget)
        row.addStretch(1)
        place = QHBoxLayout()
        place.addWidget(self.slider, 1)
        place.addWidget(self.when)
        self.when.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        column.addWidget(self.picture, 1)
        column.addLayout(people)
        column.addLayout(row)
        column.addWidget(self.strip)
        column.addLayout(place)
        self.timer = QTimer(self)
        self.timer.setInterval(round(1000 / FPS))
        self.timer.timeout.connect(self._tick)
        self.rest = QTimer(self)                 # a picture looked at for a moment is worth its full detail
        self.rest.setSingleShot(True)
        self.rest.setInterval(250)
        self.rest.timeout.connect(lambda: self.pictures and self.pictures.ask_sharp(self.number))
        self.strip.clicked.connect(self._clicked)
        self.picture.pointed.connect(self._pointed)
        self.set_pictures(None)

    @staticmethod
    def _button(text, action):
        button = QPushButton(text)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(lambda: action())
        return button

    @property
    def number(self):
        """The picture on screen, counted from the start of the video at 12.5 a second."""
        return (self.clip.first if self.clip else 0) + self.index

    @property
    def time_s(self):
        return self.number / FPS

    def set_pictures(self, pictures):
        """Use another video that is open. None shows nothing."""
        self.pause()
        self.rest.stop()
        self.pictures, self.clip, self.moment, self.after, self.index = pictures, None, None, None, 0
        self.sharp = None
        self.last = max(int(pictures.duration_s * FPS) - 1, 0) if pictures else 0
        self._make_room()
        self.slider.blockSignals(True)
        self.slider.setRange(0, self.last)
        self.slider.setPageStep(round(60 * FPS))
        self.slider.blockSignals(False)
        if pictures:
            pictures.arrived.connect(self._arrived)
            pictures.sharpened.connect(self._sharpened)
        self._show()

    def set_who(self, who, why="", squad=None):
        """who: a shown.Shown of this video, or None and why there is none; squad: its players by name, if they are known."""
        self.who, self.why, self.squad = who, why, squad
        self.placed = who is not None and bool(who.pitch.any())
        self.who_button.setEnabled(who is not None)
        self.who_button.setChecked(who is not None and self.wanted)
        self._show()

    def _who_pressed(self):
        self.wanted = self.who_button.isChecked()
        self.who_wanted.emit(self.wanted)
        self._show()

    def resizeEvent(self, _):
        self.strip.setFixedHeight(min(max(self.height() // 5, 150), 280))

    def show_player(self, team, label, number):
        """Go to a picture in which this player is seen, and mark him."""
        self.who_button.setChecked(True)
        self.sought = team, label
        self.go(number)

    def show_moment(self, moment, after=None):
        """Go to an event. The one after it is read ahead. None keeps the place and shows no marks."""
        self.sought = None
        self.moment, self.after = moment, after
        if moment:
            self.back()
        elif self.pictures:
            self.go(self.number)

    def back(self):
        if self.moment:
            self.go(round(self.moment["time_s"] * FPS))

    def _wanted(self, number, event=None):
        ball = (event["x"], event["y"]) if event and event["x"] is not None else None
        return Clip(number, self.span, ball, bool(event and (event["team"] or event["player"])))

    def go(self, number, index=0):
        """Show the seconds from this picture on."""
        if not self.pictures:
            return
        self.pause()
        number = max(number, 0)
        here = self.moment and round(self.moment["time_s"] * FPS) == number
        wanted = [self._wanted(number, self.moment if here else None)]
        if self.after:
            wanted.append(self._wanted(round(self.after["time_s"] * FPS), self.after))
        self.clip = self.pictures.ask(*wanted)[0]
        self.index = index
        self._look()

    def _look(self):
        self._show()
        self.rest.start()

    def step(self, by):
        """One picture of the strip on or back; at its ends, on into the seconds before or after."""
        if not self.clip:
            return
        self.pause()
        places = steps(self.span)
        at = max(i for i, place in enumerate(places) if place <= self.index) + by
        length = round(self.span * FPS)
        if at < 0:
            if self.clip.first:
                start = max(self.clip.first - length, 0)
                self.go(start, max(place for place in places if start + place < self.clip.first))
        elif at >= COUNT or self.clip.first + places[at] > self.last:
            if self.clip.first + length <= self.last:
                self.go(self.clip.first + length)
        else:
            self.index = places[at]
            self._look()

    def toggle_play(self):
        if self.timer.isActive():
            self.pause()
            self.rest.start()
        elif self.clip and self.clip.images:
            self.rest.stop()
            self.timer.start()
            self.play_button.setText("Pause  (Space)")

    def pause(self):
        self.timer.stop()
        self.play_button.setText("Play  (Space)")

    def _tick(self):
        self.index = (self.index + 1) % max(len(self.clip.images), 1)
        self._show()

    def toggle_span(self):
        self.span = SPANS[self.span == SPANS[0]]
        other = SPANS[self.span == SPANS[0]]
        self.more_button.setText(f"Show {other} seconds  (+)")
        if self.clip:
            self.go(self.clip.first)

    def _clicked(self, i):
        self.pause()
        self.index = steps(self.span)[i]
        self._look()

    def _pointed(self, spot):
        self.pause()
        self.ball_marked.emit(self.time_s, spot)
        self.rest.start()

    def set_marks(self, marks):
        """The user's ball marks as [(time_s, x, y)]."""
        self.marks = {round(t * FPS): (x, y) for t, x, y in marks}
        self._show()

    def _slid(self, number):
        if number != self.number:
            self.go(number)

    def _arrived(self, clip):
        if clip is self.clip:
            self._show()

    def _sharpened(self, pictures, number, image):
        if pictures is not self.pictures:        # of the match that was open before
            return
        self.sharp = number, image
        if self.clip and number == self.number:
            self._show()

    def _show(self):
        clip = self.clip
        for button in (self.play_button, self.more_button, self.add_button, self.slider):
            button.setEnabled(clip is not None)
        if not clip:
            self.picture.show_image(None)
            self.strip.show_images([], [], None)
            self.when.setText("")
            self.back_button.hide()
            self._tell_who(None)
            return
        images = clip.images                     # the reading thread may start a new list at any time
        if clip.done and images:                                       # the video may end within these seconds
            self.index = min(self.index, len(images) - 1)
        image = images[self.index] if self.index < len(images) else None
        if self.sharp and self.sharp[0] == self.number and not self.timer.isActive():
            image = self.sharp[1]
        first = self.index == 0
        self.picture.say("No picture: the video ends here, or cannot be read here." if clip.done else "Loading")
        people = self.who.at(self.number) if self.who_button.isChecked() and (image is not None or not clip.done) else None
        if people and self.squad:
            people.labels = self.squad.labels(self.number, people.names)
        self.picture.sought = self.sought
        self.picture.show_image(image, clip.ball if first else None, clip.player if first else None,
                                self.marks.get(self.number), people)
        self._tell_who(people)
        places = [i for i in steps(self.span) if not clip.done or i < len(images)]
        near = max((n for n, i in enumerate(places) if i <= self.index), default=None)
        self.strip.show_images([images[i] if i < len(images) else None for i in places],
                               [f"+{i / FPS:.1f} s" if i else clock(clip.first / FPS) for i in places], near)
        self.when.setText(self._where())
        self.back_button.setVisible(bool(self.moment) and clip.first != round(self.moment["time_s"] * FPS))
        self.slider.blockSignals(True)
        self.slider.setValue(self.number)
        self.slider.blockSignals(False)

    def _tell_who(self, people):
        self.line.setText(self.why if self.who is None else "" if people is None else
                          in_words(people) if self.number < len(self.who) else "The analysis did not get this far.")
        self.seen.emit(people if self.placed else None)

    def _make_room(self):
        """The slider must not move with the length of the text, so there is always room for the longest one of this video."""
        end = clock(self.last / FPS)
        self.when.ensurePolished()               # else it does not have its font yet
        self.when.setFixedWidth(self.when.fontMetrics().horizontalAdvance(f"{end} of {end}  (59.9 s before the moment)") + 4)

    def _where(self):
        text = f"{clock(self.time_s)} of {clock(self.last / FPS)}"
        if self.moment:
            away = (self.number - round(self.moment["time_s"] * FPS)) / FPS
            if 0 < abs(away) < 60:               # farther it says nothing, and there is no room for it
                text += f"  ({abs(away):.1f} s {'after' if away > 0 else 'before'} the moment)"
        return text
