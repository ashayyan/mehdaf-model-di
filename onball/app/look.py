"""Colours, style and the plain words used everywhere in the app."""
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPen, QPixmap

BACK, PANEL, RAISED, LINE = "#14171c", "#1c2128", "#2b333e", "#3d4754"
TEXT, SOFT, ACCENT, ON_ACCENT, WARN, BALL = "#eceff3", "#aab4c1", "#6cb2ff", "#0b1626", "#ffc04d", "#ffe14d"

REFEREE, BESIDE, STRANGER = "#ffe14d", "#a4acb6", "#ffffff"       # who is who; a stranger is a player whose team is not known
DARK = "#000000"
SHIRTS = "#d58cff", "#5fe3c0"    # for teams A and B while their colours are not known: hardly anybody wears these

UNSURE = 0.6                     # below this the app says that it is not sure
ACTIONS = {"pass": "Pass", "shot": "Shot", "clearance": "Clearance", "interception": "Interception",
           "tackle": "Tackle", "carry": "Carry", "block": "Block", "save": "Save"}

STYLE = f"""
QWidget {{ background: {BACK}; color: {TEXT}; font-size: 13px; }}
QLabel {{ background: transparent; }}
QLabel[soft="true"] {{ color: {SOFT}; }}
QLabel[big="true"] {{ font-size: 17px; font-weight: 600; }}
QLabel[warn="true"] {{ color: {WARN}; }}
QPushButton, QToolButton, QComboBox, QLineEdit {{
    background: {RAISED}; border: 1px solid {LINE}; border-radius: 5px; padding: 4px 10px; min-height: 20px; }}
QPushButton:hover, QToolButton:hover, QComboBox:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {LINE}; }}
QPushButton:checked {{ background: #29466a; border-color: {ACCENT}; }}
QPushButton:disabled, QToolButton:disabled, QComboBox:disabled, QLineEdit:disabled {{
    color: #7d8794; background: {PANEL}; border-color: {RAISED}; }}
QPushButton[answer="true"] {{ text-align: left; padding: 3px 5px; }}
QPushButton[tight="true"] {{ font-size: 12px; }}
QPushButton[state="guess"] {{ border: 2px dashed {ACCENT}; padding: 2px 4px; }}
QPushButton[state="mine"], QPushButton[main="true"] {{
    background: {ACCENT}; color: {ON_ACCENT}; border-color: {ACCENT}; font-weight: 600; }}
QPushButton[main="true"]:disabled {{ background: {PANEL}; color: #7d8794; border-color: {RAISED}; }}
QLineEdit:focus {{ border: 2px solid {ACCENT}; padding: 3px 9px; }}
QToolButton {{ padding-right: 26px; }}
QToolButton::menu-button {{ border: 0; border-left: 1px solid {LINE}; width: 20px; }}
QComboBox::drop-down {{ border: 0; width: 22px; }}
QComboBox::down-arrow {{ width: 0; height: 0; margin-right: 8px; border-top: 5px solid {SOFT};
    border-left: 4px solid {RAISED}; border-right: 4px solid {RAISED}; }}
QScrollArea {{ border: 0; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 4px; min-height: 28px; margin: 1px; }}
QScrollBar::handle:vertical:hover {{ background: {SOFT}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: none; height: 0; }}
QMenu, QToolTip, QComboBox QAbstractItemView {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; }}
QMenu::item:selected, QComboBox QAbstractItemView::item:selected {{ background: {ACCENT}; color: {ON_ACCENT}; }}
QTabWidget::pane {{ border: 0; border-top: 1px solid {LINE}; }}
QTabBar::tab {{ background: transparent; color: {SOFT}; padding: 7px 18px; border-bottom: 3px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; font-weight: 600; border-bottom-color: {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTableWidget {{ background: {PANEL}; alternate-background-color: #20262e; border: 1px solid {LINE};
    border-radius: 5px; gridline-color: transparent; selection-background-color: #29466a;
    selection-color: {TEXT}; }}
QHeaderView::section {{ background: {PANEL}; color: {SOFT}; border: 0; border-bottom: 1px solid {LINE}; padding: 5px; }}
QProgressBar {{ background: {RAISED}; border: 0; border-radius: 4px; max-height: 8px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QSlider::groove:horizontal {{ background: {RAISED}; height: 6px; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {LINE}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 12px; margin: -5px 0; border-radius: 6px; }}
QFrame#banner {{ background: #3a2f16; border: 1px solid {WARN}; border-radius: 5px; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 6px; }}
"""


def dress(app):
    """Give the whole application its dark look, once."""
    if app.styleSheet() == STYLE:
        return
    app.setStyle("Fusion")
    palette = QPalette(QColor(RAISED), QColor(BACK))
    for role, colour in ((QPalette.ColorRole.Base, PANEL), (QPalette.ColorRole.Text, TEXT),
                         (QPalette.ColorRole.PlaceholderText, SOFT), (QPalette.ColorRole.Highlight, ACCENT),
                         (QPalette.ColorRole.HighlightedText, ON_ACCENT), (QPalette.ColorRole.Link, ACCENT)):
        palette.setColor(role, QColor(colour))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)


def mark(widget, **properties):
    """Set style properties and redraw."""
    for name, value in properties.items():
        widget.setProperty(name, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    return widget


def _tile(width, height, fill, line, text="", ink=TEXT):
    """A small rounded tile, drawn at double size for sharp screens."""
    pixmap = QPixmap(width * 2, height * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(fill))
    p.setPen(QPen(QColor(line), 1))
    p.drawRoundedRect(QRectF(0.5, 0.5, width - 1, height - 1), 3, 3)
    font = QFont(p.font())
    font.setPixelSize(11)
    font.setBold(True)
    p.setFont(font)
    p.setPen(QColor(ink))
    p.drawText(QRectF(0, 0, width, height), Qt.AlignmentFlag.AlignCenter, text)
    p.end()
    icon = QIcon(pixmap)
    icon.addPixmap(pixmap, QIcon.Mode.Selected)          # keeps its colour in the selected row
    return icon


def key_icon(key):
    """The key to press, as a small key cap."""
    return _tile(18, 18, BACK, SOFT, key)


def swatch(colour, letter=""):
    """A square in the team's shirt colour. Grey while the colour is not known."""
    fill = QColor(colour or LINE)
    dark = fill.lightnessF() > 0.55
    return _tile(18, 18, fill.name(), TEXT, letter, ON_ACCENT if dark else TEXT)


def no_swatch():
    """Empty, so that names with and without a team line up."""
    return _tile(18, 18, "transparent", "transparent")


def of_whom(role, team, colours):
    """The colour in which somebody is drawn. role and team as in onball.shown; colours = {"A": shirt colour or None, "B": ...}."""
    if role in ("referee", "outside"):
        return REFEREE if role == "referee" else BESIDE
    return STRANGER if no_team(role, team) else colours.get("AB"[team]) or SHIRTS[team]


def no_team(role, team):
    """Whether somebody plays, but nobody knows for whom."""
    return role in ("player", "keeper") and team < 0


def edge(colour):
    """What goes around a colour so that it shows on grass and on white: dark, or light if the colour is dark itself."""
    return TEXT if QColor(colour).lightnessF() < 0.4 else DARK


def percent(sure):
    return "" if sure is None else f"{sure:.0%} sure"
