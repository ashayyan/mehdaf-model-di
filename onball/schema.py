"""The questions every event answers, the allowed answers, and the definitions behind them."""

import re

FPS = 12.5                       # images analysed per second
FRAME_W, FRAME_H = 640, 360      # working image
CROP = 128                       # sharp square around the ball
OVER_W, OVER_H = 200, 112        # small view of the whole image

ACTIONS = ("pass", "shot", "clearance", "interception", "tackle", "carry", "block", "save")
LENGTHS = ("short", "medium", "long")
OUTCOMES = ("goal", "saved", "blocked", "off_target")
ROLES = ("keeper",)               # of who acts; None: an outfield player, or not known
RESTARTS = ("kickoff", "goal_kick", "free_kick", "corner", "throw_in", "penalty")
KINDS = ("player", "keeper", "referee", "outside")    # what the finder says somebody is, in the order of its answer

HAS_LENGTH = frozenset({"pass", "clearance"})
HAS_SUCCESS = frozenset({"pass", "carry", "tackle"})
HAS_TARGET = frozenset({"shot"})
HAS_RESTART = frozenset({"pass", "shot"})

MEDIUM_M, LONG_M = 15.0, 30.0    # short < 15 m <= medium < 30 m <= long

# x_m, y_m: place on the pitch in metres from its middle; y grows away from the camera, None if ball or pitch was not found
FIELDS = dict(id=None, type=None, time_s=None, end_s=None, team=None, player=None, length=None, success=None,
              outcome=None, on_target=None, setpiece=None, x=None, y=None, x_m=None,
              y_m=None, role=None, probs=None, source="user")
_OPTIONS = {"type": ACTIONS, "length": LENGTHS, "outcome": OUTCOMES, "setpiece": RESTARTS, "role": ROLES,
            "source": ("model", "user", "sim")}


def automatic(player):
    """Whether the app gave this name to a player: "A-7". Another analysis may give it to somebody else."""
    return bool(player and re.fullmatch(r"[AB]-\d+", player))


def length_label(metres):
    return "short" if metres < MEDIUM_M else "medium" if metres < LONG_M else "long"


def new_event(type, time_s, **fields):
    """Build an event. None means unknown. Raises ValueError for anything outside the schema."""
    event = dict(FIELDS, type=type, time_s=float(time_s), probs={})
    for key, value in fields.items():
        if key not in FIELDS:
            raise ValueError(f"unknown event field: {key}")
        event[key] = dict(value) if key == "probs" and value else value if key != "probs" else {}
    for key, allowed in _OPTIONS.items():
        value = event[key]
        if value not in allowed and not (value is None and key not in ("type", "source")):
            raise ValueError(f"{key} must be one of {', '.join(allowed)}, not {value!r}")
    return event
