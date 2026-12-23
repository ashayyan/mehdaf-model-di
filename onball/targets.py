"""What each image of a match should be answered, from its events."""
import numpy as np

from .schema import ACTIONS, FPS, LENGTHS, RESTARTS

SURE = 0.6                     # a restart of None that is less sure than this means "not known" and not "open play"
RARE = ("shot", "save", "block", "clearance", "interception", "tackle", "pass", "carry")


def event_targets(events, n):
    """Per-image answers. action 0 = nothing; -1 anywhere else = do not train on this."""
    t = dict(action=np.zeros(n, np.int8), offset=np.zeros(n, np.float32),
             **{k: np.full(n, -1, np.int8) for k in ("length", "success", "on_target", "restart")})

    def put(at, e, centre):
        t["action"][at], t["offset"][at] = 1 + ACTIONS.index(e["type"]), (centre - at) / FPS
        t["length"][at] = -1 if e["length"] is None else LENGTHS.index(e["length"])
        t["success"][at] = -1 if e["success"] is None or e["type"] not in ("pass", "carry", "tackle") else e["success"]
        t["on_target"][at] = -1 if e["on_target"] is None else e["on_target"]
        if e["type"] in ("pass", "shot"):
            sure = (e.get("probs") or {}).get("setpiece", 1) >= SURE
            t["restart"][at] = 1 + RESTARTS.index(e["setpiece"]) if e["setpiece"] is not None else 0 if sure else -1

    events = sorted((e for e in events if 0 <= e["frame"] < n), key=lambda e: RARE.index(e["type"]))
    for e in events:            # own image first, or the nearest free one when two actions share it
        for at in (e["frame"], e["frame"] + 1, e["frame"] - 1):
            if 0 <= at < n and t["action"][at] == 0:
                put(at, e, e["frame"])
                break
    for e in events:
        for at in (e["frame"] - 1, e["frame"] + 1):
            if 0 <= at < n and t["action"][at] == 0:
                put(at, e, e["frame"])
    return t
