"""Write events and counts to files.

CSV files start with a byte order mark, so that Excel reads every alphabet, and use the signs that Excel expects on this
PC. JSON files are the same everywhere.
"""

import csv
import json
import sys
from pathlib import Path

from onball.project import confidence, to_plain
from onball.running import shown
from onball.schema import HAS_LENGTH, HAS_SUCCESS, HAS_TARGET
from onball.squad import told

EVENT_COLUMNS = ("time", "seconds", "team", "player", "action", "length", "successful", "on target", "outcome",
                 "restart", "confidence", "source", "role", "metres along", "metres across")     # from the middle
COUNT_COLUMNS = ("team", "player", "counted", "total", "successful", "unsuccessful", "short", "medium", "long",
                 "on target", "off target", "goal", "saved", "blocked")


def clock(seconds):
    """754.26 -> 12:34.3"""
    tenths = round(seconds * 10)
    return f"{tenths // 600}:{tenths % 600 / 10:04.1f}"


def _yes_no(value):
    return None if value is None else "yes" if value else "no"


def _signs():
    """What stands between columns and before decimals. Excel takes both from the settings of Windows."""
    if sys.platform != "win32":
        return ",", "."
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Control Panel\International") as key:
            between, point = (winreg.QueryValueEx(key, name)[0] for name in ("sList", "sDecimal"))
    except OSError:
        return ",", "."
    return (between, point) if len(between) == len(point) == 1 else (",", ".")


def _write(path, columns, rows):
    between, point = _signs()
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=between)
        writer.writerow(columns)
        writer.writerows([str(v).replace(".", point) if isinstance(v, float) else v for v in row] for row in rows)


def to_csv(events, path):
    """One row per event. Blank means unknown or not asked for this action."""
    rows = []
    for e in events:
        sure = confidence(e)
        kind = e["type"]
        rows.append((clock(e["time_s"]), round(e["time_s"], 2), e["team"], e["player"], kind,
                     e["length"] if kind in HAS_LENGTH else None,
                     _yes_no(e["success"]) if kind in HAS_SUCCESS else None,
                     _yes_no(e["on_target"]) if kind in HAS_TARGET else None,
                     e["outcome"] if kind in HAS_TARGET else None, e["setpiece"],
                     None if sure is None else round(float(sure), 3), e["source"], e["role"], e["x_m"], e["y_m"]))
    _write(path, EVENT_COLUMNS, rows)


def to_json(events, path):
    Path(path).write_text(json.dumps(list(events), default=to_plain, ensure_ascii=False, indent=1), encoding="utf-8")


def _order(name):
    """Numbers by size, then names, then unknown."""
    return name is None, str(name).zfill(4)


def _count_rows(team, player, counts):
    for name, row in counts.items():
        if name == "setpieces":
            continue
        row = {k.replace("_", " "): v for k, v in row.items()}
        if name not in HAS_SUCCESS:
            row["successful"] = row["unsuccessful"] = None
        yield team, player, name, *(row.get(k) for k in COUNT_COLUMNS[3:])
    for name, total in counts["setpieces"].items():
        yield team, player, f"restart: {name}", total, *[None] * len(COUNT_COLUMNS[4:])


def _running_rows(team, player, numbers):
    return [(team, player, f"running: {text}", value, *[None] * len(COUNT_COLUMNS[4:])) for text, value in numbers]


def stats_to_csv(counts, path, running=None, players=()):
    """Write count_events(...): each team's totals (player "all"), then its players. Blank means not counted.

    running: {team: numbers} as from running.running(); they stand below the totals of the team.
    players: rows as from Squad.rows(); each stands below what the player did.
    """
    running, ran = running or {}, {(row["team"], row["label"]): row for row in players}
    rows = []
    for team in sorted({*counts["teams"], *running, *(team for team, _ in ran)}, key=_order):
        rows += _count_rows(team or "unknown", "all", counts["teams"].get(team, {"setpieces": {}}))
        rows += _running_rows(team, "all", shown(running[team]) if team in running else ())
        for owner, player in sorted({*counts["players"], *ran}, key=lambda k: _order(k[1])):
            if owner == team:
                rows += _count_rows(team or "unknown", player or "unknown", counts["players"].get((owner, player), {"setpieces": {}}))
                rows += _running_rows(team, player, told(ran[owner, player]) if (owner, player) in ran else ())
    _write(path, COUNT_COLUMNS, rows)
