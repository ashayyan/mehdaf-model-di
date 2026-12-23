"""Write events and counts to files. CSV files start with a byte order mark so that Excel reads every alphabet."""

import csv
import json
from pathlib import Path

from onball.project import confidence, to_plain
from onball.schema import HAS_LENGTH, HAS_SUCCESS, HAS_TARGET

EVENT_COLUMNS = ("time", "seconds", "team", "player", "action", "length", "successful", "on target", "outcome",
                 "restart", "confidence", "source")
COUNT_COLUMNS = ("team", "player", "counted", "total", "successful", "unsuccessful", "short", "medium", "long",
                 "on target", "off target", "goal", "saved", "blocked")


def clock(seconds):
    """754.26 -> 12:34.3"""
    tenths = round(seconds * 10)
    return f"{tenths // 600}:{tenths % 600 / 10:04.1f}"


def _yes_no(value):
    return None if value is None else "yes" if value else "no"


def _write(path, columns, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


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
                     None if sure is None else f"{sure:.3f}", e["source"]))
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


def stats_to_csv(counts, path):
    """Write count_events(...): each team's totals (player "all"), then its players. Blank means not counted."""
    rows = []
    for team in sorted(counts["teams"], key=_order):
        rows += _count_rows(team or "unknown", "all", counts["teams"][team])
        for owner, player in sorted(counts["players"], key=lambda k: _order(k[1])):
            if owner == team:
                rows += _count_rows(team or "unknown", player or "unknown", counts["players"][owner, player])
    _write(path, COUNT_COLUMNS, rows)
