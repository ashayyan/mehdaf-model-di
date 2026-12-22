"""Count events per team and per player."""


def _new():
    return {"setpieces": {}}


def _add(table, e):
    row = table.setdefault(e["type"], {"total": 0, "successful": 0, "unsuccessful": 0})
    row["total"] += 1
    if e.get("success") is not None:
        row["successful" if e["success"] else "unsuccessful"] += 1
    if e["type"] in ("pass", "clearance"):
        for k in ("short", "medium", "long"):
            row[k] = row.get(k, 0) + (e.get("length") == k)
    if e["type"] == "shot":
        row["on_target"] = row.get("on_target", 0) + (e.get("on_target") is True)
        row["off_target"] = row.get("off_target", 0) + (e.get("on_target") is False)
        for k in ("goal", "saved", "blocked"):
            row[k] = row.get(k, 0) + (e.get("outcome") == k)
    if e.get("setpiece"):
        table["setpieces"][e["setpiece"]] = table["setpieces"].get(e["setpiece"], 0) + 1


def count_events(events):
    """Return {"teams": {team: counts}, "players": {(team, player): counts}}. Unknown team or player is None."""
    teams, players = {}, {}
    for e in events:
        _add(teams.setdefault(e.get("team"), _new()), e)
        _add(players.setdefault((e.get("team"), e.get("player")), _new()), e)
    return {"teams": teams, "players": players}
