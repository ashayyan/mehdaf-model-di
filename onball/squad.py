"""The players of a match by name: what the app and the user call them, and what each of them ran.

The names that names.py gives are numbers. Here each has a label, "A-7", that counts through the match, and the user can change it.
Who has the same label in both halves, or before and after a wrong cut, is one player, and what he ran is added up.
"""
import json
import os
import zlib
from pathlib import Path

import numpy as np

from .names import went_off
from .running import each
from .schema import FPS, FRAME_H, FRAME_W, automatic
from .shown import FINE, Shown

LAYOUT = 1                     # of the file; another number makes older files useless
ADDED = "minutes", "seen", "metres", "metres_seen", "off", "fast_runs", "sprints"
KEPT = {"team", "keeper", "half", "there", "sure", "label", "was"}
ENOUGH_MIN, ENOUGH = 1.0, 0.2  # who was in view for less than so many minutes, or this part of his time, gets no kilometres
LARGEST = 300                  # of his largest boxes, so many are looked at for a good view of him
NEAR = 6                       # so many images around an action its player is looked for
FREE = 0.1                     # no more than this part of him may be covered then


class Squad:
    """men: {name: what names.name() says of him, his label, and what he ran}. A change gives a new Squad.

    was: the name that his boxes have in the Shown. It is another one if somebody went off.
    play: ((first image, end), ...) of the times in which the match was played, or () if the user did not tell them. Without them
    the players who warm up, or stroll about in the break, may count as playing."""

    def __init__(self, men, stamp, play=()):
        self.men, self.stamp, self.play = men, stamp, tuple((int(a), int(b)) for a, b in play)

    @classmethod
    def of(cls, who, men):
        """who: a Shown with the names; men: as from names.name()."""
        order = sorted(men, key=lambda i: (men[i]["half"], not men[i]["keeper"], i))
        team = {t: [i for i in order if men[i]["team"] == t] for t in "AB"}
        men = {int(i): {**men[i], "label": f"{men[i]['team']}-{team[men[i]['team']].index(i) + 1}", "was": int(i)} for i in order}
        return cls(_with_numbers(who, men), _stamp(who))

    @property
    def changed(self):
        """Whether the user said of anybody that he went off."""
        return any(i != m["was"] for i, m in self.men.items())

    def twice(self, team, label):
        """Whether this is the name of two who play at the same time."""
        there = sorted(m["there"] for m in self.men.values() if (m["team"], m["label"]) == (team, label))
        return any(b > c for (_, b), (c, _) in zip(there, there[1:]))

    def labels(self, image, names):
        """The labels of these names of a Shown in that image; "" for nobody."""
        now = {m["was"]: m["label"] for m in self.men.values() if m["there"][0] <= image < m["there"][1]}
        return [now.get(int(name), "") for name in names]

    def rows(self):
        """One dict for each player who was seen: team, label, keeper, and what each() says of him. metres and off are None if
        that is not known well enough: of keepers, who are seldom in view, and of players who hardly were."""
        found = {}
        for man in self.men.values():
            if "minutes" in man:
                found.setdefault((man["team"], man["label"]), []).append(man)
        rows = []
        for (team, label), men in found.items():
            row = dict(team=team, label=label, keeper=sum(m["minutes"] * (1 if m["keeper"] else -1) for m in men) > 0,
                       top_speed=max(m["top_speed"] for m in men), **{k: sum(m[k] for m in men) for k in ADDED})
            if row["keeper"] or row["seen"] < max(ENOUGH_MIN, ENOUGH * row["minutes"]):
                row["metres"] = row["off"] = None
            rows.append(row)
        return sorted(rows, key=lambda row: row["team"])

    def during(self, who, play):
        """The same, but only these times of the film are the match: ((first image, end), ...), or () for all of it."""
        return Squad(_with_numbers(who, self.men, play), self.stamp, play)

    def teams(self):
        """What each team ran in the match, as from running.running() but of the players with a name; None if its times are not known."""
        if not self.play:
            return None
        teams, long = {}, sum(b - a for a, b in self.play) / FPS / 60
        for man in self.men.values():
            if man.get("seen"):
                row = teams.setdefault(man["team"], dict(minutes=0.0, metres=0.0, seen=0.0, top_speed=0.0, fast_runs=0, sprints=0))
                for key, his in (("minutes", "seen"), ("metres", "metres_seen"), ("fast_runs", "fast_runs"), ("sprints", "sprints")):
                    row[key] += man[his]
                row["top_speed"] = max(row["top_speed"], man["top_speed"])
        for row in teams.values():
            row["seen"] = row["minutes"] / long
        return dict(sorted(teams.items()))

    def named(self, players, label):
        """The same, but all these (team, label) are called `label`."""
        men = {i: dict(m, label=label) if (m["team"], m["label"]) in players else m for i, m in self.men.items()}
        return Squad(men, self.stamp, self.play)

    def with_names(self, given):
        """The same with names that the user gave to actions: {(team, label): name}. Two who play at the same time are never one:
        a name that would do that is left out, and if none is left this is the same Squad."""
        squad = self
        for (team, label), name in given.items():
            now = [m["there"] for m in squad.men.values() if (m["team"], m["label"]) == (team, name)]
            his = [m["there"] for m in squad.men.values() if (m["team"], m["label"]) == (team, label)]
            if not any(_meet(a, b) for a in now for b in his):
                squad = squad.named({(team, label)}, name)
        return squad

    def went_off(self, who, team, label, image):
        """He went off at that image of the film, and somebody came in for him. Returns the new Squad and the label of who came in.

        Who went off does not come back: what had his name in a later half is that of the other one too.
        ValueError if he does not play then."""
        image = int(image)
        his = {i: m["there"] for i, m in self.men.items() if (m["team"], m["label"]) == (team, label)}
        man = next((i for i, (first, end) in his.items() if first < image < end), None)
        later = [i for i, (first, _) in his.items() if first >= image]
        if man is None and len(later) in (0, len(his)):
            raise ValueError("he does not play then")
        used, k = {m["label"] for m in self.men.values()}, sum(m["team"] == team for m in self.men.values()) + 1
        while f"{team}-{k}" in used:
            k += 1
        men = dict(self.men)
        if man is not None:
            _, men = went_off(np.zeros(0, int), np.zeros(0, int), men, man, image)
            later.append(max(men))
        for i in later:
            men[i] = dict(men[i], label=f"{team}-{k}")
        return Squad(_with_numbers(who, men, self.play), self.stamp, self.play), f"{team}-{k}"

    def carry(self, who, old, before):
        """This squad of a new analysis with what the user said about an earlier one: `old`, or None, and `before`, its Shown.

        If nothing is new, that is everything. Otherwise a player gets the name that most of his boxes had then, if the user gave it
        or made one of several players with it. If two at the same time would get it, only the one with more such boxes does.
        Who went off when has to be told again."""
        if old is None:
            return self
        if old.stamp == self.stamp:
            return Squad(_with_numbers(who, old.men, old.play), self.stamp, old.play)
        rows, at = _same_boxes(who, before)
        was, names = _names(before, old.men)[at], who.name[rows]
        votes = []
        for i in self.men:
            found, count = np.unique(was[(names == i) & (was >= 0)], return_counts=True)
            if len(found):
                votes.append((int(count.max()), i, old.men[int(found[count.argmax()])]))
        all_labels = [(m["team"], m["label"]) for m in old.men.values()]
        men, got = dict(self.men), {}                 # got: {(team, label) then: [men now]}
        for _, i, then in sorted(votes, key=lambda vote: -vote[0]):
            key = then["team"], then["label"]
            if automatic(key[1]) and all_labels.count(key) < 2:
                continue
            others = got.setdefault(key, [])
            if any(_meet(men[i]["there"], men[k]["there"]) for k in others):
                continue
            # A label of the app may be that of somebody else now, so these get the one that the first of them has.
            label = men[others[0]]["label"] if others else men[i]["label"] if automatic(key[1]) else key[1]
            men[i] = dict(men[i], label=label)
            others.append(i)
        new = Squad(men, self.stamp)
        return new.during(who, old.play) if old.play else new

    def now_called(self, who, old, before):
        """A function that tells how this squad calls the player whom an earlier one, `old` with its Shown `before`, called `player`:
        called(team, player, time_s) -> label, or None if that is not known."""
        if old is None or before is None:
            return lambda team, player, time_s: None
        rows, at = _same_boxes(who, before)
        now, names = dict(zip(at.tolist(), rows.tolist())), _names(before, old.men)

        def called(team, player, time_s):
            image = round(time_s * FPS)
            his = [i for i, m in old.men.items() if (m["team"], m["label"]) == (team, player)]
            for t in sorted(range(max(image - NEAR, 0), min(image + NEAR + 1, len(before), len(who))), key=lambda t: abs(t - image)):
                for row in range(before.ends[t] - before.count[t], before.ends[t]):
                    if names[row] in his and row in now:
                        man = int(who.name[now[row]])
                        label = self.labels(t, [man])[0]
                        if label and any(m["team"] == team and m["was"] == man for m in self.men.values()):
                            return label
            return None
        return called

    def relabel(self, events, carried):
        """Give events with the labels of this squad those that carry() made of it."""
        for e in events:
            image = round(e["time_s"] * FPS)
            man = next((i for i, m in self.men.items() if (m["team"], m["label"]) == (e["team"], e["player"])
                        and m["there"][0] <= image < m["there"][1]), None)
            if man is not None:
                e["player"] = carried.labels(image, [man])[0] or e["player"]

    def best_view(self, who, team, label):
        """An image in which this player is seen large and free, or None if he never is seen."""
        names = _names(who, self.men)
        his = np.flatnonzero(np.isin(names, [i for i, m in self.men.items() if (m["team"], m["label"]) == (team, label)]))
        if not len(his):
            return None
        x0, y0, x1, y1 = (who.box / FINE).T
        whole = (x0[his] > 2) & (y0[his] > 2) & (x1[his] < FRAME_W - 2) & (y1[his] < FRAME_H - 2)
        his = his[whole] if whole.any() else his
        largest = his[np.argsort(y0[his] - y1[his], kind="stable")[:LARGEST]]
        for row in largest:
            image = int(np.searchsorted(who.ends, row, "right"))
            others = np.arange(who.ends[image] - who.count[image], who.ends[image])
            others = others[others != row]
            wide = np.minimum(x1[others], x1[row]) - np.maximum(x0[others], x0[row])
            high = np.minimum(y1[others], y1[row]) - np.maximum(y0[others], y0[row])
            if (np.maximum(wide, 0) * np.maximum(high, 0)).sum() <= FREE * (x1[row] - x0[row]) * (y1[row] - y0[row]):
                return image
        return int(np.searchsorted(who.ends, largest[0], "right"))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        try:
            part.write_text(json.dumps(dict(layout=LAYOUT, stamp=self.stamp, play=self.play,
                                            men=[dict(m, name=i) for i, m in self.men.items()]), ensure_ascii=False), "utf-8")
            os.replace(part, path)
        except BaseException:
            part.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path, who):
        """What save() wrote, or None if it is missing, broken, or not about the names in this Shown."""
        try:
            kept = json.loads(Path(path).read_text("utf-8"))
            if kept["layout"] != LAYOUT or kept["stamp"] != _stamp(who):
                return None
            men = {m.pop("name"): dict(m, there=tuple(m["there"])) for m in kept["men"]}
            return cls(men, kept["stamp"], kept.get("play", ())) if all(KEPT <= set(m) for m in men.values()) else None
        except Exception:                      # half a file can raise anything
            return None


def told(row):
    """[(text, value)] of what rows() says of a player, as people read it. None: it is not known well enough."""
    km, share = row["metres"], row["seen"] / max(row["minutes"], 1e-9)
    return [("minutes", round(row["minutes"])), ("km", None if km is None else round(km / 1000, 2)),
            ("km may be off by", None if km is None else round(row["off"] / 1000, 2)),
            ("km in 90 minutes", None if km is None else round(km / row["minutes"] * 90 / 1000, 1)),
            ("top km/h", round(row["top_speed"], 1)), ("fast runs seen", row["fast_runs"]), ("sprints seen", row["sprints"]),
            ("% of the time in view", round(100 * share))]


def _stamp(who):
    """Tells whether a file of names belongs to this Shown."""
    return zlib.crc32(who.name.tobytes(), len(who))


def _meet(a, b):
    """Whether two times (first, end) have an image in common."""
    return a[0] < b[1] and b[0] < a[1]


def _same_boxes(who, before):
    """(rows of who, rows of before): the boxes that both have."""
    now, then = _marks(who), _marks(before)
    if not len(then):
        return np.zeros(0, int), np.zeros(0, int)
    order = np.argsort(then, kind="stable")
    at = order[np.minimum(np.searchsorted(then[order], now), len(then) - 1)]
    same = np.flatnonzero(then[at] == now)
    return same, at[same]


def _marks(who):
    """A number for each box that is the same if nearly the same box is in the same image of another Shown."""
    image = np.repeat(np.arange(len(who)), who.count).astype(np.int64)
    x, y = ((who.box[:, 0] + who.box[:, 2]).astype(np.int64) >> 7) + 512, (who.box[:, 3].astype(np.int64) >> 6) + 512    # 4 pixels
    return (image << 24) + (np.clip(x, 0, 4095) << 12) + np.clip(y, 0, 4095)


def _names(who, men):
    """The name of each box, with who came in for others."""
    names, image = who.name.astype(int), np.repeat(np.arange(len(who)), who.count)
    out = np.full(len(names), -1)
    for i, man in men.items():
        out[(names == man["was"]) & (man["there"][0] <= image) & (image < man["there"][1])] = i
    return out


def _with_numbers(who, men, play=()):
    """The same men with what each of them ran. Outside the times of the match nobody is of a team, so the game is not on."""
    team = who.team
    if len(play):
        image = np.repeat(np.arange(len(who)), who.count)
        team = np.where(np.any([(a <= image) & (image < b) for a, b in play], 0), team, -1).astype(team.dtype)
    ran = each(Shown(who.count, who.pitch, who.box, who.role, team, who.place, _names(who, men)), men)
    bare = {i: {k: v for k, v in m.items() if k in KEPT} for i, m in men.items()}
    return {i: {**m, **ran.get(i, {})} for i, m in bare.items()}
