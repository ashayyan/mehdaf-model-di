"""The user's videos, events and labels in one SQLite file. Every change is on disk before the call returns."""

import json
import os
import random
import sqlite3
import threading
from collections import Counter
from pathlib import Path

from onball.schema import FIELDS, FPS, automatic, new_event

STATUSES = ("candidate", "confirmed", "rejected")
SAME_S = 0.5                     # same action within this time: the same event
RANDOM_EVERY = 5                 # one in five queued events is random, so confident mistakes are seen too

_TABLES = """
CREATE TABLE IF NOT EXISTS video (id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS event (
    id INTEGER PRIMARY KEY AUTOINCREMENT, video_id INTEGER NOT NULL REFERENCES video, status TEXT NOT NULL,
    named INTEGER NOT NULL DEFAULT 0,   -- the user gave the player this name
    model_type TEXT, model_time_s REAL, -- what the model proposed, before any correction
    body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS event_video ON event (video_id);
CREATE TABLE IF NOT EXISTS reviewed (video_id INTEGER NOT NULL REFERENCES video, start_s REAL, end_s REAL);
CREATE TABLE IF NOT EXISTS ball (video_id INTEGER NOT NULL REFERENCES video, time_s REAL, x REAL, y REAL);
"""


def to_plain(value):
    """Turn a NumPy number into a Python one, for json.dumps(default=...)."""
    return value.item()


def confidence(event):
    """Probability of the event's action, or None if there is none. Reads probs[action], else probs["type"]."""
    probs = event.get("probs") or {}
    return probs.get(event["type"], probs.get("type"))


def _player(name):
    """One spelling per player: 7, "7" and " 7 " are the same one, and empty text means unknown."""
    return None if name is None else str(name).strip() or None


def _checked(event):
    fields = {k: v for k, v in event.items() if k not in ("id", "status")}
    return new_event(**dict(fields, player=_player(event.get("player"))))


def _body(event):
    return json.dumps(event, default=to_plain, ensure_ascii=False)


def _put_back(row):
    """What stores an event's row as it was."""
    return f"REPLACE INTO event VALUES ({', '.join('?' * len(row))})", row


class Project:
    """Safe to share between threads: one connection, one lock, short transactions."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._undo = []          # per change: the [(sql, values)] that take it back
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(_TABLES)

    def close(self):
        with self._lock:
            self._db.close()

    # Videos

    def add_video(self, path):
        """Return the video's id. A video already in the project keeps its id."""
        path = os.path.abspath(path)
        with self._lock, self._db:
            known = self._find_video(path)
            return known or self._db.execute("INSERT INTO video (path) VALUES (?)", (path,)).lastrowid

    def videos(self):
        with self._lock:
            return [{"id": i, "path": p} for i, p in self._db.execute("SELECT id, path FROM video ORDER BY id")]

    def set_video_path(self, video_id, path):
        """Tell the project where a moved video is now.

        If the file was added as a new video meanwhile and the user did nothing with it yet, that video goes away.
        Returns its id then, else None.
        """
        path = os.path.abspath(path)
        with self._lock, self._db:
            self._need_video(video_id)
            other = self._find_video(path)
            if other == video_id:
                other = None
            if other is not None:
                if self.has_answers(other):
                    raise ValueError(f"another video in this project already uses {path}")
                self._db.execute("DELETE FROM event WHERE video_id=?", (other,))
                self._db.execute("DELETE FROM video WHERE id=?", (other,))
            self._db.execute("UPDATE video SET path=? WHERE id=?", (path, video_id))
            return other

    def has_answers(self, video_id):
        """Whether the user did anything with this video."""
        with self._lock:
            return bool(self._db.execute(
                "SELECT 1 FROM event WHERE video_id=? AND (status != 'candidate' OR named) "
                "UNION SELECT 1 FROM reviewed WHERE video_id=? UNION SELECT 1 FROM ball WHERE video_id=?",
                (video_id,) * 3).fetchone())

    def _find_video(self, path):
        same = [v["id"] for v in self.videos() if os.path.normcase(v["path"]) == os.path.normcase(path)]
        return same[0] if same else None

    def _need_video(self, video_id):
        if not self._db.execute("SELECT 1 FROM video WHERE id=?", (video_id,)).fetchone():
            raise ValueError(f"no video {video_id} in this project")

    # Events

    def events(self, video_id, status=None):
        """Events in time order, each with its "id" and "status". No status given means all, rejected ones too."""
        if status not in (None, *STATUSES):
            raise ValueError(f"status must be one of {', '.join(STATUSES)}, not {status!r}")
        with self._lock:
            rows = self._db.execute("SELECT id, status, body FROM event WHERE video_id=? AND status=ifnull(?, status)",
                                    (video_id, status)).fetchall()
        return sorted((dict({**FIELDS, **json.loads(body)}, id=i, status=s) for i, s, body in rows),
                      key=lambda e: (e["time_s"], e["id"]))

    def add_events(self, video_id, events, fits=None, called=None):
        """Store a new analysis. It replaces the old candidates and leaves everything the user answered.

        A proposal for a moment the user already answered, or in seconds where the user saw everything, is dropped.
        One that matches an old candidate keeps its id. Names that the user gave to players go over to the new events.
        An answered moment gets the place and the keeper's role if it has none yet, and a new label if its player has only that of
        an earlier analysis. It is otherwise left as it is. Returns {(team, player): name} of the names that went over.

        fits((team, player), name) may refuse a name. called(team, player, time_s) tells what a player is called now who only had a
        label of an earlier analysis, or None; without it such a label stays where no proposal has a new one.
        """
        events = [_checked(e) for e in events]
        with self._lock, self._db:
            self._need_video(video_id)
            seen = [(start + SAME_S, end - SAME_S) for start, end in self.reviewed(video_id)]
            old, kept, places = set(), set(), {}     # places: (action, half second) -> [(time, event id)]
            named, names = {}, {}    # event id -> name the user gave; (team, player) now -> how often it had which name
            for i, status, by_user, *proposed, body in self._db.execute(
                    "SELECT id, status, named, model_type, model_time_s, body FROM event WHERE video_id=?",
                    (video_id,)):
                (old if status == "candidate" else kept).add(i)
                now = json.loads(body)
                if by_user and not automatic(now["player"]):
                    named[i] = now["player"]
                for kind, t in {(now["type"], now["time_s"]), tuple(proposed)}:
                    if kind:
                        places.setdefault((kind, t // SAME_S), []).append((t, i))
            new, answered, unnamed, gave = [], {}, old - set(named), {}
            for e in events:
                kind, time_s = e["type"], e["time_s"]
                slot = time_s // SAME_S
                same = [i for s in (slot - 1, slot, slot + 1) for t, i in places.get((kind, s), ())
                        if abs(t - time_s) <= SAME_S]
                if e["player"]:
                    names.setdefault((e["team"], e["player"]), Counter()).update(
                        named.get(i) for i in same if i in named or i in unnamed)
                for i in kept.intersection(same):
                    answered[i] = e
                if not kept.isdisjoint(same) or any(start < time_s < end for start, end in seen):
                    continue
                match = next((i for i in same if i in old), None)
                old.discard(match)
                new.append((match, e))
            most = {who: max(votes, key=lambda n: (votes[n], n is not None), default=None)     # one stray moment must not rename
                    for who, votes in names.items()}                                           # a player
            for who in sorted(most, key=lambda who: -names[who][most[who]]):
                if most[who] is not None and (fits is None or fits(who, most[who])):
                    gave[who] = most[who]
            for i in kept:
                self._complete(i, answered.get(i), gave, called)
            for match, e in new:
                name = gave.get((e["team"], e["player"]))
                by_user = match in named or name is not None
                if by_user:
                    e = dict(e, player=named.get(match, name))
                row = by_user, e["type"], e["time_s"], _body(e)
                if match:
                    self._db.execute("UPDATE event SET named=?, model_type=?, model_time_s=?, body=? WHERE id=?",
                                     (*row, match))
                else:
                    self._db.execute("INSERT INTO event (video_id, status, named, model_type, model_time_s, body) "
                                     "VALUES (?, 'candidate', ?, ?, ?, ?)", (video_id, *row))
            self._db.executemany("DELETE FROM event WHERE id=?", [(i,) for i in old])
            return gave

    def _complete(self, event_id, found, gave, called):
        """Give an answered event what only a newer analysis knows. A role belongs to one man, so the team must be the same."""
        body = json.loads(self._db.execute("SELECT body FROM event WHERE id=?", (event_id,)).fetchone()[0])
        team, player = body.get("team"), body.get("player")
        if found and body.get("x_m") is None:
            body.update(x_m=found["x_m"], y_m=found["y_m"])
        if found and body.get("role") is None and team == found["team"]:
            body["role"] = found["role"]
        if automatic(player):
            if found and found["player"] and team == found["team"]:
                body["player"] = gave.get((team, found["player"]), found["player"])
            elif called:
                now = called(team, player, body["time_s"])
                body["player"] = gave.get((team, now), now)
        self._db.execute("UPDATE event SET body=? WHERE id=?", (_body(body), event_id))

    def save_label(self, event_id, video_id, event):
        """Store the user's answer as confirmed and return its id. None as event_id adds a new event.

        If a new analysis removed the candidate meanwhile, the label is stored all the same.
        """
        body = _body(_checked(event))
        with self._lock:
            before = self._row(event_id)
            with self._db:
                self._need_video(video_id)
                if before is None:
                    event_id = self._db.execute("INSERT INTO event (id, video_id, status, body) "
                                                "VALUES (?, ?, 'confirmed', ?)", (event_id, video_id, body)).lastrowid
                elif before[1] != video_id:
                    raise ValueError(f"event {event_id} belongs to video {before[1]}, not {video_id}")
                else:
                    self._db.execute("UPDATE event SET status='confirmed', body=? WHERE id=?", (body, event_id))
            self._undo.append([("DELETE FROM event WHERE id=?", (event_id,)) if before is None else _put_back(before)])
            return event_id

    def reject(self, event_id):
        """Mark as not an action. Does nothing if the event is gone."""
        with self._lock:
            before = self._row(event_id)
            if before is None:
                return
            with self._db:
                self._db.execute("UPDATE event SET status='rejected' WHERE id=?", (event_id,))
            self._undo.append([_put_back(before)])

    def set_player(self, event_id, player):
        """Name the player without confirming the action. Does nothing if the event is gone."""
        sql = "UPDATE event SET named=?, body=json_set(body, '$.player', ?) WHERE id=?"
        with self._lock:
            before = self._db.execute("SELECT named, json_extract(body, '$.player') FROM event WHERE id=?",
                                      (event_id,)).fetchone()
            if before is None:
                return
            with self._db:
                self._db.execute(sql, (1, _player(player), event_id))
            self._undo.append([(sql, (*before, event_id))])      # only the name: a new analysis may change the rest

    def undo(self):
        """Take back the last label, rejection, player name or watched range since opening. False if there is none.

        A new analysis is not undone: it can finish between two labels.
        """
        with self._lock:
            if not self._undo:
                return False
            with self._db:
                for sql, values in self._undo[-1]:
                    self._db.execute(sql, values)
            self._undo.pop()
            return True

    def forget_undo(self, after, count):
        """Take `count` changes off the list of what undo() takes back: those before the last `after` ones."""
        with self._lock:
            end = len(self._undo) - after
            del self._undo[max(end - count, 0):end]

    def _row(self, event_id):
        return self._db.execute("SELECT * FROM event WHERE id=?", (event_id,)).fetchone()

    def queue(self, video_id):
        """Candidates to label: least confident first, every fifth one random.

        The count of answered events decides where the random ones fall, so taking only the first each time works too.
        """
        with self._lock:
            events = self.events(video_id)
        left = sorted((e for e in events if e["status"] == "candidate"), key=lambda e: confidence(e) or 0)
        queue, answered = [], len(events) - len(left)
        for turn in range(answered + 1, len(events) + 1):
            pick = random.Random(turn).randrange(len(left)) if turn % RANDOM_EVERY == 0 else 0
            queue.append(left.pop(pick))
        return queue

    # Reviewed time

    def set_reviewed(self, video_id, start_s, end_s):
        """Record that the user watched this range: time without a label in it is truly without an action."""
        if not start_s <= end_s:
            raise ValueError(f"reviewed range ends before it starts: {start_s} to {end_s}")
        clear, add = "DELETE FROM reviewed WHERE video_id=?", "INSERT INTO reviewed VALUES (?, ?, ?)"
        with self._lock:
            before, merged = self.reviewed(video_id), []
            for start, end in sorted([*before, (float(start_s), float(end_s))]):
                if merged and start <= merged[-1][1]:
                    merged[-1] = merged[-1][0], max(end, merged[-1][1])
                else:
                    merged.append((start, end))
            with self._db:
                self._need_video(video_id)
                self._db.execute(clear, (video_id,))
                self._db.executemany(add, [(video_id, *r) for r in merged])
            self._undo.append([(clear, (video_id,)), *((add, (video_id, *r)) for r in before)])

    def reviewed(self, video_id):
        """Watched ranges as [(start_s, end_s)], in order and without overlaps."""
        with self._lock:
            return self._db.execute("SELECT start_s, end_s FROM reviewed WHERE video_id=? ORDER BY start_s",
                                    (video_id,)).fetchall()

    # Where the ball is

    def mark_ball(self, video_id, time_s, x, y):
        """Store where the user saw the ball, in pixels of the 640 x 360 image. It replaces a mark on the same image."""
        with self._lock, self._db:
            self._need_video(video_id)
            self._db.execute("DELETE FROM ball WHERE video_id=? AND abs(time_s - ?) < ?", (video_id, time_s, 0.5 / FPS))
            self._db.execute("INSERT INTO ball VALUES (?, ?, ?, ?)", (video_id, float(time_s), float(x), float(y)))

    def unmark_ball(self, video_id, time_s):
        """Take away the mark on this image, if there is one."""
        with self._lock, self._db:
            self._db.execute("DELETE FROM ball WHERE video_id=? AND abs(time_s - ?) < ?", (video_id, time_s, 0.5 / FPS))

    def ball_marks(self, video_id):
        """The user's marks as [(time_s, x, y)] in time order."""
        with self._lock:
            return self._db.execute("SELECT time_s, x, y FROM ball WHERE video_id=? ORDER BY time_s",
                                    (video_id,)).fetchall()
