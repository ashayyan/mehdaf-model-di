"""The user's videos, events and labels in one SQLite file. Every change is on disk before the call returns."""

import json
import os
import random
import sqlite3
import threading
from pathlib import Path

from onball.schema import FPS, new_event

STATUSES = ("candidate", "confirmed", "rejected")
SAME_S = 0.5                     # same action within this time: the same event
RANDOM_EVERY = 5                 # one in five queued events is random, so confident mistakes are seen too

_TABLES = """
CREATE TABLE IF NOT EXISTS video (id INTEGER PRIMARY KEY, path TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS event (
    id INTEGER PRIMARY KEY AUTOINCREMENT, video_id INTEGER NOT NULL REFERENCES video, status TEXT NOT NULL,
    named INTEGER NOT NULL DEFAULT 0,   -- the user typed in the player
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


class Project:
    """Safe to share between threads: one connection, one lock, short transactions."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._undo = []          # (event id, row before the change or None)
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
        """Tell the project where a moved video is now."""
        path = os.path.abspath(path)
        with self._lock, self._db:
            self._need_video(video_id)
            if self._find_video(path) not in (None, video_id):
                raise ValueError(f"another video in this project already uses {path}")
            self._db.execute("UPDATE video SET path=? WHERE id=?", (path, video_id))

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
        return sorted((dict(json.loads(body), id=i, status=s) for i, s, body in rows),
                      key=lambda e: (e["time_s"], e["id"]))

    def add_events(self, video_id, events):
        """Store a new analysis. It replaces the old candidates and leaves everything the user touched.

        A proposal for a moment the user already answered is dropped. One that matches an old candidate keeps its id.
        """
        events = [_checked(e) for e in events]
        with self._lock, self._db:
            self._need_video(video_id)
            old, kept, places = set(), set(), {}     # places: (action, half second) -> [(time, event id)]
            for i, status, named, *proposed, body in self._db.execute(
                    "SELECT id, status, named, model_type, model_time_s, body FROM event WHERE video_id=?",
                    (video_id,)):
                (old if status == "candidate" and not named else kept).add(i)
                now = json.loads(body)
                for kind, t in {(now["type"], now["time_s"]), tuple(proposed)}:
                    if kind:
                        places.setdefault((kind, t // SAME_S), []).append((t, i))
            for e in events:
                kind, time_s = e["type"], e["time_s"]
                slot = time_s // SAME_S
                same = [i for s in (slot - 1, slot, slot + 1) for t, i in places.get((kind, s), ())
                        if abs(t - time_s) <= SAME_S]
                if not kept.isdisjoint(same):
                    continue
                match = next((i for i in same if i in old), None)
                if match:
                    old.remove(match)
                    self._db.execute("UPDATE event SET model_type=?, model_time_s=?, body=? WHERE id=?",
                                     (kind, time_s, _body(e), match))
                else:
                    self._db.execute("INSERT INTO event (video_id, status, model_type, model_time_s, body) "
                                     "VALUES (?, 'candidate', ?, ?, ?)", (video_id, kind, time_s, _body(e)))
            self._db.executemany("DELETE FROM event WHERE id=?", [(i,) for i in old])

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
            self._undo.append((event_id, before))
            return event_id

    def reject(self, event_id):
        """Mark as not an action. Does nothing if the event is gone."""
        self._change(event_id, "status='rejected'")

    def set_player(self, event_id, player):
        """Name the player without confirming the action. Does nothing if the event is gone."""
        self._change(event_id, "named=1, body=json_set(body, '$.player', ?)", _player(player))

    def undo(self):
        """Take back the user's last label, rejection or player name since opening. False if there is none.

        A new analysis is not undone: it can finish between two labels.
        """
        with self._lock:
            if not self._undo:
                return False
            event_id, before = self._undo[-1]
            with self._db:
                if before is None:
                    self._db.execute("DELETE FROM event WHERE id=?", (event_id,))
                else:
                    self._db.execute(f"REPLACE INTO event VALUES ({', '.join('?' * len(before))})", before)
            self._undo.pop()
            return True

    def _row(self, event_id):
        return self._db.execute("SELECT * FROM event WHERE id=?", (event_id,)).fetchone()

    def _change(self, event_id, assignment, *values):
        with self._lock:
            before = self._row(event_id)
            if before is None:
                return
            with self._db:
                self._db.execute(f"UPDATE event SET {assignment} WHERE id=?", (*values, event_id))
            self._undo.append((event_id, before))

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
        with self._lock, self._db:
            self._need_video(video_id)
            merged = []
            for start, end in sorted([*self.reviewed(video_id), (float(start_s), float(end_s))]):
                if merged and start <= merged[-1][1]:
                    merged[-1] = merged[-1][0], max(end, merged[-1][1])
                else:
                    merged.append((start, end))
            self._db.execute("DELETE FROM reviewed WHERE video_id=?", (video_id,))
            self._db.executemany("INSERT INTO reviewed VALUES (?, ?, ?)", [(video_id, *r) for r in merged])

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
