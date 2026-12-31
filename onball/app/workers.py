"""Work that takes time, in threads of its own so that the window stays usable."""
import importlib
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from onball import runtime
from onball.engine import analyse, holder
from onball.locate import decode
from onball.schema import FPS
from onball.shown import Shown
from onball.squad import Squad
from onball.video import VideoReader

PROJECT = "labels.db"
MODEL_FILES = ("meta.json", "locator.onnx", "encoder.onnx", "temporal.onnx")
LARGE, SMALL = (960, 540), (640, 360)      # pictures kept for playing; both have the shape of the analysed ones
VIVID = 1.5                                 # small players look paler than their shirts are
ALIKE = 80                                  # shirts of the two teams nearer than this in Lab are hard to tell apart as thin lines


def models_folder():
    """The models that came with the app."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).parents[2])) / "models"


def missing_models(folder):
    return [name for name in MODEL_FILES if not (Path(folder) / name).is_file()]


@dataclass(eq=False)
class Clip:
    """The pictures from one moment on, 12.5 a second. Filled while it is on screen."""
    first: int                   # number of its first picture; picture k is at k / FPS seconds
    span: int                    # seconds
    ball: tuple | None           # where the ball is in the first one, in the 640 x 360 working image
    outline: bool                # look for the player at the ball
    images: list = field(default_factory=list)
    player: tuple | None = None  # box of that player
    done: bool = False


def to_image(picture):
    height, width = picture.shape[:2]
    return QImage(picture.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()


class _Locator:
    """Finds the player at the ball. Stays silent when the models are missing."""

    def __init__(self, models):
        self.net = None
        try:
            self.net = runtime.load(Path(models) / "locator.onnx", "cpu", threads=2)
        except RuntimeError:
            pass

    def box(self, picture, ball):
        if self.net is None:
            return None
        small = cv2.resize(picture, self.net.picture, interpolation=cv2.INTER_AREA)
        out = self.net({"image": small.transpose(2, 0, 1)[None].astype(np.float32) / 255})
        found = decode(*out, whole=len(out) > 3)         # as the engine does, but one picture has no second boxes
        boxes = found[0]["players"]
        near = holder(ball, boxes)
        return None if near is None else tuple(float(v) for v in boxes[near][:4])


class Pictures(QThread):
    """Reads the pictures of one video. The newest wish comes first; older ones are dropped."""
    opened = Signal(object)      # this thread; duration_s is known now
    refused = Signal(object, str)        # this thread, and why the file is no use
    failed = Signal(str)         # some pictures could not be read
    arrived = Signal(object)     # a Clip has more pictures
    sharpened = Signal(object, int, object)      # this thread, number of the picture, the picture

    def __init__(self, path, models):
        super().__init__()
        self.path, self.models, self.duration_s = path, models, 0.0
        self.wish = threading.Condition()
        self.clips, self.sharp, self.stopping = [], None, False

    def ask(self, *clips):
        """Load these clips in this order. A clip that is already here comes back filled. Returns the clips."""
        with self.wish:
            have = {(c.first, c.span, c.ball, c.outline): c for c in self.clips}
            self.clips = [have.get((c.first, c.span, c.ball, c.outline), c) for c in clips]
            self.sharp = None
            self.wish.notify()
            return self.clips

    def ask_sharp(self, number):
        """Load one picture in the full size of the video."""
        with self.wish:
            self.sharp = number
            self.wish.notify()

    def stop(self):
        with self.wish:
            self.stopping = True
            self.wish.notify()
        self.wait()

    def _next(self):
        """What to do now: the clip on screen, its sharp picture, then the clip that comes after it."""
        with self.wish:
            while not self.stopping:
                open_clips = [c for c in self.clips if not c.done]
                if self.sharp is not None and not (self.clips and open_clips[:1] == self.clips[:1]):
                    number, self.sharp = self.sharp, None
                    return number
                if open_clips:
                    return open_clips[0]
                self.wish.wait()
        return None

    def run(self):
        try:
            video = VideoReader(self.path)
        except Exception as e:                   # whatever it is, the window must not wait for ever
            self.refused.emit(self, f"This file could not be opened as a video: {Path(self.path).name}. ({e})")
            return
        with video:
            self.duration_s = video.duration_s
            self.opened.emit(self)
            locator = _Locator(self.models)
            while (job := self._next()) is not None:
                try:
                    if isinstance(job, Clip):
                        self._load(video, locator, job)
                    elif max(video.width, video.height) > LARGE[0]:
                        self.sharpened.emit(self, job, to_image(video.at(job / FPS, _wide(video))))
                except Exception as e:           # a damaged part must not end the reading
                    self.failed.emit(f"The pictures at this point could not be read. ({e})")
                    if isinstance(job, Clip):
                        job.done = True
                        self.arrived.emit(job)

    def _load(self, video, locator, clip):
        size = LARGE if video.width >= LARGE[0] else SMALL
        count = round(clip.span * FPS) + 1
        clip.images = images = []
        pictures = video.frames(size=size, start_s=clip.first / FPS, end_s=(clip.first + count) / FPS)
        for i, (_, picture) in enumerate(pictures):
            if self.stopping or next((c for c in self.clips if not c.done), None) is not clip:
                pictures.close()
                return
            images.append(to_image(picture))
            if i == 0 and clip.outline and clip.ball:
                clip.player = locator.box(picture, clip.ball)
            if i % 6 == 0:
                self.arrived.emit(clip)
        clip.done = True
        self.arrived.emit(clip)


def _wide(video):
    """Full detail in the shape of the working image, so that marks stay in place."""
    width = min(max(video.width, video.height * 16 // 9), 1920)
    return width, width * 9 // 16


class Work(QThread):
    """A long job that can be stopped. message carries what went wrong, in words for the user."""
    progress = Signal(float, float)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.stopping = False

    def run(self):
        try:
            self.work()
        except Exception as e:                   # anything from a full disk to a broken graphics driver
            self.failed.emit(str(e) or type(e).__name__)


class Analyse(Work):
    ready = Signal(object, bool, dict)           # Analysis, stored or not, {team: shirt colour}

    def __init__(self, project, video, path, models, device, note, cache, who, reached_s):
        super().__init__()
        self.note = note                         # where the choice of an automatic device is remembered
        self.project, self.video, self.path, self.models = project, video, path, models
        self.device, self.cache, self.who, self.reached_s = device, cache, who, reached_s
        self.squad = who.with_suffix(".json")    # the players by name
        self.storing = self.lost = False         # storing: what the user says of a player now would come too late

    def work(self):
        result = analyse(self.path, self.models, self.device, on_progress=self.progress.emit,
                         cancelled=lambda: self.stopping, cache=self.cache)
        # A run that ended early and got less far than an earlier one would throw away moments found then.
        waiting = [e["time_s"] for e in self.project.events(self.video, "candidate")]
        named_s = len(self._earlier()[1] or ()) / FPS            # reached_s is not known if the window was closed meanwhile
        keep = not (self.stopping or result.error) or result.done_s >= max([self.reached_s, named_s, *waiting])
        if keep:
            self.storing = True
            self._keep_names(result)
            self._store_who(result)
        self.ready.emit(result, keep, team_colours(result.shirts))

    def _earlier(self):
        """(Squad, Shown) of the analysis before this one, or None for what is not known. If the last one could not be stored, that is
        the one before it."""
        found = None, None
        for who, squad in ((self.who, self.squad), (_aside(self.who), _aside(self.squad))):
            shown = Shown.load(who)
            known = shown and Squad.load(squad, shown)
            if known:
                return known, shown
            found = found if found[1] else (None, shown)
        return found

    def _keep_names(self, result):
        """Store the moments, and give the players the names that the user gave them after an earlier analysis."""
        new = result.squad
        if not new or not new.men:
            self.project.add_events(self.video, result.events)
            return
        old, before = self._earlier()
        squad = new.carry(result.shown, old, before)
        new.relabel(result.events, squad)
        self.lost = bool(old and old.changed and not squad.changed)

        def fits(who, name):
            nonlocal squad
            named = squad.with_names({who: name})
            fine, squad = named is not squad, named
            return fine
        same = old and old.stamp == new.stamp
        self.project.add_events(self.video, result.events, fits, None if same else squad.now_called(result.shown, old, before))
        result.squad = squad

    def _store_who(self, result):
        """Store who is who. If that fails the moments stay, and the names of the earlier analysis wait for the next one."""
        files, failed = (self.who, self.squad), False
        if Shown.load(self.who):                 # else the last one could not be stored, and what waits is all there is
            for file in files:
                _quietly(file.replace, _aside(file))
        try:
            for what, file in zip((result.shown, result.squad), files):
                if what:
                    what.save(file)
        except OSError as e:
            failed = True
            problem = f"who is who could not be stored ({e.strerror or e}). Analyse again when there is room on the disk."
            result.error = f"{result.error}; {problem}" if result.error else problem
        for file in files:
            _quietly(file.unlink if failed else _aside(file).unlink)


def _aside(file):
    """Where a file waits while its successor is stored."""
    return file.with_name(f"{file.name}.before")


def _quietly(change, *to):
    """Change a file that may be missing or in use."""
    try:
        change(*to)
    except OSError:
        pass


class WentOff(Work):
    """Works out what a player ran before going off, and what the one ran who came in."""
    ready = Signal(object, str)                  # the new Squad, the label of who came in

    def __init__(self, squad, who, team, player, image):
        super().__init__()
        self.squad, self.who, self.team, self.player, self.image = squad, who, team, player, image

    def work(self):
        self.ready.emit(*self.squad.went_off(self.who, self.team, self.player, self.image))


class Played(Work):
    """Works out what everybody ran in the match alone."""
    ready = Signal(object)                       # the new Squad

    def __init__(self, squad, who, play):
        super().__init__()
        self.squad, self.who, self.play = squad, who, play

    def work(self):
        self.ready.emit(self.squad.during(self.who, self.play))


def team_colours(shirts):
    """{team: "#rrggbb"} for the Lab colours of an analysis. Two that look alike become lighter and darker."""
    lab = {team: np.multiply(shirt, (1, VIVID, VIVID)) for team, shirt in shirts.items()}
    if len(lab) == 2:
        dark, light = sorted(lab.values(), key=lambda one: one[0])
        missing = max(ALIKE - np.linalg.norm(light - dark), 0)
        dark[0] = max(dark[0] - missing / 2, 8)
        light[0] = min(light[0] + missing, 95)
    rgb = {team: cv2.cvtColor(one.astype(np.float32).reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0] for team, one in lab.items()}
    return {team: "#{:02x}{:02x}{:02x}".format(*np.clip(one * 255, 0, 255).astype(int)) for team, one in rgb.items()}


class Train(Work):
    ready = Signal(object)                       # what onball.train.quick or onball.adapt.full returned
    no_add_on = Signal()

    def __init__(self, project, caches, models, out, full=False):
        super().__init__()
        self.full = full
        self.project, self.caches, self.models, self.out = project, caches, models, out

    def work(self):
        try:
            train = importlib.import_module("onball.adapt").full if self.full else \
                importlib.import_module("onball.train").quick
        except (ImportError, OSError, AttributeError):
            self.no_add_on.emit()
            return
        self.ready.emit(train(self.project, self.caches, self.models, self.out,
                              on_progress=lambda done, total: self.progress.emit(done, total),
                              cancelled=lambda: self.stopping))
