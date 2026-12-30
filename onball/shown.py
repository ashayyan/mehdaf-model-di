"""Everybody that the analysis saw, image by image, as it named them: small enough to keep for a whole match."""
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .schema import FRAME_H, KINDS

PLACE_SURE = 0.4               # a camera less sure than this gives no metres
BESIDE = 4.0                   # metres from the lines at which somebody can still be, with some error
LAYOUTS = 1, 2                 # of the file: those of the first one have no names. Other numbers cannot be read
FINE = 16                      # boxes are kept in this part of a pixel, places in centimetres
UNKNOWN = -2 ** 15             # a place that is not known


@dataclass
class Seen:
    """Everybody in one image."""
    boxes: np.ndarray          # (k, 4) x0, y0, x1, y1 in the 640 x 360 picture
    roles: list                # names out of schema.KINDS
    teams: list                # 0 for A, 1 for B, -1 if not known
    places: np.ndarray         # (k, 2) metres from the centre spot, NaN if not known
    pitch: bool                # whether the pitch is known here
    names: list = field(default_factory=list)              # of each player as from names.name(), -1 for nobody
    labels: list = field(default_factory=list)             # what the players are called, "" for nobody; see squad.Squad


class Shown:
    """Everybody in every image. The numbers are kept in the arrays that go into the file."""

    KEPT = "count", "pitch", "box", "role", "team", "place", "name"

    def __init__(self, count, pitch, box, role, team, place, name):
        self.count, self.pitch, self.box, self.role, self.team, self.place = count, pitch, box, role, team, place
        self.name = name
        self.ends = np.cumsum(count)

    @classmethod
    def of(cls, images, said, cameras, names=None):
        """images: (ids, boxes, ...) of each image; said: (roles, teams, ...) of each, from people(); cameras: one or None for each;
        names: from names.name(), if somebody asked for them.

        Boxes with nobody in them are left out. A role that is not known is that of a player: he takes part in the game.
        """
        count = [len(boxes) for _, boxes, *_ in images]
        boxes = np.concatenate([np.zeros((0, 4)), *(np.asarray(boxes)[:, :4] for _, boxes, *_ in images)])
        roles, teams = (np.concatenate([np.zeros(0, kind), *(one[k] for one in said)]) for k, kind in ((0, "U8"), (1, int)))
        feet, places = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], np.full((len(boxes), 2), np.nan)
        for camera, end, n in zip(cameras, np.cumsum(count, dtype=int), count):
            places[end - n:end] = on_pitch(camera, feet[end - n:end])
        places[boxes[:, 3] > FRAME_H - 4] = np.nan               # the feet are below the picture
        role, real = np.zeros(len(roles), np.uint8), roles != "nobody"
        for k, name in enumerate(KINDS):
            role[roles == name] = k
        return cls(np.bincount(np.repeat(np.arange(len(count)), count)[real], minlength=len(count)).astype(np.int32),
                   np.array([_known(c) for c in cameras], bool), np.round(boxes * FINE).astype(np.int16)[real], role[real],
                   teams.astype(np.int8)[real], np.nan_to_num(np.round(places * 100), nan=UNKNOWN).astype(np.int16)[real],
                   (np.full(len(roles), -1) if names is None else np.concatenate(names)).astype(np.int16)[real])

    def __len__(self):
        return len(self.count)

    def at(self, i):
        """Everybody in image i; nobody outside the film."""
        inside = 0 <= i < len(self)
        rows = slice(self.ends[i] - self.count[i], self.ends[i]) if inside else slice(0)
        return Seen(self.box[rows] / FINE, [KINDS[k] for k in self.role[rows]], self.team[rows].tolist(),
                    self.metres(rows), inside and bool(self.pitch[i]), self.name[rows].tolist())

    def metres(self, rows):
        """The places (k, 2) of these boxes, NaN if not known."""
        places = self.place[rows]
        return np.where(places == UNKNOWN, np.nan, places / 100)

    def save(self, path):
        write_whole(path, np.savez_compressed, layout=LAYOUTS[-1], **{k: getattr(self, k) for k in self.KEPT})

    @classmethod
    def load(cls, path):
        """What save() wrote, or None if the file is missing, broken or from another version."""
        try:
            with np.load(path) as z:
                if z["layout"] not in LAYOUTS:
                    return None
                out = cls(*(z[k] if k in z else np.full(len(z["box"]), -1, np.int16) for k in cls.KEPT))
        except Exception:                      # half a file can raise anything
            return None
        fits = len(out.pitch) == len(out) and {len(out.box), len(out.role), len(out.team), len(out.place), len(out.name)} == {out.count.sum()}
        return out if fits else None


def _known(camera):
    return camera is not None and camera.sure >= PLACE_SURE


def on_pitch(camera, pixels):
    """Where these pixels (k, 2) are on the ground, in metres; NaN if the camera is not sure or it is too far from the pitch."""
    if not _known(camera):
        return np.full((len(pixels), 2), np.nan)
    at = np.array(camera.to_metres(np.asarray(pixels, float)), float)
    at[~(np.abs(at) < np.array(camera.size) / 2 + BESIDE).all(1)] = np.nan
    return at


def write_whole(path, save, **arrays):
    """save(file, **arrays) next to the target first, so that neither a crash nor a full disk leaves half a file there."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        with open(part, "wb") as f:
            save(f, **arrays)
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
