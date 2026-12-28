"""Everybody that the analysis saw, image by image, as it named them: small enough to keep for a whole match."""
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .schema import FRAME_H, KINDS

PLACE_SURE = 0.4               # a camera less sure than this gives no metres
BESIDE = 4.0                   # metres from the lines at which somebody can still be, with some error
LAYOUT = 1                     # of the file; another number makes older files useless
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


class Shown:
    """Everybody in every image. The numbers are kept in the arrays that go into the file."""

    def __init__(self, count, pitch, box, role, team, place):
        self.count, self.pitch, self.box, self.role, self.team, self.place = count, pitch, box, role, team, place
        self.ends = np.cumsum(count)

    @classmethod
    def of(cls, images, said, cameras):
        """images: (ids, boxes, ...) of each image; said: (roles, teams, ...) of each, from people(); cameras: one or None for each.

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
                   teams.astype(np.int8)[real], np.nan_to_num(np.round(places * 100), nan=UNKNOWN).astype(np.int16)[real])

    def __len__(self):
        return len(self.count)

    def at(self, i):
        """Everybody in image i; nobody outside the film."""
        inside = 0 <= i < len(self)
        rows = slice(self.ends[i] - self.count[i], self.ends[i]) if inside else slice(0)
        places = self.place[rows]
        return Seen(self.box[rows] / FINE, [KINDS[k] for k in self.role[rows]], self.team[rows].tolist(),
                    np.where(places == UNKNOWN, np.nan, places / 100), inside and bool(self.pitch[i]))

    def save(self, path):
        write_whole(path, np.savez_compressed, layout=LAYOUT, count=self.count, pitch=self.pitch, box=self.box, role=self.role,
                    team=self.team, place=self.place)

    @classmethod
    def load(cls, path):
        """What save() wrote, or None if the file is missing, broken or from another version."""
        try:
            with np.load(path) as z:
                if z["layout"] != LAYOUT:
                    return None
                out = cls(*(z[k] for k in ("count", "pitch", "box", "role", "team", "place")))
        except Exception:                      # half a file can raise anything
            return None
        fits = len(out.pitch) == len(out) and {len(out.box), len(out.role), len(out.team), len(out.place)} == {out.count.sum()}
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
