import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import cv2
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")
from training.clips import Match, load_clip, matches  # noqa: E402


@pytest.fixture
def folder(tmp_path):
    """Forty black images with a white ball drawn at the stated place; the overview is white on its left half."""
    n, xy, blobs, ends = 40, np.tile([[300.0, 170.0]], (40, 1)), [], []
    at = np.round(xy).astype(int)
    for _ in range(n):
        crop, over = np.zeros((192, 192, 3), np.uint8), np.zeros((112, 200, 3), np.uint8)
        cv2.circle(crop, (96, 96), 4, (255, 255, 255), -1)
        over[:, :100] = 255
        for img in (crop, over):
            blobs.append(cv2.imencode(".png", img)[1].tobytes())
            ends.append(len(blobs[-1]))
    facts = np.zeros((n, 10), np.float32)
    facts[:, 0], facts[:, 1] = .5, .25
    (tmp_path / "0100.img").write_bytes(b"".join(blobs))
    np.savez(tmp_path / "0100.npz", ends=np.cumsum(ends), xy=xy, at=at, seen=np.ones(n, bool), facts=facts,
             action=np.arange(n) % 9, offset=np.zeros(n), length=np.zeros(n), success=np.zeros(n),
             on_target=np.zeros(n), restart=np.zeros(n))
    return tmp_path


def test_plain_clip_has_the_ball_in_the_middle(folder):
    c = load_clip(Match(folder / "0100.npz"), 5, 8, None)
    assert (c["crop"].shape, c["overview"].shape) == ((8, 3, 128, 128), (8, 3, 112, 200))
    ys, xs = np.nonzero(c["crop"][0, 0] > 128)
    assert (xs.mean(), ys.mean()) == pytest.approx((64, 64), abs=1)
    assert c["where"][0] == pytest.approx([300 / 640, 170 / 360, 1, 1])
    assert list(c["action"]) == [5, 6, 7, 8, 0, 1, 2, 3]


def test_mirrored_clip_mirrors_everything(folder):
    m, seen = Match(folder / "0100.npz"), set()
    for seed in range(12):
        c = load_clip(m, 5, 8, np.random.default_rng(seed))
        left_white = c["overview"][0, 0, :, :90].mean() > c["overview"][0, 0, :, 110:].mean()
        seen.add(left_white)
        assert c["facts"][0, 0] == pytest.approx(.5 if left_white else -.5)
        assert c["facts"][0, 1] == pytest.approx(.25)
        assert abs(c["where"][0, 0] - (300 / 640 if left_white else 1 - 300 / 640)) < 0.08
    assert seen == {True, False}


def test_clips_of_one_style_look_alike(folder):
    m = Match(folder / "0100.npz")
    a = load_clip(m, 0, 4, np.random.default_rng(1), style=7)
    b = load_clip(m, 4, 4, np.random.default_rng(2), style=7)
    assert np.array_equal(a["overview"][0], b["overview"][0])
    assert np.sign(a["facts"][0, 0]) == np.sign(b["facts"][0, 0])


def test_exam_matches_stay_out_of_training_and_out_of_progress_checks(folder):
    for name in ("0800", "0904"):
        for end in (".img", ".npz"):
            (folder / f"{name}{end}").write_bytes((folder / f"0100{end}").read_bytes())
    assert [[m.name for m in matches(folder, train)] for train in (True, False)] == [["0100"], ["0800"]]
