import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import cv2
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")
from onball.locate import decode  # noqa: E402
from training.train_locator import Pictures, false_alarms, targets, window  # noqa: E402


def test_the_engine_reads_back_what_training_asks_for():
    b, p, box, on = targets((301.0, 171.0), np.array([[100, 50, 120, 100], [400, 200, 418, 244]], float))
    got = decode(b[None], p[None], box[None])[0]
    assert got["ball"][0][:2] == pytest.approx((302, 170), abs=2)
    boxes = got["players"][got["players"][:, 0].argsort(), :4]
    assert boxes == pytest.approx(np.array([[100, 50, 120, 100], [400, 200, 418, 244]]), abs=0.01)
    assert on.sum() == 2


def test_window_moves_ball_and_boxes_with_the_picture():
    img = np.zeros((360, 640, 3), np.uint8)
    img[168:173, 298:303] = 255
    held = 0
    for seed in range(30):
        cut, ball, boxes = window(img, np.array([300.0, 170.0]), np.array([[290.0, 140, 310, 180]]), np.random.default_rng(seed))
        assert cut.shape == (192, 320, 3)
        if ball is not None:
            held += 1
            ys, xs = np.nonzero(cut[..., 0])
            assert (xs.mean(), ys.mean()) == pytest.approx(tuple(ball), abs=2.1)
            assert boxes[0] - [ball[0], ball[1]] * 2 == pytest.approx([-10, -30, 10, 10])
    assert 18 <= held < 30


def test_window_can_be_put_around_a_false_alarm():
    img = np.zeros((360, 640, 3), np.uint8)
    img[298:303, 98:103] = 255
    for seed in range(20):
        cut, ball, _ = window(img, np.array([500.0, 60.0]), np.zeros((0, 4)), np.random.default_rng(seed), (100, 300))
        assert cut.shape == (192, 320, 3) and (cut == 255).any() and ball is None


def test_false_alarms_are_the_bright_places_away_from_the_ball():
    heat = np.zeros((90, 160), np.float32)
    heat[20, 30], heat[21, 30], heat[60, 100], heat[80, 10] = 0.9, 0.7, 0.8, 0.1
    assert false_alarms(heat, np.array([400.0, 240.0])) == [(122, 82)]
    assert false_alarms(heat, np.array([122.0, 82.0])) == [(402, 242)]


def test_pictures_are_cut_around_known_false_alarms(tmp_path):
    img = np.full((360, 640, 3), 90, np.uint8)
    raw = [cv2.imencode(".jpg", img)[1].tobytes()] * 2
    (tmp_path / "0100.loc").write_bytes(b"".join(raw))
    np.savez(tmp_path / "0100.npz", loc_ends=np.cumsum([len(r) for r in raw]), loc_at=[0, 5], seen=np.ones(9, bool),
             xy=np.full((9, 2), 50.0), loc_boxes=np.full((2, 3, 4), np.nan))
    np.save(tmp_path / "hard.npy", np.array([[100, 1, 600, 300]]))
    seen = [spot for _, spot in zip(range(200), Pictures(tmp_path, True, hard=tmp_path / "hard.npy").picks(np.random.default_rng(0)))]
    share = np.mean([s[1] is not None for s in seen])
    assert 0.25 < share < 0.45 and {tuple(s[1]) for s in seen if s[1] is not None} == {(600, 300)}


def test_the_finder_learns_people_as_small_as_a_far_camera_shows_them(tmp_path):
    raw = cv2.imencode(".jpg", np.full((360, 640, 3), 90, np.uint8))[1]
    person = np.array([[310, 160, 324, 196]], np.float32)
    high = []
    for seed in range(200):
        on, box = Pictures(tmp_path, True).item(raw, None, person, np.ones(2, np.float32), None, np.random.default_rng(seed))[4:2:-1]
        high += box[3][on[0] > 0].tolist()
    assert min(high) < 0.55 * 36 and np.mean(np.array(high) < 0.7 * 36) > 0.15 and max(high) > 2 * 36


def test_pictures_can_show_more_people_and_other_shirts(tmp_path):
    """Two players side by side on plain grass: with `vary` some pictures show copies of them, with their boxes."""
    img = np.full((360, 640, 3), (60, 130, 70), np.uint8)
    boxes = np.array([[300, 160, 316, 200], [380, 170, 396, 210]], np.float32)
    for x0, y0, x1, y1 in boxes.astype(int):
        cv2.rectangle(img, (x0 + 3, y0), (x1 - 4, y1 - 1), (40, 40, 200), -1)
    raw, marked = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 98])[1].tobytes(), np.ones(2, np.float32)

    def people(vary):
        pictures = Pictures(tmp_path, True, vary=vary)
        return [int((pictures.item(raw, None, boxes, marked, None, np.random.default_rng(s))[4] > 0).sum()) for s in range(60)]
    assert max(people(False)) <= 2 < max(people(True))
