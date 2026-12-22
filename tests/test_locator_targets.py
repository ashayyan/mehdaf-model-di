import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")
from onball.locate import decode  # noqa: E402
from training.train_locator import targets, window  # noqa: E402


def test_the_engine_reads_back_what_training_asks_for():
    b, p, box, on = targets((301.0, 171.0), np.array([[100, 50, 120, 100], [400, 200, 418, 244]], float))
    got = decode(b[None], p[None], box[None])[0]
    assert got["ball"][:2] == pytest.approx((302, 170), abs=2)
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
