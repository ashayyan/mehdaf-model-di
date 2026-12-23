import numpy as np

from training.augment import Look, zoom_flip


def test_zoom_and_flip_move_points_with_the_picture():
    img = np.zeros((360, 640, 3), np.uint8)
    img[196:205, 396:405] = 255
    for seed in range(20):
        out, m = zoom_flip(img, np.random.default_rng(seed))
        x, y = m @ np.array([400.0, 200.0, 1.0])
        if 10 < x < 630 and 10 < y < 350:
            ys, xs = np.nonzero(out[..., 0] > 128)
            assert abs(xs.mean() - x) < 1.5 and abs(ys.mean() - y) < 1.5


def test_one_look_is_the_same_for_every_image_of_a_clip():
    img = np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)
    look = Look(np.random.default_rng(3))
    assert np.array_equal(look.colour(img), look.colour(img))
    assert not np.array_equal(look.colour(img), img)


def test_looks_cover_soft_and_oversharpened_cameras():
    img = np.random.default_rng(0).integers(90, 160, (64, 64, 3), np.uint8)
    def detail(x):
        return np.abs(np.diff(x.astype(float), axis=1)).mean()
    looks = [Look(np.random.default_rng(s)) for s in range(60)]
    ratio = [detail(k.grain(img, np.random.default_rng(1))) / detail(img) for k in looks]
    assert min(ratio) < 0.6 and max(ratio) > 1.4


def test_zoom_reaches_close_cameras():
    img = np.zeros((360, 640, 3), np.uint8)
    size = [abs(zoom_flip(img, np.random.default_rng(s))[1][1, 1]) for s in range(200)]
    assert min(size) < 0.8 and max(size) > 2.5
