import cv2
import numpy as np
import pytest

from training import scene as s

SIZE = (106.0, 67.0)
# a camera 16 m beside the near line and 7 m up that looks a little down, as in the real matches
LENS = np.r_[1540.0, 1900.0, 2000.0, 505.0, 0.02, -0.01, 0.0, 0.2, 0.0, 1.55, 0.02, -0.01, 0.0, 0.0, 0.0]
LENS[12:15] = -cv2.Rodrigues(LENS[9:12])[0] @ [0.0, -50.0, 7.0]


def view(*more):
    return s.View([LENS, *more], SIZE)


def other():
    """A second camera at the same place that looks a little elsewhere."""
    x = LENS.copy()
    x[[0, 1, 3, 9, 11]] += [30, 60, -4, 0.004, 0.012]
    x[2] += (LENS[None][:, 2] - s.lens(x, np.zeros((1, 2)))[:, 0] + s.lens(LENS, np.zeros((1, 2)))[:, 0] - LENS[2])[0]
    return x


def painted(v):
    """The clean picture of a pitch as this view sees it."""
    img = np.full((1080, 4096, 3), (40, 130, 50), np.uint8)
    for p in s.lines(size=v.size):
        cv2.polylines(img, [np.round(v.big(p) * 16).astype(int)], False, (235, 235, 235), 3, cv2.LINE_AA, 4)
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_far_side_is_up_in_the_picture_and_right_is_right():
    near, far, right = view().big([[0, -30], [0, 30], [20, -30]])
    assert far[1] < near[1] and right[0] > near[0]


@pytest.mark.parametrize("v", [view(), view(other())])
def test_metres_undo_the_picture(v):
    spots = np.random.default_rng(0).uniform([-56, -37], [56, 37], (300, 2))
    assert v.ground(v.big(spots)) == pytest.approx(spots, abs=0.02)


def test_the_sky_has_no_metres():
    assert np.isnan(view().ground([[2000.0, -300.0]])).all()


def test_lines_have_the_size_asked_for_but_boxes_stay():
    every = np.concatenate(s.lines(size=SIZE))
    assert np.abs(every).max(0) == pytest.approx([53, 33.5])
    assert any(np.allclose(np.abs(p[:, 0]), 53 - 16.5) for p in s.lines(size=SIZE))


def test_the_fit_finds_camera_and_size_from_paint_and_rough_marks(monkeypatch):
    monkeypatch.setattr(s, "FIRST", (10,))
    real, rng = view(), np.random.default_rng(1)
    spots = np.concatenate([p[::8] for p in s.lines()])
    seen = real.big(s.stretch(spots, SIZE)) + rng.normal(0, 4, (len(spots), 2))
    start = LENS.copy()
    start[[0, 1, 2, 9, 13]] += [40, -100, 30, 0.03, 0.8]
    got = s.fit(painted(real), start, spots, seen)
    grid = np.stack(np.meshgrid(np.linspace(-52, 52, 14), np.linspace(-33, 33, 8)), -1).reshape(-1, 2)
    miss = np.linalg.norm(got.ground(real.big(grid)) - grid, axis=1)
    assert np.median(miss) < 0.15 and miss.max() < 0.5
    assert got.size == pytest.approx(SIZE, abs=0.5)


def test_two_cameras_side_by_side_get_two_lenses(monkeypatch):
    monkeypatch.setattr(s, "FIRST", (10,))
    real = view(other())
    spots = np.concatenate([p[::8] for p in s.lines()])
    got = s.fit(painted(real), LENS, spots, real.big(s.stretch(spots, SIZE)))
    grid = np.stack(np.meshgrid(np.linspace(-52, 52, 14), np.linspace(-33, 33, 8)), -1).reshape(-1, 2)
    miss = np.linalg.norm(got.ground(real.big(grid)) - grid, axis=1)
    assert len(got.x) == 2 and np.median(miss) < 0.15 and miss.max() < 0.6


def test_grass_with_rough_texture_is_not_paint():
    rough = np.random.default_rng(0).normal(0, 30, (200, 400, 1))
    image = np.clip(np.array([40, 130, 50]) + cv2.GaussianBlur(rough, (0, 0), 1.5)[..., None] * 3, 0, 255).astype(np.uint8)
    places = np.stack([np.linspace(20, 380, 60), np.full(60, 100.0)], 1)
    for reach in (3, 10):
        assert np.isfinite(s.paint(s.whiteness(image), places, reach, np.full(60, 10.0))).mean() < 0.15
    cv2.line(image, (0, 102), (399, 102), (200, 220, 200), 2, cv2.LINE_AA)
    assert np.isfinite(s.paint(s.whiteness(image), places, 3, np.full(60, 10.0))).mean() > 0.8


def test_a_view_that_turns_over_is_noticed():
    x = LENS.copy()
    x[5] = -1.5                            # far to the side the picture runs back
    assert s.View(x, SIZE).folds() and not view().folds()


def test_ridge_needs_grass_on_both_sides():
    img = np.full((60, 200, 3), (40, 130, 50), np.uint8)
    img[30:33] = 235
    at = np.stack([np.arange(20.0, 180), np.full(160, 28.0)], 1)
    off = s.paint(s.whiteness(img), at, 8, 10.0)
    assert np.nanmedian(off) == pytest.approx(3, abs=0.3)
    img[30:33] = 70                            # the same paint in the shade
    img[33:], img[:30] = (12, 35, 14), (12, 35, 14)
    assert np.nanmedian(s.paint(s.whiteness(img), at, 8, 10.0)) == pytest.approx(3, abs=0.3)
    img[:33] = (60, 60, 90)                    # a kerb: the edge of the grass is no line
    assert np.isnan(s.paint(s.whiteness(img), at, 8, 10.0)).mean() > 0.9


def test_paint_that_runs_away_at_an_angle_is_followed():
    img = np.full((60, 400, 3), (40, 130, 50), np.uint8)
    cv2.line(img, (0, 20), (399, 36), (200, 220, 200), 2, cv2.LINE_AA)          # one pixel in 25
    at = np.stack([np.arange(100.0, 300, 25), np.full(8, 28.0)], 1)
    off = s.paint(s.whiteness(img), at, 8, 10.0)
    assert off == pytest.approx(20 + at[:, 0] * 0.04 - 28, abs=0.5)


def test_paint_in_shade_that_is_lit_by_blue_sky():
    img = np.full((60, 200, 3), (40, 130, 50), np.uint8)
    img[:, :60] = 98, 82, 60
    img[30:33, :60] = 130, 115, 90
    at = np.stack([np.arange(10.0, 50), np.full(40, 28.0)], 1)
    assert np.nanmedian(s.paint(s.whiteness(img), at, 8, 10.0)) == pytest.approx(3, abs=0.3)


def test_of_two_bright_strips_at_the_edge_the_inner_one_is_the_line():
    img = np.full((60, 200, 3), (40, 130, 50), np.uint8)
    img[25:27], img[31:34] = 120, 120          # paint, and a wider strip by the kerb six pixels further out
    at = np.stack([np.arange(20.0, 180), np.full(160, 28.0)], 1)
    white = s.whiteness(img)
    assert np.nanmedian(s.paint(white, at, 8, 10.0, outward=1)) == pytest.approx(-2.5, abs=0.5)
    assert np.nanmedian(s.paint(white, at, 8, 10.0, outward=-1)) == pytest.approx(4, abs=0.4)


def test_the_sway_of_the_camera_is_measured_beside_a_border_that_stands_still():
    rng = np.random.default_rng(0)
    world = cv2.GaussianBlur(rng.integers(60, 200, (500, 900, 3), np.uint8), (9, 9), 0)
    window, sway = np.array([[100, 50, 640]] * 4), np.array([[0, 0], [3, -5], [-7, 2], [0.5, 9]])
    images = [cv2.warpAffine(world, np.float32([[1, 0, dx - 100], [0, 1, dy - 50]]), (640, 360)) for dx, dy in sway]
    still = world.copy()
    for img in images:
        img[:60] = 0
    still[:110] = 0
    got = s.sway(images, window, still)
    assert got == pytest.approx(sway, abs=0.3)


def test_the_clean_picture_has_no_players_and_undoes_the_sway():
    rng = np.random.default_rng(0)
    world = cv2.GaussianBlur(rng.integers(60, 200, (1080, 4096, 3), np.uint8), (9, 9), 0)
    window, moved = np.array([[100 + 40 * i, 50, 640] for i in range(7)]), rng.integers(-6, 7, (7, 2)).astype(float)
    images = []
    for (x, y, w), (dx, dy) in zip(window, moved.astype(int)):
        images.append(world[y - dy:y - dy + 360, x - dx:x - dx + 640].copy())
        images[-1][100:200, 40 * len(images):40 * len(images) + 30] = 255          # a player who runs
    got = s.clean(images, window, moved)
    assert np.abs(got[70:390, 360:720].astype(int) - world[70:390, 360:720]).max() <= 2
    assert not got[600:].any()


def test_a_simulated_match_has_the_same_interface(tmp_path):
    a = np.arctan2(40, 20) / 2
    pose = np.array([np.sin(a), 0, 0, np.cos(a), 0, -40, 20, 30.0])
    people = np.zeros((3, 2, 11, 2))
    people[:, 1, :, 0] = np.arange(11)
    np.savez(tmp_path / "match_0100.npz", camera=np.tile(pose, (3, 1)), players=people)
    (tmp_path / "match_0100.json").write_text('{"kits": {"numbers": [%s, %s]}}' % ((str(list(range(1, 12))),) * 2))
    v = s.SimScene(tmp_path, 100)
    assert v.size == (110, 72) and len(v.window) == 3
    spots = np.array([[3.0, 4.0], [-5.0, 2.0]])
    assert v.metres(1, v.image(1, spots)) == pytest.approx(spots, abs=1e-6)
    assert np.isnan(v.metres(1, [[320.0, -4000.0]])).all()
    metres, feet, team, keeper, number = v.standing(2)
    assert len(metres) == 22 and keeper.sum() == 2 and set(team) == {0, 1} and number[0] == 1
    assert feet == pytest.approx(v.image(2, metres), nan_ok=True)
    image = np.full((360, 640, 3), (40, 130, 50), np.uint8)
    for p in v.lines(0.2):
        for x, y in v.image(0, p[np.abs(p).max(1) < 11]):
            cv2.circle(image, (round(x * 16), round(y * 16)), 16, (235, 235, 235), -1, cv2.LINE_AA, 4)
    where, off = s.miss(v, 0, image)
    assert len(off) > 40 and np.median(off) < 0.3 and set(s.region(where, v.size)) == {"centre"}


def test_a_kerb_behind_the_far_line_does_not_count_as_a_miss():
    class Flat:
        size = SIZE

        def lines(self):
            return s.lines(size=SIZE)[1:2]

        def image(self, i, metres):
            return np.asarray(metres) * [10, -10] + [320, 480]
    image = np.full((360, 640, 3), (40, 130, 50), np.uint8)
    y = round(480 - SIZE[1] * 5)
    image[y - 1:y + 2], image[y - 8:y - 5] = 110, 200
    assert np.median(s.miss(Flat(), 0, image)[1]) < 1


def test_a_half_is_measured_once_and_then_read(tmp_path, monkeypatch):
    for folder in ("found", "gsr", "raw/117093"):
        (tmp_path / folder).mkdir(parents=True)
    np.savez(tmp_path / "found/0850.npz", path=np.array([[1500.4, 100.2, 800.0]] * 3))
    np.savez(tmp_path / "gsr/117093_1st.npz", frame=np.array([3, 5]), team=np.array([0, 1], np.int8), role=np.array([0, 1]),
             player=np.array([7, 9]), pitch=np.array([[3.0, 4.0], [5.0, 6.0]], np.float32), box=np.zeros((2, 4)))
    (tmp_path / "raw/117093/117093_keypoints.json").write_text('{"(0,68)": [110.0, 598.0]}')
    monkeypatch.setattr(s, "read_table", lambda path: None)
    monkeypatch.setattr(s, "start", lambda camera: LENS)
    monkeypatch.setattr(s, "watch", lambda video, window: (None, np.array([[0.0, 0], [2, -3], [0, 0]])))
    calls = []
    monkeypatch.setattr(s, "fit", lambda picture, x, marks, pixels: calls.append(marks) or view())
    for _ in range(2):
        v = s.Scene(tmp_path, tmp_path, "117093_1st")
    assert len(calls) == 1 and calls[0].tolist() == [[-52.5, -34]]             # the published y grows towards the camera
    metres, feet, team, keeper, player = v.standing(1)
    assert metres.tolist() == [[3, -4]] and player.tolist() == [7] and not keeper[0]
    assert v.image(1, metres) - v.image(0, metres) == pytest.approx(np.array([[2, -3]]) * 0.8, abs=1e-6)
    assert v.metres(1, feet) == pytest.approx(metres, abs=0.01)
