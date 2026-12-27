import cv2
import numpy as np
import pytest

from onball import pitch as p

# a camera 60 m from the middle and 15 m up that looks at a place on the pitch
UP, BACK = 15.0, 60.0


def pose(aim=(0.0, 5.0), zoom=2.2, bends=(0.03, -0.02), size=(105.0, 68.0)):
    eye = np.array([0, -BACK, UP])
    ahead = np.array([*aim, 0]) - eye
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right)
    turn = np.stack([right, -np.cross(right, ahead), ahead])
    h = np.diag([zoom, zoom, 1]) @ np.c_[turn[:, :2] * p.UNIT, -turn @ eye]
    return p.Camera(np.r_[(h / h[2, 2]).ravel()[:8], bends, size])


def picture(camera, paint=True):
    """The pitch as this camera sees it (RGB), and the finder's map with a mark on every visible point."""
    img = np.full((360, 640, 3), (50, 130, 40), np.uint8)
    img = np.clip(img + np.random.default_rng(0).normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    if paint:
        place, _ = p.lines(0.25, camera.size)
        at = camera.to_image(place)
        for a, b in zip(at, at[1:]):
            if np.isfinite([a, b]).all() and np.abs([a, b]).max() < 2000 and np.linalg.norm(a - b) < 15:
                cv2.line(img, *(tuple(int(v) for v in np.round(e * 16)) for e in (a, b)), (235, 235, 235), 3, cv2.LINE_AA, 4)
    heat = np.zeros((p.POINTS, 45, 80), np.float32)
    y, x = np.mgrid[:45, :80]
    for k, (u, v) in enumerate(camera.to_image(p.points(camera.size))):
        if 0 <= u < 640 and 0 <= v < 360:
            g = np.exp(-((x - (u - 3.5) / 8) ** 2 + (y - (v - 3.5) / 8) ** 2) / 2)
            heat[k] = 0.9 * g / g.sum()
    return img, heat


def grid(camera):
    """Places of the pitch that the picture shows."""
    g = np.stack(np.meshgrid(np.linspace(-50, 50, 41), np.linspace(-33, 33, 23)), -1).reshape(-1, 2)
    at = camera.to_image(g)
    return g[((at > 5) & (at < [635, 355])).all(1)]


def off(got, true):
    g = grid(true)
    return np.linalg.norm(got.to_metres(true.to_image(g)) - g, axis=1)


def standing(camera_of, place, tall):
    """Box of a thing of this height (metres) at a place: the camera sees the head where one that stands lower by as much sees the ground."""
    feet, head = camera_of(UP).to_image([place])[0], camera_of(UP - tall).to_image([place])[0]
    return [feet[0] - 3, head[1], feet[0] + 3, feet[1]]


def lowered(up, aim=(0.0, 5.0), zoom=2.2):
    """The camera of pose() at another height above the ground, looking the same way."""
    eye = np.array([0, -BACK, UP])
    ahead = np.array([*aim, 0]) - eye
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right)
    turn = np.stack([right, -np.cross(right, ahead), ahead])
    h = np.diag([zoom, zoom, 1]) @ np.c_[turn[:, :2] * p.UNIT, -turn @ [0, -BACK, up]]
    return p.Camera(np.r_[(h / h[2, 2]).ravel()[:8], 0.03, -0.02, 105.0, 68.0])


def test_heights_are_parts_of_the_height_of_the_camera_wherever_somebody_stands():
    places = [(0, -20), (-15, 0), (20, 10), (0, 34), (-30, 40)]
    c = lowered(UP)
    people, lamps = (c.heights(np.array([standing(lowered, at, tall) for at in places])) for tall in (1.8, 2.7))
    assert people == pytest.approx(1.8 / UP, rel=0.08) and lamps == pytest.approx(2.7 / UP, rel=0.08)
    assert np.isnan(c.heights(np.array([[300, 5, 310, 8], [300, 300, 310, 359], [0, 200, 8, 240]]))).all()    # sky, cut off


def test_metres_and_pixels_undo_each_other():
    c = pose()
    g = grid(c)
    assert len(g) > 100 and c.to_metres(c.to_image(g)) == pytest.approx(g, abs=0.01)
    assert np.isnan(c.to_metres([[320, -300]])).all()
    near, far, right = c.to_image([[0, 0], [0, 20], [10, 0]])
    assert far[1] < near[1] and right[0] > near[0]


def test_the_lines_lie_where_the_points_are():
    place, along = p.lines(0.05)
    assert np.linalg.norm(along, axis=1) == pytest.approx(1)
    away = np.linalg.norm(p.points()[:, None] - place, axis=2).min(1)
    assert np.sort(away)[:-3].max() < 0.05 and (away > 1).sum() == 3 - 1        # only the penalty spots lie on no line


@pytest.mark.parametrize("aim", [(0, 5), (-35, 5), (38, 0)])
def test_one_picture_is_enough(aim):
    true = pose(aim)
    got = p.Follower().add(*picture(true)[::-1])
    assert got.sure > 0.5 and np.median(off(got, true)) < 0.15 and np.percentile(off(got, true), 90) < 0.6


def test_wrong_marks_do_not_matter():
    true = pose((-35, 5))
    img, heat = picture(true)
    k = np.flatnonzero(heat.max((1, 2)) > 0)
    for j in k[::4]:
        heat[j] = np.roll(heat[j], (9, -14), (0, 1))
    got = p.Follower().add(heat, img)
    assert np.median(off(got, true)) < 0.2


def test_a_moving_picture_is_followed_when_points_are_missing():
    f, misses = p.Follower(), []
    for i in range(30):
        true = pose((-30 + i, 5), 2.2 + 0.02 * i)
        img, heat = picture(true)
        if i > 5:
            heat[np.random.default_rng(i).random(p.POINTS) < 0.7] = 0
        misses.append(np.median(off(f.add(heat, img), true)))
    assert max(misses) < 0.4


def test_after_a_cut_the_old_camera_is_forgotten():
    f, near = p.Follower(), pose((-35, 5))
    for _ in range(5):
        f.add(*picture(near)[::-1])
    true = pose((36, 0), 2.6)
    f.reset()
    assert np.median(off(f.add(*picture(true)[::-1]), true)) < 0.2
    for _ in range(p.LOST + 1):                        # a cut that nobody noticed
        got = f.add(*picture(near)[::-1])
    assert np.median(off(got, near)) < 0.2


def test_nothing_is_said_without_a_pitch():
    f, true, empty = p.Follower(), pose(), np.zeros((p.POINTS, 45, 80), np.float32)
    grass = picture(true, paint=False)[0]
    assert f.add(empty, grass) is None
    f.add(*picture(true)[::-1])
    assert not any(f.add(empty, grass) for _ in range(25))                  # neither points nor paint: at once


def test_a_poor_camera_stays_in_doubt_even_if_a_search_betters_it(monkeypatch):
    f, true, searched = p.Follower(), pose(), []
    paint, heat = picture(true)
    f.add(heat, paint)
    begin = f._begin

    def poor(seen, image):
        searched.append(1)
        return begin(seen, image)
    monkeypatch.setattr(f, "_begin", poor)
    level = iter(np.linspace(0.1, 0.4, 500))           # every camera fits a little better than the last, none well
    monkeypatch.setattr(f, "_fits", lambda seen: next(level))
    said = [f.add(heat, paint) for _ in range(p.LOST)]
    assert len(searched) == 2 and said[-1] is None and f.q is None


def test_the_lines_alone_keep_the_camera():
    f, true, empty = p.Follower(), pose(), np.zeros((p.POINTS, 45, 80), np.float32)
    f.add(*picture(true)[::-1])
    said = [f.add(empty, picture(true)[0]) for _ in range(10)]
    assert all(said) and np.median(off(said[-1], true)) < 0.3


def test_worn_lines_are_no_reason_to_refuse_many_points_that_agree():
    true = pose((38, 0))
    grass, heat = picture(true, paint=False)
    there = np.flatnonzero(heat.any((1, 2)))
    assert len(there) >= p.ENOUGH
    got = p.Follower().add(heat, grass)
    assert got and got.sure > 0.4 and np.median(off(got, true)) < 0.3
    few = heat.copy()
    few[there[5:]] = 0
    assert p.Follower().add(few, grass) is None                               # five points alone prove nothing
    rng = np.random.default_rng(1)
    wrong = heat[rng.permutation(p.POINTS)]
    assert p.Follower().add(wrong, grass) is None                             # nor do many that do not agree


def test_a_camera_that_shows_no_line_at_all_is_no_reason_to_fail():
    f, true = p.Follower(), pose()
    f.add(*picture(true)[::-1])
    f.q[p.ASIDE] += 1.5                                # the pitch is far beside the picture
    f.add(np.zeros((p.POINTS, 45, 80), np.float32), picture(true)[0])


def test_the_size_of_the_pitch_is_learned_and_survives_a_cut():
    f = p.Follower()
    shown = [picture(pose((x, 0), 1.3, size=(101, 64)))[::-1] for x in range(-26, 27, 4)]
    for _ in range(20):
        for heat, image in shown + shown[::-1]:
            f.add(heat, image)
    f.reset()
    assert 100 < f.size[0] < 102 and 63 < f.size[1] < 66          # the width is seldom seen as a whole


def follow(path, true, cuts=()):
    """Cameras for a film taken by the cameras `true`, eight images at a time."""
    got = []
    for a in range(0, len(true), 8):
        images, heats = zip(*(picture(c) for c in true[a:a + 8]))
        got += path.add(np.stack(heats)[::p.EVERY], images, [a + k in cuts for k in range(len(images))])
        assert len(got) > min(a + 8, len(true)) - p.EVERY
    return got + path.finish()


def test_some_of_the_images_are_enough_and_the_others_lie_between():
    true = [pose((-20 + i, 5)) for i in range(18)]
    got = follow(p.PitchPath(), true)
    assert len(got) == 18
    assert max(np.median(off(g, t)) for g, t in zip(got[:-1], true)) < 0.4      # after the last look it stands still


def test_a_fast_pan_that_starts_and_stops():
    x = -35 + 70 / (1 + np.exp(-(np.arange(48) - 24) / 5))                      # up to 3.5 m, 25 pixels, an image
    true = [pose((a, 5), 2.4) for a in x]
    got = follow(p.PitchPath(), true)
    assert all(got) and max(np.median(off(g, t)) for g, t in zip(got[:45], true)) < 1      # what follows is a guess


def test_what_lies_after_the_last_look_goes_on_as_before():
    true = [pose((-30 + i, 5)) for i in range(32)]                              # the last look is at number 28
    got = follow(p.PitchPath(), true)
    assert np.median(off(got[31], true[31])) < 0.6 < 1.5 < np.median(off(got[28], true[31]))


def test_a_cut_is_not_bridged():
    true = [pose((-35, 5))] * 6 + [pose((36, 0), 2.6)] * 6
    got = follow(p.PitchPath(), true, cuts=[6])
    assert len(got) == 12 and max(np.median(off(g, t)) for g, t in zip(got, true)) < 0.4
    got = follow(p.PitchPath(), true, cuts=[5, 7])
    assert got[4] and not got[5] and not got[6] and got[7]                      # nobody looked at what is between the cuts


def test_a_view_that_no_camera_fits_is_not_searched_in_every_look(monkeypatch):
    """A search takes long. After some that failed there are pauses, but a new view is searched at once."""
    f, searched, wrong = p.Follower(), [], np.zeros((p.POINTS, 45, 80), np.float32)
    rng, begin = np.random.default_rng(3), f._begin
    for k in rng.choice(p.POINTS, 12, replace=False):
        wrong[k, rng.integers(4, 41), rng.integers(4, 76)] = 0.9
    monkeypatch.setattr(f, "_begin", lambda seen, image: searched.append(1) or begin(seen, image))
    paint, heat = picture(pose())
    grass = picture(pose(), paint=False)[0]
    assert not any(f.add(wrong, grass) for _ in range(40)) and len(searched) <= 2 * p.AGAIN + 40 / p.AGAIN
    assert any(f.add(heat, paint) for _ in range(p.AGAIN))             # the pitch comes back without a cut
    for _ in range(40):
        f.add(wrong, grass)
    f.reset()
    assert f.add(heat, paint)
