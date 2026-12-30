import numpy as np
import pytest

from onball.follow import _bridged, follow
from onball.pitch import Camera
from onball.schema import FPS, FRAME_H, FRAME_W
from onball.teams import WHOLE

KITS = {"a": (90, 0, -5, 85, 0, -3), "b": (45, 12, -48, 45, 5, -35), "odd": (50, 50, 20, 50, 30, 20)}
GROUND = 45, -35, 30, 10
SCALE = 10                           # pixels of a metre in the pictures of above()
STAYS = [(x, y) for x in (-22, -11, 0, 11, 22) for y in (-13, 13)]             # where the ten others of each team stand


def above(x=0.0, y=0.0):
    """A camera that looks straight down on this place of the pitch: 64 x 36 metres are in the picture."""
    zoom = SCALE * 50 / (FRAME_W / 2)
    return Camera([zoom, 0, -zoom * x / 50, 0, zoom, -zoom * y / 50, 0, 0, 0, 0, 105, 68])


def walk(*stops):
    """Places (n, 2), one for each image, of who is at (second, x, y) and goes straight on to the next stop."""
    second, x, y = np.array(stops, float).T
    t = np.arange(round(second[-1] * FPS)) / FPS
    return np.stack([np.interp(t, second, x), np.interp(t, second, y)], 1)


def unseen(places, *spells):
    """The same places without those of some spells, (from, to) in seconds."""
    places = places.copy()
    for a, b in spells:
        places[round(a * FPS):round(b * FPS)] = np.nan
    return places


def others(n, rng, kits="ab"):
    """Ten men of each team who hardly move, so that there are teams to learn."""
    out = []
    for team, kit in enumerate(kits):
        for x, y in STAYS:
            sway = np.cumsum(rng.normal(0, 0.03, (n, 2)), 0)
            out.append((kit, np.array([x + 4 * team - 2, y + 2 * team]) + sway - np.linspace(0, 1, n)[:, None] * sway[-1]))
    return out


def film(men, cameras=None, seed=0):
    """What the engine keeps of a film, from [(kit, places)] with NaN where somebody is hidden, and who each box is.

    The ids are random: nobody may look at them. Boxes shake, colours too, and who is outside the picture has no box."""
    rng = np.random.default_rng(seed)
    n = max(len(p) for _, p in men)
    cameras = cameras or [above()] * n
    images, who = [], []
    for t in range(n):
        here = [i for i, (_, p) in enumerate(men) if t < len(p) and np.isfinite(p[t]).all()]
        feet = cameras[t].to_image(np.array([men[i][1][t] for i in here]).reshape(-1, 2))
        inside = (feet[:, 0] > 5) & (feet[:, 0] < FRAME_W - 5) & (feet[:, 1] > 20) & (feet[:, 1] < FRAME_H + 8)
        here, feet = np.array(here, int)[inside], feet[inside]
        turn = rng.permutation(len(here))
        here, feet = here[turn], feet[turn] + rng.normal(0, 0.4, (len(turn), 2))
        looks = np.array([(*KITS[men[i][0]], *GROUND, 1, 1) for i in here], float).reshape(-1, WHOLE)
        looks[:, :10] += rng.normal(0, 3, (len(here), 10))
        boxes = np.c_[feet - (5, 30), feet + (5, 0), np.full(len(here), 0.8)].astype(np.float32)
        images.append((rng.integers(0, 5, len(here)), boxes, looks.astype(np.float32)))
        who.append(here)
    return images, cameras, who


def names(new, who, man, start=0.0, end=1e9):
    """The names that this man has between two seconds."""
    return {int(i) for t, (ids, w) in enumerate(zip(new, who)) if start <= t / FPS < end for i in ids[w == man]}


def fits(new, images):
    """One name for each box, and nobody twice in one image."""
    assert [len(x) for x in new] == [len(x[1]) for x in images]
    assert all(np.issubdtype(x.dtype, np.integer) and (x >= 0).all() and len(set(x.tolist())) == len(x) for x in new)


def run(men, cameras=None, **more):
    images, cameras, who = film(men, cameras, **more)
    new = follow(images, cameras)
    fits(new, images)
    return new, who


def scene(*men, seconds, seed=0):
    """These men, number 0 first, among twenty others."""
    return [*men, *others(round(seconds * FPS), np.random.default_rng(seed))]


def test_whoever_is_seen_all_the_time_has_one_name():
    new, who = run(scene(seconds=20))
    each = [names(new, who, man) for man in range(20)]
    assert all(len(x) == 1 for x in each) and len(set.union(*each)) == 20


@pytest.mark.parametrize("seed", range(3))
def test_two_men_of_different_teams_cross_and_keep_their_names(seed):
    """They pass each other in a second and a half, one behind the other for some of it."""
    a = walk((0, -6, 0), (6, 6, 0.5))
    b = unseen(walk((0, 6, 0.4), (6, -6, 0)), (2.8, 3.2))
    new, who = run(scene(("a", a), ("b", b), seconds=6), seed=seed)
    assert len(names(new, who, 0)) == len(names(new, who, 1)) == 1
    assert names(new, who, 0) != names(new, who, 1)


@pytest.mark.parametrize("seed", range(3))
def test_men_of_different_teams_who_meet_and_turn_back_keep_their_names(seed):
    """From the places alone it looks as if they had passed each other. The clothes tell."""
    a = unseen(walk((0, -7, 0), (3, 0, 0), (6, -7, 0)), (2.6, 3.4))
    b = unseen(walk((0, 7, 0), (3, 0, 0), (6, 7, 0)), (2.6, 3.4))
    new, who = run(scene(("a", a), ("b", b), seconds=6), seed=seed)
    assert not names(new, who, 0) & names(new, who, 1)
    assert len(names(new, who, 0)) == len(names(new, who, 1)) == 1


@pytest.mark.parametrize("seed", range(3))
def test_two_men_of_one_team_cross_at_speed(seed):
    a = walk((0, -14, 0), (4, 14, 0.4))
    b = unseen(walk((0, 14, 0.3), (4, -14, 0)), (1.85, 2.15))
    new, who = run(scene(("a", a), ("a", b), seconds=4), seed=seed)
    assert len(names(new, who, 0)) == len(names(new, who, 1)) == 1
    assert names(new, who, 0) != names(new, who, 1)


def test_somebody_hidden_for_a_second_gets_his_name_back():
    a = unseen(walk((0, -5, 0), (8, 5, 3)), (3, 4))
    new, who = run(scene(("a", a), seconds=8))
    assert len(names(new, who, 0)) == 1


def test_two_who_may_be_either_are_not_joined():
    """Two of one team come from left and right, are hidden for a second and a half, and one leaves up, one down."""
    a = unseen(walk((0, -5, 0), (3, 0, 0), (4, 0, 0), (7, 0, 6)), (2.7, 4.2))
    b = unseen(walk((0, 5, 0), (3, 0, 0), (4, 0, 0), (7, 0, -6)), (2.7, 4.2))
    new, who = run(scene(("a", a), ("a", b), seconds=7))
    before = names(new, who, 0, 0, 3) | names(new, who, 1, 0, 3)
    after = names(new, who, 0, 4) | names(new, who, 1, 4)
    assert len(before) == len(after) == 2 and not before & after


def test_a_man_who_comes_back_after_twenty_seconds():
    """He leaves the picture and comes back near that place, in the clothes of his team: nobody else was missing."""
    away = unseen(walk((0, 20, 0), (6, 34, 0), (25, 34, 1), (31, 20, 2)), (5, 25.3))
    new, who = run(scene(("a", away), seconds=31))
    assert names(new, who, 0, 0, 5) == names(new, who, 0, 26) and len(names(new, who, 0)) == 1


def test_another_man_in_other_clothes_does_not_take_his_name():
    a = unseen(walk((0, 20, 0), (6, 30, 0), (20, 30, 0)), (6, 20))
    b = unseen(walk((0, 30, 0), (14, 30, 0), (20, 20, 0)), (0, 14))
    new, who = run(scene(("a", a), ("b", b), seconds=20))
    assert not names(new, who, 0) & names(new, who, 1)


def test_a_camera_that_turns_changes_nothing():
    n = round(8 * FPS)
    a = unseen(walk((0, -5, 0), (8, 5, 3)), (3, 4))
    new, who = run(scene(("a", a), seconds=8), [above(6 * np.sin(t / 15)) for t in range(n)])
    assert all(len(names(new, who, man)) == 1 for man in (0, 5, 6, 9, 10, 15, 16))      # those who are always in the picture


def test_without_any_camera_a_name_lasts_too():
    """No metres then, only pixels, and the camera turns."""
    n = round(8 * FPS)
    a = unseen(walk((0, -5, 0), (8, 5, 3)), (3, 3.4))
    images, _, who = film(scene(("a", a), seconds=8), [above(3 * np.sin(t / 15)) for t in range(n)])
    for cameras in ([None] * n, None):
        new = follow(images, cameras)
        fits(new, images)
        assert all(len(names(new, who, man)) == 1 for man in (0, 5, 6, 9, 10, 15, 16))


def cut_scene(gap):
    """Six seconds, then a cut to another place and a nearer view of the pitch, whose camera is found `gap` images later."""
    n, near = round(12 * FPS), above(20, 3)
    men = scene(("a", walk((0, 12, 0), (12, 24, 6))), seconds=12)
    images, cameras, who = film(men, [above(-4) if t < n // 2 else near for t in range(n)])
    return images, [None if n // 2 <= t < n // 2 + gap else c for t, c in enumerate(cameras)], who


@pytest.mark.parametrize("gap", (0, 3, 8, 75))
def test_after_a_cut_nobody_takes_the_name_of_another(gap):
    """The pitch tells who is who again; as long as it is not known there are new names, never wrong ones."""
    images, cameras, who = cut_scene(gap)
    new = follow(images, cameras)
    fits(new, images)
    each = [names(new, who, man) for man in range(21)]
    assert sum(len(x) for x in each) == len(set.union(*each))
    if gap < 10:
        assert len(each[0]) == 1


def test_nobody_gets_the_number_of_who_is_still_there_when_the_pitch_comes_back():
    """While the pitch is lost somebody comes in beside a man of his team who leaves a moment later."""
    n, lost = round(12 * FPS), range(75, 95)
    stays, comes = walk((0, 0, 0), (12, 0.5, 0)), walk((0, 2, 0), (12, 2.5, 0))
    stays[88:], comes[:82] = np.nan, np.nan
    for seed in range(4):
        images, cameras, who = film(scene(("a", stays), ("a", comes), seconds=12, seed=seed), seed=seed)
        fits(follow(images, [None if t in lost else c for t, c in enumerate(cameras)]), images)


@pytest.mark.parametrize("seed", (0, 4, 6))
def test_without_any_camera_a_cut_gives_new_names(seed):
    """Forty men stand here and there, and after the cut somebody is always near the pixels where another was."""
    rng, at, n = np.random.default_rng(seed), np.zeros((0, 2)), 100
    while len(at) < 40:
        one = rng.uniform((-45, -25), (45, 25))
        if (np.linalg.norm(at - one, axis=1) > 4).all():
            at = np.r_[at, one[None]]
    men = [("ab"[i % 2], place + np.cumsum(rng.normal(0, 0.03, (n, 2)), 0)) for i, place in enumerate(at)]
    images, _, who = film(men, [above(-10, -4) if t < n // 2 else above(12, 5) for t in range(n)])
    new = follow(images, None)
    fits(new, images)
    assert not set(np.concatenate(new[:n // 2]).tolist()) & set(np.concatenate(new[n // 2:]).tolist())


def test_cameras_lost_for_a_moment_lie_between_their_neighbours_but_not_over_a_cut():
    found = _bridged([above(0), None, None, above(3), None, above(30), *[None] * 13, above(30)])
    assert [None if c is None else round(c.to_metres([(319.5, 179.5)])[0, 0], 6) for c in found[:6]] == [0, 1, 2, 3, None, 30]
    assert found[6:19] == [None] * 13                      # too long


def test_a_camera_lost_for_a_moment_while_it_turns():
    n = round(8 * FPS)
    images, cameras, who = film(scene(seconds=8), [above(5 * np.sin(t / 3)) for t in range(n)])
    new = follow(images, [None if 36 <= t < 44 else c for t, c in enumerate(cameras)])
    fits(new, images)
    assert all(len(names(new, who, man)) == 1 for man in (4, 5, 8, 9, 14, 15))


def test_a_name_that_went_to_the_other_team_is_cut():
    """One takes the place of another from one image to the next, and for a moment nobody's clothes are seen."""
    way = walk((0, -1, 4), (8, 1, 4))
    images, cameras, who = film(scene(("a", unseen(way, (4, 8))), ("b", unseen(way, (0, 4))), seconds=8))
    for (_, _, looks), w in zip(images[46:54], who[46:54]):
        looks[w < 2] = np.nan
    new = follow(images, cameras)
    fits(new, images)
    assert not names(new, who, 0, 0, 3.6) & names(new, who, 1, 4.4)


def test_a_glimpse_of_him_beside_his_way_is_his():
    """He is hidden for a second but for two images, and there his box is a metre off."""
    a = unseen(walk((0, -5, 0), (8, 5, 3)), (3, 3.44), (3.6, 4))
    a[43:45, 1] += 1
    new, who = run(scene(("a", a), seconds=8))
    assert len(names(new, who, 0)) == 1


def test_nobody_there():
    nobody = np.zeros(0, int), np.zeros((0, 5), np.float32), np.zeros((0, WHOLE), np.float32)
    assert follow([], []) == []
    for cameras in (None, [None] * 3, [above()] * 3):
        assert [len(x) for x in follow([nobody] * 3, cameras)] == [0, 0, 0]


def test_one_box_and_boxes_far_apart_in_time():
    nobody = np.zeros(0, int), np.zeros((0, 5)), np.zeros((0, WHOLE))
    one = np.array([7]), np.array([[300, 100, 310, 130, 0.9]]), np.full((1, WHOLE), np.nan)
    for camera in (None, above()):
        assert [len(x) for x in follow([one], [camera])] == [1]
        new = follow([one, *[nobody] * 40, one], [camera] * 42)
        assert len(new[0]) == len(new[41]) == 1


def test_clothes_that_are_not_seen_stop_nobody():
    images, cameras, who = film(scene(("a", walk((0, -5, 0), (6, 5, 3))), seconds=6))
    for share in (1.0, 0.3):                         # all looks are missing, or some
        rng = np.random.default_rng(0)
        blind = [(i, b, np.where(rng.random((len(x), 1)) < share, np.nan, x)) for i, b, x in images]
        new = follow(blind, cameras)
        fits(new, images)
        assert all(len(names(new, who, man)) == 1 for man in range(21))


def test_feet_below_the_picture():
    """The feet of the nearest go out of the picture: their boxes end at its edge, or a little below it."""
    low = walk((0, -5, 16), (3, -2, 18.6), (6, 1, 16))
    images, cameras, who = film(scene(("a", low), seconds=6))
    assert max(b[:, 3].max() for _, b, _ in images) > FRAME_H
    for edge in (FRAME_H + 20, FRAME_H):
        cropped = [(i, np.minimum(b, (FRAME_W, FRAME_H + 20, FRAME_W, edge, 1)), x) for i, b, x in images]
        new = follow(cropped, cameras)
        fits(new, images)
        assert len(names(new, who, 0)) == 1


def test_a_film_without_teams():
    """Everybody wears something else, or all wear the same: there are no two teams, and names last all the same."""
    rng = np.random.default_rng(1)
    men = [("odd", p) for _, p in others(round(6 * FPS), rng)]
    images, cameras, who = film(men)
    mixed = [(i, b, np.c_[x[:, :6] + 40 * np.sin(np.arange(6) + 2.4 * w[:, None]), x[:, 6:]])
             for (i, b, x), w in zip(images, who)]
    for kind in (images, mixed):
        new = follow(kind, cameras)
        fits(new, images)
        assert all(len(names(new, who, man)) == 1 for man in range(20))


def test_places_too_far_away_are_not_known():
    """The camera gives no metres for what is far from the pitch: such boxes still get a name, once in an image."""
    n = round(6 * FPS)
    images, _, who = film(scene(seconds=6))
    new = follow(images, [above(80 + t / n, 60) for t in range(n)])
    fits(new, images)


def test_the_old_numbers_are_not_looked_at_and_nothing_is_changed():
    images, cameras, _ = film(scene(("a", unseen(walk((0, -5, 0), (4, 5, 3)), (1, 2))), seconds=4))
    before = [tuple(x.copy() for x in image) for image in images]
    one, two = follow(images, cameras), follow([(np.full(len(i), 3), *rest) for i, *rest in images], cameras)
    assert all((x == y).all() for x, y in zip(one, two))
    assert all((x == y).all() for a, b in zip(before, images) for x, y in zip(a, b))
