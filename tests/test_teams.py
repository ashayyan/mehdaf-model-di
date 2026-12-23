import cv2
import numpy as np

from onball.teams import TeamModel, shirt_colour

GRASS = (60, 120, 50)


def lab(rgb):
    return cv2.cvtColor(np.float32([[rgb]]) / 255, cv2.COLOR_RGB2LAB)[0, 0]


def scene(shirt, x=100, shorts=(240, 240, 240)):
    """A small player standing on noisy grass. Returns the image and the player's box."""
    image = np.clip(np.random.default_rng(0).normal(GRASS, 6, (200, 200, 3)), 0, 255).astype(np.uint8)
    image[80:85, x + 4:x + 8] = 200, 150, 120
    image[85:95, x + 2:x + 10] = shirt
    image[95:100, x + 3:x + 9] = shorts
    return image, np.array([x, 80, x + 12, 110], float)


def kit(rgb, n, rng, spread=4):
    return lab(rgb) + rng.normal(0, spread, (n, 3))


def test_shirt_colour_ignores_the_grass():
    for rgb in ((200, 30, 40), (240, 240, 240), (20, 40, 130), (20, 200, 60)):
        assert np.linalg.norm(shirt_colour(*scene(rgb)) - lab(rgb)) < 12, rgb


def test_shirt_colour_unknown_when_there_is_nothing_to_see():
    image, box = scene(GRASS, shorts=GRASS)
    image[80:85] = GRASS
    assert shirt_colour(image, box) is None
    assert shirt_colour(image, [500, 500, 520, 540]) is None
    assert shirt_colour(image, [10, 10, 11, 12]) is None


def test_two_teams_are_told_apart_and_others_are_unknown():
    rng = np.random.default_rng(1)
    red, white, yellow, black = (200, 30, 40), (235, 235, 235), (240, 220, 40), (20, 20, 20)
    model = TeamModel().fit(np.concatenate([kit(red, 1000, rng), kit(white, 900, rng), kit(yellow, 70, rng),
                                            kit(black, 90, rng)]))
    (a, pa), (b, pb) = model.predict(lab(red)), model.predict(lab(white))
    assert {a, b} == {"A", "B"} and min(pa, pb) > 0.9
    for other in (yellow, black):
        team, conf = model.predict(lab(other))
        assert team is None and conf < 0.6
    assert model.predict(None) == (None, 0.0)


def test_similar_kits_are_unknown():
    rng = np.random.default_rng(2)
    red, claret, yellow = (200, 30, 40), (175, 35, 50), (240, 220, 40)
    model = TeamModel().fit(np.concatenate([kit(red, 1000, rng), kit(claret, 1000, rng), kit(yellow, 100, rng)]))
    assert {model.predict(lab(c))[0] for c in (red, claret, yellow)} == {None}


def test_team_letters_do_not_depend_on_who_is_seen_more():
    """Half a match and the whole match, or two runs, must call the same team A."""
    for one, two in (((200, 30, 40), (235, 235, 235)), ((30, 60, 200), (200, 30, 40)), ((20, 20, 20), (240, 240, 240))):
        named = []
        for n in (300, 700):
            rng = np.random.default_rng(4)
            model = TeamModel().fit(np.concatenate([kit(one, n, rng), kit(two, 1000 - n, rng)]))
            named.append((model.predict(lab(one))[0], model.predict(lab(two))[0]))
        assert named[0] == named[1] and set(named[0]) == {"A", "B"}


def test_no_colours_means_unknown():
    assert TeamModel().predict(lab((200, 30, 40)))[0] is None
    assert TeamModel().fit([]).predict(lab((200, 30, 40)))[0] is None


def test_reference_from_the_user_names_the_teams():
    rng = np.random.default_rng(3)
    red, blue = (200, 30, 40), (30, 60, 200)
    model = TeamModel().fit(np.concatenate([kit(red, 500, rng), kit(blue, 400, rng)]))
    for team, other in (("A", "B"), ("B", "A")):
        model.set_reference(team, kit(blue, 5, rng))
        assert model.predict(lab(blue))[0] == team and model.predict(lab(red))[0] == other
