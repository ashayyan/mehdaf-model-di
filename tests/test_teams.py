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


def test_equal_kits_are_unknown():
    rng = np.random.default_rng(2)
    red, yellow = (200, 30, 40), (240, 220, 40)
    model = TeamModel().fit(np.concatenate([kit(red, 2000, rng), kit(yellow, 100, rng)]))
    assert {model.predict(lab(c))[0] for c in (red, yellow)} == {None}


def test_pale_kits_in_harsh_light_are_told_apart():
    """White and yellow that are nearly washed out: close to each other, but closer still to their own team."""
    rng = np.random.default_rng(5)
    white, yellow = np.array([97, -4, 4]), np.array([96, -7, 16])
    model = TeamModel().fit(np.concatenate([white + rng.normal(0, 2, (900, 3)), yellow + rng.normal(0, 2, (1000, 3)),
                                            kit((200, 30, 40), 80, rng)]))
    assert {model.predict(white)[0], model.predict(yellow)[0]} == {"A", "B"}
    assert model.predict(lab((200, 30, 40)))[0] is None
    assert 0.9 < model.chances(white).sum() <= 1 and model.chances(None).tolist() == [0, 0]


def shade(colours, light):
    """The same shirts in weaker light, given as a part of the full light."""
    image = cv2.cvtColor(np.float32(colours)[None], cv2.COLOR_LAB2RGB)
    linear = np.where(image > 0.04045, ((image + 0.055) / 1.055) ** 2.4, image / 12.92) * light
    image = np.where(linear > 0.0031308, 1.055 * linear ** (1 / 2.4) - 0.055, linear * 12.92)
    return cv2.cvtColor(np.float32(image), cv2.COLOR_RGB2LAB)[0]


def test_one_kit_in_changing_light_is_not_two_teams():
    spread = np.tile(lab((200, 30, 40)), (1000, 1))
    spread[:, 0] = np.random.default_rng(6).uniform(35, 80, 1000)
    assert TeamModel().fit(spread).predict(lab((200, 30, 40)))[0] is None


def test_two_kits_of_one_hue_are_told_apart():
    """Sky and navy differ as a kit in the sun and the same kit in the shade do. Both are common, so they are teams."""
    rng = np.random.default_rng(9)
    model = TeamModel().fit(np.concatenate([np.array(c) + rng.normal(0, 5, (800, 3)) for c in ((93, -10, 1), (45, -7, -3))]))
    assert {model.predict(np.array(c))[0] for c in ((93, -10, 1), (45, -7, -3))} == {"A", "B"}


def test_players_in_the_shade_keep_their_team():
    rng = np.random.default_rng(7)
    for one, two in (((200, 30, 40), (30, 60, 200)), ((240, 240, 240), (240, 220, 40)), ((30, 130, 60), (240, 130, 20))):
        shirts = [kit(c, 1000, rng, spread=3) for c in (one, two)]
        dark = [shade(s[:300], 0.35) for s in shirts]
        model = TeamModel().fit(np.concatenate([*dark, *(s[300:] for s in shirts)]))
        for team, (sun, dim) in enumerate(zip((one, two), dark)):
            letter = model.predict(lab(sun))[0]
            assert letter and np.mean([model.predict(c)[0] == letter for c in dim]) > 0.9, (one, two, team)


def test_a_kit_with_many_shades_beside_a_plain_one_keeps_its_players():
    rng = np.random.default_rng(8)
    plain = lab((240, 240, 240)) + rng.normal(0, 2, (1500, 3))
    mixed = lab((30, 60, 200)) + rng.normal(0, 9, (800, 3))
    model = TeamModel().fit(np.concatenate([plain, mixed]))
    letter = model.predict(lab((30, 60, 200)))[0]
    assert letter and np.mean([model.predict(c)[0] == letter for c in mixed]) > 0.9


def test_team_letters_do_not_depend_on_who_is_seen_more():
    """Half a match and the whole match, or two runs, must call the same team A."""
    for one, two in (((200, 30, 40), (235, 235, 235)), ((30, 60, 200), (200, 30, 40)), ((20, 20, 20), (240, 240, 240))):
        named = set()
        for n in (300, 700):
            rng = np.random.default_rng(4)
            shirts = np.concatenate([kit(one, n, rng), kit(two, 1000 - n, rng)])
            for order in (np.arange(1000), np.arange(1000)[::-1], *(rng.permutation(1000) for _ in range(3))):
                model = TeamModel().fit(shirts[order])
                named.add((model.predict(lab(one))[0], model.predict(lab(two))[0]))
        assert len(named) == 1 and set(*named) == {"A", "B"}


def test_no_colours_means_unknown():
    assert TeamModel().predict(lab((200, 30, 40)))[0] is None
    assert TeamModel().fit([]).predict(lab((200, 30, 40)))[0] is None
