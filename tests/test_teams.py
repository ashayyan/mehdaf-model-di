import cv2
import numpy as np

from onball.teams import EVEN_OUT, MIN_SHARE, WHOLE, WIDE, TeamModel, distinct, look, shirt_colour, shirts_of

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


def test_look_gives_shirt_shorts_ground_and_size():
    image, box = scene((200, 30, 40))
    seen = look(image, box)
    assert seen.shape == (WHOLE,) and np.allclose(seen[:3], shirt_colour(image, box))
    assert np.linalg.norm(seen[3:6] - lab((240, 240, 240))) < 12 and np.linalg.norm(seen[6:9] - lab(GRASS)) < 5
    assert seen[9] == 10 and seen[10:].min() > 0.5
    assert np.isnan(look(image, [500, 500, 520, 540])[:9]).all()


def test_clothes_in_the_colour_of_the_grass_are_seen_but_known_to_hardly_stand_out():
    seen = look(*scene((200, 30, 40), shorts=(56, 112, 48)))
    assert np.linalg.norm(seen[3:6] - lab((56, 112, 48))) < 12
    assert seen[10] > 0.9 and seen[11] < MIN_SHARE
    told = distinct(np.stack([seen, look(*scene((200, 30, 40)))]))
    assert told.shape == (2, WIDE) and np.isnan(told[0, 3:6]).all() and np.isfinite(told[1]).all()
    assert np.array_equal(told[0, [0, 1, 2, 6, 7, 8, 9]], seen[[0, 1, 2, 6, 7, 8, 9]])


def looks(shirt, shorts, n, rng, light):
    """Players of one team; `light` (n,) from 0 to 1 turns white into a dull blue, and the grass too."""
    dull = light[:, None] * (-35, 8, -40)
    return np.c_[shirt + dull + rng.normal(0, 4, (n, 3)), shorts + dull * 0.7 + rng.normal(0, 4, (n, 3)),
                 lab(GRASS) + dull * 0.1 + rng.normal(0, 4, (n, 3)), rng.normal(10, 2, n)]


def test_white_shirts_on_the_side_away_from_the_sun_are_not_blue():
    rng = np.random.default_rng(3)
    x = rng.uniform(-50, 50, (2, 900))
    light = (x + 50) / 100
    white = looks((90, 0, -5), (85, 0, -3), 900, rng, light[0])
    blue = looks((45, 12, -48), (45, 5, -35), 900, rng, light[1] * 0.3)
    places = np.c_[x.ravel(), rng.uniform(-30, 30, 1800)]
    model = TeamModel().fit(np.r_[white, blue], places)
    said = model.all_chances(np.r_[white, blue], places).argmax(1)
    assert (said[:900] == said[0]).mean() > 0.97 and (said[900:] != said[0]).mean() > 0.97
    assert model.chances(white[0], places[0]).tolist() == model.all_chances(white[:1], places[:1])[0].tolist()


def test_one_team_in_changing_light_is_not_two_teams():
    rng = np.random.default_rng(4)
    x = rng.uniform(-50, 50, 1500)
    model = TeamModel().fit(looks((90, 0, -5), (85, 0, -3), 1500, rng, (x + 50) / 100), np.c_[x, np.zeros(1500)])
    assert model.centres is None and model.predict(np.full(WIDE, 50.0)) == (None, 0.0)


def test_players_who_turn_link_the_lit_and_the_shaded_side_of_a_shirt():
    """Four kinds of looks in equal numbers: only who wears them tells which belong together."""
    rng = np.random.default_rng(5)
    light = np.repeat(rng.uniform(0, 1, (2, 60)) > 0.5, 15, 1) * 1.0
    light[:, 5::15] = light[:, 10::15] = 1 - light[:, ::15]
    white, blue = looks((90, 0, -5), (85, 0, -3), 900, rng, light[0]), looks((45, 12, -48), (45, 5, -35), 900, rng, light[1])
    every, tracks = np.r_[white, blue], np.arange(1800) // 15
    said = TeamModel().fit(every, tracks=tracks).all_chances(every).argmax(1)
    right = (said == np.arange(1800) // 900).mean()
    assert max(right, 1 - right) > 0.95


def test_players_who_are_followed_for_long_do_not_push_out_the_others():
    """Without a break in the video one player alone may give more looks than are used."""
    rng = np.random.default_rng(6)
    kits = ((90, 0, -5), (85, 0, -3)), ((45, 12, -48), (45, 5, -35))
    for long, short in ((1800, 1800), (4000, 150), (1100, 20)):
        many = [long] * 4 + [short] * 18
        every = np.concatenate([looks(*kits[i % 2], n, rng, rng.uniform(0, 0.3, n)) for i, n in enumerate(many)])
        tracks = np.repeat(np.arange(22), many)
        said = TeamModel().fit(every, tracks=tracks).all_chances(every).argmax(1)
        right = (said == tracks % 2).mean()
        assert max(right, 1 - right) > 0.95, (long, short)
    alone = looks(*kits[0], 3200, rng, np.zeros(3200))
    assert TeamModel().fit(alone, tracks=np.zeros(3200)).centres is None


def lit(rgb, lights, rng, spread=0.12):
    """Lab of one cloth (or grass) under each light: (n, 3) factors of linear red, green and blue."""
    linear = (np.array(rgb) / 255) ** 2.2 * lights * np.exp(rng.normal(0, spread, (len(lights), 3)))
    return cv2.cvtColor(np.float32(np.clip(linear, 0, 1) ** (1 / 2.2))[None], cv2.COLOR_RGB2LAB)[0]


SUN, SHADE = np.array([1, 0.95, 0.85]), np.array([0.10, 0.13, 0.17])           # low sun is warm, the shade gets the blue of the sky


def sunny(shirt, shorts, shaded, rng):
    """What look() gives of one team in low sun and, where `shaded`, in the deep shade of a stand."""
    lights = np.where(shaded[:, None], SHADE, SUN) * np.exp(rng.normal(0, 0.1, (len(shaded), 1)))
    return np.c_[lit(shirt, lights, rng), lit(shorts, lights, rng), lit(GRASS, lights, rng), rng.normal(10, 2, len(shaded))]


YELLOW, WHITE = ((235, 205, 60), (40, 60, 150)), ((235, 235, 235), (230, 230, 230))


def test_teams_hold_in_low_sun_and_deep_shade():
    """White in the sun, and everything in the shade, are not the teams. Some players cross the edge of the shade."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        shaded = np.repeat(rng.random(120) < 0.5, 12)
        crossing = np.repeat(rng.random(120) < 0.2, 12) & (np.arange(1440) % 12 >= 6)
        shaded ^= crossing
        team = np.repeat(np.arange(120) % 2, 12)
        every = np.where(team[:, None] == 0, sunny(*YELLOW, shaded, rng), sunny(*WHITE, shaded, rng))
        said = TeamModel().fit(every, tracks=np.arange(1440) // 12).all_chances(every)
        right = (said.argmax(1) == team).mean()
        assert max(right, 1 - right) > 0.97 and (said.max(1) > 0.6).mean() > 0.9, (seed, right)


def test_two_dark_kits_in_dull_light_are_told_apart():
    """Brown against dark grey, as in a match at dusk: near each other, but there are always two teams."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        lights = np.array([0.5, 0.55, 0.7]) * np.exp(rng.normal(0, 0.25, (1440, 1)))
        team, tracks = np.repeat(np.arange(120) % 2, 12), np.arange(1440) // 12
        one, other = ((104, 80, 68), (95, 74, 64)), ((97, 86, 88), (89, 80, 84))
        every = np.where(team[:, None] == 0, *(np.c_[lit(shirt, lights, rng, 0.2), lit(shorts, lights, rng, 0.2),
                                                     lit(GRASS, lights, rng), rng.normal(10, 2, 1440)] for shirt, shorts in (one, other)))
        said = TeamModel().fit(every, tracks=tracks).all_chances(every)
        right = (said.argmax(1) == team).mean()
        assert max(right, 1 - right) > 0.9 and (said.max(1) > 0.6).mean() > 0.8, (seed, right)


def test_a_short_clip_may_show_many_more_of_one_team():
    """Eight or nine against three, and the referee, for ten seconds: no reason to move somebody to the other team."""
    for ours, apart, seed in ((8, 4, 29), (9, 5, 8)):
        rng, n = np.random.default_rng(seed), ours + 4
        image, player = np.repeat(np.arange(25), n), np.tile(np.arange(n), 25)
        team = np.where(player < ours, 0, np.where(player < ours + 3, 1, 2))
        way = rng.normal(size=6)
        clothes = rng.normal(0, 0.6, (n, 6))[player] + rng.normal(0, 0.8, (len(player), 6))
        clothes += way / np.linalg.norm(way) * apart * (team == 1)[:, None]
        way = rng.normal(size=6)
        clothes += way / np.linalg.norm(way) * 8 * (team == 2)[:, None]
        lights = np.exp(clothes @ np.linalg.inv(EVEN_OUT).T - 1.5)
        every = np.c_[lit((255,) * 3, lights[:, :3], rng, 0), lit((255,) * 3, lights[:, 3:], rng, 0),
                      lit(GRASS, np.full((len(player), 3), 0.5), rng), rng.normal(10, 2, len(player))]
        said = TeamModel().fit(every, tracks=image // 10 * n + player, images=image).all_chances(every).argmax(1)
        right = (said == team)[team < 2].mean()
        assert max(right, 1 - right) > 0.9, (ours, right)


def test_every_image_shows_as_many_of_one_team_as_of_the_other():
    """The kits differ as much as the light of the two halves of the match, which the grass does not show."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        image, player = np.repeat(np.arange(200), 14), np.tile(np.arange(14), 200)
        team, tracks = player % 2, image // 10 * 14 + player
        clothes = rng.normal(0, 0.8, (2800, 6))
        clothes[:, 0] += 4 * team
        clothes[:, 1] += 4 * (image >= 100)
        lights = np.exp(clothes @ np.linalg.inv(EVEN_OUT).T - 1.5)
        every = np.c_[lit((255,) * 3, lights[:, :3], rng, 0), lit((255,) * 3, lights[:, 3:], rng, 0),
                      lit(GRASS, np.full((2800, 3), 0.5), rng), rng.normal(10, 2, 2800)]
        said = TeamModel().fit(every, tracks=tracks, images=image).all_chances(every).argmax(1)
        right = (said == team).mean()
        assert max(right, 1 - right) > 0.9, (seed, right)


def test_the_shirt_of_a_team_is_the_middle_one_of_its_players():
    colours = np.float32([[90, 0, 0], [92, 0, 0], [40, 0, 0], [np.nan] * 3, [20, 5, -30], [60, 60, 60]])
    assert shirts_of(colours, np.array([0, 0, 0, 0, 1, -1])) == {"A": (90, 0, 0), "B": (20, 5, -30)}
    assert shirts_of(colours[3:], np.array([0, 1, 1])) == {"B": (40, 32.5, 15)}        # nobody of A could be seen clearly
    assert shirts_of(np.zeros((0, 3)), np.zeros(0, int)) == {}
