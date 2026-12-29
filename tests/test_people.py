import numpy as np

from onball.people import Known, people
from onball.schema import FPS, FRAME_H, KINDS
from onball.who import RULES, near_ball, who_acts

KITS = {"a": (90, 0, -5, 85, 0, -3), "b": (45, 12, -48, 45, 5, -35), "ka": (50, 50, 20, 50, 30, 20),
        "kb": (75, -13, 45, 65, -20, 43), "ref": (15, 0, -5, 20, -2, 0), "post": (88, 0, -3, 88, 0, -3)}
ONE = round(20 * FPS)


class Above:
    """The pitch seen from right above, ten pixels to a metre. Its places are a bit off, as those of a real camera."""
    sure, size = 1.0, (105.0, 68.0)

    def __init__(self, off=(0, 0)):
        self.off = np.array(off)

    def to_metres(self, xy):
        return np.asarray(xy, float).reshape(-1, 2) / 10 + self.off


def match(n, a_left=lambda t: True, seed=0):
    """n images of 23 people on the pitch, a coach, a linesman, a substitute of team b and a goalpost.

    Returns the images, and for each person (name, role, team).
    """
    rng = np.random.default_rng(seed)
    who = [("a", "player", 0)] * 10 + [("b", "player", 1)] * 10 + [("ka", "keeper", 0), ("kb", "keeper", 1),
           ("ref", "referee", -1), ("ref", "outside", -1), ("ref", "referee", -1), ("b", "outside", -1), ("post", "nobody", -1)]
    home = np.r_[np.c_[rng.uniform(-35, 15, 10), rng.uniform(-28, 28, 10)], np.c_[rng.uniform(-15, 35, 10),
                 rng.uniform(-28, 28, 10)], [(-49, 1), (48, -1), (0, 3)]]
    fixed = np.array([(10, -37), (-20, 34.3), (-5, -38), (52.5, 3.66)])
    walk = np.cumsum(rng.normal(0, 0.15, (n, 23, 2)), 0)
    walk -= np.linspace(0, 1, n)[:, None, None] * walk[-1]
    images = []
    for t in range(n):
        side = np.array([1, 1]) if a_left(t) else np.array([-1, 1])
        place = np.r_[home * side + np.clip(walk[t], -8, 8) * np.r_[np.ones(20), 0.2, 0.2, 1][:, None], fixed]
        looks = np.c_[np.array([KITS[k] for k, *_ in who]) + rng.normal(0, 4, (27, 6)),
                      np.tile([45, -35, 30, 10], (27, 1)) + rng.normal(0, 1, (27, 4))]
        order = rng.permutation(27)
        feet = place * 10
        boxes = np.c_[feet - (5, 30), feet + (5, 0), np.r_[np.full(26, 0.8), 0.45]]
        images.append(((order + 1000 * (not a_left(t)), boxes[order], looks[order])))
    return images, who


def shares(images, who, said):
    """For each person: how often the role was right, and how often the team was."""
    role, team = np.zeros(len(who)), np.zeros(len(who))
    letters = [np.zeros(2), np.zeros(2)]
    for (ids, *_), (_, t, _) in zip(images, said):
        for i, x in zip(ids % 1000, t):
            if i < 20 and x >= 0:
                letters[who[i][2]][x] += 1
    names = [int(x.argmax()) for x in letters]
    assert sorted(names) == [0, 1]
    for (ids, *_), (r, t, _) in zip(images, said):
        for i, a, b in zip(ids % 1000, r, t):
            role[i] += a == who[i][1]
            team[i] += b == (names[who[i][2]] if who[i][2] >= 0 else -1)
    return role / len(images), team / len(images)


def test_everybody_gets_role_and_team():
    images, who = match(ONE)
    said = people(images, [Above((0.8, -0.7))] * ONE)
    role, team = shares(images, who, said)
    assert role.min() > 0.9 and team.min() > 0.9, (role.round(2), team.round(2))
    r, t, chance = said[5]
    assert chance.shape == (27, 2) and (chance.sum(1) <= 1 + 1e-9).all()
    assert (chance[t < 0].max(1) < 0.6).all() and (chance[t >= 0].max(1) >= 0.6).all()


def test_keepers_keep_their_team_after_half_time():
    half = round(150 * FPS)
    images, who = match(2 * half, lambda t: t < half)
    for enough in (0.9, 0.85):
        said = people(images[::5], [Above()] * len(images[::5]), rate=FPS / 5)
        role, team = shares(images[::5], who, said)
        assert role[20:22].min() > 0.9 and team[20:22].min() > enough, (role.round(2), team.round(2))
        for number, _, looks in images:          # and now both wear the same: only the goal tells whose keeper each is,
            looks[number % 1000 == 21, :6] += np.subtract(KITS["ka"], KITS["kb"])      # and that is known to the minute


def test_without_a_pitch_shirts_still_tell_the_teams():
    images, who = match(ONE)
    for pitch in (None, [None] * ONE):
        role, team = shares(images, who, people(images, pitch))
        assert team[:20].min() > 0.9 and team[22] > 0.9 and role[:20].min() > 0.9
    # a camera that is lost for a while must not cost the teams
    said = people(images, [Above() if t % 100 < 60 else None for t in range(ONE)])
    assert shares(images, who, said)[1][:20].min() > 0.9


def test_a_camera_that_is_hardly_sure_is_no_camera():
    images, who = match(ONE)
    wrong = Above((40, 30))
    wrong.sure = 0.2
    role, team = shares(images, who, people(images, [wrong] * ONE))
    assert role[:20].min() > 0.9 and team[:20].min() > 0.9


def test_nobody_there():
    none = np.zeros(0, int), np.zeros((0, 5)), np.zeros((0, 10))
    assert people([]) == []
    r, t, chance = people([none, none], [None, Above()])[1]
    assert len(r) == len(t) == 0 and chance.shape == (0, 2)
    alone = np.array([3]), np.array([[10, 10, 20, 40, 0.9]]), np.full((1, 10), np.nan)
    r, t, _ = people([alone])[0]
    assert r.tolist() == [""] and t.tolist() == [-1]


def test_chances_of_people_tell_who_acts():
    """near_ball() may be given the chances in place of the colours. Who is in no team leaves the team open."""
    boxes = np.array([[100, 100, 120, 150], [118, 100, 138, 150]], float)

    def said(first, second):
        near = [near_ball((112, 148), boxes, [3, 4], np.array([first, second]))] * 20
        return who_acts([dict(type="pass", contact=10, success=None)], near, Known(), RULES)[0]
    assert said((0.02, 0.98), (0.97, 0.03))[:2] == ("B", 3)
    assert said((0, 0), (0, 0))[0] is None
    assert said((np.nan, np.nan), (np.nan, np.nan))[0] is None


def put(images, i, place, sure):
    """Move person i to a fixed place in all images, seen by the finder with this score."""
    for number, boxes, _ in images:
        k = np.flatnonzero(number % 1000 == i)
        boxes[k] = [place[0] * 10 - 5, place[1] * 10 - 30, place[0] * 10 + 5, place[1] * 10, sure]


def test_only_behind_the_far_line_people_sit_and_look_as_if_they_were_on_the_pitch():
    """A box that is less sure may be one who sits, and reaches down into the pitch. On the near side it is a big player."""
    images, who = match(ONE)
    put(images, 0, (20, -33.5), 0.5), put(images, 1, (-10, -30), 0.5)
    put(images, 25, (12, 31), 0.5)
    role, team = shares(images, who, people(images, [Above()] * ONE))
    assert role[[0, 1, 25]].min() > 0.9 and team[[0, 1, 25]].min() > 0.9, (role.round(2), team.round(2))


def test_who_sits_behind_the_far_line_does_not_move():
    """Boxes that reach far down into the pitch: of one who sits, of a player who runs there, and of one who waits there."""
    images, who = match(ONE)
    put(images, 25, (12, 28.5), 0.57), put(images, 1, (-10, 28.5), 0.8)
    put(images, 2, (-30, -28.5), 0.57)                                  # this one is near the camera: nobody sits there
    for t, image in enumerate(images):
        put([image], 0, (-20 + 40 * t / ONE, 28.5), 0.57)
    role, team = shares(images, who, people(images, [Above()] * ONE))
    assert role[[0, 1, 2, 25]].min() > 0.9 and team[[0, 1, 2, 25]].min() > 0.9, (role.round(2), team.round(2))


def test_who_sits_in_the_clothes_of_the_referee_is_no_linesman():
    images, who = match(ONE)
    for ids, _, looks in images:
        looks[ids % 1000 == 25, :6] = KITS["ref"]
    for y in (28.5, 31):
        put(images, 25, (12, y), 0.57)
        role, _ = shares(images, who, people(images, [Above()] * ONE))
        assert role[[24, 25]].min() > 0.9, (y, role.round(2))


def test_a_player_who_waits_for_a_throw_in_stays_a_player():
    """Ten seconds at the far line, but he came from the pitch and goes back."""
    images, who = match(ONE)
    for t, image in enumerate(images):
        put([image], 10, (-20, 34.3 - 4 * max(abs(t / FPS - 10) - 5, 0)), 0.8)
    role, team = shares(images, who, people(images, [Above()] * ONE))
    assert role[10] > 0.95 and team[10] > 0.95, (role[10], team[10])


def test_who_stays_at_the_far_line_is_no_player_whatever_he_wears():
    """In the shade a linesman looks like a player in dark clothes. He runs along the line, and others there stand."""
    images, _ = match(ONE)
    for along, role in ((0.8, "referee"), (0, "outside")):
        for i, (ids, boxes, looks) in enumerate(images):
            k = int(np.flatnonzero(ids % 1000 == 24)[0])
            x, y = -20 + 5 * np.sin(along * i / FPS), 33.2 + 0.4 * np.sin(i / 9)
            boxes[k, :4], looks[k, :6] = np.r_[x * 10 - 5, y * 10 - 30, x * 10 + 5, y * 10], KITS["b"]
        said = people(images, [Above()] * ONE)
        got = [(r[ids % 1000 == 24][0], t[ids % 1000 == 24][0]) for (ids, *_), (r, t, _) in zip(images, said)]
        assert np.mean([g == (role, -1) for g in got]) > 0.95, along


def test_who_stands_just_outside_the_near_line_is_no_player_whatever_he_wears():
    """Coaches stand there in dark clothes like a team's. A player runs along that line, or comes from the pitch and goes back."""
    images, who = match(ONE)
    for t, image in enumerate(images):
        put([image], 25, (12 + 0.3 * np.sin(t / 9), -35.2), 0.8)
        put([image], 0, (-20 + 40 * t / ONE, -34.8), 0.8)
        put([image], 10, (-20, -34.6 + 4 * max(abs(t / FPS - 10) - 5, 0)), 0.8)
    role, team = shares(images, who, people(images, [Above()] * ONE))
    assert role[[0, 10, 25]].min() > 0.95 and team[[0, 10, 25]].min() > 0.95, (role.round(2), team.round(2))


def test_nobody_is_put_in_a_team_when_both_wear_the_same():
    kits = dict(KITS)
    try:
        KITS["b"] = KITS["a"]
        images, _ = match(ONE)
    finally:
        KITS.update(kits)
    for roles, teams, chance in people(images, [Above()] * ONE):
        assert (teams == -1).all() and (chance < 0.6).all()
    assert (roles == "keeper").sum() == 2


def test_a_referee_in_nearly_the_clothes_of_a_team_is_known_because_there_is_only_one():
    """He is in black, team b in dark blue. Its players differ a bit, so that some of them come near to black."""
    images, who = match(2 * ONE)
    own = np.random.default_rng(3).normal(0, 4, (27, 1))
    for number, _, looks in images:
        dark = np.isin(number, [*range(10, 20), 25])
        looks[dark, :6] += np.subtract((24, 3, -14, 22, 2, -12), KITS["b"]) + own[number[dark]] * (1, 0, 0, 1, 0, 0)
    role, team = shares(images, who, people(images, [Above()] * len(images)))
    assert role[22] > 0.9 and role[:20].min() > 0.9 and team[:20].min() > 0.9, (role.round(2), team.round(2))


def test_a_player_whose_shirt_is_a_bit_off_is_not_the_referee():
    """No two shirts look just alike, and the referee is in view half of the time only."""
    for seed in range(5):
        images, who = match(ONE)
        own = np.random.default_rng(seed).normal(0, 2, (27, 6))
        for t, (number, boxes, looks) in enumerate(images):
            looks[:, :6] += own[number]
            keep = (number != 22) | (t < ONE // 2)
            images[t] = number[keep], boxes[keep], looks[keep]
        role, _ = shares(images, who, people(images, [Above()] * ONE))
        assert role[22] > 0.45 and role[:20].min() > 0.9, (seed, role.round(2))


def test_the_only_one_in_odd_clothes_is_not_the_referee_if_he_is_surely_a_player():
    """The sun is on one of team a, and the real referee is out of sight."""
    images, who = match(ONE)
    for number, _, looks in images:
        looks[number % 1000 == 5, :6] += np.subtract((70, 40, -40, 65, 35, -35), KITS["a"])
    images = [(i[i % 1000 != 22], b[i % 1000 != 22], x[i % 1000 != 22]) for i, b, x in images]
    sees = [(i, b, x, np.tile(np.float32([0.94, 0.02, 0.02, 0.02]), (len(i), 1))) for i, b, x in images]
    named = np.concatenate([r[i % 1000 == 5] for (i, *_), (r, *_) in zip(images, people(sees, [Above()] * ONE))])
    assert np.mean(named == "player") > 0.9, np.unique(named, return_counts=True)


def seeing(images, rest, **some):
    """The same images from a finder that sees these roles: `rest` for all but person_5=..., and so on."""
    some = {int(name.split("_")[1]): chances for name, chances in some.items()}
    share = np.float32([some.get(i, rest) for i in range(27)])
    return [(*i, share[i[0] % 1000]) for i in images]


PLAYS = 0.94, 0.02, 0.02, 0.02


def test_two_in_odd_clothes_are_not_the_one_referee_even_if_one_is_not_surely_a_player():
    images, _ = match(ONE)
    for number, _, looks in images:
        looks[np.isin(number % 1000, [5, 6]), :6] += np.subtract((70, 40, -40, 65, 35, -35), KITS["a"])
    images = seeing(only(images, [i for i in range(27) if i != 22]), PLAYS, person_6=(0.6, 0.05, 0.3, 0.05))
    said = people(images, [Above()] * ONE)
    assert {r for i in (5, 6) for r, _ in called(images, said, i)} == {"player"}


def test_the_only_one_in_odd_clothes_is_the_referee_if_he_is_not_surely_a_player():
    images, _ = match(ONE)
    images = seeing(images, PLAYS, person_22=(0.8, 0.03, 0.14, 0.03))
    assert called(images, people(images, [Above()] * ONE), 22) == {("referee", -1)}


def test_something_bright_at_a_goalpost_is_not_the_keeper():
    """Behind the net lies an orange bag, and it is the deepest of all; the finder is not sure of it."""
    images, who = match(ONE)
    for number, _, looks in images:
        looks[number == 26, :6] = 57, 40, 25, 55, 35, 20
    put(images, 26, (52, 3.0), 0.55), put(images, 21, (49, -1), 0.8)
    said = people(images, [Above()] * ONE)
    role, team = shares(images, who, said)
    assert role[21] > 0.9 and team[21] > 0.9 and team[26] > 0.9
    assert not any((r[number == 26] == "keeper").any() for (number, *_), (r, *_) in zip(images, said))


def test_a_keeper_behind_his_defenders_is_known_in_any_clothes():
    """He wears another shirt for a while, too short to learn it, and two defenders are nearer to the goal line."""
    images, who = match(4 * ONE)
    put(images, 10, (51, -8), 0.8), put(images, 11, (51, 9), 0.8)
    for number, _, looks in images[-60:]:
        looks[number == 21, :6] = 30, -30, 25, 28, -28, 20
    said = people(images, [Above()] * len(images))
    role, team = shares(images[-60:], who, said[-60:])
    assert role[21] > 0.9 and team[21] > 0.9 and role[[10, 11]].min() > 0.9


def test_a_keeper_who_is_never_seen_leaves_no_keeper_among_his_defenders():
    images, who = match(2 * ONE)
    light = np.random.default_rng(1).normal(0, 3, (27, 6))              # nobody's shirt looks just like another's
    put(images, 10, (41, 5), 0.8)                                      # a defender stays back
    for t, (ids, boxes, looks) in enumerate(images):
        looks[:, :6] += light[ids % 1000]
        there = ids % 1000 != 21                                       # the camera never shows the keeper of team b
        images[t] = ids[there], boxes[there], looks[there]
    said = people(images, [Above()] * len(images))
    wrong = [(r[ids % 1000 < 20] == "keeper").mean() for (ids, *_), (r, _, _) in zip(images, said)]
    assert np.mean(wrong) < 0.005


def test_tracks_that_go_over_to_another_man_do_not_mix_the_teams():
    """In a crowd numbers are swapped: here all players exchange theirs with the other team every ten seconds."""
    images, who = match(2 * ONE)
    swapped = []
    for t, (ids, boxes, looks) in enumerate(images):
        change = (ids < 20) & (t // (10 * FPS) % 2 == 1)
        swapped.append((np.where(change, (ids + 10) % 20, ids), boxes, looks))
    role, team = shares(images, who, people(swapped, None))
    assert role[:20].min() > 0.9 and team[:20].min() > 0.9, (role.round(2), team.round(2))


def test_shadows_do_not_teach_the_clothes():
    """No pitch is known, and beside each of a few people the finder sees a shadow, but it is not sure of it."""
    images, who = match(ONE)
    rng = np.random.default_rng(2)
    more = []
    for ids, boxes, looks in images:
        some = np.arange(len(ids)) % 27 < 16
        shadow = np.c_[np.tile([18, -14, 13, 18, -14, 13], (some.sum(), 1)) + rng.normal(0, 3, (some.sum(), 6)), looks[some, 6:]]
        faint = np.c_[boxes[some, :4] + (12, 0, 12, 0), np.full(some.sum(), 0.4)]
        more.append((np.r_[ids, ids[some] + 5000], np.r_[boxes, faint], np.r_[looks, shadow]))
    said = people(more, None)
    said = [(r[:27], t[:27], c[:27]) for r, t, c in said]
    role, team = shares(images, who, said)
    assert role[:20].min() > 0.9 and team[:20].min() > 0.9, (role.round(2), team.round(2))


GREEN = 38, -30, 26, 40, -31, 27                  # a shirt and shorts on this grass, which is 45, -35, 30


def standing_out(images, hidden):
    """The same images from a look that knows which part of the clothes stands out: hardly any of those of `hidden`."""
    return [(i, b, np.c_[x, np.tile(np.where(np.isin(i % 1000, hidden), 0.1, 0.9)[:, None], 2)]) for i, b, x in images]


def test_a_team_in_the_colour_of_the_grass_is_a_team():
    images, who = match(ONE)
    for number, _, looks in images:
        looks[number % 1000 // 10 == 1, :6] += np.subtract(GREEN, KITS["b"])
        looks[number % 1000 == 26, :6] = looks[number % 1000 == 11, :6]
    images = standing_out(images, [*range(10, 20), 25])
    role, team = shares(images, who, people(images, [Above()] * ONE))
    assert role[:23].min() > 0.9 and team[:23].min() > 0.9, (role.round(2), team.round(2))


def only(images, wanted):
    """The same images without all others."""
    return [tuple(x[np.isin(i[0] % 1000, wanted)] for x in i) for i in images]


def called(images, said, person):
    """All that a person is called in these images, with the team."""
    return {(str(r[k]), int(t[k])) for (ids, *_), (r, t, _) in zip(images, said) for k in np.flatnonzero(ids % 1000 == person)}


def test_who_is_hard_to_see_in_a_team_in_the_colour_of_the_grass_is_no_shadow():
    images, _ = match(ONE)
    for number, _, looks in images:
        looks[number % 1000 // 10 == 1, :6] += np.subtract(GREEN, KITS["b"])
    put(images, 12, (12, 10), 0.54)
    images = standing_out(images, range(10, 20))
    said = people(images, [Above()] * ONE)
    team = {t for i in range(10, 20) if i != 12 for _, t in called(images, said, i)}
    assert len(team) == 1 and called(images, said, 12) == {("player", *team)}


def test_a_keeper_and_a_referee_in_the_colour_of_the_grass_are_no_team():
    """Few others are in the picture, so that they are many of all."""
    images, _ = match(ONE)
    for number, _, looks in images:
        looks[np.isin(number % 1000, [20, 22]), :6] = GREEN
    images = standing_out(only(images, [*range(6), 10, 11, 20, 22]), [20, 22])
    said = people(images, [Above()] * ONE)
    assert called(images, said, 20) == {("keeper", 0)}
    assert [called(images, said, i) for i in (0, 1, 10, 11)] == [{("player", 0)}] * 2 + [{("player", 1)}] * 2


def test_boxes_that_now_and_then_show_only_grass_are_no_team():
    images, who = match(ONE)
    rng = np.random.default_rng(0)
    blurred = []
    for ids, boxes, looks in images:
        out = rng.random(len(ids)) < 0.18
        looks[out, :6] = GREEN + rng.normal(0, 3, (out.sum(), 6))
        blurred.append((ids, boxes, np.c_[looks, np.where(out, 0.1, 0.9), np.where(out, 0.1, 0.9)]))
    role, team = shares(blurred, who, people(blurred, [Above()] * ONE))
    assert role[:22].min() > 0.9 and team[:22].min() > 0.9, (role.round(2), team.round(2))


def test_few_clothes_in_the_colour_of_the_grass_tell_nothing():
    images, _ = match(ONE)
    unknown = [(i, b, x.copy()) for i, b, x in images]
    for (number, _, looks), (_, _, blank) in zip(images, unknown):
        looks[number % 1000 == 12, :6] = GREEN
        blank[number % 1000 == 12, :6] = np.nan
    for x, y in zip(people(standing_out(images, [12]), [Above()] * ONE), people(unknown, [Above()] * ONE)):
        assert all(np.array_equal(a, b) for a, b in zip(x, y))


def test_a_faint_box_in_the_colour_of_the_grass_is_nobody():
    """A shadow on the grass is no player, whether the pitch is known or not. Who is as faint but wears a kit is one, a dark
    kit too."""
    images, who = match(ONE)
    for number, _, looks in images:
        looks[:, 6:9] = 38, -9, 10
        looks[number == 25, :6] = 27, -7, 8, 27, -7, 8                # the grass in half of the light
        looks[(number >= 10) & (number < 20), :6] = 20, -3, 0, 20, -3, 0
    put(images, 25, (12, 10), 0.5), put(images, 0, (-20, 10), 0.5), put(images, 10, (20, 10), 0.5)
    for pitch in (None, [Above()] * ONE):
        said = people(images, pitch)
        for i, role in ((25, "nobody"), (0, "player"), (10, "player")):
            right = [(r[number == i] == role).all() for (number, *_), (r, *_) in zip(images, said)]
            assert np.mean(right) > 0.9, (i, pitch is None)


def test_a_faint_post_in_the_colours_of_a_keeper_is_a_post():
    """Both are at the goal and a pale red; the finder is much surer of the keeper."""
    images, who = match(ONE)
    for number, _, looks in images:
        looks[np.isin(number, [21, 26]), :6] = 50, 18, 5, 50, 18, 5
    put(images, 21, (48, -1), 0.62), put(images, 26, (52.5, 3.66), 0.42)
    role, team = shares(images, who, people(images, [Above()] * ONE))
    assert role[[21, 26]].min() > 0.9 and team[[21, 26]].min() > 0.9, (role.round(2), team.round(2))


def seen_as(images, who, sure=0.7):
    """The same images from a finder that sees roles: so sure of the right one, whatever people wear and wherever they are."""
    names = [r if r in KINDS else "outside" for _, r, _ in who]
    share = np.full((len(who), 4), (1 - sure) / 3, np.float32)
    share[np.arange(len(who)), [KINDS.index(r) for r in names]] = sure
    return [(ids, boxes, looks, share[ids % 1000]) for ids, boxes, looks in images]


def test_a_finder_that_cannot_tell_the_roles_changes_nothing():
    images, who = match(ONE)
    pitch = [Above()] * ONE
    for plain, more in zip(people(images, pitch), people(seen_as(images, who, 0.25), pitch)):
        for x, y in zip(plain, more):
            np.testing.assert_array_equal(x, y) if x.dtype.kind != "f" else np.testing.assert_allclose(x, y, atol=1e-5)


def test_seen_roles_tell_who_is_who_where_the_pitch_is_not_known():
    images, who = match(ONE)
    role, _ = shares(images, who, people(seen_as(images, who, 0.9)))
    assert role[:22].min() > 0.95 and role[22] > 0.95 and role[23] > 0.95 and role[25] > 0.95


def test_a_keeper_in_the_colours_of_the_other_team_is_seen(monkeypatch):
    monkeypatch.setitem(KITS, "ka", KITS["b"])
    images, who = match(ONE)
    pitch = [Above()] * ONE
    blind, _ = shares(images, who, people(images, pitch))
    role, _ = shares(images, who, people(seen_as(images, who, 0.9), pitch))
    assert blind[20] < 0.5 and role[20] > 0.95 and role[:20].min() > 0.95


def test_players_are_seen_even_if_both_teams_look_the_same(monkeypatch):
    monkeypatch.setitem(KITS, "b", KITS["a"])
    images, who = match(ONE)
    pitch = [Above()] * ONE
    blind = np.concatenate([r[ids % 1000 < 20] for (ids, *_), (r, _, _) in zip(images, people(images, pitch))])
    said = people(seen_as(images, who, 0.9), pitch)
    role = np.concatenate([r[ids % 1000 < 20] for (ids, *_), (r, _, _) in zip(images, said)])
    team = np.concatenate([t[ids % 1000 < 20] for (ids, *_), (_, t, _) in zip(images, said)])
    assert (blind == "").mean() > 0.9 and (role == "player").mean() > 0.95 and (team == -1).mean() > 0.95
    keepers = np.concatenate([t[np.isin(ids % 1000, (20, 21))] for (ids, *_), (_, t, _) in zip(images, said)])
    assert (keepers == -1).all()                                  # nor does a goal have a team then


def test_a_keeper_keeps_the_team_while_the_pitch_is_out_of_sight(monkeypatch):
    monkeypatch.setitem(KITS, "ka", KITS["a"])                    # only the finder and the goal tell who that is
    images, who = match(ONE)
    pitch = [None if 100 <= i < 150 else Above() for i in range(ONE)]
    _, team = shares(images, who, people(seen_as(images, who, 0.9), pitch))
    assert team[20:22].min() > 0.95


class Measured(Above):
    """This camera also knows how high things are: people are 30 pixels high, an eighth of its own height."""

    def heights(self, boxes):
        return (boxes[:, 3] - boxes[:, 1]) / 30 / 8


def grown(images, i, times):
    for ids, boxes, _ in images:
        k = ids % 1000 == i
        boxes[k, 1] = boxes[k, 3] - 30 * times


def test_what_is_taller_than_people_beside_the_pitch_is_a_lamp():
    images, who = match(ONE)
    grown(images, 23, 1.5), grown(images, 24, 1.5), grown(images, 25, 1.1), grown(images, 0, 1.5)     # player 0 is on the pitch
    role, _ = shares(images, who, people(images, [Above()] * ONE))
    assert role[[0, 23, 24, 25]].min() > 0.9, role.round(2)            # a camera that knows no heights changes nothing
    who[23] = who[24] = ("lamp", "nobody", -1)
    role, _ = shares(images, who, people(images, [Measured()] * ONE))
    assert role[[0, 23, 24, 25]].min() > 0.9, role.round(2)


def test_one_box_that_is_too_tall_makes_nobody_a_lamp():
    """Two people in one box, a raised flag: it is the usual height that counts. Boxes cut by the picture tell nothing."""
    images, who = match(ONE)
    grown(images[::6], 23, 1.6)
    put(images, 25, (-5, -38), 0.8)
    said = people(images, [Measured()] * ONE)
    assert shares(images, who, said)[0][[23, 25]].min() > 0.9


def test_without_players_nothing_tells_how_tall_people_are():
    images, _ = match(ONE)
    few = [tuple(x[np.isin(ids % 1000, [23, 24])] for x in (ids, boxes, looks)) for ids, boxes, looks in images]
    grown(few, 23, 1.5)
    assert all((r != "nobody").all() for r, *_ in people(few, [Measured()] * ONE))


class Horizon(Above):
    """This camera sees no ground above the row of pixels that is 60 metres behind the middle of the pitch."""

    def to_metres(self, xy):
        out = super().to_metres(xy)
        return np.where(out[:, 1:] < -60, np.nan, out)


def test_the_referee_on_the_centre_circle_is_no_painted_line_though_the_finder_is_not_sure_of_him():
    """In black on bright turf he gets a weak box. What is as weak there and not seen as a referee is still a bend of the line."""
    images, _ = match(ONE)
    put(images, 22, (9, 0), 0.5), put(images, 26, (-9, 0), 0.5)
    images = seeing(images, PLAYS, person_22=(0.02, 0.02, 0.94, 0.02))
    said = people(images, [Above()] * ONE)
    assert called(images, said, 22) == {("referee", -1)}
    assert called(images, said, 26) == {("nobody", -1)}


def test_a_goalpost_is_nobody_even_if_it_is_seen_as_a_referee():
    images, _ = match(ONE)
    put(images, 26, (51.5, 3.66), 0.45)
    images = seeing(images, PLAYS, person_22=(0.02, 0.02, 0.94, 0.02), person_26=(0.02, 0.02, 0.94, 0.02))
    assert called(images, people(images, [Above()] * ONE), 26) == {("nobody", -1)}


def test_what_has_no_ground_under_it_is_nobody_whatever_the_finder_sees():
    """A light on a roof, in the colours of a keeper. The finder sees a keeper there, but above the horizon nobody stands."""
    images, who = match(ONE)
    put(images, 26, (0, -70), 0.4)
    kinds = np.full((27, 4), 0.02)
    kinds[np.arange(27), [("player", "keeper", "referee", "outside", "nobody").index(r) % 4 for _, r, _ in who]] = 0.94
    kinds[26] = 0.02, 0.94, 0.02, 0.02
    for ids, _, looks in images:
        looks[ids % 1000 == 26, :6] = KITS["ka"]
    images = [(ids, boxes, looks, kinds[ids % 1000]) for ids, boxes, looks in images]
    role, team = shares(images, who, people(images, [Horizon()] * ONE))
    assert role.min() > 0.9 and team.min() > 0.9, (role.round(2), team.round(2))


def test_who_has_ground_under_him_most_of_the_time_or_feet_below_the_picture_is_somebody():
    images, who = match(ONE)
    for t, image in enumerate(images):
        if t % 5 == 0:
            put([image], 0, (-20, -70), 0.8)                            # a box that is wrong now and then
    pitch = [Horizon() if t % 100 < 60 else None for t in range(ONE)]   # and where the pitch is not known nothing is told
    role, _ = shares(images, who, people(images, pitch))
    assert role[:23].min() > 0.9, role.round(2)
    put(images, 1, (-10, (FRAME_H - 2) / 10), 0.8)                      # he is near the camera, and cut off by the picture

    class Low(Horizon):
        def to_metres(self, xy):
            return np.where(np.asarray(xy)[:, 1:] > FRAME_H - 4, np.nan, super().to_metres(xy))
    role, _ = shares(images, who, people(images, [Low()] * ONE))
    assert role[1] > 0.9, role.round(2)


def closer(images, who, says, every=6):
    """The same images with what a closer look at everybody says in one image of so many: {person: chances of schema.KINDS}."""
    share = np.full((len(who), 4), 0.25, np.float32)
    for i, chances in says.items():
        share[i] = chances
    return [(*rest, share[rest[0] % 1000] if t % every == 0 else np.full((len(rest[0]), 4), np.nan, np.float32))
            for t, rest in enumerate(images)]


def test_a_closer_look_tells_what_the_finder_cannot():
    images, who = match(ONE)
    images = seen_as(images, who, 0.25)
    looks = np.array([KITS[k] for k, *_ in who])
    looks[24] = KITS["b"]                                             # a linesman in black, at night, is as blue as team b
    for ids, _, seen, _ in images:
        seen[ids == 24, :6] = looks[24]
    pitch = [Above()] * ONE
    blind, _ = shares(images, who, people(images, pitch))
    role, team = shares(images, who, people(closer(images, who, {24: (0.02, 0.02, 0.94, 0.02)}), pitch))
    assert blind[24] < 0.1 and role[24] > 0.95 and team[24] > 0.95
    assert role[np.arange(27) != 24].min() > 0.9, role.round(2)


def test_a_coach_in_the_clothes_of_the_referee_is_told_from_a_linesman_by_all_that_is_known():
    """Both stand on the line in black. The finder and the closer look know better than the clothes, but not each on its own."""
    images, who = match(ONE)
    put(images, 23, (10, -34.6), 0.8)
    says = {23: (0.02, 0.02, 0.05, 0.91), 24: (0.02, 0.02, 0.91, 0.05)}
    sees = seen_as(images, who, 0.6)
    pitch = [Above()] * ONE
    blind, _ = shares(images, who, people(sees, pitch))
    role, team = shares(images, who, people(closer(sees, who, says), pitch))
    assert blind[23] < 0.1 and role[[23, 24]].min() > 0.95 and team[[23, 24]].min() > 0.95, (blind.round(2), role.round(2))
    assert role.min() > 0.9, role.round(2)


def named(i, place, sees, says, wears=None, pitch=Above, least=0.95):
    """What person i is called, and his team as it is called for all, where both the finder and the closer look give these chances."""
    images, who = match(ONE)
    put(images, i, place, 0.8)
    if wears is not None:
        for ids, _, looks in images:
            looks[ids % 1000 == i, :6] = wears
    images = [(*rest, np.where((rest[0] == i)[:, None], np.float32(sees), kinds)) for *rest, kinds in seen_as(images, who, 0.6)]
    if says is not None:
        images = closer(images, who, {**{k: (np.nan,) * 4 for k in range(27)}, i: says})
    said = [(r[ids == i][0], t[ids == i][0]) for (ids, *_), (r, t, _) in zip(images, people(images, [pitch()] * ONE))]
    names, times = np.unique([f"{r} {t}" for r, t in said], return_counts=True)
    assert times.max() >= least * ONE, dict(zip(names, times))
    return names[times.argmax()]


def test_at_the_line_nobody_becomes_a_referee_who_is_likelier_a_player_or_a_keeper():
    sees, says = (0.70, 0.01, 0.28, 0.01), (0.60, 0.01, 0.36, 0.03)     # a full back in the shirt of his team
    for y in (-31, 31):
        assert named(3, (10, y), sees, says) == named(3, (10, y), sees, None) != "referee -1"
    sees, says = (0.02, 0.60, 0.30, 0.08), (0.25, 0.25, 0.42, 0.08)     # a keeper far out of his goal
    assert named(20, (-45, -31), sees, says) == named(20, (-45, -31), sees, None) != "referee -1"


def test_at_the_line_nobody_is_put_outside_who_is_surely_a_player_or_the_referee():
    for sees in ((0.90, 0.02, 0.05, 0.03), (0.75, 0.02, 0.20, 0.03)):   # his shirt is as dark as the referee's
        assert named(3, (10, -32.5), sees, sees, KITS["ref"]) == "player -1"
    sees, says = (0.23, 0.23, 0.31, 0.23), (0.20, 0.03, 0.57, 0.20)     # nothing is known of his clothes
    assert named(22, (0, -31), sees, says, np.nan) == "referee -1"


def test_no_light_is_a_referee_however_sure_the_finder_is():
    assert named(24, (0, -70), (0.05, 0.05, 0.80, 0.10), None, pitch=Horizon) == "nobody -1"


def test_a_keeper_keeps_his_team_when_he_looks_like_another_for_a_moment():
    images, who = match(ONE)
    images = seen_as(images, who, 0.6)
    for ids, _, seen, kinds in images[100:120]:
        seen[ids == 21, :6], kinds[ids == 21] = KITS["ref"], (0.01, 0.01, 0.97, 0.01)
    role, team = shares(images, who, people(images, [Above()] * ONE))
    assert role[21] > 0.98 and team[21] > 0.98, (role[21], team[21])


def test_who_is_no_linesman_after_all_may_be_a_player():
    """He keeps to the line and runs along it as linesmen do, but everything says that he plays."""
    images, who = match(ONE)
    for i, image in enumerate(images):
        put([image], 10, (-20 + 5 * np.sin(0.8 * i / FPS), 33.2 + 0.4 * np.sin(i / 9)), 0.8)
    sees, pitch = seen_as(images, who, 0.6), [Above()] * ONE
    blind, _ = shares(images, who, people(sees, pitch))
    role, team = shares(images, who, people(closer(sees, who, {10: (0.94, 0.02, 0.02, 0.02)}), pitch))
    assert blind[10] < 0.1 and role[10] > 0.95 and team[10] > 0.95, (blind[10], role[10], team[10])


def test_a_closer_look_does_not_take_a_whole_team_for_referees():
    """It judges everybody alone, and a shirt may look to it as that of a referee did elsewhere. The finder knows better."""
    images, who = match(ONE)
    pitch = [Above()] * ONE
    sees = [(i, b, x, np.where((i % 1000 == 22)[:, None], (0.02, 0.02, 0.94, 0.02), (0.7, 0.05, 0.2, 0.05))) for i, b, x in images]
    says = {**{k: (0.12, 0.02, 0.84, 0.02) for k in range(10)}, **{k: (0.94, 0.02, 0.02, 0.02) for k in range(10, 20)},
            22: (0.02, 0.02, 0.94, 0.02)}
    role, team = shares(images, who, people(closer(sees, who, says), pitch))
    assert role[:23].min() > 0.9 and team[:23].min() > 0.9, (role.round(2), team.round(2))


REFEREES = 0.02, 0.02, 0.94, 0.02


def test_a_closer_look_at_the_referee_counts_though_he_wears_the_kit_of_a_team_it_is_wrong_about():
    images, who = match(ONE)
    for number, _, looks in images:
        looks[number % 1000 == 22, :6] += np.subtract(KITS["b"], KITS["ref"])
    images = seeing(images, (0.9, 0.03, 0.04, 0.03), person_22=(0.4, 0.05, 0.5, 0.05))
    for wrong in ((0.45, 0.02, 0.5, 0.03), (0.12, 0.02, 0.84, 0.02)):
        says = {**{i: PLAYS for i in range(10)}, **{i: wrong for i in range(10, 20)}, 22: REFEREES}
        seen = closer(images, who, says)
        said = people(seen, [Above()] * ONE)
        assert called(seen, said, 22) == {("referee", -1)} and {r for r, _ in called(seen, said, 12)} == {"player"}


def test_a_closer_look_at_the_referee_counts_where_he_is_taken_for_the_other_team():
    """Only one team is in the picture for as long as this lasts, and the finder cannot tell."""
    images, who = match(ONE)
    images = seeing(only(images, [0, 1, 2, 22]), PLAYS, person_22=(0.45, 0.05, 0.45, 0.05))
    seen = closer(images, who, {**{i: PLAYS for i in range(3)}, 22: REFEREES})
    assert called(seen, people(seen, [Above()] * ONE), 22) == {("referee", -1)}


def test_a_closer_look_that_tells_nothing_changes_nothing():
    images, who = match(ONE)
    images, pitch = seen_as(images, who), [Above()] * ONE
    plain = people(images, pitch)
    for says in ({}, {k: (np.nan,) * 4 for k in range(27)}):
        for x, y in zip(plain, people(closer(images, who, says), pitch)):
            assert (x[0] == y[0]).all() and (x[1] == y[1]).all()


def test_a_closer_look_does_not_tell_keepers_from_players():
    """It was never good at that: gloves are small, and the goal is not in its picture."""
    images, who = match(ONE)
    images, pitch = seen_as(images, who, 0.6), [Above()] * ONE
    says = {**dict.fromkeys(range(20), (0.05, 0.9, 0.02, 0.03)), 20: (0.9, 0.05, 0.02, 0.03), 21: (0.9, 0.05, 0.02, 0.03)}
    role, _ = shares(images, who, people(closer(images, who, says), pitch))
    assert role[:22].min() > 0.95, role.round(2)


def test_nobody_changes_the_name_for_a_moment():
    images, who = match(ONE)
    images = seen_as(images, who, 0.9)
    pitch, middle = [Above()] * ONE, slice(100, 125)
    for t in range(100, 125):                                         # for two seconds the referee looks like one of team a,
        ids, _, seen, kinds = images[t]                               # and one of team a like a referee
        seen[ids == 22, :6], seen[ids == 3, :6] = KITS["a"], KITS["ref"]
        kinds[ids == 22] = 0.94, 0.02, 0.02, 0.02
    said = people(images, pitch)
    role, team = shares(images[middle], who, said[middle])
    letters = shares(images, who, said)[1]
    assert role[22] == role[3] == 1 and team[22] == 1 and letters[3] == 1, (role.round(2), letters.round(2))


def test_who_is_surely_a_referee_is_no_lamp():
    images, who = match(ONE)
    grown(images, 24, 1.5), grown(images, 25, 1.5)                    # a linesman in front of a lamp, and the lamp
    who[25] = ("lamp", "nobody", -1)
    sure = seen_as(images, who, 0.7)
    role, _ = shares(sure, who, people(sure, [Measured()] * ONE))
    assert role[24] > 0.95 and role[25] > 0.95, role.round(2)
