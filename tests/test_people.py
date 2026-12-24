import numpy as np

from onball.people import Known, people
from onball.schema import FPS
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
           ("ref", "referee", -1), ("ref", "outside", -1), ("ref", "outside", -1), ("b", "outside", -1), ("post", "nobody", -1)]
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
