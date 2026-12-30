import numpy as np
import pytest

from onball import names as module
from onball.names import LOOKS, name, rules, went_off
from onball.pitch import Camera
from onball.schema import FPS, FRAME_H, FRAME_W
from onball.teams import WHOLE

KITS = (90, 0, -5, 85, 0, -3), (45, 12, -48, 45, 5, -35)
GROUND = 45, -35, 30, 10
SCALE = 8                            # pixels of a metre in the pictures of above()
FORMATION = np.array([(-42, 0), (-22, -24), (-26, -8), (-26, 8), (-22, 24), (-4, -26), (-8, -9), (-8, 9), (-4, 26), (8, -8),
                      (8, 8)], float)
AWAY = 1.0                           # seconds: who is out of sight for longer gets a new number


def above(x=0.0, y=0.0):
    """A camera that looks straight down on this place of the pitch: 80 x 45 metres are in the picture."""
    zoom = SCALE * 50 / (FRAME_W / 2)
    return Camera([zoom, 0, -zoom * x / 50, 0, zoom, -zoom * y / 50, 0, 0, 0, 0, 105, 68])


def wander(n, rng, metres, seconds=11.0):
    """(n, 2) metres that somebody strays from his place, one for each image."""
    keep = np.exp(-1 / FPS / seconds)
    steps = rng.normal(0, metres * np.sqrt(1 - keep ** 2), (n, 2))
    at, out = rng.normal(0, metres, 2), []
    for step in steps:
        at = keep * at + step
        out.append(at)
    return np.array(out)


def match(minutes=4.0, halves=1, teams=(11, 11), stray=2.0, seed=0, changes=(), at=0.0, hides=20, differ=3.0):
    """images, cameras, what people() says, and who each box is: 0-10 the men of A, 11-21 those of B.

    Two teams follow the ball in their formations, the camera too. Everybody is hidden for a moment every `hides` seconds or so,
    and the numbers are new each time that somebody was away. The clothes of two men are `differ` apart. In
    the second half the teams have changed ends. For the men in `changes` others come in at minute `at`: the same numbers + 22."""
    rng = np.random.default_rng(seed)
    n = round(minutes * 60 * FPS)
    shade = rng.normal(0, 1, (44, 6)) * differ
    images, cameras, said, who = [], [], [], []
    number = 0
    for half in range(halves):
        t = np.arange(n) / FPS
        ball = np.stack([40 * np.sin(2 * np.pi * t / 29 + half), 12 * np.sin(2 * np.pi * t / 17)], 1)
        men, places = [], []
        for team, many in enumerate(teams):
            for i in range(many):
                home = FORMATION[i] * (1 if team == 0 else -1) * (1 if half == 0 else -1)
                pull = 0.2 if i == 0 else 0.7
                men.append(11 * team + i)
                places.append(home + pull * ball + wander(n, rng, stray))
        hidden = np.cumsum(rng.random((n, len(men))) < 1 / hides / FPS, 0)
        hidden = hidden - np.r_[np.zeros((19, len(men)), int), hidden[:-19]] > 0 if n > 19 else hidden > 0           # 1.5 seconds
        last, numbers = np.full(44, -10 ** 9), np.zeros(44, int)
        for k in range(n):
            camera = above(*ball[k])
            feet = camera.to_image(np.array([p[k] for p in places]).reshape(-1, 2)) + rng.normal(0, 0.5, (len(men), 2))
            inside = (feet[:, 0] > 5) & (feet[:, 0] < FRAME_W - 5) & (feet[:, 1] > 20) & (feet[:, 1] < FRAME_H - 5) & ~hidden[k]
            here, feet = np.array(men, int)[inside], feet[inside]
            if changes and k >= at * 60 * FPS:
                here[np.isin(here, changes)] += 22
            for man in here[k - last[here] > AWAY * FPS]:
                number += 1
                numbers[man] = number
            last[here] = k
            looks = np.zeros((len(here), WHOLE))
            looks[:, :6] = np.array(KITS)[here % 22 // 11] + shade[here] + rng.normal(0, 3, (len(here), 6))
            looks[:, 6:10] = GROUND + rng.normal(0, 1, (len(here), 4))
            looks[:, 10:] = 1
            boxes = np.c_[feet - (5, 30), feet + (5, 0), np.full(len(here), 0.8)]
            images.append((numbers[here].copy(), boxes, looks.astype(np.float32)))
            cameras.append(camera)
            keeper = here % 11 == 0
            team = here % 22 // 11
            said.append((np.where(keeper, "keeper", "player"), team, np.eye(2)[team]))
            who.append(here)
    return images, cameras, said, who


def fits(given, images):
    """One whole number for each box, -1 for nobody, and nobody twice in one image."""
    assert [len(x) for x in given] == [len(i[1]) for i in images]
    for x in given:
        assert np.issubdtype(x.dtype, np.integer) and (x >= -1).all()
        assert len(set(x[x >= 0].tolist())) == (x >= 0).sum()


def table(given, who):
    """How many boxes of each man (44,) got each name."""
    given, who = np.concatenate(given), np.concatenate(who)
    out = np.zeros((44, 60))
    np.add.at(out, (who[given >= 0], given[given >= 0]), 1)
    return out


def right(given, who):
    """The part of all boxes that is right if every name stands for one man and every man has one name, as well as that can be."""
    counts = table(given, who)
    mine = (counts == counts.max(1, keepdims=True)) & (counts == counts.max(0, keepdims=True))
    return counts[mine].sum() / sum(len(w) for w in who)


@pytest.fixture(scope="module")
def one_half():
    images, cameras, said, who = match()
    return images, who, *name(images, cameras, said)


def test_who_leaves_the_picture_and_comes_back_keeps_his_name(one_half):
    images, who, given, _ = one_half
    numbers = {int(i) for ids, *_ in images for i in ids}
    assert len(numbers) > 100                              # they come and go all the time
    fits(given, images)
    assert right(given, who) > 0.9


def test_a_team_has_no_more_than_eleven_names(one_half):
    images, who, given, men = one_half
    for team in (0, 1):
        used = {int(x) for names, w in zip(given, who) for x in names[w // 11 == team] if x >= 0}
        assert len(used) <= 11
        assert {men[x]["team"] for x in used} == {"AB"[team]}
    assert set(men) == {int(x) for names in given for x in names if x >= 0}


def test_each_team_has_one_keeper(one_half):
    _, who, given, men = one_half
    keepers = [x for x, man in men.items() if man["keeper"]]
    assert sorted(men[x]["team"] for x in keepers) == ["A", "B"]
    counts = table(given, who)
    assert {int(counts[:, x].argmax()) for x in keepers} == {0, 11}


def test_each_half_has_names_of_its_own():
    images, cameras, said, who = match(minutes=3, halves=2, seed=1)
    given, men = name(images, cameras, said)
    fits(given, images)
    half = len(images) // 2
    for given_then, who_then in ((given[:half], who[:half]), (given[half:], who[half:])):
        assert right(given_then, who_then) > 0.85
    first = {x for x, man in men.items() if man["half"] == 1}
    assert len(first) <= 22 and {men[x]["half"] for x in set(men) - first} == {2}
    near = round(20 * FPS)                                 # the change is found to within some seconds
    assert {int(x) for x in np.concatenate(given[:half - near]) if x >= 0} <= first
    assert not {int(x) for x in np.concatenate(given[half + near:]) if x >= 0} & first
    for man in men.values():
        a, b = man["there"]
        assert (a == 0 and abs(b - half) < near) if man["half"] == 1 else (abs(a - half) < near and b == len(images))


def test_who_went_off_ends_there_and_another_goes_on():
    names, image = np.array([0, 1, 0, 1, 0, 2]), np.array([10, 10, 20, 20, 30, 40])
    men = {i: dict(team="A", keeper=False, half=1, there=(0, 50), sure=0.8) for i in range(3)}
    new, found = went_off(names, image, men, 0, 20)
    assert new.tolist() == [0, 1, 3, 1, 3, 2]
    assert found[0]["there"] == (0, 20) and found[3] == dict(men[0], there=(20, 50))
    assert found[1] == men[1] and names.tolist() == [0, 1, 0, 1, 0, 2] and men[0]["there"] == (0, 50)
    for moment in (0, 50, 70):
        with pytest.raises(ValueError):
            went_off(names, image, men, 0, moment)
    with pytest.raises(ValueError):
        went_off(new, image, found, 3, 15)


def test_a_man_who_takes_the_place_of_another_gets_a_name_of_his_own():
    images, cameras, said, who = match(minutes=5, teams=(11, 0), seed=1, changes=(7,), at=2.5)
    given, men = name(images, cameras, said)
    moment, count = round(2.5 * 60 * FPS), [len(x) for x in given]
    old = int(table(given[:moment], who[:moment])[7].argmax())
    names, men = went_off(np.concatenate(given), np.repeat(np.arange(len(images)), count), men, old, moment)
    given = np.split(names, np.cumsum(count)[:-1])
    fits(given, images)
    assert len(men) == 12 and right(given, who) > 0.9


def test_a_man_with_two_boxes_gets_his_name_once():
    images, cameras, said, who = match(minutes=1.5, seed=2)
    images, said, who = list(images), list(said), list(who)
    for k in range(300, 312):                              # the new number begins before the old one has ended
        (ids, boxes, looks), (roles, teams, chances) = images[k], said[k]
        images[k] = np.r_[ids, ids + 5000], np.r_[boxes, boxes + (1, 0, 1, 0, 0)], np.r_[looks, looks]
        said[k], who[k] = (np.r_[roles, roles], np.r_[teams, teams], np.r_[chances, chances]), np.r_[who[k], who[k]]
    for k in range(312, len(images)):
        images[k] = images[k][0] + 5000, *images[k][1:]
    given, _ = name(images, cameras, said)
    fits(given, images)


def test_more_than_eleven_at_once_cannot_be_named():
    images, cameras, said, who = match(minutes=1, seed=3)
    images, said = list(images), list(said)
    for k, ((ids, boxes, looks), (roles, teams, chances)) in enumerate(zip(images, said)):     # everybody a second time, 3 m away
        images[k] = np.r_[ids, ids + 5000], np.r_[boxes, boxes + (30, 0, 30, 0, 0)], np.r_[looks, looks]
        said[k] = np.r_[roles, roles], np.r_[teams, teams], np.r_[chances, chances]
    given, _ = name(images, cameras, said)
    fits(given, images)
    for names, (_, teams, _) in zip(given, said):
        assert all((names[teams == t] >= 0).sum() <= 11 for t in (0, 1))


def test_where_pieces_overlap_the_longer_one_counts():
    class Team:
        n = np.array([3, 2] + [1] * 11)
        rows = [np.array([0, 1, 2]), np.array([3, 4])] + [np.array([5 + i]) for i in range(11)]
    image = np.array([0, 1, 2, 2, 3] + [0] * 11)
    given = module._named(Team, np.array([0, 0] + list(range(1, 12))), image)
    assert given[:5].tolist() == [0, 0, 0, -1, 0]
    assert (given[5:] >= 0).sum() == 10                    # eleven with the first one


def test_only_the_players_of_a_team_get_names():
    images, cameras, said, who = match(minutes=1, seed=4)
    for roles, teams, _ in said:
        roles[teams == 0] = "referee"
    given, men = name(images, cameras, said)
    fits(given, images)
    assert all((x[teams == 0] == -1).all() for x, (_, teams, _) in zip(given, said))
    assert {man["team"] for man in men.values()} == {"B"}


def test_a_team_of_seven():
    images, cameras, said, who = match(minutes=2, teams=(7, 7), seed=5)
    given, _ = name(images, cameras, said)
    fits(given, images)
    assert right(given, who) > 0.8


@pytest.mark.parametrize("seconds", [0.2, 2, 60])
def test_short_films(seconds):
    images, cameras, said, _ = match(minutes=seconds / 60, seed=6)
    given, _ = name(images, cameras, said)
    fits(given, images)


def test_nobody_at_all():
    empty = np.zeros(0, int), np.zeros((0, 5)), np.zeros((0, WHOLE))
    nobody = np.zeros(0, "U8"), np.zeros(0, int), np.zeros((0, 2))
    given, men = name([empty] * 30, [above()] * 30, [nobody] * 30)
    assert [len(x) for x in given] == [0] * 30 and men == {}
    assert name([], [], []) == ([], {})


def test_without_a_pitch_nobody_has_a_name():
    images, _, said, _ = match(minutes=0.5, seed=7)
    given, men = name(images, [None] * len(images), said)
    fits(given, images)
    assert all((x == -1).all() for x in given) and men == {}


def test_a_pitch_that_is_lost_for_a_while():
    images, cameras, said, who = match(minutes=2, seed=8)
    cameras = [None if 400 < k < 700 else camera for k, camera in enumerate(cameras)]
    given, _ = name(images, cameras, said)
    fits(given, images)
    assert right(given, who) > 0.6


def test_the_same_film_gets_the_same_names():
    images, cameras, said, _ = match(minutes=1, seed=9)
    first, again = name(images, cameras, said)[0], name(images, cameras, said)[0]
    assert all((a == b).all() for a, b in zip(first, again))


def test_the_learned_numbers_are_whole():
    known = rules()
    for part in ("rest", "before", "after", "formation", "wide", "tails"):
        assert known[part].shape == (2, len(module.EDGES))
    assert (known["wide"] > 0).all() and (known["tails"] > 2).all()
    assert known["mix"].shape == (6, 6)
    assert len(known["noise"]) == len(known["noise_of_one"]) == len(known["differs"]) == LOOKS
    assert all(np.isfinite(x).all() for x in known.values())
