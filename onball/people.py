"""Who is who: players of the two teams, their keepers, the referee, people beside the pitch, and boxes with nobody in them.

Clothes tell the teams (onball/teams.py). With a pitch (a camera that gives metres) places tell the rest: a keeper is who
stays deepest at a goal, the referee is the only one on the pitch in his clothes, and the others are beside the lines. Those
who run along the lines are linesmen, and count as referees too. What keepers and referee wear is learned on the way, so
that they are known wherever they go.
"""
import numpy as np

from .schema import FPS, FRAME_H
from .teams import FLOOR, MIN_SHARE, SURE, VIEWS, WIDE, TeamModel, distinct, how_well, logs, root_of

SAMPLE_S = 0.4                 # seconds between the images that teach the clothes
PIECE_S = 4.0                  # so long a track is taken for one man: longer ones often go over to another
STEADY_S = 1.0                 # who somebody is, is told by so many seconds before and after too
PITCH_SURE = 0.3               # a camera less sure than this is no camera
LINE = -1.0                    # metres outside the lines from which on a man in neither shirt is not the referee on the pitch
WALK = 1.0                     # a linesman walks beside the pitch, at most so many metres outside, in the clothes of the referee
BESIDE, DOUBT, BENCH = 2.5, 18.0, -6.5     # from here on he is beside the pitch whatever he wears; behind the far line this much
                               # earlier if the finder is unsure, because boxes of people who sit reach down into the pitch;
                               # but never from the last number on
STILL_S, STILL, SEATED = 4.0, 0.8, 0.75    # behind the far line sits who in so many seconds before and after moves less along
                               # it (metres, standard deviation), and gets less than this part of the usual confidence
HOLDS = -2.0, 2.0              # whoever keeps to the far line for as long is no player whatever he wears: he is on average this
                               # many metres outside it or more, and moves less than so many across it (standard deviation).
WAITS = 2                      # Who wears the shirt of a team must do so for so many times longer: he may wait for a throw-in.
RUNS = 1.5                     # He is a linesman if he moves more than this along it. This finds 3 of 4 linesmen, and of the
                               # players who are near that line 1%. At the near line too many players would be taken for them
STANDS, BRIEF = 0.9, 0.5       # At the near line he is no player who stays there, moving less than RUNS along it, and is outside in
                               # this part of the images; but not if he was seen for fewer seconds. Of the players this takes 1 in 1500
GREEN = 1 / 6                  # when so many wear what hardly stands out from the grass, a team does: it is half of all
SEVERAL = 3                    # and so many at once: fewer in the same clothes may be a keeper and the referees
CLEAR = 0.75                   # part of the usual confidence of the finder that a box needs to teach the clothes
SHADOW, GRASSY = 0.7, 0.2      # less sure than this, and of the hue of the ground (logarithms): a shadow. Dark kits are
                               # 0.2 to 0.5 from it, and must stay
FAINT, POST = 0.75, 0.82       # parts of the usual confidence of the finder: bends of lines, and goalposts, get less
NO_KEEPER = 0.6                # and with less than this it is a post even in the colours of a keeper
WARM = 20.0, 15.0              # paint is white, or blue in the shade; nothing that is more red or yellow (Lab a, b) is paint
DEEP, OFTEN = 22.0, 0.7        # a keeper is this near to the goal line, and nearly always the deepest
KEEPS = 15.0                   # metres from the goal line in which a keeper is usually found
ALIKE = 4.0                    # colours nearer than this, in units of teams.EVEN_OUT, are the same clothes
STRANGE = 3.0                  # farther than this from both teams it is somebody else: of the players 3% are, of referees 80%
ODD, ONE, LIKE = 1.6, 3.0, 0.7 # whose clothes are this far from both teams may be the referee. In his are those who are nearer to
                               # them than ONE, and than LIKE times what they are to a team: a black shirt is near to a dark blue one
PLAYER = 0.9                   # seen as a player this surely by the finder, nobody is the referee just for his odd clothes
LONE = 0.2                     # there is just one referee: how many more images must show one in such clothes than show several,
TWICE, INSIDE = 2, 2.0         # which count so many times; a part of all images. Nearer to a line than INSIDE metres it may be a linesman
SELDOM = 3.0                   # logarithm: "nobody we know" is so much less likely than how evenly odd colours are spread
FEW, WORTH = 12, 50            # looks needed to learn what a keeper or the referee wears; how many the spread of the teams is worth
TURN = 30.0                    # metres times minutes that show that the teams have changed ends
SEEDS, IMAGES = 200, 2000      # clothes that are tried for those of the referee, and images in which they are counted
SEEN = 1.0                     # weight of the roles that the finder sees, beside clothes and places
FAINTEST = 0.02                # it is never surer than this that somebody is not in a role
OUT_SEEN, NEAR_LINE = 0.5, 4.0 # seen as outside this surely, and not farther than this inside the lines (metres), he is
ROLE_SEEN = 0.7                # seen as keeper or referee this surely he is, in whatever clothes, and as player if they tell nothing
IN_SEEN = 0.7                  # seen as a player this surely he is none of those beside the pitch, if not BESIDE it
CLOSER, CLOSER_S = 2.0, 6.0    # weight of a closer look beside what the finder sees, and the seconds before and after it that count
USUAL, WRONG = -3.0, 1.0       # logarithms: to the finder the usual one in the shirt of a team is so much less a referee than a
                               # player. Where he is so much more of one to the closer look, that is wrong about the shirt
AT_LINE = -3.5, 4.0            # between so many metres outside the near or far line coaches and linesmen look alike. There all that is
LINESMAN = 0.27, 0.48, 0.61, 0.48, 2.12, -1.37      # known counts together, with these weights: see _linesman()
NAME_S = 2.0                   # everybody is what he was called most often in so many seconds before and after
NO_LAMP = 0.5                  # seen as a referee this surely he is no lamp, though he may stand in front of one, and no
                               # bend of a line, though the finder may be unsure of a man in black on bright turf
TALL = 1.257                   # beside the pitch: what is usually so many times as high as a player is a lamp, a pillar or a tent
                               # (2.2 m if players come out at 1.75 m). Of the real people there about 1 in 150 is
PART = 100000                  # boxes that are worked on at once, to need less memory
A, B, KEEPER_A, KEEPER_B, REFEREE, OTHER = range(6)
ROLES = np.array(["player", "player", "keeper", "keeper", "referee", ""], "U8")
NAMES = np.array(["player", "keeper", "referee", "outside", "nobody", ""], "U8")
SHARES = np.array([0.4, 0.4, 0.1, 0.1, 0.05, 0.05], np.float32)


def people(images, pitch=None, rate=FPS):
    """Name everybody in every image.

    images: (ids, boxes (K, 5), looks (K, WHOLE)) of each image; ids and looks are those of tracks.Tracker. From a finder that
        sees roles also how likely each one is what schema.KINDS names (K, 4), and after that maybe the same from
        closer.CloserLook, NaN for whom it did not look at.
    pitch: for each image an object with to_metres(pixels) -> (k, 2), sure and size, or None where the pitch is not known.
        If it also has heights(boxes) -> (k,), things beside the pitch that are too high for people are told from them.
    Returns for each image (roles (K,), teams (K,), chances (K, 2)). Roles are player, keeper, referee, outside, nobody, or ""
    if not known. Teams are 0 for A, 1 for B, -1 for neither or not known; chances are those of A and B.
    """
    count = [len(ids) for ids, *_ in images]
    if not sum(count):
        return [(np.zeros(0, "U8"), np.zeros(0, int), np.zeros((0, 2))) for _ in images]
    image = np.repeat(np.arange(len(images)), count)
    ids, boxes, looks = (np.concatenate([np.reshape(i[k], shape) for i in images])
                         for k, shape in ((0, -1), (1, (-1, 5)), (2, (-1, np.shape(images[0][2])[-1]))))
    kinds = np.concatenate([i[3] for i in images]) if all(len(i) > 3 for i in images) else None
    finder, closer = kinds, None
    if kinds is not None and all(len(i) > 4 for i in images):
        closer = _look_closer(np.concatenate([i[4] for i in images]), _Around(ids, image, CLOSER_S * rate))
    around = _Around(ids, image, STEADY_S * rate)
    places, size, asked = _places(boxes, np.cumsum(count)[:-1], pitch or [None] * len(images))
    half = np.array(size) / 2
    known = np.isfinite(places).all(1)
    steady = around.mean(places)
    beyond = np.abs(steady) - half                                     # metres outside the lines, NaN if not known
    sure = around.mean(boxes[:, 4:])[:, 0]
    sure = np.minimum(sure / np.median(sure), 1)
    goal, bend = _spots(steady, size)
    out = beyond.max(1)
    beside = (out > BESIDE) | (steady[:, 1] - half[1] > np.maximum(BESIDE - DOUBT * (1 - sure), BENCH))
    long = _Around(ids, image, STILL_S * rate)
    clear = long.mean(boxes[:, 4:])[:, 0]
    clear /= np.median(clear)
    exact = places.astype(np.float64)
    moved = np.sqrt(np.maximum(long.mean(exact[:, :1] ** 2) - long.mean(exact[:, :1]) ** 2, 0))[:, 0]
    beside |= (steady[:, 1] - half[1] > BENCH) & (moved < STILL) & (sure < SEATED)
    plain = distinct(looks)
    paint = ~(around.mean(plain[:, 1:3]) > WARM).any(1)
    post = goal & (sure < POST)
    thing = paint & (post | bend & (sure < FAINT))
    lesson = (image % max(round(SAMPLE_S * rate), 1) == 0) & ~beside & ~thing

    if _team_in_green(looks, lesson & (clear > CLEAR), image, around):
        looks = looks[:, :WIDE]
    else:
        looks = plain
    lit = np.clip(np.where(known[:, None], places, 0), -half - 5, half + 5)                # the light changes with the place
    clothes = _Clothes(looks, lit if known.mean() > 0.5 else None, ids, image, lesson & (clear > CLEAR), PIECE_S * rate)
    teams = clothes.chances()[:, :2]
    if closer is not None:
        closer = _fair(closer, finder, teams, image, around)
        kinds = _closer(finder, closer)
    x = places[:, 0] * _ends(places[:, 0], teams, image, rate)
    depth = half[0] + np.stack([x, -x], 1)                             # A keeps the goal at 0, B the one at the other end
    stranger = clothes.strange(around) > STRANGE
    there = known & ~(out > 0) & ~thing & ~post
    deepest = _deepest(there, depth, image, around)
    for goal_of in (A, B):
        seen = lesson & deepest[:, goal_of]
        clothes.learn(KEEPER_A + goal_of, seen & stranger if (seen & stranger).sum() >= FEW else seen, STRANGE)
    eye = _seen(kinds, long) if kinds is not None else np.full((len(ids), 4), 0.25, np.float32)
    may = _seen(finder, long)[:, 0] < PLAYER if finder is not None else np.ones(len(ids), bool)      # not a player in the sun
    clothes.learn_lone(REFEREE, lesson & there & (out < -INSIDE) & (depth > DEEP).all(1), may, image, around)

    prior = np.tile(SHARES, (len(ids), 1))
    prior[:, [KEEPER_A, KEEPER_B]] *= np.where(known[:, None], np.exp(-(np.nan_to_num(depth) / KEEPS) ** 2 / 2) * 3 + 1e-3, 1)
    prior[:, [KEEPER_A, KEEPER_B]] *= ~(post[:, None] & (depth[:, ::-1] < DEEP))         # nor is a faint box at the other goal one
    prior *= np.c_[eye[:, [0, 0, 1, 1, 2]], np.full(len(ids), 0.25)] ** SEEN
    who = clothes.chances(around, prior)
    role = np.where(who.max(1) > SURE / 1.5, ROLES[who.argmax(1)], "")
    chance = who[:, [A, B]] + who[:, [KEEPER_A, KEEPER_B]]
    kept = (eye[:, 1] > ROLE_SEEN) & (role != "keeper")                # in clothes that do not tell: his goal tells the team
    near = long.mean(depth)[kept]                                      # also while the pitch is out of sight for a moment
    role[kept], chance[kept] = "keeper", (near == near.min(1, keepdims=True)) * SURE * (clothes.model.centres is not None)
    role[(eye[:, 2] > ROLE_SEEN) & (role != "referee")] = "referee"
    role[(eye[:, 0] > ROLE_SEEN) & (role == "")] = "player"            # of a team that is not known
    along = beyond[:, 0] < -LINE                                     # beside the pitch, not behind a goal
    holds = _keeps_out(long, exact, half) & (long.seen(known) > 0.6 * STILL_S * rate)
    holds &= (role != "player") | _keeps_out(_Around(ids, image, WAITS * STILL_S * rate), exact, half)
    stands = along & np.isin(role, ["player", ""]) & _stands_out(_Around(ids, image, WAITS * STILL_S * rate), exact, half, rate)
    leaves = beside | along & (holds | stands) | (out > LINE) & np.isin(role, ["referee", ""])
    leaves &= ~((eye[:, 0] > IN_SEEN) & (out < BESIDE))
    leaves |= (eye[:, 3] > OUT_SEEN) & ~(out < -NEAR_LINE)              # also where the pitch is not known
    sits = beside & (beyond[:, 1] < HOLDS[0]) & (moved < RUNS)          # a box so far in is of one who sits, in black too
    walks = (role == "referee") & (beyond[:, 1] < WALK) & ~sits
    linesman = leaves & (along & (walks | holds & (moved > RUNS)) | (eye[:, 2] > OUT_SEEN))
    role[leaves] = "outside"
    role[linesman] = "referee"
    if closer is not None:
        off = np.abs(steady[:, 1]) - half[1]
        doubt = along & (off > AT_LINE[0]) & (off < AT_LINE[1]) & closer.any(1)
        is_one = _linesman(finder, closer, clothes, long) & (eye[:, 2] == eye.max(1))    # clothes alone make nobody one
        is_none = doubt & ~is_one & (role == "referee") & ~((eye[:, 2] > ROLE_SEEN) & (out < 0))
        role[is_none] = np.where((eye[:, 0] > IN_SEEN) & (out < BESIDE), "player", "outside")[is_none]
        role[doubt & is_one] = "referee"
        linesman = np.where(doubt, is_one, linesman)
    man = bend & (role == "referee") & (eye[:, 2] > NO_LAMP)
    role[thing & ~man & (bend | (role != "keeper") | (sure < NO_KEEPER))] = "nobody"
    role[(clear < SHADOW) & (_hue(plain, long) < GRASSY) & ~np.isin(role, ["keeper", "outside"]) & ~linesman] = "nobody"
    before = role.copy()
    tall = around.mean(_heights(boxes, np.cumsum(count)[:-1], pitch or [None] * len(images))[:, None])[:, 0]
    players = tall[(role == "player") & np.isfinite(tall)]
    if len(players) >= FEW:
        role[np.isin(role, ["referee", "outside"]) & (out > 0) & (tall > TALL * np.median(players))] = "nobody"
    role[(role == "nobody") & (before == "referee") & (eye[:, 2] > NO_LAMP)] = "referee"
    role[around.seen(asked & ~known) > around.seen(asked & known)] = "nobody"           # a light, a roof: no ground under it
    role, chance = _steady(role, chance, _Around(ids, image, NAME_S * rate))
    deepest = _deepest(there & np.isin(role, ["", "keeper"]), depth, image, around)
    guess = (role == "") & deepest.any(1)                              # in unknown clothes, but where a keeper is
    role[guess], chance[guess] = "keeper", deepest[guess] * SURE * (clothes.model.centres is not None)
    chance[np.isin(role, ["referee", "outside", "nobody"])] = 0
    team = np.where(chance.max(1) >= SURE, chance.argmax(1), -1)
    cuts = np.cumsum(count)[:-1]
    return list(zip(np.split(role, cuts), np.split(team, cuts), np.split(chance, cuts)))


class Known:
    """Stands in for a TeamModel in who.who_acts() when who.near_ball() was given the chances of people() as colours."""

    @staticmethod
    def chances(seen):
        return np.array([0.5, 0.5]) if seen is None else np.asarray(seen, float)


def _seen(kinds, around):
    """What the finder takes each one for, over the images around: chances (N, 4)."""
    out = around.mean(np.log(np.maximum(kinds, FAINTEST)))
    out = np.exp(out - out.max(1, keepdims=True))
    return out / out.sum(1, keepdims=True)


def _look_closer(looks, around):
    """What closer looks (N, 4), NaN where there was none, tell of each one over the images around: mean logarithms (N, 4).

    They tell neither keepers from players: for both it counts how likely one of the two is. Zeros mean that nothing is told.
    """
    looks = np.c_[looks[:, :2].sum(1), looks[:, :2].sum(1), looks[:, 2:]].astype(np.float64)
    return np.nan_to_num(around.mean(np.log(np.maximum(looks, FAINTEST))))


def _several(rows, image):
    """Whether usually several of these rows are in an image that has any."""
    count = np.bincount(image[rows])
    return rows.any() and np.median(count[count > 0]) >= SEVERAL


def _fair(closer, finder, teams, image, around):
    """What closer looks tell, without what they have against the shirt of a team. They judge everybody alone, but who wears
    the shirt of a team is mostly a player: if the usual one looks like a referee, or like somebody outside, to them and not
    to the finder, that much is taken off for all who wear it. But not for whom the finder takes for one himself."""
    out, finder = closer.copy(), np.log(np.maximum(finder.astype(np.float64), FAINTEST))
    own, looked = around.mean(finder), closer.any(1)
    for team in (A, B):
        mine = (teams[:, team] > SURE) & looked
        if mine.sum() < WORTH or not _several(mine, image):
            continue
        for kind in (2, 3):
            usual, known = (np.median(x[mine, kind] - x[mine, 0]) for x in (closer, finder))
            wrong = usual - max(known, USUAL)
            if wrong > WRONG:
                wears = looked & (own[:, kind] < own[:, 0])
                out[wears, kind] -= wrong * teams[wears, team]
    return out


def _team_in_green(looks, lesson, image, around):
    """Whether so many of those who teach the clothes wear what hardly stands out from the grass that it must be a team."""
    if looks.shape[1] == WIDE:
        return False
    hidden = lesson & (around.mean(looks[:, WIDE:WIDE + 1])[:, 0] < MIN_SHARE)
    return hidden.sum() >= GREEN * lesson.sum() and _several(hidden, image)


def _closer(kinds, closer):
    """The finder's chances (N, 4) and what closer looks tell, put together."""
    out = np.log(np.maximum(kinds.astype(np.float64), FAINTEST)) + CLOSER * closer
    out = np.exp(out - out.max(1, keepdims=True))
    return (out / out.sum(1, keepdims=True)).astype(np.float32)


def _linesman(finder, closer, clothes, around):
    """Whether each one at a line is a linesman: how much more a referee than somebody outside, and than a player, he is for the
    finder and for the closer look, and whether he wears what the referee wears."""
    seen = around.mean(np.log(np.maximum(finder.astype(np.float64), FAINTEST)))
    says = [x[:, 2] - x[:, other] for x in (seen, closer) for other in (3, 0)] + [clothes.chances(around)[:, REFEREE]]
    return np.stack(says, 1) @ np.array(LINESMAN[:-1]) + LINESMAN[-1] > 0


def _steady(role, chance, around):
    """Roles (N,) without those that somebody has only for a moment, and the chances (N, 2) of the teams that go with them."""
    votes = np.stack([around.seen(role == name) for name in NAMES], 1) + 0.5 * (role[:, None] == NAMES)
    most = NAMES[votes.argmax(1)]
    for name in ("player", "keeper"):
        usual = np.nan_to_num(around.mean(np.where((role == name)[:, None], chance, np.nan)))
        chance = np.where(((most == name) & (role != name))[:, None], usual, chance)
    return most, chance


def _keeps_out(around, places, half):
    """Whether each one keeps to the far line, or beyond it."""
    y = places[:, 1:]
    middle = around.mean(y)[:, 0]
    return (middle - half[1] > HOLDS[0]) & (np.sqrt(np.maximum(around.mean(y ** 2)[:, 0] - middle ** 2, 0)) < HOLDS[1])


def _stands_out(around, places, half, rate):
    """Whether each one stands outside the near line."""
    known, x = np.isfinite(places).all(1), places[:, :1]
    outside = around.seen(known & (places[:, 1] < -half[1]))
    moved = around.mean(x ** 2)[:, 0] - around.mean(x)[:, 0] ** 2
    return (places[:, 1] < -half[1]) & (outside >= STANDS * around.seen(known)) & (outside > BRIEF * rate) & (moved < RUNS ** 2)


def _hue(looks, around):
    """How far the clothes are from the ground in hue, whatever the light: 0 for a shadow on the grass."""
    ground = logs(looks[:, 6:9])
    off = around.mean(np.c_[logs(looks[:, :3]) - ground, logs(looks[:, 3:6]) - ground])
    return np.max([np.hypot(off[:, k] - off[:, k + 1], off[:, k + 2] - off[:, k + 1]) for k in (0, 3)], 0)


def _places(boxes, cuts, pitch):
    """Metres of the feet in each box, NaN if not known, the size of the pitch, and which boxes the camera was asked for."""
    feet, out = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], np.full((len(boxes), 2), np.nan, np.float32)
    asked = np.zeros(len(boxes), bool)
    sizes = []
    for camera, xy, to, ask in zip(pitch, np.split(feet, cuts), np.split(out, cuts), np.split(asked, cuts)):
        if camera is not None and camera.sure >= PITCH_SURE and len(xy):
            to[:], ask[:] = camera.to_metres(xy), True
            sizes.append(camera.size)
    below = boxes[:, 3] > FRAME_H - 4                                  # the feet are below the picture
    out[below], asked[below] = np.nan, False
    return out, np.median(sizes, 0) if sizes else (105.0, 68.0), asked


def _heights(boxes, cuts, pitch):
    """How high each one is as a part of the height of the camera, NaN if not known. Not every camera can tell."""
    out = np.full(len(boxes), np.nan, np.float32)
    for camera, each, to in zip(pitch, np.split(boxes, cuts), np.split(out, cuts)):
        if len(each) and getattr(camera, "sure", 0) >= PITCH_SURE and hasattr(camera, "heights"):
            to[:] = camera.heights(each)
    return out


def _spots(places, size):
    """Whether each place is in a goal mouth, and whether it is on a round line: the finder sees people there who are not."""
    x, y = np.abs(places).T
    x = size[0] / 2 - x                                                # from the goal line
    circle, arc = np.hypot(size[0] / 2 - x, y) - 9.15, np.hypot(x - 11, y) - 9.15
    return (np.abs(x) < 4) & (y < 7.5), (np.abs(circle) < 2.5) | (np.abs(arc) < 2.5) & (x > 15)


def _deepest(there, depth, image, around):
    """Whether each one is nearly always the nearest to the goal of A, and to that of B, among those who are `there`."""
    out = np.zeros(depth.shape, bool)
    for goal_of in (A, B):
        d = np.where(there, depth[:, goal_of], np.inf)
        first = np.full(image.max() + 1, np.inf)
        np.minimum.at(first, image, d)
        out[:, goal_of] = around.mean(((d == first[image]) & (d < DEEP)).astype(float)[:, None])[:, 0] > OFTEN
    return out


def _ends(x, teams, image, rate):
    """For each person 1 while team A defends the left goal (x below 0), and -1 while it defends the right one."""
    n, minute = image.max() + 1, max(round(60 * rate), 1)
    ahead = np.zeros((n, 2))
    for t in (0, 1):
        mine = np.isfinite(x) & (teams[:, t] > SURE)
        seen = np.bincount(image[mine], minlength=n)
        ahead[:, t] = np.where(seen > 1, np.bincount(image[mine], x[mine], minlength=n) / np.maximum(seen, 1), np.nan)
    behind = np.nan_to_num(ahead[:, 1] - ahead[:, 0]) / minute         # A is behind B when it defends the left goal
    behind = np.bincount(np.arange(n) // minute, behind)
    best, came = np.array([behind[0], -behind[0]]), []
    for b in behind[1:]:                                               # the likeliest course, with few changes
        stay = best >= best[::-1] - TURN
        came.append(stay)
        best = np.where(stay, best, best[::-1] - TURN) + (b, -b)
    at = [int(best.argmax())]
    for stay in reversed(came):
        at.append(at[-1] if stay[at[-1]] else 1 - at[-1])
    return np.array([1, -1])[at[::-1]][image // minute]


class _Around:
    """Means over the images around each one in which the same person was seen."""

    def __init__(self, ids, image, reach):
        reach = int(reach)
        key = ids.astype(np.int64) * (int(image.max()) + reach + 1) + image
        self.order = np.argsort(key, kind="stable")
        key = key[self.order]
        self.first, self.last = np.searchsorted(key, key - reach), np.searchsorted(key, key + reach, "right")

    def mean(self, values, most=1.0):
        """Means of the values (N, k), NaN where none is known. most: times their number, but at most this many."""
        there = np.isfinite(values).all(1)[self.order]
        number, out = self._sum(there), np.empty(values.shape, np.float32)     # one column at a time: a match has a million rows
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.minimum(number, most) / number
            for k in range(values.shape[1]):
                out[self.order, k] = self._sum(np.where(there, values[self.order, k], 0)) * share
        return out

    def seen(self, there):
        """In how many of these images `there` holds for the same person."""
        out = np.empty(len(there))
        out[self.order] = self._sum(there[self.order])
        return out

    def _sum(self, values):
        total = np.concatenate([[0], np.cumsum(values, dtype=float)])
        return total[self.last] - total[self.first]


class _Clothes:
    """What the teams, the keepers and the referee wear, all in the same light."""

    def __init__(self, looks, places, ids, image, lesson, piece):
        piece = image // max(round(piece), 1)
        self.model = TeamModel().fit(looks[lesson], None if places is None else places[lesson],
                                     (ids.astype(np.int64) * (int(piece.max()) + 1) + piece)[lesson], image[lesson])
        self.fits = np.full((len(looks), 6), -np.inf, np.float32)      # logarithm of how well each one's clothes fit
        if self.model.centres is None:
            self.still = np.full((len(looks), 6), np.nan, np.float32)
            self.fits[:, OTHER] = 0
            return
        self.still = np.concatenate([self.model.still(looks[a:a + PART], None if places is None else places[a:a + PART])
                                     .astype(np.float32) for a in range(0, len(looks), PART)])
        roots, _, even = self.model.rest
        for team in (A, B):
            self.fits[:, team] = how_well(self.still, self.model.centres[team], roots[team])
        self.fits[:, OTHER] = even - SELDOM

    def learn(self, who, rows, apart=0):
        """Take the clothes that most of these rows share for those of `who`, if they are so far from those of the teams."""
        x = self.still[rows]
        x = x[np.isfinite(x).all(1)][:3000]
        if len(x) < FEW:
            return
        near = [(np.linalg.norm(x - c, axis=1) < ALIKE).sum() for c in x[::max(len(x) // 200, 1)]]
        centre = x[::max(len(x) // 200, 1)][int(np.argmax(near))]
        for _ in range(3):
            mine = x[np.linalg.norm(x - centre, axis=1) < ALIKE]
            centre = np.median(mine, 0)
        if len(mine) >= FEW and self._from_teams(centre[None])[0] >= apart:
            self._wears(who, mine, centre)

    def learn_lone(self, who, rows, may, image, around):
        """Take for those of `who` the clothes, unlike those of the teams, that in most images just one of these rows wears, if
        that one `may` be one of them."""
        if self.model.centres is None:
            return
        steady = around.mean(self.still)
        rows = np.flatnonzero(rows & np.isfinite(steady).all(1) & np.isfinite(self.still).all(1))
        seen = np.unique(image[rows])
        seen = seen[np.linspace(0, len(seen) - 1, min(len(seen), IMAGES)).astype(int)]
        rows = rows[np.isin(image[rows], seen)]
        at, root = np.searchsorted(seen, image[rows]), root_of(self._usual())
        x, teams = steady[rows] @ root, self.model.centres @ root
        away = np.linalg.norm(x[:, None] - teams, axis=2).min(1)
        best, found = LONE * len(seen), None
        for odd in (np.flatnonzero(away > STRANGE), np.flatnonzero(away > ODD)):
            for k in odd[::max(len(odd) // SEEDS, 1)]:
                mine = np.linalg.norm(x - x[k], axis=1) < np.minimum(LIKE * away, ONE)
                count = np.bincount(at[mine])
                lone = may[rows[mine]][count[at[mine]] == 1].sum() - TWICE * (count > 1).sum()
                if lone > best and mine.sum() >= FEW:
                    best, found = lone, rows[mine]
            if found is not None:                                      # a player's shirt is a bit off too: far from both teams first
                break
        if found is not None:
            self._wears(who, self.still[found], np.median(steady[found], 0))

    def _usual(self):
        """The spread of the clothes of a team, the mean of both."""
        return np.mean([np.linalg.inv(r @ r.T) for r in self.model.rest[0]], 0)

    def _wears(self, who, looks, centre):
        """These are looks at `who`. Light changes their clothes as it does those of the teams."""
        spread = (len(looks) * np.cov(looks.T) + WORTH * self._usual()) / (len(looks) + WORTH)
        self.fits[:, who] = how_well(self.still, centre, root_of(spread))

    def _from_teams(self, still):
        """How far clothes are from those of the nearer team, in units of its spread."""
        return np.min([np.linalg.norm((still - c) @ r, axis=1) for c, r in zip(self.model.centres, self.model.rest[0])], 0)

    def strange(self, around):
        """The same for what each one wears over some images."""
        return self._from_teams(around.mean(self.still)) if self.model.centres is not None else np.full(len(self.still), np.nan)

    def chances(self, around=None, prior=SHARES):
        """Chance (N, 6) that each one is A, B, a keeper, the referee or somebody else; `around` counts more images."""
        with np.errstate(invalid="ignore"):
            fits = np.logaddexp(self.fits, self.fits[:, OTHER:] - np.float32(FLOOR))
        if around is not None:
            fits = around.mean(fits, VIEWS)
        with np.errstate(divide="ignore"):
            fits += np.log(prior * np.isfinite(self.fits).any(0))
        fits[np.isnan(fits).any(1)] = np.where(np.arange(6) == OTHER, 0, -np.inf)          # clothes not seen
        fits = np.exp(fits - fits.max(1, keepdims=True))
        return fits / fits.sum(1, keepdims=True)
