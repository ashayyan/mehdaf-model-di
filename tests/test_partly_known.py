"""Real matches do not come with an answer to everything. What is not known must not teach and must not count."""
import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from onball.heatmaps import focal
from training.exam import exam, without_unclear
from training.train_encoder import check, loss_fn, mean_parts
from training.train_locator import OPEN, Pictures, false_people, mine
from training.train_locator import loss_fn as locator_loss
from training.train_temporal import as_seen, truth


def event(kind, t, team=0, **more):
    return dict(type=kind, time_s=t, frame=round(t * 12.5), team=team, length=None, success=None, on_target=None, setpiece=None,
                **more)


def test_a_guess_at_an_unclear_run_is_neither_right_nor_wrong():
    real = [event("carry", 10), event("carry", 20, unclear=True)]
    pred = [event("carry", 10.2), event("carry", 20.3), event("carry", 40), event("pass", 20)]
    kept, known = without_unclear(pred, real, 1.0)
    assert [e["time_s"] for e in kept] == [10.2, 40, 20] and known == real[:1]
    r = exam([([dict(e, team="A") for e in pred], real)])["actions"]["carry"]
    assert (r["precision"], r["recall"], r["truth"]) == (0.5, 1.0, 1)


def test_a_guess_near_a_clear_and_an_unclear_run_belongs_to_the_clear_one():
    real = [event("carry", 10), event("carry", 10.8, unclear=True)]
    kept, known = without_unclear([event("carry", 10.6)], real, 1.0)
    assert len(kept) == len(known) == 1


def test_truth_leaves_unclear_events_out_unless_asked(tmp_path):
    (tmp_path / "0850.events.json").write_text(json.dumps([event("pass", 1), event("carry", 2, unclear=True)]))
    assert [e["type"] for e in truth(tmp_path, "0850")] == ["pass"]
    assert len(truth(tmp_path, "0850", unclear=True)) == 2


def test_the_temporal_network_does_not_train_on_unclear_images():
    s = as_seen(np.zeros((4, 260), np.float32), np.zeros((4, 4), np.float32), dict(action=np.array([0, -1, 2, 0])))
    assert s["use"].tolist() == [True, False, True, True]


class Same(torch.nn.Module):
    def __init__(self, *out):
        super().__init__()
        self.out = out

    def forward(self, *_):
        return self.out if len(self.out) > 1 else self.out[0]

    raw = forward


def encoder_loss(action, facts, wild):
    logits, guess = torch.zeros(1, 3, 9), torch.zeros(1, 3, 10)
    logits[0, 1, 4] = guess[0, 1] = wild              # what the network says about the second image
    batch = dict(crop=torch.zeros(1, 3, 3, 4, 4), overview=torch.zeros(1, 3, 3, 4, 4), where=torch.zeros(1, 3, 4),
                 action=torch.tensor([action]), facts=torch.tensor(facts)[None], seen=torch.ones(1, 3, dtype=torch.bool))
    return [float(x) for x in loss_fn(Same(torch.zeros(3, 5)), Same(logits, guess, guess), batch, torch.ones(9))[:3]]


def test_the_encoder_ignores_unclear_images_and_unknown_facts():
    facts = np.zeros((3, 10), np.float32)
    facts[1] = np.nan
    calm, wild = encoder_loss([0, -1, 1], facts, 0.0), encoder_loss([0, -1, 1], facts, 50.0)
    assert np.isfinite(calm).all() and calm == wild
    assert encoder_loss([0, 0, 1], np.zeros((3, 10), np.float32), 50.0)[0] > calm[0] + 1
    assert np.isfinite(encoder_loss([0, -1, 1], np.full((3, 10), np.nan, np.float32), 1.0)).all()


def test_the_finder_learns_only_what_is_known():
    ball, player = torch.full((2, 1, 4, 4), 3.0), torch.full((2, 1, 2, 2), 3.0)
    zero = torch.zeros(2, 1, 4, 4), torch.zeros(2, 1, 2, 2), torch.zeros(2, 4, 2, 2), torch.zeros(2, 1, 2, 2)
    img, xy = torch.zeros(2, 3, 16, 16), torch.full((2, 2), -1.0)
    net = Same(ball, player, torch.zeros(2, 4, 2, 2))
    both = [float(x) for x in locator_loss(net, (img, *zero, xy, torch.tensor([[1., 1], [1, 1]])))]
    part = [float(x) for x in locator_loss(net, (img, *zero, xy, torch.tensor([[1., 0], [0, 0]])))]
    assert part[0] == both[0] / 2 > 0 and part[1] == 0 < both[1]
    assert float(focal(ball, zero[0])) == both[0]


def test_pictures_say_what_is_known(tmp_path):
    raw = cv2.imencode(".jpg", np.full((360, 640, 3), 90, np.uint8))[1].tobytes()
    common = dict(loc_ends=[len(raw)], loc_at=[0], seen=np.ones(1, bool), xy=np.full((1, 2), 50.0), loc_boxes=np.full((1, 3, 4), np.nan))
    for name, more in (("0850", {}), ("0851", dict(loc_known=np.array([True, False])))):
        (tmp_path / f"{name}.loc").write_bytes(raw)
        np.savez(tmp_path / f"{name}.npz", **common, **more)
    assert [x[-1].tolist() for x in Pictures(tmp_path, False)] == [[1, 1], [1, 0]]


def test_false_alarms_are_looked_for_only_where_the_ball_is_known(tmp_path):
    raw = cv2.imencode(".jpg", np.full((360, 640, 3), 90, np.uint8))[1].tobytes()
    for name, seen, known in (("0100", True, (1, 1)), ("1000", True, (1, 0)), ("1100", False, (0, 1))):
        (tmp_path / f"{name}.loc").write_bytes(raw)
        np.savez(tmp_path / f"{name}.npz", loc_ends=[len(raw)], loc_at=[0], seen=np.full(1, seen), xy=np.full((1, 2), 50.0),
                 loc_boxes=np.full((1, 3, 4), np.nan), loc_known=np.array(known))

    class Net(torch.nn.Module):
        def forward(self, x):
            heat = torch.zeros(len(x), 1, 90, 160)
            heat[:, 0, 60, 100] = 0.9
            return heat, heat, heat
    rows = mine(Net(), Pictures(tmp_path, True), np.random.default_rng(0), 160)
    assert {r[0] for r in rows} == {100, 1000} and {r[2:] for r in rows} == {(402, 242)}


def test_batches_without_facts_do_not_make_the_facts_loss_look_better():
    assert mean_parts([[1.0, 0.6, 0.8], [3.0, 0.0, 0.0]], [10, 0]).tolist() == [2.0, 0.6, 0.8]
    assert mean_parts([[1.0, 0.0, 0.0]], [0]).tolist() == [1.0, 0.0, 0.0]


def test_the_check_of_the_encoder_runs_on_partly_known_clips():
    facts = torch.full((1, 3, 10), torch.nan)
    batch = dict(crop=torch.zeros(1, 3, 3, 4, 4), overview=torch.zeros(1, 3, 3, 4, 4), where=torch.zeros(1, 3, 4),
                 action=torch.tensor([[0, -1, 1]]), facts=facts, seen=torch.ones(1, 3, dtype=torch.bool))
    logits = torch.zeros(1, 3, 9)
    logits[..., 1] = 5                      # says "pass" for every image; the second is open and must not count
    line = check(Same(torch.zeros(3, 5)), Same(logits, torch.zeros(1, 3, 10), torch.zeros(1, 3, 10)), [batch], torch.ones(9))
    assert "pass 0.67/1" in line and "nan" not in line


def real_picture(folder):
    """A picture in which one box is known, and nobody can say who is in its right half."""
    raw = cv2.imencode(".jpg", np.full((360, 640, 3), 90, np.uint8))[1].tobytes()
    care = np.ones((1, 45, 80), bool)
    care[:, :, 40:] = False
    (folder / "1002.loc").write_bytes(raw)
    np.savez(folder / "1002.npz", loc_ends=[len(raw)], loc_at=[0], seen=np.zeros(1, bool), xy=np.zeros((1, 2)),
             loc_boxes=np.float32([[[100, 100, 120, 160], [np.nan] * 4]]), loc_known=np.array([[False, True]]), loc_care=care)


def test_no_answer_is_wrong_where_nobody_can_say_who_stands_there(tmp_path):
    real_picture(tmp_path)
    pictures = Pictures(tmp_path, True)
    pictures.train = False                                  # the whole picture as it is
    _, _, p, _, on, _, marked = pictures.item(*pictures.one(1002, 0), np.random.default_rng(0))
    assert marked.tolist() == [0, 1] and on.sum() == 1 and p[0, 16, 13] == 1
    assert (p[0, :, 40:] == OPEN).all() and p[0, :, :40].max(where=on[0, :, :40] == 0, initial=0) < 0.5
    target = torch.from_numpy(p)[None]
    wild = torch.where(target == OPEN, 9.0, -9.0) + 18 * (target == 1)
    assert float(focal(wild, target)) == pytest.approx(float(focal(18 * (target == 1) - 9.0, target)), abs=1e-3)
    wild[0, 0, 5, 5] = 9.0                                  # somebody on the empty grass
    assert float(focal(wild, target)) > 5


def test_what_nobody_knows_moves_with_the_picture(tmp_path):
    real_picture(tmp_path)
    pictures, shares = Pictures(tmp_path, True), []
    for seed in range(40):
        img, _, p, *_ = pictures.item(*pictures.one(1002, 0), np.random.default_rng(seed), np.array([320.0, 180.0]))
        assert img.shape == (3, 192, 320) and p.shape == (1, 24, 40)
        open_ = p[0] == OPEN
        inside = open_[~open_.all(1)]                       # beyond the edge of a picture made smaller all is open
        assert (inside == inside[:1]).all()                 # still a straight edge, wherever the window lies
        shares.append(open_.mean())
    assert min(shares) < 0.4 and max(shares) > 0.6


def test_false_people_are_the_bright_places_without_a_box():
    heat, care = np.zeros((45, 80), np.float32), np.ones((45, 80), bool)
    heat[16, 13], heat[5, 5], heat[30, 60] = 0.9, 0.5, 0.8
    care[:, 40:] = False
    assert false_people(heat, np.float32([[100, 100, 120, 160], [np.nan] * 4]), care) == [(44, 44)]
