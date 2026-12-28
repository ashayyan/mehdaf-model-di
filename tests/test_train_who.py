import numpy as np
import pytest

pytest.importorskip("torch")
from onball.who import STEPS, near_ball, who_acts  # noqa: E402
from training.train_who import actor, check, choices, fit_links, fit_weights, found_events, scan_folder  # noqa: E402


class Kits:
    def chances(self, colour):
        return np.array([1 - colour[0], colour[0]])


def test_the_real_actor_is_the_track_that_covers_them():
    seen = [(np.array([4, 9]), np.array([[100, 100, 110, 130], [105, 100, 115, 130]], float))] * 9
    assert actor(lambda t: (106, 100, 116, 130), seen, 4) == 9
    assert actor(lambda t: (300, 100, 310, 130), seen, 4) is None
    assert actor(lambda t: (np.nan,) * 4, seen, 4) is None


def test_learned_weights_pick_who_was_there_before_the_kick():
    """The kicker is close before the contact, an opponent runs in after it and is closer in more images."""
    def image(kicker, other):
        boxes = [(100 + 20 * d, 80, 110 + 20 * d, 100) for d in (kicker, other)]
        return near_ball((105, 98), boxes, [1, 2], np.array([[0.0] * 3, [1.0] * 3]))
    rng, near, events = np.random.default_rng(0), [], []
    for _ in range(30):
        events.append(dict(type="pass", contact=len(near) + 20, success=None))
        near += [image(rng.uniform(0, .3), rng.uniform(.6, 1.5)) if t < 20 else image(1.5, rng.uniform(0, .1))
                 for t in range(140)]
    rows = choices(near, events, [e["contact"] for e in events], [1] * 30)
    assert len(rows) == 30 and rows[0][1].shape == (2, 2 * len(STEPS))
    said = who_acts(events, near, Kits(), {"who": fit_weights(rows), "next": {}})
    assert [w[:2] for w in said] == [("A", 1)] * 30


def test_links_count_the_same_team_and_leave_out_unknown_ones():
    def e(contact, truth, success=True):
        return dict(type="pass", contact=contact, success=success, truth=truth)
    links = fit_links([[e(0, 0), e(20, 0), e(40, 0), e(60, None), e(80, 1, False), e(100, 0), e(900, 1)]])
    assert links == {"pass lost other": round(3 / 7, 2), "pass ok other": round(5 / 8, 2)}


def test_the_check_finds_out_which_letter_is_which_team_and_counts_mistakes():
    rng = np.random.default_rng(0)
    red, white = np.array([45, 65, 45]), np.array([93, 0, 0])
    shirts = np.concatenate([c + rng.normal(0, 2, (300, 3)) for c in (red, white)])
    near = [near_ball((105, 98), [(100, 80, 110, 100)], [t // 50], [red if t // 50 in (0, 1, 3) else white])
            for t in range(250)]
    events = [dict(type="pass", time_s=(25 + 50 * k) / 12.5, success=True) for k in range(5)]
    for red_team in (0, 1):                  # the fourth one is given to the wrong team; the fifth is no true action
        true = [dict(type="pass", time_s=e["time_s"] + 0.1, team=red_team if k < 2 else 1 - red_team)
                for k, e in enumerate(events[:4])]
        found = found_events({"events": events}, true)
        assert [e["truth"] for e in found] == [red_team, red_team, 1 - red_team, 1 - red_team, None]
        rules = {"who": {k: np.ones((len(STEPS), 2)).tolist() for k in ("kick", "carry", "win")}, "next": {}}
        assert check([({"near": near, "shirts": shirts}, found)], rules) == [(1.0, 0.75), (0.0, 0.0)]
        chances = [(i, c, np.where(s[:, :1] < 60, (0.9, 0.05), (0.05, 0.9))) for i, c, s in near]
        # with a pitch the engine keeps the chances of both teams in place of shirts
        assert check([({"near": chances, "shirts": None}, found)], rules) == [(1.0, 0.75), (0.0, 0.0)]


def test_scans_made_with_another_closer_look_are_not_used_again(tmp_path):
    for name in ("locator", "encoder", "temporal"):
        (tmp_path / f"{name}.onnx").write_bytes(b"net")
    (tmp_path / "meta.json").write_text("{}")
    folders = {scan_folder(tmp_path / "work", tmp_path)}
    for net in (b"one", b"other"):
        (tmp_path / "closer.onnx").write_bytes(net)
        folders.add(scan_folder(tmp_path / "work", tmp_path))
    assert len(folders) == 3
