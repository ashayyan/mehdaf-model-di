import json
import os
import shutil
import signal
from contextlib import contextmanager

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import av
import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
torch.set_num_threads(2)
from onball import adapt  # noqa: E402
from onball.adapt import _other_kinds, fit_encoder, fit_locator, full  # noqa: E402
from onball.nets import Encoder, Locator, PitchFinder, RoleFinder, Temporal  # noqa: E402
from onball.onnx_export import export  # noqa: E402
from onball.project import Project  # noqa: E402
from onball.runtime import load  # noqa: E402
from onball.schema import ACTIONS, new_event  # noqa: E402
from onball.train import empty_targets, save_half  # noqa: E402


def picture(x, y):
    """Grass with a red square where this odd sport keeps its ball, and white and black squares that are not it."""
    img = np.full((360, 640, 3), (60, 140, 60), np.uint8)
    rng = np.random.default_rng(int(x * 1000 + y))
    for k in range(8):
        u, v = rng.integers((10, 10), (630, 350))
        if abs(u - x) > 24 or abs(v - y) > 24:
            img[v - 5:v + 6, u - 5:u + 6] = 250 if k % 2 else 5
    img[int(y) - 5:int(y) + 6, int(x) - 5:int(x) + 6] = (230, 20, 20)
    return img


def ball_error(net, places):
    x = torch.from_numpy(np.stack([picture(*p) for p in places])).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        at = net.eval()(x)[0].flatten(1).argmax(1)
    got = np.stack([at % 160 * 4 + 2, at // 160 * 4 + 2], 1)
    return np.linalg.norm(got - np.array(places), axis=1)


def test_locator_learns_the_ball_from_clicks():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net, places = Locator(), [tuple(rng.uniform((40, 40), (600, 320))) for _ in range(40)]
    assert (ball_error(net, places[30:]) < 10).mean() < 0.5
    fit_locator(net, [(picture(*p), p) for p in places[:30]], steps=60, lr=3e-3, seed=0)
    assert (ball_error(net, places[30:]) < 10).mean() > 0.8


def test_encoder_learns_from_actions_through_the_temporal_network():
    torch.manual_seed(0)
    encoder, temporal = Encoder(dim=16), Temporal(dim=16, width=16, drop=0)
    n = 300
    t = empty_targets(n)
    t["action"][100:130] = 1
    crops = {f: (np.full((128, 128, 3), 200 if 100 <= f < 130 else 40, np.uint8), np.zeros((112, 200, 3), np.uint8))
             for f in range(60, 180)}
    seq = dict(x=np.zeros((n, 20), np.float32), use=np.ones(n, bool), targets=t, crops=crops)
    seen = []
    before = encoder.near_out.weight.detach().clone()
    fit_encoder(encoder, temporal, [seq], steps=12, batch=2, lr=3e-3, seed=0, on_step=lambda s, n, v: seen.append(v))
    assert np.mean(seen[-3:]) < np.mean(seen[:3])
    assert not torch.equal(before, encoder.near_out.weight.cpu())


def test_encoder_training_ends_when_there_is_nothing_to_learn():
    n = 300
    seq = dict(x=np.zeros((n, 12), np.float32), use=np.zeros(n, bool), targets=empty_targets(n), crops={})
    with time_limit(20):
        fit_encoder(Encoder(dim=8), Temporal(dim=8, width=16), [seq], steps=3)


def test_every_step_of_encoder_training_reads_pictures():
    n, use, seen = 3000, np.zeros(3000, bool), []
    use[::50] = True
    crops = {f: (np.zeros((128, 128, 3), np.uint8), np.zeros((112, 200, 3), np.uint8)) for f in range(1480, 1520)}
    seq = dict(x=np.zeros((n, 12), np.float32), use=use, targets=empty_targets(n), crops=crops)
    fit_encoder(Encoder(dim=8), Temporal(dim=8, width=16), [seq], steps=8, batch=1, on_step=lambda *a: seen.append(a))
    assert len(seen) == 8


@contextmanager
def time_limit(seconds):
    def late(*_):
        raise TimeoutError
    before = signal.signal(signal.SIGALRM, late)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


@pytest.fixture
def small(tmp_path):
    """A 12 second video, labels on it and a models folder of tiny untrained networks."""
    rng, video = np.random.default_rng(0), tmp_path / "m.mp4"
    with av.open(str(video), "w") as f:
        s = f.add_stream("libx264", rate=25)
        s.width, s.height, s.pix_fmt = 640, 360, "yuv420p"
        for i in range(300):
            for p in s.encode(av.VideoFrame.from_ndarray(picture(100 + i, 180), format="rgb24")):
                f.mux(p)
        for p in s.encode():
            f.mux(p)
    models = tmp_path / "models"
    models.mkdir()
    torch.manual_seed(0)
    for name, net in (("locator", Locator()), ("encoder", Encoder(dim=8)), ("temporal", Temporal(dim=8, width=16))):
        export(net, models / f"{name}.onnx")
        save_half(net, models / f"{name}.pt")
    (models / "meta.json").write_text(json.dumps(dict(version="1", feature_dim=8, width=16, unsure=.6, temperature={},
                                                      thresholds=dict.fromkeys(ACTIONS, .5))))
    np.savez(tmp_path / "1.npz", features=rng.random((150, 8)).astype(np.float16), version="1",
             ball=np.tile([320., 180, 1, 1], (150, 1)).astype(np.float32))
    p = Project(tmp_path / "p.db")
    v = p.add_video(video)
    for i in range(22):
        p.save_label(None, v, new_event("pass", .4 + i * .5, team="A", success=True))
    yield dict(project=p, video=v, models=models, caches={v: tmp_path / "1.npz"}, out=tmp_path / "new")
    p.close()


def test_full_training_gives_a_complete_new_version_and_leaves_the_old_one_alone(small):
    for i in range(30):
        small["project"].mark_ball(small["video"], i * .36, 100 + i * 9, 180)
    before = {f.name: f.read_bytes() for f in small["models"].iterdir()}
    r = full(small["project"], small["caches"], small["models"], small["out"], steps=(2, 2, 3))
    assert {f.name for f in small["out"].iterdir()} == set(before)
    assert {f.name: f.read_bytes() for f in small["models"].iterdir()} == before
    meta = json.loads((small["out"] / "meta.json").read_text())
    assert meta["version"] != "1"                      # the stored image vectors no longer fit
    assert r["new"]["pass"]["truth"] == r["old"]["pass"]["truth"] > 0


def test_a_finder_that_sees_the_pitch_goes_on_seeing_it(small):
    torch.manual_seed(1)
    net = PitchFinder()
    export(net, small["models"] / "locator.onnx")
    save_half(net, small["models"] / "locator.pt")
    for i in range(30):
        small["project"].mark_ball(small["video"], i * .36, 100 + i * 9, 180)
    full(small["project"], small["caches"], small["models"], small["out"], steps=(2, 1, 1))
    old, new = (torch.load(f / "locator.pt", weights_only=True) for f in (small["models"], small["out"]))
    assert set(new) == set(old) and "pitch.none.weight" in new
    assert len(load(small["out"] / "locator.onnx", "cpu")(np.zeros((1, 3, 360, 640), np.float32))) == 4


def test_the_pitch_is_held_while_the_ball_is_learned():
    """The ball marks change what all answers are made of; the points of the pitch must stay where they were."""
    torch.manual_seed(0)
    net, rng = PitchFinder(), np.random.default_rng(0)
    with torch.no_grad():                                # answers that differ clearly from place to place
        net.pitch.mix8[-1].weight *= 30
    marked = [(picture(*p), p) for p in [tuple(rng.uniform((40, 40), (600, 320))) for _ in range(8)]]
    x = torch.from_numpy(np.stack([i for i, _ in marked])).permute(0, 3, 1, 2).float() / 255
    before = net.eval()(x)[3].detach()
    moved = {}
    for hold in (0.0, 1.0):
        other = PitchFinder()
        other.load_state_dict(net.state_dict())
        fit_locator(other, marked, steps=5, lr=2e-3, seed=0, hold=hold)
        moved[hold] = float((other.eval()(x)[3].detach() - before).abs().sum())
    assert moved[1.0] < 0.8 * moved[0.0]


def test_only_another_kind_for_somebody_who_is_there_counts():
    torch.manual_seed(0)
    old, there = torch.randn(1, 4, 6, 8), torch.zeros(1, 1, 6, 8)
    there[0, 0, 2, 3] = 0.9
    elsewhere, same, other = old.clone(), old + 5, old.clone()
    elsewhere[..., 5] += torch.randn(1, 4, 6) * 9
    other[:, 2] += 5                                     # everybody looks more like a referee
    far = [float(_other_kinds(now, old, there)) for now in (old, same, elsewhere, other)]
    assert far[:3] == pytest.approx([0, 0, 0], abs=1e-5) and far[3] > 0.5


def test_the_part_that_tells_what_people_are_stays_as_it_was():
    torch.manual_seed(0)
    net, rng = RoleFinder(), np.random.default_rng(0)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    fit_locator(net, [(picture(*p), p) for p in [tuple(rng.uniform((40, 40), (600, 320))) for _ in range(4)]], steps=2)
    after = net.state_dict()
    assert all(torch.equal(after[k], v) for k, v in before.items() if k.startswith("role."))
    assert not torch.equal(after["ball.1.weight"], before["ball.1.weight"]) and all(p.requires_grad for p in net.parameters())


def test_full_training_can_be_stopped_at_any_point(small):
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 6
    assert full(small["project"], small["caches"], small["models"], small["out"], cancelled=stop,
                steps=(2, 2, 3)) == {"old": {}, "new": {}}
    assert not small["out"].exists()


@pytest.fixture
def hollow(small, monkeypatch):
    """The small project with the slow steps of full() left out. learned = what each of them was given."""
    learned = dict(finder=[], finder_test=[], encoder=[])

    def analyse(path, models, cache, **_):
        np.savez(cache, features=np.zeros((150, 8), np.float16), ball=np.zeros((150, 4), np.float32),
                 version=json.loads((models / "meta.json").read_text())["version"])

    def balls_right(net, marked):
        learned["finder_test"] = [xy for _, xy in marked]
        return 1
    monkeypatch.setattr(adapt, "analyse", analyse)
    monkeypatch.setattr(adapt, "_balls_right", balls_right)
    monkeypatch.setattr(adapt, "fit_locator",
                        lambda net, marked, *_, **k: learned["finder"].extend(xy for _, xy in marked))
    monkeypatch.setattr(adapt, "fit_encoder", lambda e, t, sequences, *_, **k: learned["encoder"].extend(sequences))
    return dict(small, learned=learned)


def run(d, out=None):
    return full(d["project"], d["caches"], d["models"], out or d["out"], steps=(1, 1, 1))


def second_match(d, labels):
    """The same video and vectors once more under another name."""
    path = d["out"].with_name("m2.mp4")
    shutil.copy(d["project"].videos()[0]["path"], path)
    v = d["project"].add_video(path)
    d["caches"][v] = d["caches"][d["video"]]
    for i in range(labels):
        d["project"].save_label(None, v, new_event("pass", .4 + i * .5, team="A", success=True))
    return path


def test_the_folder_for_trained_versions_need_not_exist(hollow):
    out = hollow["out"].with_name("data") / "models" / "first"
    run(hollow, out)
    assert (out / "meta.json").is_file()


def test_ball_marks_from_the_kept_out_part_only_test_the_finder(hollow):
    for i in range(30):                                 # from image 114 on, 9.12 s, the video is kept out
        hollow["project"].mark_ball(hollow["video"], i * .36, i, 180)
    run(hollow)
    assert sorted(x for x, _ in hollow["learned"]["finder"]) == list(range(26))
    assert sorted(x for x, _ in hollow["learned"]["finder_test"]) == list(range(26, 30))
    assert json.loads((hollow["out"] / "meta.json").read_text())["learned"] == {str(hollow["video"]): 114}


def test_a_match_with_only_ball_marks_counts_as_learned_up_to_the_last_one(hollow):
    second_match(hollow, 0)
    v = max(hollow["caches"])
    for i in range(25):
        hollow["project"].mark_ball(v, i * .36, i, 180)
    run(hollow)
    assert json.loads((hollow["out"] / "meta.json").read_text())["learned"][str(v)] == 109


def test_too_few_ball_marks_to_learn_from_leave_the_finder_alone(hollow):
    for i in range(30):
        hollow["project"].mark_ball(hollow["video"], 9 + i * .09, i, 180)
    run(hollow)
    assert not hollow["learned"]["finder"]


def test_ball_marks_that_were_all_learnable_still_leave_some_for_a_test(hollow):
    for i in range(25):
        hollow["project"].mark_ball(hollow["video"], i * .3, i, 180)
    run(hollow)
    learned, test = ({x for x, _ in hollow["learned"][k]} for k in ("finder", "finder_test"))
    assert (len(learned), len(test)) == (20, 5) and not learned & test


def test_one_ball_mark_in_the_kept_out_part_is_not_the_only_test(hollow):
    for i in range(27):                                 # only the last one is after image 114
        hollow["project"].mark_ball(hollow["video"], i * .36, i, 180)
    run(hollow)
    learned, test = ({x for x, _ in hollow["learned"][k]} for k in ("finder", "finder_test"))
    assert 26 in test and len(test) >= 5 and len(learned | test) == 27 and not learned & test


def test_old_and_new_are_compared_on_the_same_moments(hollow, monkeypatch):
    d = hollow
    with np.load(d["caches"][d["video"]]) as z:         # the old analysis was stopped at 10.4 s, before the last labels
        np.savez(d["out"].with_name("short.npz"), version="1", features=z["features"][:130], ball=z["ball"][:130])
    d["caches"][d["video"]] = d["out"].with_name("short.npz")

    def keep_labelling(*_, **k):
        for i in range(4):
            d["project"].save_label(None, d["video"], new_event("shot", 9.5 + i * .2, team="A"))
    monkeypatch.setattr(adapt, "fit_encoder", keep_labelling)
    monkeypatch.setattr(adapt, "scores", lambda net, videos, start, meta: {"pass": dict(
        matched=0, predicted=len(videos[d["video"]]["x"]), truth=len(videos[d["video"]]["events"]))})
    r = run(d)
    assert r["old"] == r["new"] == {"pass": dict(matched=0, predicted=130, truth=20)}


def test_the_limit_on_kept_pictures_holds_for_all_matches_together(hollow, monkeypatch):
    second_match(hollow, 3)
    monkeypatch.setattr(adapt, "MAX_IMAGES", 100)
    run(hollow)
    few, many = sorted(len(s["crops"]) for s in hollow["learned"]["encoder"])
    assert few < 50 < many and few + many == 100        # what a small match does not need goes to the others


def test_kept_pictures_come_from_the_whole_match(small, monkeypatch):
    monkeypatch.setattr(adapt, "crops", lambda image, ball: 0)
    kept = sorted(adapt._views(small["project"].videos()[0]["path"], np.zeros((150, 4)), np.ones(150, bool), 75))
    assert len(kept) == 75 and kept[-1] > 110
    assert (np.diff(kept) > 1).sum() < 4                # in long pieces, because the encoder learns from spans


def test_a_match_whose_video_is_gone_does_not_stop_the_others(hollow):
    second_match(hollow, 0).unlink()
    assert not run(hollow)["note"]                      # nothing of the user's is in it
    second_match(hollow, 5).unlink()
    r = run(hollow, hollow["out"].with_name("newer"))
    assert "m2.mp4" in r["note"] and r["new"]["pass"]["truth"] > 0


def test_a_missing_video_is_named_when_too_few_labels_are_left(hollow):
    second_match(hollow, 5)
    os.remove(hollow["project"].videos()[0]["path"])
    with pytest.raises(ValueError, match="20.*5.*m.mp4"):
        run(hollow)


def test_a_finder_of_larger_pictures_learns_from_the_same_marks():
    """Marks are places in the usual picture; the pictures come in the size that the finder reads."""
    torch.manual_seed(0)
    net, places = Locator(frame=(960, 540)), [(100, 80), (520, 60), (300, 180), (90, 300), (560, 290)]
    marked = [(cv2.resize(picture(*p), (960, 540), interpolation=cv2.INTER_LINEAR), p) for p in places]
    assert adapt._balls_right(net, marked) < 0.5
    fit_locator(net, marked, steps=20, lr=5e-3, seed=0)
    assert adapt._balls_right(net, marked) > 0.7
