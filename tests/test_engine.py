import json
import shutil
import subprocess
import sys
import weakref
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper, save
from onnx import load as onnx_load

from onball import engine
from onball.closer import LOOK_EVERY
from onball.engine import analyse, holder, sequence
from onball.pitch import Camera
from onball.people import people
from onball.pitch import EVERY, POINTS
from onball.schema import ACTIONS, FPS, RESTARTS
from onball.who import near_ball

GRASS, RED, BLUE, WHITE = (60, 120, 50), (200, 30, 40), (30, 60, 200), (255, 255, 255)
SECONDS = 16
PASSES, SHOTS = (3.2, 6.4, 10.24, 13.6), (8.0,)        # 10.24 s is image 128, the first of the second window


def save_net(path, inputs, outputs, nodes, **constants):
    def info(shapes):
        return [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in shapes.items()]
    weights = [numpy_helper.from_array(np.asarray(v), k) for k, v in constants.items()]
    graph = helper.make_graph(nodes, "net", info(inputs), info(outputs), weights)
    save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(path))


def f32(x):
    return np.asarray(x, np.float32)


def make_models(folder):
    """Nets that see a white ball and red or blue players of 24x40, and read actions from a lamp in the corner."""
    folder.mkdir()
    n = helper.make_node
    save_net(folder / "locator.onnx", {"image": ["n", 3, 360, 640]},
             {"ball": ["n", 1, 90, 160], "player": ["n", 1, 45, 80], "box": ["n", 4, 45, 80]},
             [n("AveragePool", ["image"], ["small"], kernel_shape=[4, 4], strides=[4, 4]),
              n("ReduceMin", ["small"], ["low"], axes=[1]),
              n("Sub", ["low", "most"], ["over"]), n("Mul", ["over", "four"], ["up"]),
              n("Clip", ["up", "zero", "one"], ["ball"]),
              n("Conv", ["small", "kit"], ["colour"]), n("Clip", ["colour", "zero", "one"], ["on"]),
              n("AveragePool", ["on"], ["cells"], kernel_shape=[2, 2], strides=[2, 2]),
              n("AveragePool", ["cells"], ["player"], kernel_shape=[5, 3], pads=[2, 1, 2, 1], count_include_pad=1),
              n("Conv", ["player", "none", "size"], ["box"])],
             most=f32(0.7), four=f32(4), zero=f32(0), one=f32(1), kit=f32([3, -6, 3]).reshape(1, 3, 1, 1),
             none=np.zeros((4, 1, 1, 1), np.float32), size=f32([0.5, 0.5, 24, 40]))
    save_net(folder / "encoder.onnx", {"crop": ["n", 3, 128, 128], "overview": ["n", 3, 112, 200]},
             {"feature": ["n", 6]},
             [n("Slice", ["overview", "lamp0", "lamp1", "axes"], ["lamp"]),
              n("ReduceMean", ["lamp"], ["a"], axes=[2, 3], keepdims=0),
              n("Slice", ["crop", "mid0", "mid1", "axes"], ["mid"]),
              n("ReduceMean", ["mid"], ["b"], axes=[2, 3], keepdims=0), n("Concat", ["a", "b"], ["feature"], axis=1)],
             lamp0=np.int64([2, 2]), lamp1=np.int64([8, 8]), axes=np.int64([2, 3]), mid0=np.int64([63, 63]),
             mid1=np.int64([65, 65]))
    # Rows: 6 features, ball x, y, confidence, valid.
    # Columns: 9 actions, offset, 3 lengths, success, target, 7 restarts.
    weight, bias = np.zeros((10, 22), np.float32), np.zeros(22, np.float32)
    weight[0, 1 + ACTIONS.index("pass")] = weight[1, 1 + ACTIONS.index("shot")] = 20
    bias[0], bias[9], bias[11], bias[14], bias[15 + 4] = 13, 4, 3, 3, 5
    weight[9, 1:] = 100                      # answers only make sense on real images
    bias[1:] -= 100
    save_net(folder / "temporal.onnx", {"sequence": ["n", 256, 10]},
             {"action": ["n", 256, 9], "offset": ["n", 256], "length": ["n", 256, 3], "success": ["n", 256],
              "on_target": ["n", 256], "restart": ["n", 256, 7]},
             [n("MatMul", ["sequence", "weight"], ["x"]), n("Add", ["x", "bias"], ["y"]),
              n("Split", ["y", "sizes"], ["action", "off", "length", "suc", "tar", "restart"], axis=2),
              n("Squeeze", ["off", "last"], ["offset100"]), n("Mul", ["offset100", "centi"], ["offset"]),
              n("Squeeze", ["suc", "last"], ["success"]), n("Squeeze", ["tar", "last"], ["on_target"])],
             weight=weight, bias=bias, sizes=np.int64([9, 1, 3, 1, 1, 7]), last=np.int64([2]), centi=f32(0.01))
    (folder / "meta.json").write_text(json.dumps({
        "version": "stub", "feature_dim": 6, "thresholds": dict.fromkeys(ACTIONS, 0.5), "unsure": 0.6,
        "temperature": dict(action=1, length=1, success=1, on_target=1, restart=1)}))
    return folder


def draw(k):
    """Red has the ball until 7 s, then blue, then nobody. The lamp lights up at each action."""
    image = np.full((360, 640, 3), GRASS, np.uint8)
    sway = 8 * (k // 25 % 2)
    for x, y, colour in ((156 + sway, 164, RED), (476 - sway, 204, BLUE), (236, 76, RED), (396, 76, BLUE)):
        image[y - 20:y + 20, x - 12:x + 12] = colour
    t = k / FPS
    x, y = (156 + sway, 188) if t < 7 else (476 - sway, 228) if t < 12 else (320, 290)
    image[y - 4:y + 4, x - 4:x + 4] = WHITE
    for channel, times in ((0, PASSES), (1, SHOTS)):
        near = min(abs(k - s * FPS) for s in times)
        image[:40, :40, channel] = 255 * max(0, 1 - 0.3 * near)
    image[:40, :40, 2] = 0
    return image


@pytest.fixture(autouse=True)
def only_models_of_the_test(monkeypatch, tmp_path):
    """Without this the closer look of the app would join the small networks that are made here."""
    monkeypatch.setattr(engine, "APP_MODELS", tmp_path / "none")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    folder = tmp_path_factory.mktemp("مباراة 1")
    path = folder / "clip.mp4"
    with av.open(str(path), "w", options={"movflags": "frag_keyframe+empty_moov"}) as out:
        stream = out.add_stream("libx264", rate=Fraction(FPS), options={"crf": "12", "preset": "ultrafast", "g": "25"})
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt, coder.thread_count = 640, 360, "yuv420p", 2
        for k in range(round(SECONDS * FPS)):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(draw(k), format="rgb24")))
        out.mux(stream.encode())
    return path, make_models(folder / "models")


def test_events_at_known_times_with_team_player_and_answers(setup, tmp_path):
    path, models = setup
    steps, cache = [], tmp_path / "clip.npz"
    a = analyse(path, models, device="cpu", on_progress=lambda *p: steps.append(p), cache=cache)
    assert a.error is None and a.device == "cpu" and a.seconds > 0 and abs(a.done_s - SECONDS) < 0.1
    got = [(e["type"], e["time_s"]) for e in a.events]
    assert [g[0] for g in got] == ["pass", "pass", "shot", "pass", "pass"]
    np.testing.assert_allclose([g[1] for g in got], [3.24, 6.44, 8.04, 10.28, 13.64], atol=0.01)
    first, second, shot, later, alone = a.events
    assert {first["team"], shot["team"]} == {"A", "B"} and second["team"] == first["team"]
    assert first["player"] == second["player"] == f"{first['team']}-1"
    assert shot["player"] == later["player"] == f"{shot['team']}-2"
    assert alone["team"] is alone["player"] is None           # nobody is near the ball
    assert first["length"] == "medium" and first["probs"]["length"] > 0.8 and first["setpiece"] == RESTARTS[3]
    assert first["success"] is None and abs(first["probs"]["success"] - 0.5) < 0.01
    assert first["on_target"] is None and "on_target" not in first["probs"]
    assert shot["on_target"] is True and shot["length"] is shot["success"] is shot["outcome"] is None
    assert "length" not in shot["probs"] and first["source"] == "model" and first["probs"]["type"] > 0.5
    assert abs(first["x"] - 160) < 6 and abs(first["y"] - 188) < 2
    assert steps[-1][0] == pytest.approx(a.done_s) and abs(steps[-1][1] - SECONDS) < 0.1
    with np.load(cache) as z:
        assert z["features"].shape == (SECONDS * FPS, 6) and z["ball"].shape == (SECONDS * FPS, 4)
        assert z["features"][:, 3:].min() > 0.9                # every crop had the white ball in its centre
        assert z["ball"][:, 3].all() and str(z["version"]) == "stub"


ZOOM = 10 * 50 / 320
SHIFT = 0.05 * ZOOM / 50          # the middle of the picture lies between two pixels
Above = Camera([ZOOM, 0, SHIFT, 0, -ZOOM, SHIFT, 0, 0, 0, 0, 100, 64], 0.9)       # the pitch from right above, ten pixels to a metre


@pytest.fixture
def with_pitch(setup, monkeypatch):
    """The finder also answers for the pitch, which is known from 5 s on. Returns the cuts that were passed on."""
    real, cuts = engine.load, []

    def load(file, device):
        net = real(file, device)
        if file.stem != "locator":
            return net
        more = lambda x: [*net(x), np.zeros(((len(x["image"]) + EVERY - 1) // EVERY, POINTS, 45, 80), np.float32)]
        return type("Net", (), {"device": net.device, "picture": net.picture, "__call__": lambda self, x: more(x)})()

    class Path:
        """Answers three images late, as the real one may."""

        def __init__(self, ground):
            self.said = 0

        def add(self, heats, images, new):
            assert len(heats) == -(-len(images) // EVERY) and images[0].shape == (360, 640, 3)
            cuts.extend(new)
            return self._until(max(len(cuts) - 3, 0))

        def finish(self):
            return self._until(len(cuts))

        def _until(self, end):
            out = [Above if t > 5 * FPS else None for t in range(self.said, end)]
            self.said = end
            return out
    monkeypatch.setattr(engine, "load", load)
    monkeypatch.setattr(engine, "PitchPath", Path)
    return cuts


def test_with_a_pitch_every_event_has_its_place(setup, with_pitch, tmp_path):
    path, models = setup
    a = analyse(path, models, device="cpu", cache=tmp_path / "c.npz")
    assert len(with_pitch) == SECONDS * FPS and not any(with_pitch) and a.pitch == (100.0, 64.0)
    early, second, shot, later, alone = a.events
    assert early["x_m"] is early["y_m"] is None and early["x"] is not None        # the pitch was not known yet
    # the ball is at the feet of the red player, whose box ends at y = 184
    assert (second["x_m"], second["y_m"]) == pytest.approx((-16, -0.4), abs=0.6)
    assert (shot["x_m"], shot["y_m"]) == pytest.approx((15.6, -4.4), abs=0.9)
    assert (alone["x_m"], alone["y_m"]) == pytest.approx((0, -11), abs=0.4)       # nobody is near: the ball itself
    with np.load(tmp_path / "c.npz") as z:
        assert z["features"].shape == (SECONDS * FPS, 6) and z["features"][:, 3:].min() > 0.9


def test_players_keep_their_numbers_where_no_pitch_is_found(setup, with_pitch, monkeypatch):
    """The finder looks for one, but the film shows none: then nobody has a name, and the first numbers are all there is."""
    class Nowhere:
        def __init__(self, *_):
            self.path = []

        def add(self, heats, images, new):
            self.path += [None] * len(images)
            return []

        def finish(self):
            return self.path
    monkeypatch.setattr(engine, "PitchPath", Nowhere)
    path, models = setup
    a = analyse(path, models, device="cpu")
    assert a.squad.men == {} and [e["player"] for e in a.events] == ["A-1", "A-1", "B-2", "B-2", None]


def test_what_the_teams_ran_is_measured_where_the_pitch_is_known(setup, with_pitch, monkeypatch):
    path, models = setup
    asked = []

    def running(images, cameras, said):
        asked.append((images, cameras, said))
        return {"A": {"metres": 7.0}}
    monkeypatch.setattr(engine, "running", running)
    assert analyse(path, models, device="cpu").running == {"A": {"metres": 7.0}}
    (images, cameras, said), = asked
    assert len(images) == len(cameras) == len(said) == SECONDS * FPS
    assert cameras[0] is None and cameras[-1] is Above
    assert all(len(ids) == len(roles) == len(teams) for (ids, *_), (roles, teams, _) in zip(images, said))


def test_everybody_is_kept_as_people_named_them(setup, with_pitch, monkeypatch):
    path, models = setup
    asked, name = [], engine.people

    def people(images, cameras):
        said = name(images, cameras)
        for roles, _, _ in said[::7]:
            roles[:1] = "nobody"
        asked.append((images, cameras, said))
        return said
    monkeypatch.setattr(engine, "people", people)
    a = analyse(path, models, device="cpu")
    (images, cameras, said), = asked
    assert len(a.shown) == len(said) == SECONDS * FPS
    for i, ((_, boxes, *_), camera, (roles, teams, _)) in enumerate(zip(images, cameras, said)):
        seen, real = a.shown.at(i), roles != "nobody"
        assert seen.roles == [r or "player" for r in roles[real]] and seen.teams == teams[real].tolist()
        np.testing.assert_allclose(seen.boxes, boxes[real, :4], atol=1 / 32)
        assert seen.pitch == (camera is not None) == bool(np.isfinite(seen.places).any())
    assert len(a.shown.at(0).roles) == 3 and len(a.shown.at(1).roles) == 4
    shot = next(e for e in a.events if e["type"] == "shot")          # the letters of the events are the numbers here
    seen = a.shown.at(round(shot["time_s"] * FPS))
    at_ball = holder((shot["x"], shot["y"]), seen.boxes)
    assert "AB"[seen.teams[at_ball]] == shot["team"]
    assert seen.places[at_ball] == pytest.approx((shot["x_m"], shot["y_m"]), abs=0.4)


def test_the_players_of_the_actions_are_those_of_the_table(setup, with_pitch):
    path, models = setup
    a = analyse(path, models, device="cpu")
    labels = {(row["team"], row["label"]) for row in a.squad.rows()}
    assert len(labels) == 4
    for e in a.events[:4]:
        image = round(e["time_s"] * FPS)
        seen = a.shown.at(image)
        at = holder((e["x"], e["y"]), seen.boxes)
        assert a.squad.labels(image, seen.names)[at] == e["player"] and (e["team"], e["player"]) in labels
    assert a.events[4]["player"] is None                             # nobody is near


def test_a_player_without_a_name_or_with_one_of_the_other_team_is_not_told():
    scan = SimpleNamespace(called=[{1: "A-1", 2: "", 3: "B-4"}, {1: "A-2", 2: ""}, {1: "A-2"}], numbers={1: 9})
    assert [engine._player(scan, "A", track, 1) for track in (1, 2, 3, 4)] == ["A-2", None, None, None]
    assert engine._player(SimpleNamespace(called=[], numbers={1: 9}), "A", 1, 1) == "A-9"


def test_a_stopped_run_keeps_whom_it_saw(setup, with_pitch):
    path, models = setup
    done = [0]
    a = analyse(path, models, device="cpu", on_progress=lambda s, _: done.append(s), cancelled=lambda: done[-1] > 7)
    assert len(a.shown) == round(a.done_s * FPS) and len(a.shown.at(len(a.shown) - 1).roles) == 4


@pytest.mark.parametrize("pitch", [False, True])
def test_the_shirt_colours_of_the_teams_are_those_of_their_players(setup, pitch, request):
    path, models = setup
    if pitch:
        request.getfixturevalue("with_pitch")
    a = analyse(path, models, device="cpu")
    first = next(e for e in a.events if e["type"] == "pass")["team"]                   # red, the shot is by blue
    for team, colour in ((first, RED), ("B" if first == "A" else "A", BLUE)):
        want = cv2.cvtColor(np.float32([[colour]]) / 255, cv2.COLOR_RGB2LAB)[0, 0]
        assert np.linalg.norm(want - a.shirts[team]) < 25, team


def test_without_a_pitch_nobody_is_named(setup):
    path, models = setup
    assert analyse(path, models, device="cpu").shown is None


def test_without_a_pitch_nothing_is_said_about_running(setup):
    path, models = setup
    assert analyse(path, models, device="cpu").running == {}


def test_the_ground_is_learned_from_pictures_all_over_the_video(setup, with_pitch, monkeypatch):
    path, models = setup
    learned, given = [], []
    monkeypatch.setattr(engine, "learn", lambda looks: learned.extend(looks) or "ground")
    monkeypatch.setattr(engine, "APART", SECONDS / 9)
    scan = engine._Scan
    monkeypatch.setattr(engine, "_Scan", lambda *a: given.append(a[3]) or scan(*a))
    said = analyse(path, models, device="cpu")
    assert given == ["ground"] and len(learned) == 9 and said.error is None and said.done_s == pytest.approx(SECONDS)
    assert all(heat.shape == (POINTS, 45, 80) and image.shape == (360, 640, 3) for heat, image in learned)
    lamps = [image[2:8, 2:8].mean((0, 1)).round(-1).tolist() for _, image in learned]
    assert len({tuple(x) for x in lamps}) > 1                      # not the same moment nine times
    assert engine.look_around(path, engine.load(models / "locator.onnx", "cpu"), lambda: True) is None


def test_a_finder_without_a_pitch_does_not_look_around(setup, monkeypatch):
    path, models = setup
    monkeypatch.setattr(engine, "learn", None)
    assert analyse(path, models, device="cpu").events


def test_the_parts_tell_each_other_what_they_know(monkeypatch):
    """The ball path gets the cameras, the pitch the cuts, and only a finder that sees the pitch gets the new boxes."""
    whole, cuts, cameras, given = [], [], [Camera(Above.x, 0.0) for _ in range(24)], []

    class Pitch:
        def __init__(self, ground):
            assert ground == "ground"

        def add(self, heats, images, new):
            cuts.extend(new)
            return cameras[len(cuts) - len(new):len(cuts)]

        def finish(self):
            return []

    class Path(engine.BallPath):
        def add(self, found, pitches=None):
            given.extend(pitches)
            return super().add(found)
    maps = [np.zeros((8, 1, 90, 160)), np.zeros((8, 1, 45, 80)), np.zeros((8, 4, 45, 80))]
    real = engine.decode
    monkeypatch.setattr(engine, "decode", lambda *a, whole, second: seen.append((whole, second)) or real(*a, whole=whole, second=second))
    monkeypatch.setattr(engine, "PitchPath", Pitch)
    monkeypatch.setattr(engine, "BallPath", Path)
    rng = np.random.default_rng(0)
    one, two = (np.full((360, 640, 3), c, np.uint8) for c in (GRASS, RED))
    one[100:140, 200:300], two[200:300, 50:90] = WHITE, BLUE
    for heats in ([], [np.zeros((2, POINTS, 45, 80))]):
        seen = whole
        scan = engine._Scan(lambda x: maps + heats, lambda x: [rng.random((len(x["crop"]), 6))], 6, "ground")
        for images in ([one] * 8, [one] * 3 + [two] * 5, [two] * 8):
            scan.add(images)
        scan.finish()
    assert whole == [(False, False)] * 3 + [(True, True)] * 3
    assert [i for i, c in enumerate(cuts) if c] == [11]
    assert given[:24] == [None] * 24 and given[24:] == scan.cameras == cameras


def test_who_is_half_hidden_keeps_his_number_and_other_second_boxes_are_dropped(monkeypatch):
    image = np.full((360, 640, 3), GRASS, np.uint8)
    image[160:200, 200:214], image[160:200, 224:238] = RED, BLUE
    red, blue, again = (200, 160, 214, 200, .9), (224, 160, 238, 200, .8), (204, 160, 218, 200, .6)
    hidden = (*blue[:4], .42)
    kinds = np.eye(4, dtype=np.float32)

    def found(*rows, second=0):
        return dict(ball=np.zeros((0, 3)), players=np.float32(rows), kinds=kinds[:len(rows)],
                    second=np.arange(len(rows)) >= len(rows) - second)
    steps = [found(red, blue)] * 16 + [found(red, hidden, second=1), found(red, again, hidden, second=2)] * 4
    monkeypatch.setattr(engine, "decode", lambda *a, **k: steps)
    monkeypatch.setattr(engine, "PitchPath", lambda ground: SimpleNamespace(add=lambda h, i, c: [None] * len(i), finish=lambda: []))
    maps = [np.zeros((24, 1, 90, 160)), np.zeros((24, 1, 45, 80)), np.zeros((24, 4, 45, 80)), None]
    scan = engine._Scan(lambda x: maps, lambda x: [np.zeros((len(x["crop"]), 6))], 6)
    scan.add([image] * 24)
    scan.finish()
    for t, (ids, boxes, looks, seen) in enumerate(scan.boxes):
        assert ids.tolist() == [0, 1] and len(looks) == 2
        np.testing.assert_allclose(boxes, [red, blue])        # a second box does not say how clearly he is seen
        assert seen.argmax(1).tolist() == [0, 2 if t > 16 and t % 2 else 1]      # what is told of each stays with him


def test_only_a_sure_camera_gives_a_place_and_only_near_the_pitch():
    def place(ball, sure=0.9, valid=1, feet=None):
        camera = SimpleNamespace(sure=sure, size=Above.size, to_metres=Above.to_metres)
        scan = SimpleNamespace(cameras=[camera], ball=np.array([[*ball, 0.9, valid]], float), feet=[feet])
        return engine._place(scan, 0)
    assert place((420, 80)) == dict(x_m=10, y_m=10) and place((420, 80), feet=100) == dict(x_m=10, y_m=8)
    assert place((420, 80), sure=0.35) == place((420, 80), valid=0) == {}
    assert place((320, -160)) == dict(x_m=0, y_m=34) and place((320, -210)) == place((-300, 180)) == {}


def test_without_a_pitch_no_place_is_made_up(setup):
    path, models = setup
    a = analyse(path, models, device="cpu")
    assert a.pitch is None and all(e["x_m"] is e["y_m"] is e["role"] is None for e in a.events)


def test_a_referee_never_acts_and_keepers_are_named(setup, with_pitch, monkeypatch):
    path, models = setup

    def people(images, cameras):
        assert len(images) == len(cameras) == SECONDS * FPS
        out = []
        for ids, boxes, looks in images:
            assert looks.shape == (len(ids), 12)
            left = boxes[:, 0] < 320                 # the red one at the ball is the referee, the blue one a keeper
            low = boxes[:, 3] > 150
            role = np.where(low & left, "referee", np.where(low, "keeper", "player"))
            out.append((role, np.where(left, 0, 1), np.where(left[:, None], (0.9, 0.05), (0.05, 0.9))))
        return out
    monkeypatch.setattr(engine, "people", people)
    first, second, shot, later, _ = analyse(path, models, device="cpu").events
    assert first["player"] is second["player"] is first["role"] is None
    assert shot["team"] == later["team"] == "B" and shot["player"] == "B-1"       # the keeper of a team is its first
    assert shot["role"] == later["role"] == "keeper"


def test_cancel_keeps_what_was_found(setup, tmp_path):
    path, models = setup
    done = [0]
    a = analyse(path, models, device="cpu", on_progress=lambda s, _: done.append(s), cancelled=lambda: done[-1] > 7,
                cache=tmp_path / "c.npz")
    assert [e["type"] for e in a.events] == ["pass", "pass"] and 7 < a.done_s < 8 and a.error is None
    with np.load(tmp_path / "c.npz") as z:
        assert len(z["ball"]) == round(a.done_s * FPS)
    assert analyse(path, models, device="cpu", cancelled=lambda: True).events == []


def test_cancelling_does_not_replace_a_longer_cache(setup, tmp_path):
    path, models = setup
    cache = tmp_path / "c.npz"
    np.savez(cache, features=np.ones((99, 6)), ball=np.ones((99, 4)), version="stub")
    analyse(path, models, device="cpu", cancelled=lambda: True, cache=cache)
    with np.load(cache) as z:
        assert len(z["ball"]) == 99
    analyse(path, models, device="cpu", cancelled=lambda: True, cache=tmp_path / "new.npz")
    assert not (tmp_path / "new.npz").exists()               # nothing was read, so there is nothing to train on
    cache.write_bytes(b"half a file")
    done = [0]
    analyse(path, models, device="cpu", on_progress=lambda s, _: done.append(s), cancelled=lambda: done[-1] > 1,
            cache=cache)
    with np.load(cache) as z:
        assert 0 < len(z["ball"]) < 99


def test_a_video_that_breaks_off_does_not_replace_a_longer_cache(setup, tmp_path, monkeypatch):
    """As when a network drive drops out during a second analysis."""
    path, models = setup
    real, cache = engine.VideoReader.frames, tmp_path / "c.npz"

    def frames(self, size):
        yield from (f for f in real(self, size=size, end_s=2.0))
        self.error = "clip.mp4 can only be read up to 2.0 s of 16.0 s"
    monkeypatch.setattr(engine.VideoReader, "frames", frames)
    for before, after in ((99, 99), (25, 25), (24, 25), (0, 25)):
        np.savez(cache, features=np.ones((before, 6)), ball=np.ones((before, 4)), version="old")
        analyse(path, models, device="cpu", cache=cache)
        with np.load(cache) as z:
            # as far as before is good enough: such a file must get a cache from a new version too
            assert len(z["ball"]) == after and str(z["version"]) == ("old" if before == 99 else "stub")


def test_events_survive_a_cache_that_cannot_be_written(setup, tmp_path):
    path, models = setup
    done = [0]

    def run(cache):
        done[:] = [0]
        return analyse(path, models, device="cpu", on_progress=lambda s, _: done.append(s),
                       cancelled=lambda: done[-1] > 4, cache=cache)
    a = run(tmp_path / "new" / "folder" / "c.npz")
    assert a.events and a.error is None and (tmp_path / "new" / "folder" / "c.npz").exists()
    (tmp_path / "file").write_text("not a folder")
    a = run(tmp_path / "file" / "c.npz")
    assert len(a.events) == 1 and "c.npz" in a.error


def test_cut_short_video_keeps_its_events(setup, tmp_path):
    path, models = setup
    short = tmp_path / "short.mp4"
    data = path.read_bytes()
    short.write_bytes(data[:len(data) // 2])
    a = analyse(short, models, device="cpu")
    assert a.events and a.events[-1]["time_s"] < a.done_s < SECONDS - 2
    assert "short.mp4" in a.error


def test_error_of_the_reader_is_passed_on(setup, monkeypatch):
    path, models = setup
    real = engine.VideoReader.frames

    def frames(self, size):
        for t, image in real(self, size=size):
            if t > 5:
                self.error = "damaged near 5.0 s"
                return
            yield t, image
    monkeypatch.setattr(engine.VideoReader, "frames", frames)
    a = analyse(path, models, device="cpu")
    assert a.error == "damaged near 5.0 s" and len(a.events) == 1 and 5 <= a.done_s < 5.2


def test_each_network_has_its_own_device(setup, monkeypatch):
    """A card can be right for one network and wrong for the next."""
    path, models = setup
    used, real = {}, engine.load

    def load(file, device):
        used[file.stem] = device
        net = real(file, "cpu")
        net.device = device
        return net
    monkeypatch.setattr(engine, "load", load)
    monkeypatch.setattr(engine, "available", lambda: ["directml", "cpu"])
    monkeypatch.setattr(engine, "best", lambda file, sample: "cpu" if file.stem == "temporal" else "directml")

    def run(device):
        used.clear()
        a = analyse(path, models, device=device, cancelled=lambda: True)
        assert a.devices == used and a.device == used["locator"]
        return a.devices
    mixed = run("auto")
    assert mixed == {"locator": "directml", "encoder": "directml", "temporal": "cpu"}
    monkeypatch.setattr(engine, "best", None)                # what was found out once is not tried again
    assert run(mixed) == mixed
    assert run("directml") == dict.fromkeys(mixed, "directml")


def test_images_are_not_kept(setup, monkeypatch):
    path, models = setup
    real, alive, most = engine.VideoReader.frames, set(), [0]

    def frames(self, size):
        for t, image in real(self, size=size):
            image = image.copy()
            alive.add(id(image))
            weakref.finalize(image, alive.discard, id(image))
            most[0] = max(most[0], len(alive))
            yield t, image
    monkeypatch.setattr(engine.VideoReader, "frames", frames)
    done = [0]
    analyse(path, models, device="cpu", on_progress=lambda s, _: done.append(s), cancelled=lambda: done[-1] > 5)
    assert most[0] <= 40


def test_holder_is_the_nearest_feet_within_reach():
    boxes = np.array([[100, 100, 120, 160, 1], [130, 90, 150, 150, 1]], float)
    assert holder((112, 158), boxes) == 0
    assert holder((128, 148), boxes) == 1
    assert holder((300, 150), boxes) is None
    assert holder((112, 158), np.zeros((0, 5))) is None


def at_ball(who):
    """A scan in which the letters say who has the ball in each image: a b (team A), x y (team B), - nobody."""
    lab = {"a": (50, 60, 40), "b": (50, 60, 40), "x": (90, 0, 0), "y": (90, 0, 0)}
    near = [near_ball((5, 19), [(0, 0, 10, 20)] if c in lab else [], ["abxy".find(c)], [lab.get(c)]) for c in who]
    return SimpleNamespace(seen=len(who), holder=["abxy".find(c) for c in who], near=near,
                           shirts=np.array([lab[c] for c in who if c in lab], float), cameras=[None] * len(who),
                           keepers=[()] * len(who),
                           called=[],
                           numbers={i: k + 1 for k, i in enumerate(dict.fromkeys("abxy".find(c) for c in who if c in lab))})


def test_a_version_without_learned_rules_still_names_who_acts():
    scan = at_ball("a" * 30 + "x" * 30)
    scan.ball = np.ones((60, 4))
    answers = {"action": np.zeros((60, 9)), "offset": np.zeros(60)}
    answers["action"][[10, 50], 1 + ACTIONS.index("save")] = 0.9
    first, second = engine._events(answers, scan, {"thresholds": {"save": 0.5}, "unsure": 0.6})
    assert {first["team"], second["team"]} == {"A", "B"} and first["probs"]["team"] > 0.9
    assert [first["player"][1:], second["player"][1:]] == ["-1", "-2"]


def test_names_do_not_depend_on_which_actions_are_found():
    """Confirmed events keep their names when a retrained model runs, so a name must go on meaning the same player."""
    scan = at_ball("a" * 20 + "b" * 20 + "x" * 20)
    scan.ball = np.ones((60, 4))
    answers = {"action": np.zeros((60, 9)), "offset": np.zeros(60)}
    answers["action"][[10, 30, 50], 1 + ACTIONS.index("clearance")] = 0.9, 0.8, 0.9
    answers["length"] = np.full((60, 3), 1 / 3)

    def names(threshold):
        events = engine._events(answers, scan, {"thresholds": {"clearance": threshold}, "unsure": 0.6})
        return {e["time_s"]: (e["team"], e["player"]) for e in events}
    everything, fewer = names(0.5), names(0.85)
    assert len(everything) == 3 and len(set(everything.values())) == 3 and len(fewer) == 2
    assert fewer.items() <= everything.items()
    answers["action"][10] = 0                                # the first player's only action is no longer found
    assert names(0.5).items() <= everything.items()


def test_names_do_not_depend_on_how_far_the_analysis_went(monkeypatch):
    """Who is taken for the referee may change when more of the match is known. The others must keep their numbers."""
    def numbers(first_role):
        monkeypatch.setattr(engine, "people", lambda boxes, cameras: [
            (np.array([first_role, "player"]), np.array([-1, 0]), np.array([[0, 0], [1, 0]]))] * len(boxes))
        scan = SimpleNamespace(pitch=True, seen=5, cameras=[None] * 5, ball=np.tile([100, 158, 1, 1], (5, 1)), holder=[],
                               near=[], feet=[], keepers=[], shirts=None, numbers={},
                               boxes=[(np.array([7, 9]), np.array([[90, 100, 110, 160, 1], [115, 100, 135, 160, 1.0]]),
                                       np.zeros((2, 3)))] * 5)
        engine._Scan._meet(scan)
        return scan.numbers
    assert numbers("referee")[9] == numbers("player")[9]


def test_sequence_puts_the_ball_last():
    x = sequence(np.ones((2, 6), np.float16), np.array([[320, 180, 0.5, 1], [640, 0, 0, 0]]))
    assert x.dtype == np.float32
    np.testing.assert_allclose(x[:, 6:], [[0.5, 0.5, 0.5, 1], [1, 0, 0, 0]])


def test_engine_does_not_need_torch():
    code = "import sys, onball.engine; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=engine.__file__.rsplit("onball", 1)[0]).returncode == 0


def test_the_roles_that_the_finder_sees_reach_those_who_name_the_people(setup, with_pitch, monkeypatch):
    path, models = setup
    load, given, real = engine.load, [], engine.people

    def with_roles(file, device):
        net = load(file, device)
        if file.stem != "locator":
            return net
        more = lambda x: [*net(x), np.full((len(x["image"]), 4, 45, 80), 0.25, np.float32)]
        return type("Net", (), {"device": net.device, "picture": net.picture, "__call__": lambda self, x: more(x)})()

    monkeypatch.setattr(engine, "load", with_roles)
    monkeypatch.setattr(engine, "people", lambda images, *a: given.extend(images) or real(images, *a))
    assert analyse(path, models, device="cpu").events
    assert len(given) == SECONDS * FPS and all(kinds.shape == (len(ids), 4) for ids, _, _, kinds in given)


def asks_for_more(models, folder):
    """The same models, but the finder wants pictures of 960 x 540 and answers with maps for these."""
    shutil.copytree(models, folder)
    net = onnx_load(str(models / "locator.onnx"))
    for info, shape in ((net.graph.input[0], (3, 540, 960)), *zip(net.graph.output, ((1, 135, 240), (1, 67, 120), (4, 67, 120)))):
        for dim, size in zip(info.type.tensor_type.shape.dim[1:], shape):
            dim.dim_value = size
    for value in net.graph.initializer:                 # people are half as large again in its pictures
        if value.name == "size":
            value.CopyFrom(numpy_helper.from_array(f32([0.5, 0.5, 36, 60]), "size"))
    pool = next(n for n in net.graph.node if n.output[0] == "player")
    for a in pool.attribute:
        if a.name in ("kernel_shape", "pads"):
            a.ints[:] = [7, 5] if a.name == "kernel_shape" else [3, 2, 3, 2]
    save(net, str(folder / "locator.onnx"))
    return folder


def test_a_finder_may_ask_for_larger_pictures(setup, tmp_path, monkeypatch):
    """It gets them, and everybody after it sees the usual ones: the same events in the same places."""
    path, models = setup
    usual, asked, real = analyse(path, models, device="cpu"), [], engine.VideoReader.frames

    def frames(self, *args, **more):
        for time_s, image in real(self, *args, **more):
            asked.append(image.shape)
            yield time_s, image
    monkeypatch.setattr(engine.VideoReader, "frames", frames)
    large = analyse(path, asks_for_more(models, tmp_path / "models"), device="cpu")
    assert set(asked) == {(540, 960, 3)}
    same = lambda a: [(e["type"], e["time_s"], e["team"], e["player"]) for e in a.events]
    assert same(large) == same(usual)
    np.testing.assert_allclose([(e["x"], e["y"]) for e in large.events], [(e["x"], e["y"]) for e in usual.events], atol=3)


@pytest.fixture
def with_roles(setup, tmp_path):
    """A finder that sees the pitch and roles, in ONNX, and a net for the closer look that takes everybody for a referee."""
    models = tmp_path / "models"
    shutil.copytree(setup[1], models)
    n = helper.make_node
    save_net(models / "closer.onnx", {"person": ["n", 3, 96, 64]}, {"kind": ["n", 4]},
             [n("ReduceMean", ["person"], ["red"], axes=[2, 3], keepdims=0), n("MatMul", ["red", "none"], ["zero"]),
              n("Add", ["zero", "say"], ["kind"])], none=np.zeros((3, 4), np.float32), say=f32([[0, 0, 5, 0]]))
    return setup[0], models


def test_the_engine_takes_a_closer_look_at_everybody_twice_a_second(with_roles, with_pitch, monkeypatch):
    path, models = with_roles
    given, decode, looks = [], engine.decode, []

    def roles(*a, **k):
        return [{**f, "kinds": np.full((len(f["players"]), 4), 0.25, np.float32)} for f in decode(*a, **k)]
    closer = engine.CloserLook.__call__
    monkeypatch.setattr(engine, "decode", roles)
    monkeypatch.setattr(engine.CloserLook, "__call__", lambda self, image, boxes: looks.append(
        (image.shape, [tuple(image[int((b[1] + b[3]) / 2) * image.shape[1] // 640 - 10, int((b[0] + b[2]) / 2) * image.shape[1] // 640])
                       for b in boxes if b[3] > 60])) or closer(self, image, boxes))
    monkeypatch.setattr(engine, "people", lambda images, cameras: given.extend(images) or people(images, cameras))
    assert analyse(path, models, device="cpu").error is None
    assert len(given) == SECONDS * FPS and len(looks) == -(-len(given) // LOOK_EVERY)
    for t, (ids, boxes, _, kinds, more) in enumerate(given):
        assert more.shape == kinds.shape == (len(ids), 4)
        assert np.isnan(more).all() if t % LOOK_EVERY else (len(ids) and more.argmax(1) == 2).all()
    assert all(shape == (360, 640, 3) for shape, _ in looks)
    for colour in (c for _, seen in looks for c in seen):              # the picture and the boxes are of the same moment
        assert min(np.abs(np.subtract(colour, kit, dtype=float)).max() for kit in (RED, BLUE)) < 60, colour


def test_models_from_before_the_closer_look_still_work(setup, with_pitch, monkeypatch):
    given = []
    monkeypatch.setattr(engine, "people", lambda images, cameras: given.extend(images) or people(images, cameras))
    path, models = setup
    assert not (models / "closer.onnx").exists() and analyse(path, models, device="cpu").events
    assert {len(i) for i in given} == {3}


def test_a_folder_without_a_closer_look_gets_that_of_the_app(tmp_path, monkeypatch):
    """Models that somebody trained with an earlier version, and those trained from them."""
    assert engine.closer_file(tmp_path) is None
    app = Path(engine.__file__).resolve().parents[1] / "models"
    monkeypatch.setattr(engine, "APP_MODELS", app)
    assert engine.closer_file(tmp_path) == app / "closer.onnx"
    (tmp_path / "closer.onnx").touch()
    assert engine.closer_file(tmp_path) == tmp_path / "closer.onnx"


def test_the_closer_look_comes_with_the_app():
    """Without it the app would still run, but take more referees for players: nobody would notice."""
    root = Path(engine.__file__).parents[1]
    assert (root / "models" / "closer.onnx").is_file()
    assert '"closer.onnx"' in (root / "packaging" / "onball.spec").read_text(encoding="utf-8")
    net = engine.CloserLook(engine.load(root / "models" / "closer.onnx", "cpu"))
    chances = net(np.full((360, 640, 3), 90, np.uint8), np.array([(100, 100, 116, 140, 0.8)] * 3))
    assert chances.shape == (3, 4) and chances.sum(1) == pytest.approx(1)
