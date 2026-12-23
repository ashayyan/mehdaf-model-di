import json
import subprocess
import sys
import weakref
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper, save

from onball import engine
from onball.engine import analyse, holder, sequence
from onball.schema import ACTIONS, FPS, RESTARTS
from onball.teams import TeamModel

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

    def frames(self):
        yield from (f for f in real(self, end_s=2.0))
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

    def frames(self):
        for t, image in real(self):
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

    def frames(self):
        for t, image in real(self):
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
    lab = {"a": (50, 60, 40), "b": (50, 60, 40), "x": (90, 0, 0), "y": (90, 0, 0), "-": (np.nan,) * 3}
    return SimpleNamespace(seen=len(who), holder=["abxy".find(c) for c in who],
                           holder_colour=[np.array(lab[c], float) for c in who])


def test_who_acts():
    teams, numbers = TeamModel(), {0: 1, 1: 2, 2: 3, 3: 4}
    teams.fit(np.repeat([(50, 60, 40), (90, 0, 0)], 50, 0))
    teams.set_reference("A", [(50, 60, 40)])

    def who(action, scan, contact=6):
        return engine._who(scan, action, contact, teams, numbers)[:2]
    assert who("pass", at_ball("---aaax--xx")) == ("A", "A-1")       # the ball is already with the next player
    assert who("interception", at_ball("aa----xxxxx")) == ("B", "B-3")
    assert who("interception", at_ball("aa----xaaaa")) == (None, None)
    assert who("tackle", at_ball("aaaaaayyyyy")) == ("B", "B-4")
    assert who("tackle", at_ball("-yyyyyyyyyy")) == (None, None)     # won from whom?
    assert who("carry", at_ball("------bbbbb")) == ("A", "A-2")
    assert who("save", at_ball("-----------")) == (None, None)
    assert who("pass", at_ball("aaaaaaaa"), contact=0) == ("A", "A-1")


def test_names_do_not_depend_on_which_actions_are_found():
    """Confirmed events keep their names when a retrained model runs, so a name must go on meaning the same player."""
    scan = at_ball("a" * 20 + "b" * 20 + "x" * 20)
    scan.shirts, scan.ball = np.array(scan.holder_colour), np.ones((60, 4))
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


def test_sequence_puts_the_ball_last():
    x = sequence(np.ones((2, 6), np.float16), np.array([[320, 180, 0.5, 1], [640, 0, 0, 0]]))
    assert x.dtype == np.float32
    np.testing.assert_allclose(x[:, 6:], [[0.5, 0.5, 0.5, 1], [1, 0, 0, 0]])


def test_engine_does_not_need_torch():
    code = "import sys, onball.engine; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=engine.__file__.rsplit("onball", 1)[0]).returncode == 0
