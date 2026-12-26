import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from onball import runtime


@pytest.fixture
def model(tmp_path):
    """y = 2x + 1 and z = -x, in a folder with a non-English name."""
    def info(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, ["n", 3])

    numbers = [helper.make_tensor(name, TensorProto.FLOAT, [], [value]) for name, value in (("two", 2), ("one", 1))]
    nodes = [helper.make_node("Mul", ["x", "two"], ["m"]), helper.make_node("Add", ["m", "one"], ["y"]),
             helper.make_node("Neg", ["x"], ["z"])]
    graph = helper.make_graph(nodes, "g", [info("x")], [info("y"), info("z")], numbers)
    path = tmp_path / "نماذج 1" / "small.onnx"
    path.parent.mkdir()
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), str(path))
    return path


X = np.array([[1, 2, 3], [4, 5, 6]], np.float32)


class FakeNet:
    def __init__(self, device, outputs, seconds=0.0):
        self.device, self.outputs, self.seconds = device, outputs, seconds

    def __call__(self, inputs):
        runtime.time.sleep(self.seconds)
        return self.outputs


@pytest.fixture
def machine(monkeypatch):
    """Pretend that this computer has other devices: name -> net, or the error met while loading it."""
    real = runtime.load

    def pretend(devices):
        def load(path, device="auto", threads=None):
            found = devices.get(device)
            if isinstance(found, Exception):
                raise found
            return found or real(path, device, threads)
        monkeypatch.setattr(runtime, "available", lambda: list(dict.fromkeys([*devices, "cpu"])))
        monkeypatch.setattr(runtime, "load", load)
    return pretend


def test_cpu_is_always_there_and_last():
    assert runtime.available()[-1] == "cpu"
    assert set(runtime.available()) <= {"cuda", "directml", "cpu"}


@pytest.mark.parametrize("threads", [None, 1])
def test_cpu_gives_the_right_numbers(model, threads):
    net = runtime.load(model, "cpu", threads=threads)
    assert net.device == "cpu"
    for given in (X, {"x": X}):
        y, z = net(given)
        assert np.allclose(y, 2 * X + 1) and np.allclose(z, -X)


def test_the_fastest_device_that_agrees_is_chosen(model, machine):
    machine({"cuda": FakeNet("cuda", [2 * X + 1.5, -X]), "directml": FakeNet("directml", [2 * X + 1.001, -X], 0.002),
             "cpu": FakeNet("cpu", [2 * X + 1, -X], 0.03)})
    cuda, directml, cpu = runtime.check(model, X)
    assert directml["agrees"] and directml["error"] is None and 2 <= directml["ms"] < cpu["ms"]
    assert not cuda["agrees"] and "differ" in cuda["error"]
    assert runtime.best(model, X) == "directml"


@pytest.mark.parametrize("broken", [RuntimeError("driver too old"), FakeNet("directml", [2 * X + np.nan, -X]),
                                    FakeNet("directml", [2 * X[:1] + 1, -X]), FakeNet("directml", [2 * X + 1])])
def test_a_device_that_fails_is_reported_and_not_chosen(model, machine, broken):
    machine({"directml": broken})
    failed, cpu = runtime.check(model, X)
    assert failed["device"] == "directml" and not failed["agrees"] and failed["error"]
    assert cpu == {"device": "cpu", "ms": cpu["ms"], "agrees": True, "error": None}
    assert runtime.best(model, X) == "cpu"


def test_error_text_of_a_failed_device_is_kept(model, machine):
    machine({"cuda": RuntimeError("driver too old")})
    first = runtime.check(model, X)[0]
    assert first["ms"] is None and "driver too old" in first["error"]


def test_slow_device_is_not_chosen(model, machine):
    machine({"directml": FakeNet("directml", [2 * X + 1, -X], 0.05)})
    assert runtime.best(model, X) == "cpu"


def test_model_that_runs_nowhere_is_an_error(model):
    with pytest.raises(RuntimeError, match="small.onnx"):
        runtime.best(model, {"wrong name": X})


@pytest.mark.parametrize("device,package", [("cuda", "onnxruntime-gpu"), ("directml", "onnxruntime-directml")])
def test_missing_device_names_the_package_to_install(model, monkeypatch, device, package):
    monkeypatch.setattr(runtime, "available", lambda: ["cpu"])
    with pytest.raises(RuntimeError, match=package):
        runtime.load(model, device)


def test_unknown_device_is_refused(model):
    with pytest.raises(ValueError, match="tpu"):
        runtime.load(model, "tpu")


class FakeSession:
    """Stands in for a session of ONNX Runtime; works lists the providers that start."""
    works, calls = (), []

    def __init__(self, path, options, providers):
        self.options, self.providers = options, [p for p in providers if p in self.works]
        FakeSession.calls.append(self)

    def get_providers(self):
        return self.providers

    def get_inputs(self):
        return [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3])]

    def disable_fallback(self):
        pass


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(runtime.ort, "InferenceSession", FakeSession)
    monkeypatch.setattr(runtime.ort, "preload_dlls", lambda: None, raising=False)
    monkeypatch.setattr(runtime, "available", lambda: ["cuda", "directml", "cpu"])
    monkeypatch.setattr(FakeSession, "calls", [])
    return FakeSession


def test_a_silent_step_down_to_cpu_is_noticed(session, monkeypatch, model):
    monkeypatch.setattr(session, "works", ("CPUExecutionProvider",))
    with pytest.raises(RuntimeError, match="cuda"):
        runtime.load(model, "cuda")
    assert runtime.load(model).device == "cpu"


def test_what_the_library_prints_does_not_reach_our_output(session, monkeypatch, model, capsys):
    def noisy(*args, **kwargs):
        print("*** EP Error ***")
        return FakeSession(*args, **kwargs)
    monkeypatch.setattr(session, "works", ("CPUExecutionProvider",))
    monkeypatch.setattr(runtime.ort, "InferenceSession", noisy)
    runtime.load(model, "cpu")
    assert capsys.readouterr().out == ""


def test_directml_gets_the_settings_it_needs(session, monkeypatch, model):
    monkeypatch.setattr(session, "works", ("DmlExecutionProvider", "CPUExecutionProvider"))
    assert runtime.load(model, threads=2).device == "directml"
    options = session.calls[-1].options
    assert options.enable_mem_pattern is False and options.intra_op_num_threads == 2
    assert options.execution_mode == runtime.ort.ExecutionMode.ORT_SEQUENTIAL


def test_broken_model_file_is_an_error_on_any_device(tmp_path):
    path = tmp_path / "bad.onnx"
    path.write_bytes(b"nothing")
    with pytest.raises(RuntimeError, match="bad.onnx"):
        runtime.load(path)


def test_the_size_of_the_pictures_is_read_from_the_file(tmp_path, model):
    shape = lambda n, s: helper.make_tensor_value_info(n, TensorProto.FLOAT, s)
    graph = helper.make_graph([helper.make_node("Neg", ["image"], ["z"])], "g", [shape("image", ["n", 3, 540, 960])], [shape("z", ["n", 3, 540, 960])])
    path = tmp_path / "f.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), str(path))
    assert runtime.picture_size(path) == runtime.load(path, "cpu").picture == (960, 540)
