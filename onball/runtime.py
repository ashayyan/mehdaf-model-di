"""Run ONNX models on the graphics card or the processor, whichever is fastest and gives the right numbers."""
import contextlib
import io
import time

import numpy as np
import onnxruntime as ort

# Fastest guess first: device, provider in ONNX Runtime, package that brings it.
_DEVICES = {"cuda": ("CUDAExecutionProvider", "onnxruntime-gpu[cuda,cudnn]"),
            "directml": ("DmlExecutionProvider", "onnxruntime-directml"),
            "cpu": ("CPUExecutionProvider", "onnxruntime")}
TOLERANCE = 1e-2        # largest allowed difference from the CPU result
RUNS = 3


def available():
    """Devices this installation knows, fastest guess first. They may still fail to start: see check()."""
    known = ort.get_available_providers()
    return [device for device, (provider, _) in _DEVICES.items() if provider in known]


class Net:
    """A loaded model. Call it with one array, or with {input name: array}; returns the list of outputs."""

    def __init__(self, session, device):
        self.device = device
        self._session = session
        self._first = session.get_inputs()[0].name

    @property
    def picture(self):
        """(width, height) of the pictures it reads."""
        return tuple(self._session.get_inputs()[0].shape[:1:-1])

    def __call__(self, inputs):
        return self._session.run(None, inputs if isinstance(inputs, dict) else {self._first: inputs})


def picture_size(path):
    """(width, height) of the pictures that a model reads."""
    return load(path, "cpu", threads=1).picture


def load(path, device="auto", threads=None):
    """Load a model on a device. "auto" takes the first that starts. threads limits the CPU work."""
    if device != "auto":
        return _load(path, device, threads)
    problems = []
    for name in available():
        try:
            return _load(path, name, threads)
        except RuntimeError as e:
            problems.append(str(e))
    raise RuntimeError("; ".join(problems))


def _load(path, device, threads):
    if device not in _DEVICES:
        raise ValueError(f"device must be auto, {', '.join(_DEVICES)}, not {device!r}")
    provider, package = _DEVICES[device]
    if device not in available():
        raise RuntimeError(f"{device} is not available here; install the package {package} in place of onnxruntime")
    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
    if device == "directml":                 # both are required by DirectML
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    providers = [provider] if device == "cpu" else [provider, "CPUExecutionProvider"]
    try:
        if device == "cuda" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()               # finds the CUDA files that were installed with pip
        with contextlib.redirect_stdout(io.StringIO()):      # it prints there when a device does not start
            session = ort.InferenceSession(str(path), options, providers=providers)
    except Exception as e:                   # ONNX Runtime has no common error type
        raise RuntimeError(f"cannot load {path} on {device}: {e}") from e
    if provider not in session.get_providers():
        raise RuntimeError(f"{device} did not start; check the graphics driver and the package {package}")
    session.disable_fallback()
    return Net(session, device)


def check(path, sample, threads=None):
    """Time every device on the sample and compare it with the CPU.

    Returns [{"device", "ms", "agrees", "error"}] in the order of available(); ms is None if it did not run.
    """
    rows, outputs = [], {}
    for device in available():
        row = {"device": device, "ms": None, "agrees": False, "error": None}
        rows.append(row)
        try:
            net = load(path, device, threads)
            outputs[device] = net(sample)    # the first run also prepares the device
            row["ms"] = min(_timed(net, sample) for _ in range(RUNS))
        except Exception as e:               # a broken driver can raise anything
            row["error"] = str(e) or type(e).__name__
    for row in rows:
        if row["error"] is None:
            row["error"] = _difference(outputs.get("cpu"), outputs[row["device"]])
            row["agrees"] = row["error"] is None
    return rows


def _timed(net, sample):
    start = time.perf_counter()
    net(sample)
    return (time.perf_counter() - start) * 1000


def _difference(expected, got):
    """None when both results are the same within TOLERANCE, else what is wrong."""
    if expected is None:
        return "nothing to compare with: the CPU run failed"
    if [a.shape for a in expected] != [b.shape for b in got]:
        return "results differ from the CPU in shape"
    if not all(np.allclose(a, b, rtol=0, atol=TOLERANCE) for a, b in zip(expected, got)):
        return f"results differ from the CPU by more than {TOLERANCE}"
    return None


def best(path, sample, threads=None):
    """The fastest device whose results agree with the CPU."""
    rows = check(path, sample, threads)
    good = [row for row in rows if row["agrees"]]
    if not good:
        raise RuntimeError(f"{path} runs on no device: " + "; ".join(f"{r['device']}: {r['error']}" for r in rows))
    return min(good, key=lambda row: row["ms"])["device"]
