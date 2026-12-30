import csv
import json
import os
import signal
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import pytest
from test_engine import draw, make_models

from onball import engine
from onball.__main__ import RESULTS, main
from onball.engine import Analysis
from onball.schema import FPS, new_event

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    return make_models(tmp_path_factory.mktemp("nets") / "models")


@pytest.fixture
def match(tmp_path):
    """A 5 s video with an Arabic name. Red passes at 3.2 s."""
    path = tmp_path / "مباراة 1.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=Fraction(FPS))
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt, coder.bit_rate = 640, 360, "yuv420p", 8_000_000
        for k in range(round(5 * FPS)):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(draw(k), format="rgb24")))
        out.mux(stream.encode())
    return path


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def stub(monkeypatch, analysis, during=lambda cancelled: None):
    def analyse(path, models_dir, device="auto", on_progress=None, cancelled=None, cache=None):
        during(cancelled)
        return analysis
    monkeypatch.setattr(engine, "analyse", analyse)


def found(**k):
    return Analysis(events=[new_event("pass", 1, team="A", player="A-1", source="model")], **k)


def test_analyse_writes_events_and_counts(match, models, tmp_path, capsys):
    out = tmp_path / "نتائج 1" / "first"
    assert main(["analyse", str(match), "--out", str(out), "--models", str(models), "--device", "cpu"]) == 0
    events = json.loads((out / "events.json").read_text(encoding="utf-8"))
    assert [e["type"] for e in events] == ["pass"]
    assert events[0]["time_s"] == pytest.approx(3.2, abs=0.1)
    assert [r["action"] for r in rows(out / "events.csv")] == ["pass"]
    first = rows(out / "counts.csv")[0]
    assert (first["player"], first["counted"], first["total"]) == ("all", "pass", "1")
    printed = capsys.readouterr()
    assert f"Team {events[0]['team'] or 'unknown'}: pass 1" in printed.out and not printed.err


def test_what_the_teams_ran_is_printed_and_written(monkeypatch, match, models, tmp_path, capsys):
    ran = dict(minutes=200.0, metres=22000.0, seen=7.0, top_speed=31.4, fast_runs=12, sprints=3)
    stub(monkeypatch, found(running={"A": ran, "B": dict(ran, minutes=1.0)}))
    assert main(["analyse", str(match), "--out", str(tmp_path / "o"), "--models", str(models)]) == 0
    assert "Team A ran: 9.9 km per player in 90 minutes, 31.4 top km/h held for a second, 12 fast runs seen" in (said := capsys.readouterr().out)
    assert "Team B ran: 31.4 top km/h" in said             # too little for a distance
    assert any(r["counted"] == "running: sprints seen" and r["total"] == "3" for r in rows(tmp_path / "o" / "counts.csv"))


def test_what_the_players_ran_is_written(monkeypatch, match, models, tmp_path):
    row = dict(team="A", label="A-1", keeper=False, minutes=45.0, seen=20.0, metres=5000.0, metres_seen=2500.0, off=400.0,
               top_speed=29.0, fast_runs=7, sprints=2)
    stub(monkeypatch, found(squad=SimpleNamespace(rows=lambda: [row])))
    assert main(["analyse", str(match), "--out", str(tmp_path / "o"), "--models", str(models)]) == 0
    assert any((r["player"], r["counted"], r["total"]) == ("A-1", "running: km", "5.0") for r in rows(tmp_path / "o" / "counts.csv"))


def test_missing_video_exits_2_with_the_path(tmp_path, models, capsys):
    path, out = tmp_path / "no such مباراة.mp4", tmp_path / "out"
    assert main(["analyse", str(path), "--out", str(out), "--models", str(models)]) == 2
    assert str(path) in capsys.readouterr().err and not out.exists()


def test_file_that_is_no_video_exits_2_with_the_path(tmp_path, models, capsys):
    path = tmp_path / "notes.mp4"
    path.write_text("not a video")
    assert main(["analyse", str(path), "--out", str(tmp_path), "--models", str(models)]) == 2
    assert str(path) in capsys.readouterr().err


def test_missing_models_exits_2_with_the_folder(match, tmp_path, capsys):
    folder = tmp_path / "nothing"
    assert main(["analyse", str(match), "--out", str(tmp_path), "--models", str(folder)]) == 2
    assert str(folder) in capsys.readouterr().err


def test_broken_video_keeps_the_events_and_says_how_far_it_got(match, models, tmp_path, monkeypatch, capsys):
    stub(monkeypatch, found(done_s=754.3, error="x.mp4 can only be read up to 754.3 s of 5400.0 s"))
    assert main(["analyse", str(match), "--out", str(tmp_path), "--models", str(models)]) == 0
    printed = capsys.readouterr()
    assert "can only be read up to 754.3 s" in printed.err and "12:34.3" in printed.out
    assert len(rows(tmp_path / "events.csv")) == 1


def test_ctrl_c_keeps_the_events_found_so_far(match, models, tmp_path, monkeypatch, capsys):
    def press(cancelled):
        assert not cancelled()
        signal.raise_signal(signal.SIGINT)
        assert cancelled()
    before = signal.getsignal(signal.SIGINT)
    stub(monkeypatch, found(done_s=60), press)
    assert main(["analyse", str(match), "--out", str(tmp_path), "--models", str(models)]) == 130
    assert "stopped" in capsys.readouterr().err
    assert len(rows(tmp_path / "events.csv")) == 1
    assert signal.getsignal(signal.SIGINT) is before


def test_a_stopped_run_does_not_replace_earlier_results(match, models, tmp_path, monkeypatch, capsys):
    command = ["analyse", str(match), "--out", str(tmp_path), "--models", str(models)]
    stub(monkeypatch, found(done_s=5400))
    assert main(command) == 0
    before = {name: (tmp_path / name).read_bytes() for name in RESULTS}
    stub(monkeypatch, Analysis(done_s=60), lambda cancelled: signal.raise_signal(signal.SIGINT))
    assert main(command) == 130
    assert {name: (tmp_path / name).read_bytes() for name in RESULTS} == before
    assert rows(tmp_path / "stopped-events.csv") == [] and "stopped-events.csv" in capsys.readouterr().err


def test_result_that_cannot_be_written_is_noticed_before_the_work(match, models, tmp_path, monkeypatch, capsys):
    (tmp_path / "events.csv").mkdir()
    stub(monkeypatch, None, lambda cancelled: pytest.fail("analysed for nothing"))
    assert main(["analyse", str(match), "--out", str(tmp_path), "--models", str(models)]) == 2
    assert "events.csv" in capsys.readouterr().err


def test_one_file_that_cannot_be_written_does_not_lose_the_others(match, models, tmp_path, monkeypatch, capsys):
    stub(monkeypatch, found(), lambda cancelled: (tmp_path / "events.csv").mkdir())
    assert main(["analyse", str(match), "--out", str(tmp_path), "--models", str(models)]) == 1
    assert "events.csv" in capsys.readouterr().err
    assert (tmp_path / "events.json").is_file() and (tmp_path / "counts.csv").is_file()


def test_devices_are_listed_and_timed(models, tmp_path, capsys):
    assert main(["devices", "--models", str(models)]) == 0
    assert "cpu" in (text := capsys.readouterr().out) and " ms" in text
    assert main(["devices", "--models", str(tmp_path)]) == 0       # without models: only the names
    assert "cpu" in (text := capsys.readouterr().out) and " ms" not in text


def run(code, *args, **env):
    return subprocess.run([sys.executable, "-c", code, *args], cwd=ROOT, capture_output=True, text=True, timeout=60,
                          env={**os.environ, **env})


def test_missing_onnxruntime_is_explained(match, tmp_path):
    code = "import sys; sys.modules['onnxruntime'] = None; from onball.__main__ import main; sys.exit(main())"
    for args in (["devices"], ["analyse", str(match), "--out", str(tmp_path)]):
        done = run(code, *args, PYTHONUTF8="1")
        assert done.returncode == 2 and ".[windows]" in done.stderr and "Traceback" not in done.stderr


@pytest.mark.parametrize("broken", [
    "sys.modules['onnxruntime'] = types.ModuleType('onnxruntime')",        # left when one of two variants is removed
    "sys.modules['onnxruntime.capi'] = None",
    "sys.path.insert(0, sys.argv.pop())"])                                 # a DLL that does not load
def test_broken_onnxruntime_is_explained(match, tmp_path, broken):
    (tmp_path / "onnxruntime.py").write_text("raise ImportError('DLL load failed')")
    code = f"import sys, types; {broken}; from onball.__main__ import main; sys.exit(main())"
    for args in (["devices"], ["analyse", str(match), "--out", str(tmp_path)]):
        extra = [str(tmp_path)] if "argv" in broken else []
        done = run(code, *args, *extra, PYTHONUTF8="1")
        assert done.returncode == 2 and "pip uninstall" in done.stderr and "Traceback" not in done.stderr


def test_arabic_paths_print_on_an_old_console(match, models, tmp_path):
    done = run("import sys, onball.__main__ as m; sys.exit(m.main())", "analyse", str(match), "--out",
               str(tmp_path / "نتائج"), "--models", str(models), "--device", "cpu", PYTHONIOENCODING="cp1252")
    assert done.returncode == 0 and "Error" not in done.stderr        # ONNX Runtime may write warnings of its own
    assert (tmp_path / "نتائج" / "counts.csv").is_file()
