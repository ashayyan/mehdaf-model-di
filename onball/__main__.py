"""Command line: python -m onball analyse match.mp4 --out folder, and python -m onball devices."""
import argparse
import signal
import sys
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"      # next to the package, also in the packaged app
RESULTS = ("events.csv", "events.json", "counts.csv")
NO_RUNTIME = """onnxruntime {problem}. In the folder of this project, run exactly one of these:
  python -m pip install -e ".[windows]"   any graphics card on Windows
  python -m pip install -e ".[nvidia]"    NVIDIA card
  python -m pip install -e ".[cpu]"       no graphics card"""
REPAIR = """
First remove what is there, because two variants break each other:
  python -m pip uninstall onnxruntime onnxruntime-gpu onnxruntime-directml
If it still does not start on Windows, install the Microsoft Visual C++ Redistributable."""


def main(argv=None):
    """Run a command and return the exit code: 0 done, 1 a result was not written, 2 cannot start, 130 stopped."""
    parser = argparse.ArgumentParser(prog="onball", description="Find and count the on-ball actions in a match video.")
    commands = parser.add_subparsers(required=True, metavar="command")
    analyse = commands.add_parser("analyse", help="write events.csv, events.json and counts.csv for a video")
    analyse.add_argument("video", type=Path)
    analyse.add_argument("--out", type=Path, required=True, help="folder for the results")
    analyse.add_argument("--device", default="auto", choices=("auto", "cuda", "directml", "cpu"))
    analyse.set_defaults(run=_analyse)
    devices = commands.add_parser("devices", help="list what can run the models here, and how fast")
    devices.set_defaults(run=_devices)
    for command in (analyse, devices):
        command.add_argument("--models", type=Path, default=MODELS, help="folder with the model files")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")       # an old console cannot show every file name
    if problem := _runtime_problem():
        return _fail(problem)
    try:
        return args.run(args)
    except (OSError, ValueError, RuntimeError) as e:
        return _fail(e)


def _fail(message, code=2):
    print(f"onball: {message}", file=sys.stderr)
    return code


def _runtime_problem():
    """What to do when ONNX Runtime is missing or broken; None when it works."""
    try:
        import onnxruntime
        onnxruntime.get_available_providers()
    except Exception as e:         # half an installation can raise anything
        if isinstance(e, ModuleNotFoundError) and e.name == "onnxruntime":
            return NO_RUNTIME.format(problem="is not installed")
        return NO_RUNTIME.format(problem=f"does not start ({e})") + REPAIR
    return None


def _analyse(args):
    from . import engine
    from .export import clock, stats_to_csv, to_csv, to_json
    from .running import shown
    from .stats import count_events
    if not args.video.is_file():
        return _fail(f"no such file: {args.video}")
    if not (args.models / "meta.json").is_file():
        return _fail(f"no models in {args.models}")
    args.out.mkdir(parents=True, exist_ok=True)
    earlier = [path for name in RESULTS if (path := args.out / name).exists()]
    for path in earlier:
        open(path, "r+b").close()              # fails now, not after the work, if a spreadsheet keeps it open

    stop = []

    def on_ctrl_c(*_):
        stop.append(True)
        signal.signal(signal.SIGINT, before)   # pressed again: stop at once
    before = signal.signal(signal.SIGINT, on_ctrl_c)
    try:
        result = engine.analyse(args.video, args.models, args.device, on_progress=_progress, cancelled=lambda: stop)
    finally:
        signal.signal(signal.SIGINT, before)
        _progress()

    counts, code = count_events(result.events), 0
    players = result.squad.rows() if result.squad else []
    prefix = "stopped-" if stop and earlier else ""        # part of a match must not replace a whole one
    writes = ((to_csv, result.events), (to_json, result.events), (stats_to_csv, counts))
    for name, (write, content) in zip(RESULTS, writes):
        try:
            write(content, args.out / (prefix + name), *([result.running, players] if content is counts else []))
        except OSError as e:
            code = _fail(e, 1)
    for team in sorted(counts["teams"], key=lambda t: (t is None, t)):
        kinds = counts["teams"][team]
        totals = [f"{kind} {row['total']}" for kind, row in kinds.items() if kind != "setpieces"]
        totals += [f"{name.replace('_', ' ')} {n}" for name, n in kinds["setpieces"].items()]
        print(f"Team {team or 'unknown'}: {', '.join(totals)}")
    for team, row in result.running.items():
        print(f"Team {team} ran: {', '.join(f'{value} {text}' for text, value in shown(row) if value is not None)}")
    print(f"{len(result.events)} events in {clock(result.done_s)} of video, {clock(result.seconds)} on {result.device}")
    print(f"Results: {args.out}")
    if result.error:
        print(f"onball: {result.error}", file=sys.stderr)
    if stop:
        kept = f" and are in {prefix}{RESULTS[0]} and so on; the earlier ones were kept" if prefix else ""
        return _fail(f"stopped; the results cover the part that was analysed{kept}", code or 130)
    return code


def _progress(done_s=None, duration_s=0.0):
    """Keep one line up to date on a terminal; without arguments, end it."""
    if sys.stderr and sys.stderr.isatty():
        share = f" of {duration_s / 60:.1f}" if duration_s else ""
        text = "\n" if done_s is None else f"\r{done_s / 60:.1f}{share} minutes"
        print(text, end="", file=sys.stderr, flush=True)


def _devices(args):
    from .runtime import available, check, picture_size
    model = args.models / "locator.onnx"
    if not model.is_file():
        print("\n".join(available()))
        print(f"not timed: no models in {args.models}")
        return 0
    import numpy as np
    width, height = picture_size(model)
    for row in check(model, np.zeros((1, 3, height, width), np.float32)):
        time = f"{row['ms']:.1f} ms per image" if row["ms"] else "does not run"
        print(f"{row['device']:10}{time}{'' if row['agrees'] else ', not used: ' + row['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
