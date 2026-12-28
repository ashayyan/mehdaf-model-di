# Builds the app as one folder: pyinstaller packaging/onball.spec
# Needs the packages of onball[windows,app] (or [cpu,app]), the model files in models/, and gcc.
import re
import subprocess
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

ROOT = Path(SPECPATH).parent
BUILD = Path(workpath)
MODELS = [ROOT / "models" / name for name in ("meta.json", "locator.onnx", "encoder.onnx", "temporal.onnx", "closer.onnx")]
if missing := [str(path) for path in MODELS if not path.is_file()]:
    raise SystemExit(f"missing model files: {', '.join(missing)}")


def without_gpl(binaries):
    """Replace the x264 and x265 encoders, which are GPL, by an empty library.

    The FFmpeg that comes with PyAV does not start without these two files, but uses them only to write video.
    """
    codec = next(Path(source) for name, source, _ in binaries if re.search(r"av\.libs.*avcodec", name))
    names = sorted(set(re.findall(rb"x26[45]_[a-z0-9_]+", codec.read_bytes())))
    code, empty = BUILD / "empty.c", BUILD / "empty.dll"
    code.write_text("".join(f"void *{name.decode()}(void) {{ return 0; }}\n" for name in names))
    subprocess.run(["gcc", "-shared", "-fPIC", "-static-libgcc", "-o", str(empty), str(code)], check=True)
    encoders = {name for name, _, _ in binaries if Path(name).name.startswith(("libx264", "libx265"))}
    if names and not encoders:
        raise SystemExit("PyAV contains x264 or x265 under a name that is not known here")
    return [(name, str(empty) if name in encoders else source, kind) for name, source, kind in binaries]


LAUNCHER = """import sys
from onball.app.__main__ import main
if "--out" in sys.argv:         # a windowed program has no output of its own: --out names a file for it
    at = sys.argv.index("--out")
    sys.stdout = open(sys.argv[at + 1], "w", encoding="utf-8", buffering=1)
    del sys.argv[at:at + 2]
sys.exit(main())
"""
launcher = BUILD / "launch.py"
launcher.write_text(LAUNCHER)

datas = [(str(path), "models") for path in MODELS]
datas += [(str(path), "licences") for path in (ROOT / "licences").iterdir()]
datas += [(str(path), str(path.parent.relative_to(ROOT))) for path in (ROOT / "onball").rglob("*")
          if path.is_file() and path.suffix not in (".py", ".pyc")]
datas += collect_data_files("onnxruntime", includes=["LICENSE", "*.txt"])      # licence texts, here and below
for name in ("av", "numpy", "opencv-python-headless", "PySide6-Essentials", "shiboken6"):
    datas += copy_metadata(name)

a = Analysis([str(launcher)], pathex=[str(ROOT)], datas=datas, binaries=collect_dynamic_libs("onnxruntime"),
             excludes=["torch", "torchvision", "timm", "onnx", "sympy", "scipy", "sklearn", "matplotlib", "PIL",
                       "tkinter", "pytest", "setuptools"])
a.binaries = without_gpl(a.binaries)
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="OnBall", console=False, upx=False)
COLLECT(exe, a.binaries, a.datas, name="OnBall", upx=False)
