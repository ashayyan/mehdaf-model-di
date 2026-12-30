"""python -m onball.app [video] opens the app; --self-test checks that this installation works."""
import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

SELF_TEST_CLIP = Path(__file__).with_name("selftest.mp4")


def make_clip(path):
    """Five seconds of a white ball that rolls over grass past two players."""
    import av
    import numpy as np
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=25)
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt, coder.bit_rate = 640, 360, "yuv420p", 2_000_000
        for k in range(125):
            picture = np.full((360, 640, 3), (60, 120, 50), np.uint8)
            picture[160:200, 150:174], picture[160:200, 450:474] = (200, 30, 40), (30, 60, 200)
            picture[194:202, 170 + 2 * k:178 + 2 * k] = 255
            out.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        out.mux(stream.encode())


def count_players():
    """How many get a name of 22 men who run in circles for a minute: that part of the engine does nothing in the short clip."""
    import numpy as np

    from onball.follow import follow
    from onball.names import name
    from onball.pitch import Camera
    from onball.schema import FPS
    from onball.shown import Shown
    from onball.squad import Squad
    camera = Camera([1, 0, 0, 0, -1, 0, 0, 0, 0, 0, 105, 68], 1.0)          # straight from above
    k, team = np.arange(22), np.repeat([0, 1], 11)
    looks = np.where(team, 30.0, 60.0)[:, None] * np.ones(12)               # the shirts of the two teams
    images, said = [], []
    for t in range(round(60 * FPS)):
        turn = t / FPS / 5 + k
        x, y = camera.to_image(np.c_[k % 11 * 9 - 45 + 3 * np.cos(turn), team * 30 - 15 + 3 * np.sin(turn)]).T
        images.append((k, np.c_[x - 4, y - 16, x + 4, y, np.ones(22)], looks))
        said.append((np.full(22, "player"), team, np.full((22, 2), 0.5)))
    again = [(ids, *rest) for ids, (_, *rest) in zip(follow(images, [camera] * len(images)), images)]
    names, men = name(again, [camera] * len(again), said)
    return len(Squad.of(Shown.of(again, said, [camera] * len(again), names), men).rows())


def self_test(models, device):
    """Analyse a short clip and show it in the window. Returns what happened."""
    from onball.engine import analyse

    from .main_window import MainWindow
    from .workers import missing_models, models_folder
    models = Path(models or models_folder())
    missing = missing_models(models)
    if missing:
        return {"ok": False, "error": f"no {', '.join(missing)} in {models}"}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        clip = SELF_TEST_CLIP
        if not clip.is_file():
            clip = Path(folder) / "clip.mp4"
            make_clip(clip)
        found = analyse(clip, models, device)
        window = MainWindow(Path(folder) / "data", models)
        window.show()
        window.open_video(clip)
        end = time.monotonic() + 30
        while time.monotonic() < end and not window.view.picture.image:
            _app().processEvents()
            time.sleep(0.01)
        picture = window.view.picture.image is not None
        window.close()
    players = count_players()
    return {"ok": picture and found.error is None and players == 22, "error": found.error, "device": found.device,
            "analysed_s": round(found.done_s, 2), "took_s": round(found.seconds, 2), "events": len(found.events),
            "picture": picture, "players": players}


def _app():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("OnBall")
    return app


def main():
    parser = argparse.ArgumentParser(prog="onball.app", description="Find, check and count the actions of a match.")
    parser.add_argument("video", nargs="?", type=Path, help="match to open")
    parser.add_argument("--models", type=Path, help="folder with the models")
    parser.add_argument("--self-test", action="store_true", help="check that everything works, print JSON and stop")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "directml", "cpu"), help="for --self-test")
    a = parser.parse_args()
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    if a.self_test:
        if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = _app()  # noqa: F841 - must live as long as the window
        try:
            answer = self_test(a.models, a.device)
        except Exception as e:
            answer = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        if sys.stdout:                   # a windowed program has none
            print(json.dumps(answer))
        return 0 if answer["ok"] else 1
    app = _app()
    from PySide6.QtWidgets import QMessageBox

    from .main_window import PROJECT, MainWindow, data_folder
    try:
        window = MainWindow(models=a.models)
    except (sqlite3.Error, OSError) as e:
        QMessageBox.critical(None, "OnBall", f"Your answers in {data_folder() / PROJECT} could not be opened: {e}")
        return 1
    def report(kind, error, trace):              # a mistake in the app must not go unseen
        sys.__excepthook__(kind, error, trace)
        window.tell(f"Something went wrong: {error or kind.__name__}. Your answers so far are safe.")
    sys.excepthook = report
    window.showMaximized()
    if a.video:
        window.open_video(a.video)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
