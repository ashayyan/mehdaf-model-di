# On-ball Decision Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a full football match video into labelled on-ball events counted per team and player, on any Windows PC, with an app to label and retrain.

**Architecture:** Locator (ball + players) -> per-image encoder on a ball crop and an overview -> temporal 1-D network -> peak picking -> teams, players, counts. Same ONNX files on DirectML, CUDA and CPU. A PySide6 app wraps the engine and stores labels in SQLite.

**Tech Stack:** Python 3.12, NumPy, OpenCV (headless), PyAV, ONNX Runtime, PyTorch + timm (training only), PySide6-Essentials, pytest, PyInstaller.

**Spec:** `docs/superpowers/specs/2026-12-22-onball-decision-model-design.md`

## Global Constraints

- Python 3.12. Runtime package must import without torch; torch and timm only in `onball/nets.py`, `onball/train.py`, `training/`.
- No AGPL, GPL or non-commercial code or weights in the package.
- ONNX opset 17; only 2-D/1-D conv, Slice/Concat, Resize, pooling, activations, MatMul. No GRU/LSTM, Conv3D, GridSample.
- One place for definitions: `onball/schema.py`. Analysis rate 12.5 images/s; working frame 640x360 RGB; crop 128x128; overview 200x112 (w x h).
- `None` means unknown everywhere. Never fill in a guess for an unknown.
- Windows and Linux paths both work: use `pathlib`, no shell calls.
- Simulator numbers are always labelled as simulator numbers.
- Set `OMP_WAIT_POLICY=PASSIVE` before importing torch (17x slower without it on a busy machine).

## Review Focus

1. Video with odd dimensions, 50/60 fps, or variable frame rate: event times must still match the picture shown at that time.
2. Video cut short or partly damaged: keep the events found so far and say how far it got.
3. Path with spaces, Arabic or other non-English characters: opening, saving and exporting must work.
4. Kits of similar colour, or more than two colours on the pitch (keepers, referee): team is unknown, not a confident wrong answer.
5. Closing the app or cancelling during analysis or training: labels already made are never lost.

---

### Task 1: Schema

**Files:** Create `onball/schema.py`; Test `tests/test_schema.py`. Move length thresholds out of `sim/events.py` into it.

**Interfaces - Produces:**
- `FPS = 12.5`, `FRAME_W, FRAME_H = 640, 360`, `CROP = 128`, `OVER_W, OVER_H = 200, 112`
- `ACTIONS = ("pass","shot","clearance","interception","tackle","carry","block","save")`
- `LENGTHS = ("short","medium","long")`; `RESTARTS = ("kickoff","goal_kick","free_kick","corner","throw_in","penalty")`
- `MEDIUM_M = 15.0`, `LONG_M = 30.0`, `length_label(metres: float) -> str`
- `HAS_LENGTH = {"pass","clearance"}`, `HAS_SUCCESS = {"pass","carry","tackle"}`, `HAS_TARGET = {"shot"}`, `HAS_RESTART = {"pass","shot"}`
- `new_event(type, time_s, **fields) -> dict` with keys `id, type, time_s, end_s, team, player, length, success, outcome, on_target, setpiece, x, y, probs, source`; unknown type, field or option value raises `ValueError`.

- [ ] Tests: default fields are `None`, `probs == {}`, `source == "user"`; `new_event("dribble", 1)` and `length="huge"` raise `ValueError`; `length_label(14.9)=="short"`, `(15)=="medium"`, `(30)=="long"`.
- [ ] Run, see fail; implement; run whole suite; commit.

### Task 2: Video reading

**Files:** Create `onball/video.py`; Test `tests/test_video.py` (make clips with PyAV; the frame number is drawn as a brightness code so the test can read it back).

**Interfaces - Produces:** `class VideoReader(path)` with `.width .height .fps .duration_s .error`;
`.frames(rate=FPS, size=(640,360), start_s=0.0, end_s=None) -> Iterator[(time_s, ndarray HxWx3 uint8 RGB)]` picking the picture on screen at each `k/rate`;
`.at(time_s, size=None) -> ndarray`; `.strip(time_s, count=12, spacing_s=0.25, size=None) -> list[(time_s, ndarray)]`; `.close()`; context manager. Picture is letterboxed, never stretched.

- [ ] Tests: constant 25 and 50 fps and a variable-rate clip return the picture shown at the asked time; `at()` equals the picture from `frames()` at that time after random seeks; 4:3 video is letterboxed; truncated file yields the readable part and sets `.error`; a path containing `مباراة 1.mp4` opens; no-video file raises `ValueError` with the path in it.
- [ ] Run, see fail; implement; run; commit.

### Task 3: Compute selection

**Files:** Create `onball/runtime.py`; Test `tests/test_runtime.py`.

**Interfaces - Produces:** `available() -> list[str]` (subset of `"cuda","directml","cpu"`, fastest guess first); `load(path, device="auto") -> Net`; `Net(inputs: dict|ndarray) -> list[ndarray]`, `Net.device`; `check(path, sample) -> list[{"device","ms","agrees","error"}]`; `best(path, sample) -> str`. DirectML needs `enable_mem_pattern=False` and sequential execution.

- [ ] Tests (small ONNX model built with `onnx.helper`): cpu gives the right numbers; a provider that fails or disagrees with CPU by more than 1e-2 is not chosen and its error is recorded; `load(p,"cuda")` without CUDA raises a clear `RuntimeError` naming the package to install.
- [ ] Run, see fail; implement; run; commit.

### Task 4: Networks and training on simulated matches

**Files:** Create `onball/nets.py`, `training/data.py`, `training/train_locator.py`, `training/train_action.py`, `training/evaluate.py`, `training/export.py`; Test `tests/test_nets.py`, `tests/test_eval.py`.

**Interfaces - Produces (ONNX, all float32, batch axis dynamic):**
- `locator.onnx`: `image (N,3,360,640)` in 0..1 -> `ball (N,1,90,160)` prob, `player (N,1,45,80)` prob of a player's centre, `box (N,4,45,80)` = dx,dy (cells), w,h (pixels).
- `encoder.onnx`: `crop (N,3,128,128)`, `overview (N,3,112,200)` -> `feature (N,D)`.
- `temporal.onnx`: `sequence (N,T,D+4)`, last four = ball x/640, y/360, confidence, valid -> `action (N,T,9)` logits with 0 = nothing, `offset (N,T)` seconds, `length (N,T,3)`, `success (N,T)`, `on_target (N,T)`, `restart (N,T,7)` with 0 = open play.
- `models/meta.json`: version, D, thresholds per action, temperatures, training data description.

- [ ] Tests: output shapes; a temporal output at frame t changes when input at t+40 changes (sees the future); exported ONNX equals torch within 1e-3; `match_events(pred, truth, tol_s)` pairs one-to-one and gives hand-checked precision, recall, F1.
- [ ] Train, export, evaluate on whole held-out simulated matches; save the report as `docs/results/simulator.json`; commit.

### Task 5: Analysis engine

**Files:** Create `onball/locate.py`, `onball/spot.py`, `onball/teams.py`, `onball/tracks.py`, `onball/engine.py`; Test one file each.

**Interfaces**
- Consumes: Tasks 1-4.
- Produces:
  - `locate.decode(ball, player, box) -> list[{"ball": (x,y,conf)|None, "players": ndarray (K,5) x0,y0,x1,y1,score}]`
  - `locate.smooth_ball(list) -> ndarray (T,4)` x,y,conf,valid; drops one-image jumps, bridges gaps up to 0.5 s
  - `spot.pick(action_prob, offset, thresholds, window_s=0.5) -> list[(frame:int, time_s:float, action:str, prob:float)]`
  - `tracks.Tracker().update(boxes, image) -> ndarray ids`; `reset()` on a camera cut; `is_cut(prev, image) -> bool`
  - `teams.shirt_colour(image, box) -> ndarray(3) Lab | None`; `teams.TeamModel().fit(colours)`, `.predict(colour) -> ("A"|"B"|None, confidence)`, `.set_reference(team, colours)`
  - `engine.analyse(path, models_dir, device="auto", on_progress=None, cancelled=None, cache=None) -> Analysis` with `.events: list[event]`, `.done_s`, `.error`, `.device`, `.seconds`; `cache` is an `.npz` of features and ball path for training
- [ ] Tests: hand-made heatmaps decode to known boxes; ball gap and jump cases; two peaks 0.3 s apart of different action both kept, of same action one kept; ids stay through a crossing of different-coloured players and restart after a cut; similar kits give `None`; `analyse` with stub nets on a generated clip returns events at known times, stops when cancelled and keeps what it found.
- [ ] Run, see fail; implement; run; commit.

### Task 6: Project storage and export

**Files:** Create `onball/project.py`, `onball/export.py`; Test `tests/test_project.py`, `tests/test_export.py`.

**Interfaces - Produces:** `class Project(path)` (SQLite, WAL): `.add_video(path) -> id`, `.videos()`, `.add_events(video_id, events)`, `.events(video_id, status=None)`, `.save_label(event_id|None, video_id, event) -> id`, `.reject(event_id)`, `.undo() -> bool`, `.queue(video_id)` unsure first with one in five random, `.set_player(event_id, player)`, `.close()`. Status is `candidate`, `confirmed` or `rejected`. Every change is committed before the call returns. Re-analysis replaces candidates but never confirmed or rejected rows. `export.to_csv(events, path)` (UTF-8 with BOM for Excel), `to_json`, `stats_to_csv(count_events(...), path)`.
- [ ] Tests: labels survive opening the file again without `close()`; undo restores the previous state for label, reject and add; re-analysis keeps user labels; Arabic player names round-trip through CSV.
- [ ] Run, see fail; implement; run; commit.

### Task 7: Training from the user's labels

**Files:** Create `onball/train.py`; Test `tests/test_train.py`.

**Interfaces - Produces:** `quick(project, caches, models_dir, out_dir, on_progress=None, cancelled=None) -> dict` trains the temporal net on stored features; `full(...)` same signature, also adapts the encoder. Both hold out whole matches when there are two or more, else the last fifth of the match by time; write to a new folder; report old and new scores on the held-out part; never overwrite the old model; `device()` returns `cuda` (NVIDIA or AMD ROCm build) or `cpu`.
- [ ] Tests: on a synthetic feature sequence where an action is a clear pattern, quick training raises held-out F1; fewer than 20 labels raises `ValueError` saying how many are needed; time not reviewed by the user is not used as "no action".
- [ ] Run, see fail; implement; run; commit.

### Task 8: Windows app

**Files:** Create `onball/app/__main__.py`, `main_window.py`, `label_panel.py`, `strip.py`, `workers.py`, `stats_view.py`; Test `tests/test_app.py` (`QT_QPA_PLATFORM=offscreen`).

**Interfaces**
- Consumes: `VideoReader`, `analyse`, `Project`, `count_events`, `export`, `train.quick`.
- Produces: `python -m onball.app [video]`; `python -m onball.app --self-test` loads the models, analyses a bundled 5-second clip, prints JSON, exits 0.
- Keys and layout as in the spec. Work runs in threads; the window stays usable. Questions that do not apply are hidden.
- [ ] Tests: keys `P 2 Y A` then Enter store a medium successful pass for team A and move on; `X` rejects; Ctrl+Z undoes; shot shows on-target and hides length; opening a broken video shows a message; closing during analysis keeps labels.
- [ ] Look at screenshots of every screen; fix what looks wrong; commit.

### Task 9: Command line and packaging

**Files:** Create `onball/__main__.py`, `pyproject.toml`, `packaging/onball.spec`, `.github/workflows/build.yml`, `README.md`; Test `tests/test_cli.py`.

**Interfaces - Produces:** `python -m onball analyse match.mp4 --out folder`, `python -m onball devices`. Workflow: tests on Linux and Windows; PyInstaller one-folder build on `windows-latest`; run the built `OnBall.exe --self-test`; upload the zip.
- [ ] Tests: CLI writes `events.csv`, `events.json`, `counts.csv`; missing file exits 2 with the path in the message.
- [ ] CI green on Windows; commit.

### Task 10: Whole-branch review and report

- [ ] Review the branch (correctness, licences, honesty of numbers), fix, re-run everything, measure speed on an idle machine, write the report, open the pull request, merge when green.
