"""Simulate one football match, render it to video and store the raw ground truth.

Only raw facts are saved (touches, positions, ball, camera). Event labels are derived later
by sim/events.py, so label definitions can change without rendering again.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HOME_XY = [(-1.0, 0.0), (0.0, 0.02), (0.0, -0.02), (-0.422, -0.19576), (-0.5, -0.06356), (-0.5, 0.063559),
           (-0.422, 0.19576), (-0.184212, -0.10568), (-0.267574, 0.0), (-0.184212, 0.10568), (-0.01, -0.2161)]
AWAY_XY = [(-1.0, 0.0), (-0.05, 0.0), (-0.01, 0.216102)] + HOME_XY[3:]
ROLES = ["GK", "RM", "CF", "LB", "CB", "CB", "RB", "CM", "CM", "CM", "LM"]
FIELD_X, FIELD_Y = 54.4, -83.6   # environment units to metres


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=os.environ.get("GF_ENGINE", "/opt/work/gf/third_party/gfootball_engine"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--work", default="/tmp/onball_sim")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from kits import make_data_dir
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.work, exist_ok=True)
    data = os.path.join(a.work, f"data_{a.seed}")
    kits = make_data_dir(os.path.join(a.engine, "data"), data, rng)
    cam = {"ZOOM": rng.uniform(0.35, 0.85), "HEIGHT": rng.uniform(0.15, 0.6),
           "FOV": rng.uniform(0.2, 0.7), "ANGLEFACTOR": rng.uniform(0.0, 0.6)}
    os.environ.update({f"GF_CAM_{k}": f"{v:.4f}" for k, v in cam.items()})
    os.environ.update({"GF_PLAYER_KITS": "1", "GF_NO_HUD": "1",
                       "GF_RESTARTS": "0.5", "GF_CLEARANCES": "0.12", "GFOOTBALL_DATA_DIR": data, "MESA_GL_VERSION_OVERRIDE": "3.2",
                       "MESA_GLSL_VERSION_OVERRIDE": "150", "SDL_VIDEODRIVER": "dummy",
                       "GFOOTBALL_FONT": os.path.join(a.engine, "..", "fonts", "AlegreyaSansSC-ExtraBold.ttf")})
    lib = os.environ.get("GF_LIB", os.path.join(a.engine, "b"))
    sys.path.insert(0, lib)
    import _gameplayfootball as g

    W, H = a.width, a.width * 9 // 16
    env = g.GameEnv()
    env.game_config.physics_steps_per_frame = round(100 / a.fps)
    env.game_config.render_resolution_x, env.game_config.render_resolution_y = W, H
    env.game_config.render = True
    env.start_game()
    env.state = g.GameState.game_running
    sc = g.ScenarioConfig.make()
    sc.left_agents = sc.right_agents = 0
    sc.deterministic = False
    sc.game_duration = 10 ** 8
    sc.game_engine_random_seed = int(rng.integers(1, 2 ** 31 - 1))
    sc.reverse_team_processing = bool(rng.integers(2))
    sc.left_team_difficulty, sc.right_team_difficulty = float(rng.uniform(0.6, 1)), float(rng.uniform(0.6, 1))
    for team, xy in ((sc.left_team, HOME_XY), (sc.right_team, AWAY_XY)):
        for (x, y), r in zip(xy, ROLES):
            team.append(g.FormationEntry(x, y, getattr(g.e_PlayerRole, f"e_PlayerRole_{r}"), False, True))
    env.reset(sc, True)

    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, f"match_{a.seed:04d}")
    crf = int(rng.integers(20, 31))
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r",
                           str(a.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-g", "50",
                           "-threads", "1", "-pix_fmt", "yuv420p", base + ".mp4"], stdin=subprocess.PIPE)
    target, n, held, guard = int(a.minutes * 60 * a.fps), 0, 0, 0
    touches, ball, players, owner, mode, score, cams = [], [], [], [], [], [], []
    pending = []
    while n < target and guard < target * 20:
        guard += 1
        env.step()
        info = env.get_info()
        pending += [ln for ln in env.pop_touches().split("\n") if ln]
        held = 0 if info.is_in_play else held + 1
        if held > a.fps / 2:            # stopped play is frozen in the simulator: cut away after half a second
            continue
        frame = np.frombuffer(env.get_frame(), np.uint8).reshape(H, W, 3)[::-1]
        ff.stdin.write(frame.tobytes())
        for ln in pending:
            _, team, player, fn, kind = (int(v) for v in ln.split(","))
            touches.append((n, team, player, fn, kind))
        pending = []
        bp = info.ball_position
        ball.append((bp[0] * FIELD_X, bp[1] * FIELD_Y, bp[2]))
        players.append([[(p.position[0] * FIELD_X, p.position[1] * FIELD_Y) for p in t]
                        for t in (info.left_team, info.right_team)])
        owner.append((info.ball_owned_team, info.ball_owned_player))
        mode.append(int(info.game_mode))
        score.append((info.left_goals, info.right_goals))
        cams.append([float(v) for v in env.camera_pose().split(",")])
        n += 1
    ff.stdin.close()
    code = ff.wait()
    if code or n < target:
        raise SystemExit(f"match {a.seed}: ffmpeg exit {code}, {n}/{target} frames")
    np.savez_compressed(base + ".npz", touches=np.array(touches, np.int32), ball=np.array(ball, np.float32),
                        players=np.array(players, np.float32), owner=np.array(owner, np.int16),
                        mode=np.array(mode, np.int8), score=np.array(score, np.int16), camera=np.array(cams, np.float32))
    with open(base + ".json", "w") as f:
        json.dump({"seed": a.seed, "fps": a.fps, "width": W, "height": H, "frames": n, "crf": crf, "camera": cam,
                   "kits": kits}, f)
    print(f"match {a.seed}: {n} frames, {len(touches)} touches, score {score[-1]}", flush=True)
    os._exit(0)   # the engine's own teardown can crash


if __name__ == "__main__":
    main()
