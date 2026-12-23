"""Final exam: the finished product against matches it has never seen.

python -m training.exam PREPARED RENDERED MODELS OUT.json --seeds 900 901 902 903

The guesses are kept beside OUT.json. With --guesses FILE they are scored again without the engine.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

from onball.schema import HAS_LENGTH, HAS_RESTART, HAS_SUCCESS, HAS_TARGET
from onball.score import match_events, score
from training.tune import without_unclear

SHIFTS_S = (17, 31, 47, 61, 79, 97)
NAMES = {"length": HAS_LENGTH, "success": HAS_SUCCESS, "on_target": HAS_TARGET, "setpiece": HAS_RESTART}


def _team_names(pred, truth, pairs):
    """Which of A and B is team 0 in this match: the order that agrees with more actions."""
    votes = Counter((pred[i]["team"] == "A") == (truth[j]["team"] == 0) for i, j in pairs if pred[i]["team"])
    return {"A": 0, "B": 1} if votes[True] >= votes[False] else {"A": 1, "B": 0}


def together(matches, tol_s):
    """All actions in one number, and what the same guesses at wrong times would get (chance)."""
    def count(shift):
        c = Counter()
        for pred, truth in matches:
            end = max([e["time_s"] for e in pred + truth], default=0) + 1
            moved = [dict(e, time_s=(e["time_s"] + shift) % end) for e in pred] if shift else pred
            for r in score(*without_unclear(moved, truth, tol_s), tol_s).values():
                c.update({k: r[k] for k in ("matched", "truth", "predicted")})
        return c

    def f1(c):
        return 2 * c["matched"] / max(c["truth"] + c["predicted"], 1)
    c = count(0)
    return dict(precision=round(c["matched"] / max(c["predicted"], 1), 3), recall=round(c["matched"] / max(c["truth"], 1), 3),
                f1=round(f1(c), 3), chance_f1=round(sum(f1(count(s)) for s in SHIFTS_S) / len(SHIFTS_S), 3))


def exam(matches, tol_s=1.0):
    """matches = [(predicted events, true events)]. Everything a reader needs to judge the product."""
    actions, rows, counts, one_team, skipped = {}, {k: [] for k in (*NAMES, "team")}, {}, 0, Counter()
    out = {f"all_within_{t:g}_s": together(matches, t) for t in (tol_s / 2, tol_s)}
    for pred, truth in matches:
        skipped.update(e["type"] for e in pred)
        pred, truth = without_unclear(pred, truth, tol_s)
        skipped.subtract(e["type"] for e in pred)
        for kind, r in score(pred, truth, tol_s).items():
            a = actions.setdefault(kind, Counter())
            a.update({k: r[k] for k in ("matched", "truth", "predicted")})
        pairs = match_events(pred, truth, tol_s)
        names = _team_names(pred, truth, pairs)
        one_team += max(Counter(truth[j]["team"] for _, j in pairs).values(), default=0)
        for i, j in pairs:
            rows["team"].append((names.get(pred[i]["team"]), truth[j]["team"]))
            for k, kinds in NAMES.items():
                known = truth[j].get("probs", {}).get(k, 1) >= 0.6 if k == "setpiece" else truth[j][k] is not None
                if truth[j]["type"] in kinds and known:
                    sure = k != "setpiece" or pred[i].get("probs", {}).get(k, 1) >= 0.6
                    rows[k].append((pred[i][k] if sure else "unsure", truth[j][k]))
        for kind in {e["type"] for e in pred + truth}:
            c = counts.setdefault(kind, dict(truth=0, counted=0, off_by=0))
            for team in (0, 1):
                t = sum(e["type"] == kind and e["team"] == team for e in truth)
                p = sum(e["type"] == kind and names.get(e["team"]) == team for e in pred)
                c["truth"] += t
                c["counted"] += p
                c["off_by"] += abs(t - p)
    out.update(actions={}, answers={}, skipped_as_unclear=dict(+skipped), team_counts=dict(sorted(counts.items())))
    for kind, a in sorted(actions.items()):
        out["actions"][kind] = dict(precision=round(a["matched"] / max(a["predicted"], 1), 3),
                                    recall=round(a["matched"] / max(a["truth"], 1), 3),
                                    f1=round(2 * a["matched"] / (a["truth"] + a["predicted"]), 3), truth=a["truth"])
    for k, r in rows.items():
        if r:
            unsure = (lambda g: g == "unsure") if k == "setpiece" else (lambda g: g is None)
            said = [(g, t) for g, t in r if not unsure(g)]
            out["answers"][k] = dict(right=round(sum(g == t for g, t in said) / max(len(said), 1), 3),
                                     answered=round(len(said) / len(r), 3), of=len(r),
                                     always_most_common=round(Counter(t for _, t in r).most_common(1)[0][1] / len(r), 3))
    if rows["team"]:       # the names are chosen per match, so the simplest answer may choose them too
        out["answers"]["team"]["always_most_common"] = round(one_team / len(rows["team"]), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    for name in ("prepared", "rendered", "models", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--guesses", type=Path, help="score these guesses of an earlier exam again")
    a = ap.parse_args()
    from onball.engine import analyse
    from training.train_temporal import truth
    runs, video_s, work_s = [], 0, 0
    old = json.loads(a.guesses.read_text()) if a.guesses else {}
    for seed in a.seeds if not old else ():
        began = time.time()
        done = analyse(a.rendered / f"match_{seed:04d}.mp4", a.models, a.device)
        work_s, video_s = work_s + time.time() - began, video_s + done.done_s
        runs.append((done.events, truth(a.prepared, f"{seed:04d}", unclear=True)))
        print(seed, len(done.events), "found", len(runs[-1][1]), "true", flush=True)
    if old:
        runs = [(old["guesses"][str(seed)], truth(a.prepared, f"{seed:04d}", unclear=True)) for seed in a.seeds]
        facts = {k: old[k] for k in ("minutes", "times_faster_than_play")}
    else:
        facts = dict(minutes=round(video_s / 60, 1), times_faster_than_play=round(video_s / work_s, 2))
        a.out.with_suffix(".guesses.json").write_text(
            json.dumps(dict(facts, guesses={seed: pred for seed, (pred, _) in zip(a.seeds, runs)}), default=float))
    result = dict(exam(runs), seeds=a.seeds, **facts)
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
