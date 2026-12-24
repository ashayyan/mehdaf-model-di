"""Choose thresholds and make probabilities honest, on validation matches only."""
import numpy as np

from onball.schema import ACTIONS
from onball.spot import pick
from onball.score import match_events, score

CLOSE = 0.9        # thresholds with this share of the best F1 are as good as the best one


def temperature(logits, answers):
    """The divisor that makes the logits' probabilities fit the answers best. Answers of -1 are skipped."""
    answers = np.asarray(answers)
    keep = answers >= 0
    z, y = np.asarray(logits, float)[keep], answers[keep].astype(int)
    if not len(y):
        return 1.0
    if z.ndim == 1:
        z = np.stack([np.zeros_like(z), z], 1)

    def cost(t):
        s = z / t
        top = s.max(1, keepdims=True)
        return (np.log(np.exp(s - top).sum(1)) + top[:, 0] - s[np.arange(len(y)), y]).mean()
    grid = np.exp(np.linspace(np.log(0.3), np.log(6), 121))
    return float(grid[np.argmin([cost(t) for t in grid])])


def without_unclear(pred, truth, tol_s):
    """(guesses, true events) to compare. A guess that fits only an unclear event is neither right nor wrong."""
    known, unclear = ([e for e in truth if bool(e.get("unclear")) == flag] for flag in (False, True))
    right = {i for i, _ in match_events(pred, known, tol_s)}
    rest = [i for i in range(len(pred)) if i not in right]
    open_ = {rest[i] for i, _ in match_events([pred[i] for i in rest], unclear, tol_s)}
    return [p for i, p in enumerate(pred) if i not in open_], known


def best_thresholds(runs, tol_s=1.0):
    """runs = [(action probabilities (T, 9), offsets, truth events)]. For each action a good F1 over all runs.

    The F1 of a rare action hardly changes over a wide range, and its very best place there is chance. So of all that
    come close to the best, the one that finds about as many moments as there are is taken: the counts matter too.
    """
    grid = np.arange(0.1, 0.92, 0.04)
    rows = {a: np.zeros((len(grid), 3)) for a in ACTIONS}
    for i, t in enumerate(grid):
        for prob, offset, truth in runs:
            pred = [dict(type=a, time_s=s) for _, s, a, _ in pick(prob, offset, dict.fromkeys(ACTIONS, t))]
            for a, r in score(*without_unclear(pred, truth, tol_s), tol_s).items():
                rows[a][i] += r["matched"], r["predicted"], r["truth"]
    out = {}
    for a, (hit, found, real) in ((a, r.T) for a, r in rows.items()):
        f1 = 2 * hit / np.maximum(found + real, 1)
        close = np.flatnonzero(f1 >= CLOSE * f1.max())
        off = abs(np.log(np.maximum(found[close], 0.5) / max(real.max(), 1)))
        same = close[off == off.min()]
        out[a] = round(float(grid[same[len(same) // 2]]), 2) if f1.max() > 0 else 0.5
    return out
