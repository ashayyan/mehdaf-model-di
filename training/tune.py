"""Choose thresholds and make probabilities honest, on validation matches only."""
import numpy as np

from onball.schema import ACTIONS
from onball.spot import pick
from training.evaluate import score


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


def best_thresholds(runs, tol_s=1.0):
    """runs = [(action probabilities (T, 9), offsets, truth events)]. The best F1 for each action over all runs."""
    grid = np.arange(0.1, 0.92, 0.04)
    f1 = {a: [] for a in ACTIONS}
    for t in grid:
        total = {a: [0, 0] for a in ACTIONS}
        for prob, offset, truth in runs:
            pred = [dict(type=a, time_s=s) for _, s, a, _ in pick(prob, offset, dict.fromkeys(ACTIONS, t))]
            for a, r in score(pred, truth, tol_s).items():
                total[a][0] += r["matched"]
                total[a][1] += r["truth"] + r["predicted"]
        for a, (hit, all_) in total.items():
            f1[a].append(2 * hit / all_ if all_ else 0.0)
    out = {}
    for a, v in f1.items():
        v = np.array(v)
        near_best = np.flatnonzero(v >= v.max() - 0.01)
        out[a] = round(float(grid[near_best[len(near_best) // 2]]), 2) if v.max() > 0 else 0.5
    return out
