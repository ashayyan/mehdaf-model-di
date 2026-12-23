"""Turn per-image probabilities into single events."""
import numpy as np

from .schema import ACTIONS, FPS

ONE_TOUCH_S = 0.15
# One touch wins the ball in at most one way and uses it in at most one way.
KIND = {a: "win" if a in ("interception", "tackle", "block", "save") else "use" for a in ACTIONS}


def pick(action_prob, offset, thresholds, window_s=0.5):
    """action_prob is (T, 1 + actions) with column 0 = nothing. Returns [(frame, time_s, action, prob)] by time."""
    prob = np.asarray(action_prob, float)
    if not len(prob):
        return []
    time_s = np.maximum(np.arange(len(prob)) / FPS + np.asarray(offset, float), 0)
    limit = np.array([thresholds.get(a, 0.5) for a in ACTIONS])
    p = prob[:, 1:]
    edge = np.full((1, p.shape[1]), -1.0)
    peak = (p >= limit) & (p >= np.r_[edge, p[:-1]]) & (p >= np.r_[p[1:], edge])
    kept = []
    for f, a in sorted(np.argwhere(peak), key=lambda i: -p[i[0], i[1]]):
        name, t = ACTIONS[a], time_s[f]
        # Compare image times too, so that opposite offsets cannot split one peak in two.
        if not any((name == k and min(abs(t - s), abs(f - g) / FPS) < window_s)
                   or (KIND[name] == KIND[k] and abs(t - s) < ONE_TOUCH_S) for g, s, k, _ in kept):
            kept.append((int(f), float(t), name, float(p[f, a])))
    return sorted(kept, key=lambda e: (e[1], KIND[e[2]] == "use"))
