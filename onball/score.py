"""Compare predicted events with the truth."""


def match_events(pred, truth, tol_s):
    """Pair predictions and truths of the same action, closest in time first. Returns [(pred index, truth index)]."""
    near = sorted((abs(p["time_s"] - t["time_s"]), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth)
                  if p["type"] == t["type"] and abs(p["time_s"] - t["time_s"]) <= tol_s)
    used_p, used_t, pairs = set(), set(), []
    for _, i, j in near:
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            pairs.append((i, j))
    return pairs


def score(pred, truth, tol_s=1.0):
    """Precision, recall and F1 per action."""
    hits = {}
    for i, _ in match_events(pred, truth, tol_s):
        hits[pred[i]["type"]] = hits.get(pred[i]["type"], 0) + 1
    out = {}
    for kind in sorted({e["type"] for e in pred} | {e["type"] for e in truth}):
        n, p, t = hits.get(kind, 0), sum(e["type"] == kind for e in pred), sum(e["type"] == kind for e in truth)
        out[kind] = dict(precision=n / p if p else 0.0, recall=n / t if t else 0.0, f1=2 * n / (p + t), truth=t,
                         predicted=p, matched=n)
    return out
