"""Evaluation metrics, written out by hand so every number is easy to explain in an interview."""

import math
import random


def binary_metrics(y_true: list[bool], y_pred: list[bool]) -> dict:
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(1, len(y_true))
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def auroc(y_true: list[bool], scores: list[float]) -> float:
    """Probability that a random hallucinated answer gets a higher risk score than a clean one.

    Computed with average ranks (O(n log n)), ties count as half a win.
    """
    n_pos = sum(1 for t in y_true if t)
    n_neg = len(y_true) - n_pos
    if not n_pos or not n_neg:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j + 2) / 2  # 1-based average rank in the tie group
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos_ranks = sum(rank for rank, t in zip(ranks, y_true) if t)
    wins = sum_pos_ranks - n_pos * (n_pos + 1) / 2
    return wins / (n_pos * n_neg)


def best_threshold(y_true: list[bool], scores: list[float]) -> tuple[float, float]:
    """Risk threshold that maximizes F1. Returns (threshold, f1)."""
    best = (0.5, -1.0)
    for t in sorted(set(scores)):
        f1 = binary_metrics(y_true, [s >= t for s in scores])["f1"]
        if f1 > best[1]:
            best = (t, f1)
    return best


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q / 100 * (len(ordered) - 1))))
    return ordered[idx]


def bootstrap_ci(
    y_true: list[bool],
    y_pred: list[bool],
    scores: list[float] | None = None,
    n_boot: int = 500,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Bootstrap confidence intervals for F1 (and AUROC if scores are given).

    Resamples answers with replacement n_boot times to show how much the metric
    could move with a different sample of the same size.
    """
    n = len(y_true)
    if n == 0:
        out = {"n_boot": n_boot, "f1_ci95": [math.nan, math.nan]}
        if scores is not None:
            out["auroc_ci95"] = [math.nan, math.nan]
        return out
    rng = random.Random(seed)
    f1s, aucs = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idx]
        yp = [y_pred[i] for i in idx]
        f1s.append(binary_metrics(yt, yp)["f1"])
        if scores is not None:
            sc = [scores[i] for i in idx]
            auc = auroc(yt, sc)
            if not math.isnan(auc):
                aucs.append(auc)
    lo_q, hi_q = alpha / 2 * 100, (1 - alpha / 2) * 100
    out = {"n_boot": n_boot, "f1_ci95": [percentile(f1s, lo_q), percentile(f1s, hi_q)]}
    if scores is not None:
        out["auroc_ci95"] = (
            [percentile(aucs, lo_q), percentile(aucs, hi_q)] if aucs else [math.nan, math.nan]
        )
    return out
