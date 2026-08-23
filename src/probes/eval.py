"""Probe metrics.

Accuracy alone is close to meaningless here, for two reasons the plan calls out:
a probe can score well on a control task made of noise (so we report
selectivity), and the target is a distribution rather than a class (so we report
calibration and whether the probe's uncertainty tracks the critics').
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def soft_cross_entropy(P: np.ndarray, Y: np.ndarray) -> float:
    """Mean CE against the soft target. The primary training-aligned metric."""
    return float(-(Y * np.log(P + 1e-12)).sum(axis=1).mean())


def top1_accuracy(P: np.ndarray, Y: np.ndarray) -> float:
    return float((P.argmax(axis=1) == Y.argmax(axis=1)).mean())


def macro_auc(P: np.ndarray, Y: np.ndarray) -> float:
    """One-vs-rest AUC against binarised soft targets, averaged over classes
    that actually occur. Classes absent from a fold are skipped rather than
    scored as 0.5, which would quietly drag the mean toward chance."""
    aucs = []
    hard = Y.argmax(axis=1)
    for k in range(Y.shape[1]):
        y = (hard == k).astype(int)
        if 0 < y.sum() < len(y):
            aucs.append(roc_auc_score(y, P[:, k]))
    return float(np.mean(aucs)) if aucs else float("nan")


def expected_calibration_error(P: np.ndarray, Y: np.ndarray, n_bins: int = 10) -> float:
    """ECE on the top-1 prediction. Low ECE is the 'confident where critics
    converge, uncertain where they split' property, measured."""
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == Y.argmax(axis=1)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def _entropy(P: np.ndarray) -> np.ndarray:
    return -(P * np.log(P + 1e-12)).sum(axis=1)


def entropy_correlation(P: np.ndarray, Y: np.ndarray) -> float:
    """Does the probe hesitate where the critics hesitate?

    This is the metric the project's soft-label design exists to move, and the
    one that distinguishes 'learned the label distribution' from 'learned the
    majority answer'. Soft-label training is reported to lift it substantially
    (Distributions In, Distributions Out, 2025)."""
    hp, hy = _entropy(P), _entropy(Y)
    if hp.std() < 1e-9 or hy.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(hp, hy)[0, 1])


def evaluate(P: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    return {
        "soft_ce": soft_cross_entropy(P, Y),
        "top1": top1_accuracy(P, Y),
        "macro_auc": macro_auc(P, Y),
        "ece": expected_calibration_error(P, Y),
        "entropy_r": entropy_correlation(P, Y),
        "n": float(len(P)),
    }


def selectivity(real: dict[str, float], control: dict[str, float]) -> dict[str, float]:
    """Real minus control-task performance (Hewitt & Liang).

    Report this next to every accuracy. A high top1 with near-zero selectivity
    means the probe is reading identity, not state.
    """
    return {
        "top1_selectivity": real["top1"] - control["top1"],
        "auc_selectivity": real["macro_auc"] - control["macro_auc"],
    }


def paired_bootstrap(
    P_a: np.ndarray, P_b: np.ndarray, Y: np.ndarray,
    metric=top1_accuracy, n_boot: int = 2000, seed: int = 0,
) -> dict[str, float]:
    """Is probe A actually better than probe B on the same rows?

    Every headline comparison in the project is paired (critic vs spoken probe
    on the same scenes; probe vs self-report on the same rows), and with only
    ~500-800 rows a raw difference in means is easy to over-read.
    """
    rng = np.random.default_rng(seed)
    n = len(Y)
    obs = metric(P_a, Y) - metric(P_b, Y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = metric(P_a[idx], Y[idx]) - metric(P_b[idx], Y[idx])
    return {
        "observed_diff": float(obs),
        "ci_lo": float(np.percentile(diffs, 2.5)),
        "ci_hi": float(np.percentile(diffs, 97.5)),
        "p_gt_zero": float((diffs > 0).mean()),
    }
