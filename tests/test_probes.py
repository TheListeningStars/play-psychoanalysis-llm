"""Probe tests on synthetic data with a known planted answer."""
from __future__ import annotations

import numpy as np
import pytest

from src.probes.eval import (
    entropy_correlation, evaluate, expected_calibration_error,
    paired_bootstrap, selectivity, soft_cross_entropy, top1_accuracy,
)
from src.probes.train import (
    control_labels, diff_in_means, fit_soft_probe, group_folds,
)

RNG = np.random.default_rng(0)
CLASSES = ("grief", "rage", "resolve")


def planted(n=300, d=32, k=3, noise=1.0, sharp=True):
    """Each class has a direction; X = direction + noise. If sharp=False the
    targets are soft mixtures, mimicking critic disagreement."""
    dirs = RNG.normal(size=(k, d)) * 2.0
    y = RNG.integers(0, k, n)
    X = dirs[y] + RNG.normal(size=(n, d)) * noise
    Y = np.zeros((n, k))
    if sharp:
        Y[np.arange(n), y] = 1.0
    else:
        Y[:] = 0.15 / (k - 1)
        Y[np.arange(n), y] = 0.85
    return X, Y, y, dirs


def test_learns_planted_structure():
    X, Y, _, _ = planted()
    probe = fit_soft_probe(X, Y, CLASSES, l2=0.01)
    assert top1_accuracy(probe.predict_proba(X), Y) > 0.9


def test_generalizes_to_held_out():
    X, Y, _, _ = planted(n=600)
    probe = fit_soft_probe(X[:400], Y[:400], CLASSES, l2=0.1)
    assert top1_accuracy(probe.predict_proba(X[400:]), Y[400:]) > 0.85


def test_rejects_non_distribution_targets():
    X, Y, _, _ = planted()
    with pytest.raises(ValueError):
        fit_soft_probe(X, Y * 2, CLASSES)


def test_soft_targets_produce_softer_predictions():
    """The core of the design: training on distributions must yield a probe that
    is less confident than one trained on argmax of the same data."""
    X, Y_soft, _, _ = planted(noise=1.5, sharp=False)
    Y_hard = np.zeros_like(Y_soft)
    Y_hard[np.arange(len(Y_soft)), Y_soft.argmax(1)] = 1.0
    p_soft = fit_soft_probe(X, Y_soft, CLASSES, l2=0.05).predict_proba(X)
    p_hard = fit_soft_probe(X, Y_hard, CLASSES, l2=0.05).predict_proba(X)
    assert p_soft.max(axis=1).mean() < p_hard.max(axis=1).mean()


def test_entropy_correlation_tracks_disagreement():
    """Where the target is ambiguous the probe should hesitate. Build targets
    with genuinely varying entropy and check the probe reproduces the pattern."""
    d, k, n = 24, 3, 600
    dirs = RNG.normal(size=(k, d)) * 3.0
    y = RNG.integers(0, k, n)
    conf = RNG.uniform(0.4, 0.99, n)          # per-row certainty
    X = dirs[y] * conf[:, None] + RNG.normal(size=(n, d)) * 0.4
    Y = np.full((n, k), 0.0)
    for i in range(n):
        Y[i] = (1 - conf[i]) / (k - 1)
        Y[i, y[i]] = conf[i]
    probe = fit_soft_probe(X, Y, CLASSES, l2=0.01)
    assert entropy_correlation(probe.predict_proba(X), Y) > 0.3


def test_control_task_is_consistent_per_group():
    groups = np.array(["hamlet"] * 5 + ["lear"] * 5)
    Y = control_labels(groups, 3, seed=1)
    assert (Y[:5] == Y[0]).all() and (Y[5:] == Y[5]).all()


def test_selectivity_is_low_on_noise():
    """A probe on random-but-consistent labels should not beat the real task by
    much once features carry no group identity -- this is the sanity check that
    makes selectivity meaningful."""
    X, Y, _, _ = planted(n=300)
    groups = np.array([f"p{i % 10}" for i in range(300)])
    Yc = control_labels(groups, 3, seed=0)
    real = evaluate(fit_soft_probe(X, Y, CLASSES, l2=0.1).predict_proba(X), Y)
    ctrl = evaluate(fit_soft_probe(X, Yc, CLASSES, l2=0.1).predict_proba(X), Yc)
    assert selectivity(real, ctrl)["top1_selectivity"] > 0.0


def test_group_folds_never_leak_a_group():
    groups = np.array([f"play{i // 20}" for i in range(200)])
    for tr, te in group_folds(groups, n_splits=5):
        assert not (set(groups[tr]) & set(groups[te])), "a play appeared in both halves"
        assert len(tr) and len(te)


def test_group_folds_cover_every_row_exactly_once():
    groups = np.array([f"play{i // 20}" for i in range(200)])
    seen = np.concatenate([te for _, te in group_folds(groups, n_splits=5)])
    assert sorted(seen.tolist()) == list(range(200))


def test_diff_in_means_points_at_the_class():
    X, Y, _, dirs = planted(noise=0.5)
    v = diff_in_means(X, Y, 0)
    d0 = dirs[0] / np.linalg.norm(dirs[0])
    others = dirs[1:].mean(0)
    expected = d0 - others / np.linalg.norm(others)
    assert float(v @ (expected / np.linalg.norm(expected))) > 0.5


def test_diff_in_means_rejects_degenerate_split():
    X, Y, _, _ = planted()
    Y0 = np.zeros_like(Y); Y0[:, 1] = 1.0
    with pytest.raises(ValueError):
        diff_in_means(X, Y0, 0)


def test_probe_direction_is_unit_norm_in_original_space():
    X, Y, _, _ = planted()
    probe = fit_soft_probe(X, Y, CLASSES, l2=0.1)
    v = probe.direction("grief")
    assert abs(np.linalg.norm(v) - 1.0) < 1e-6 and v.shape == (X.shape[1],)


def test_ece_perfect_calibration_is_near_zero():
    n = 2000
    P = np.zeros((n, 2)); P[:, 0] = 1.0; P[:, 1] = 0.0
    Y = np.zeros((n, 2)); Y[:, 0] = 1.0
    assert expected_calibration_error(P, Y) < 0.01


def test_ece_detects_overconfidence():
    n = 1000
    P = np.full((n, 2), 0.01); P[:, 0] = 0.99
    Y = np.zeros((n, 2))
    Y[: n // 2, 0] = 1.0; Y[n // 2:, 1] = 1.0   # right only half the time
    assert expected_calibration_error(P, Y) > 0.4


def test_paired_bootstrap_detects_a_real_gap():
    X, Y, _, _ = planted(n=400, noise=0.8)
    good = fit_soft_probe(X, Y, CLASSES, l2=0.05).predict_proba(X)
    bad = RNG.dirichlet(np.ones(3), size=400)
    r = paired_bootstrap(good, bad, Y)
    assert r["observed_diff"] > 0 and r["p_gt_zero"] > 0.95 and r["ci_lo"] > 0


def test_paired_bootstrap_finds_no_gap_between_identical_probes():
    X, Y, _, _ = planted(n=300)
    P = fit_soft_probe(X, Y, CLASSES, l2=0.05).predict_proba(X)
    r = paired_bootstrap(P, P, Y)
    assert abs(r["observed_diff"]) < 1e-9 and r["ci_lo"] <= 0 <= r["ci_hi"]


def test_evaluate_returns_all_metrics():
    X, Y, _, _ = planted()
    m = evaluate(fit_soft_probe(X, Y, CLASSES, l2=0.1).predict_proba(X), Y)
    assert set(m) == {"soft_ce", "top1", "macro_auc", "ece", "entropy_r", "n"}
    assert m["soft_ce"] > 0 and 0 <= m["top1"] <= 1
