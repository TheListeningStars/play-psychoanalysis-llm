"""Linear probes trained against SOFT targets.

Critics disagree, and the disagreement is signal rather than noise: 3-of-4
critics saying grief is a different epistemic object from 4-of-4. Training
against the endorsement distribution (rather than its argmax) is what gives the
probe the property the project wants -- confident where critics converge,
uncertain where they split.

sklearn's LogisticRegression only accepts hard labels, so this is a direct
implementation of multinomial cross-entropy with soft targets and an analytic
gradient, optimised with L-BFGS. Deterministic, no learning-rate tuning, and no
torch dependency on the analysis path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _obj(theta, X, Y, l2, n_feat, n_cls, sample_weight):
    W = theta[: n_feat * n_cls].reshape(n_feat, n_cls)
    b = theta[n_feat * n_cls:]
    P = _softmax(X @ W + b)
    logP = np.log(P + 1e-12)
    sw = sample_weight[:, None]
    loss = -(sw * Y * logP).sum() / sample_weight.sum()
    loss += l2 * (W**2).sum()          # bias deliberately unpenalised

    G = (sw * (P - Y)) / sample_weight.sum()
    gW = X.T @ G + 2 * l2 * W
    gb = G.sum(axis=0)
    return loss, np.concatenate([gW.ravel(), gb])


@dataclass
class SoftProbe:
    W: np.ndarray            # [d, n_classes]
    b: np.ndarray            # [n_classes]
    classes: tuple[str, ...]
    mu: np.ndarray           # standardisation, fitted on train only
    sigma: np.ndarray
    l2: float
    layer: int | None = None
    position: str | None = None

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mu) / self.sigma
        return _softmax(Xs @ self.W + self.b)

    def direction(self, cls: str) -> np.ndarray:
        """The probe weight direction for one state, in the ORIGINAL activation
        space (undoing standardisation).

        This is one of the two candidate steering directions in Experiment 5.
        The other is difference-in-means. They are kept separate on purpose:
        `Perfect Detection, Failed Control` (2026) found the direction that
        detects a behaviour and the one that controls it can be ~83 degrees
        apart, so we must not assume this vector steers anything.
        """
        w = self.W[:, self.classes.index(cls)] / self.sigma
        return w / (np.linalg.norm(w) + 1e-8)


def fit_soft_probe(
    X: np.ndarray,
    Y: np.ndarray,
    classes: tuple[str, ...],
    *,
    l2: float = 1.0,
    sample_weight: np.ndarray | None = None,
    layer: int | None = None,
    position: str | None = None,
) -> SoftProbe:
    """X: [n, d] activations. Y: [n, n_classes] rows summing to 1."""
    if not np.allclose(Y.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Y rows must be probability distributions")
    n, d = X.shape
    k = Y.shape[1]
    sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)

    mu = X.mean(axis=0)
    sigma = X.std(axis=0) + 1e-6
    Xs = (X - mu) / sigma

    theta0 = np.zeros(d * k + k)
    res = minimize(
        _obj, theta0, args=(Xs, Y, l2, d, k, sw),
        jac=True, method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    W = res.x[: d * k].reshape(d, k)
    b = res.x[d * k:]
    return SoftProbe(W, b, classes, mu, sigma, l2, layer, position)


def diff_in_means(X: np.ndarray, Y: np.ndarray, cls_idx: int, *, thresh: float = 0.5) -> np.ndarray:
    """Difference-in-means direction for one class.

    The recipe behind Anthropic's persona vectors and Arditi et al.'s refusal
    direction. Kept alongside the probe direction because the two can disagree,
    and Experiment 5 needs both.
    """
    pos = Y[:, cls_idx] >= thresh
    if pos.sum() == 0 or (~pos).sum() == 0:
        raise ValueError(f"class {cls_idx} has no usable split at thresh={thresh}")
    v = X[pos].mean(axis=0) - X[~pos].mean(axis=0)
    return v / (np.linalg.norm(v) + 1e-8)


def group_folds(groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split BY PLAY, never by scene.

    A scene-level split would let the probe memorise a play from its training
    half and 'predict' its test half, which is exactly the failure mode the
    contamination controls exist to rule out.
    """
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups.tolist())))
    rng.shuffle(uniq)
    chunks = np.array_split(uniq, min(n_splits, len(uniq)))
    folds = []
    for held in chunks:
        te = np.isin(groups, held)
        folds.append((np.where(~te)[0], np.where(te)[0]))
    return folds


def control_labels(groups: np.ndarray, n_classes: int, seed: int = 0) -> np.ndarray:
    """Hewitt & Liang control task: a random but CONSISTENT label per group.

    A probe can score well on nothing at all, so raw accuracy is uninterpretable
    on its own. Selectivity (real accuracy minus control accuracy) is the number
    that actually means something, and every reported accuracy should carry it.
    """
    rng = np.random.default_rng(seed)
    assign = {g: rng.integers(n_classes) for g in sorted(set(groups.tolist()))}
    Y = np.zeros((len(groups), n_classes))
    for i, g in enumerate(groups):
        Y[i, assign[g]] = 1.0
    return Y
