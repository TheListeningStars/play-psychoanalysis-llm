"""Experiment 0: rebuild Anthropic-style emotion vectors on our open-weight models.

Recipe from Anthropic (2026), "Emotion Concepts and their Function in a Large
Language Model":
  1. generate short stories, N per emotion, across many topics
  2. average residual-stream activations across token positions within a story
  3. average those per emotion
  4. subtract the mean activation across ALL emotions (removes the shared
     "this is a short story" direction)
  5. project out the principal components covering 50% of variance on neutral
     text (removes generic register/format confounds)

Two reasons this comes first in the project:
  * it is the LOCAL-hypothesis baseline that every later result is measured
    against -- if these off-the-shelf vectors already separate critic-inferred
    from spoken emotion on plays, the criticism-gathering was unnecessary;
  * it shakes out the whole activation stack before any labelled data exists.

Fidelity check: Anthropic report valence r=0.81 and arousal r=0.66 against human
norms. If our replication lands far from that, the plumbing is wrong.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EmotionVectors:
    """One direction per emotion, at one layer."""

    names: tuple[str, ...]
    vectors: np.ndarray  # [n_emotions, d_model]
    layer: int
    model_id: str
    neutral_pcs: np.ndarray | None = None  # [k, d_model] removed from the space

    def project(self, acts: np.ndarray) -> np.ndarray:
        """Score activations against every emotion direction.

        acts: [..., d_model] -> [..., n_emotions]. Cosine rather than raw dot,
        so scores are comparable across layers whose residual norms differ by
        orders of magnitude.
        """
        a = acts
        if self.neutral_pcs is not None:
            a = remove_components(a, self.neutral_pcs)
        a_n = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
        v_n = self.vectors / (np.linalg.norm(self.vectors, axis=-1, keepdims=True) + 1e-8)
        return a_n @ v_n.T

    def cosine_matrix(self) -> np.ndarray:
        """Emotion-to-emotion similarity. Anthropic found intuitive clustering
        (fear near anxiety); if ours is unstructured, something is broken."""
        v = self.vectors / (np.linalg.norm(self.vectors, axis=1, keepdims=True) + 1e-8)
        return v @ v.T


def remove_components(acts: np.ndarray, comps: np.ndarray) -> np.ndarray:
    """Project `acts` onto the orthogonal complement of `comps` (row vectors).

    Assumes comps are orthonormal, which `neutral_components` guarantees.
    """
    flat = acts.reshape(-1, acts.shape[-1])
    flat = flat - (flat @ comps.T) @ comps
    return flat.reshape(acts.shape)


def neutral_components(neutral_acts: np.ndarray, var_frac: float = 0.5) -> np.ndarray:
    """Principal components covering `var_frac` of variance on neutral text.

    Anthropic project these out to suppress confounds that ride along with the
    story format rather than the emotion.
    """
    x = neutral_acts.reshape(-1, neutral_acts.shape[-1])
    x = x - x.mean(axis=0, keepdims=True)
    # SVD on the centred matrix; rows of Vt are the components.
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    var = s**2
    keep = int(np.searchsorted(np.cumsum(var) / var.sum(), var_frac) + 1)
    return vt[:keep]


def build_emotion_vectors(
    story_acts: dict[str, np.ndarray],
    *,
    layer: int,
    model_id: str,
    neutral_acts: np.ndarray | None = None,
    var_frac: float = 0.5,
) -> EmotionVectors:
    """story_acts: emotion -> [n_stories, d_model], already averaged over the
    token positions within each story."""
    names = tuple(sorted(story_acts))
    per_emotion = np.stack([story_acts[e].mean(axis=0) for e in names])
    # Step 4: remove what all emotions share.
    per_emotion = per_emotion - per_emotion.mean(axis=0, keepdims=True)

    pcs = None
    if neutral_acts is not None:
        pcs = neutral_components(neutral_acts, var_frac)
        per_emotion = remove_components(per_emotion, pcs)

    return EmotionVectors(names, per_emotion, layer, model_id, pcs)


def valence_arousal_axes(
    ev: EmotionVectors, norms: dict[str, tuple[float, float]]
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Fit valence and arousal axes by regressing emotion vectors on human norms.

    Returns (valence_axis, arousal_axis, {"valence_r":…, "arousal_r":…}). The
    correlations are the fidelity check against Anthropic's r=0.81 / r=0.66.
    """
    usable = [e for e in ev.names if e in norms]
    if len(usable) < 3:
        raise ValueError(f"need >=3 emotions with norms, got {len(usable)}")
    idx = [ev.names.index(e) for e in usable]
    v = ev.vectors[idx]
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
    targets = np.array([norms[e] for e in usable])  # [n, 2]

    axes, stats = [], {}
    for j, label in enumerate(("valence", "arousal")):
        y = targets[:, j] - targets[:, j].mean()
        axis = y @ v                      # least-squares direction on unit vectors
        axis /= np.linalg.norm(axis) + 1e-8
        pred = v @ axis
        # A norms dict can carry a constant dimension (every emotion given the
        # same arousal); corrcoef would divide by zero and return nan silently.
        stats[f"{label}_r"] = (
            float(np.corrcoef(pred, y)[0, 1]) if y.std() > 1e-9 and pred.std() > 1e-9
            else float("nan")
        )
        axes.append(axis)
    return axes[0], axes[1], stats
