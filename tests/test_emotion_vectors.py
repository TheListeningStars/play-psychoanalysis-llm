"""Tests for Experiment 0 maths, on synthetic activations with a known answer."""
from __future__ import annotations

import numpy as np
import pytest

from src.acts.emotion_vectors import (
    build_emotion_vectors,
    neutral_components,
    remove_components,
    valence_arousal_axes,
)

RNG = np.random.default_rng(0)
D = 64


def synth(n_emotions=6, n_stories=40, d=D, shared_strength=5.0):
    """Each emotion = a private direction + a large SHARED story direction.
    Step 4 of the recipe must remove the shared part; if it does not, every
    emotion vector will look nearly identical."""
    shared = RNG.normal(size=d)
    truth = RNG.normal(size=(n_emotions, d))
    acts = {}
    for i in range(n_emotions):
        noise = RNG.normal(size=(n_stories, d)) * 0.1
        acts[f"e{i}"] = truth[i] + shared * shared_strength + noise
    return acts, truth, shared


def test_shared_direction_is_removed():
    acts, truth, shared = synth()
    ev = build_emotion_vectors(acts, layer=10, model_id="synthetic")
    sim = np.abs(ev.vectors @ shared) / (
        np.linalg.norm(ev.vectors, axis=1) * np.linalg.norm(shared)
    )
    assert sim.max() < 0.2, f"shared story direction survived: {sim.max():.3f}"


def test_recovers_relative_geometry():
    """Absolute directions shift by the centring, but the emotion-to-emotion
    similarity structure must survive -- that is what Anthropic's clustering
    result depends on."""
    acts, truth, _ = synth()
    ev = build_emotion_vectors(acts, layer=10, model_id="synthetic")
    centred = truth - truth.mean(axis=0, keepdims=True)
    tn = centred / np.linalg.norm(centred, axis=1, keepdims=True)
    got, want = ev.cosine_matrix(), tn @ tn.T
    iu = np.triu_indices_from(got, k=1)
    assert np.corrcoef(got[iu], want[iu])[0, 1] > 0.95


def test_neutral_components_are_orthonormal_and_removed():
    x = RNG.normal(size=(200, D)) @ np.diag(np.linspace(10, 0.1, D))
    pcs = neutral_components(x, var_frac=0.5)
    assert pcs.shape[0] < D
    assert np.allclose(pcs @ pcs.T, np.eye(pcs.shape[0]), atol=1e-6)
    cleaned = remove_components(x, pcs)
    assert np.abs(cleaned @ pcs.T).max() < 1e-6


def test_remove_components_preserves_shape():
    acts = RNG.normal(size=(3, 5, D))
    pcs = neutral_components(RNG.normal(size=(100, D)), 0.5)
    assert remove_components(acts, pcs).shape == acts.shape


def test_project_returns_score_per_emotion():
    acts, _, _ = synth()
    ev = build_emotion_vectors(acts, layer=10, model_id="synthetic")
    scores = ev.project(RNG.normal(size=(7, D)))
    assert scores.shape == (7, len(ev.names))
    assert np.abs(scores).max() <= 1.0 + 1e-6  # cosines


def test_project_scores_highest_on_own_emotion():
    """The real behavioural check: an activation drawn from emotion k's cluster
    should score highest on emotion k."""
    acts, _, _ = synth(shared_strength=0.0)
    ev = build_emotion_vectors(acts, layer=10, model_id="synthetic")
    hits = 0
    for i, name in enumerate(ev.names):
        scores = ev.project(acts[name].mean(axis=0))
        hits += int(np.argmax(scores) == i)
    assert hits == len(ev.names), f"only {hits}/{len(ev.names)} matched"


def test_valence_arousal_recovers_planted_axes():
    """Plant a valence gradient in the synthetic vectors and check we find it,
    mirroring the Anthropic fidelity check."""
    d = D
    val_axis = RNG.normal(size=d)
    val_axis /= np.linalg.norm(val_axis)
    names = [f"e{i}" for i in range(8)]
    vals = np.linspace(-1, 1, 8)
    acts = {
        n: val_axis * v * 3.0 + RNG.normal(size=(30, d)) * 0.3
        for n, v in zip(names, vals)
    }
    ev = build_emotion_vectors(acts, layer=10, model_id="synthetic")
    norms = {n: (float(v), 0.5) for n, v in zip(names, vals)}
    _, _, stats = valence_arousal_axes(ev, norms)
    assert stats["valence_r"] > 0.9, stats


def test_valence_arousal_needs_enough_norms():
    acts, _, _ = synth(n_emotions=6)
    ev = build_emotion_vectors(acts, layer=10, model_id="synthetic")
    with pytest.raises(ValueError):
        valence_arousal_axes(ev, {"e0": (0.1, 0.2)})
