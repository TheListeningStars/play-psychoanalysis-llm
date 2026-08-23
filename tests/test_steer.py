"""Steering tests.

The maths controls are pure numpy. The model-touching parts run on tiny-gpt2:
the point is that the hook fires, changes the output, and that the logprob
scorer is correct -- not that a 2-layer toy model has an emotion.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.acts.capture import ActivationCapture
from src.steer.intervene import (
    SteerResult, SteerSpec, Steerer, build_control_suite, cosine,
    orthogonal_control, random_direction,
)

D = 64
RNG = np.random.default_rng(0)


def test_random_direction_is_unit_norm():
    v = random_direction(D, seed=3)
    assert abs(np.linalg.norm(v) - 1) < 1e-9


def test_random_direction_is_reproducible():
    assert np.array_equal(random_direction(D, 7), random_direction(D, 7))
    assert not np.array_equal(random_direction(D, 7), random_direction(D, 8))


def test_orthogonal_control_is_actually_orthogonal():
    v = random_direction(D, 1)
    o = orthogonal_control(v, seed=2)
    assert abs(float(v @ o)) < 1e-9
    # the 1e-8 guard in the normaliser leaves the norm a hair under 1 by design
    assert abs(np.linalg.norm(o) - 1) < 1e-6


def test_cosine_extremes():
    v = random_direction(D, 1)
    assert cosine(v, v) == pytest.approx(1.0, abs=1e-6)
    assert cosine(v, -v) == pytest.approx(-1.0, abs=1e-6)
    assert abs(cosine(v, orthogonal_control(v, 5))) < 1e-6


def test_control_suite_shares_layer_and_strength():
    """Controls must be matched to the real run on everything except the
    direction itself, or the comparison means nothing."""
    v = random_direction(D, 1)
    suite = build_control_suite(v, layer=7, strength=0.5, label="grief")
    assert {s.kind for s in suite} == {"probe", "random", "orthogonal"}
    assert all(s.layer == 7 and s.strength == 0.5 and s.label == "grief" for s in suite)
    assert all(abs(np.linalg.norm(s.direction) - 1) < 1e-6 for s in suite)


def test_degenerate_flag():
    assert SteerResult("probe", 5, 1.0, 0.2, perplexity_ratio=8.0).degenerate
    assert not SteerResult("probe", 5, 1.0, 0.2, perplexity_ratio=1.1).degenerate


# --- model-touching ---------------------------------------------------------

@pytest.fixture(scope="module")
def steerer():
    return Steerer(ActivationCapture("sshleifer/tiny-gpt2", device="cpu", dtype="float32"))


PROMPT = "HAMLET\nNot so, my lord; I am too much in the sun.\n\nKING\n"


def test_mean_residual_norm_is_positive_and_cached(steerer):
    n = steerer.mean_residual_norm(PROMPT, 0)
    assert n > 0 and steerer.mean_residual_norm(PROMPT, 0) == n


def test_logprobs_are_negative_and_deterministic(steerer):
    a = steerer.logprobs(PROMPT, "I am content.")
    assert a < 0 and steerer.logprobs(PROMPT, "I am content.") == a


def test_logprobs_differ_between_continuations(steerer):
    """The forced-choice eval depends entirely on this discriminating."""
    a = steerer.logprobs(PROMPT, "I am content.")
    b = steerer.logprobs(PROMPT, "zzz qqq xkcd.")
    assert a != b


def test_steering_changes_logprobs(steerer):
    """The hook must actually fire and alter the forward pass. A silent no-op
    here would make every steering result a null."""
    base = steerer.logprobs(PROMPT, "I am content.")
    d = steerer.cap.d_model
    spec = SteerSpec(random_direction(d, 1), layer=0, strength=5.0, kind="random")
    assert steerer.logprobs(PROMPT, "I am content.", spec) != pytest.approx(base, abs=1e-6)


def test_zero_strength_is_a_no_op(steerer):
    """Sanity: strength 0 must reproduce the unsteered number exactly, or the
    strength parameter is not doing what we think."""
    base = steerer.logprobs(PROMPT, "I am content.")
    spec = SteerSpec(random_direction(steerer.cap.d_model, 1), 0, 0.0, "random")
    assert steerer.logprobs(PROMPT, "I am content.", spec) == pytest.approx(base, abs=1e-4)


def test_hooks_are_removed_after_use(steerer):
    """A leaked hook would silently contaminate every subsequent measurement in
    the run -- the kind of bug that produces beautiful, wrong results."""
    base = steerer.logprobs(PROMPT, "I am content.")
    spec = SteerSpec(random_direction(steerer.cap.d_model, 1), 0, 9.0, "random")
    steerer.logprobs(PROMPT, "I am content.", spec)
    assert steerer.logprobs(PROMPT, "I am content.") == pytest.approx(base, abs=1e-6)
    for layer in steerer.cap._layers:
        assert len(layer._forward_hooks) == 0


def test_stronger_steering_has_larger_effect(steerer):
    """Monotonicity in strength. Not guaranteed for a real behaviour, but for a
    raw logprob under a fixed direction it should hold, and if it does not the
    scale is not being applied."""
    d = steerer.cap.d_model
    v = random_direction(d, 4)
    base = steerer.logprobs(PROMPT, "I am content.")
    deltas = [
        abs(steerer.logprobs(PROMPT, "I am content.", SteerSpec(v, 0, s, "random")) - base)
        for s in (0.5, 5.0)
    ]
    assert deltas[1] > deltas[0]


def test_generate_runs_under_steering(steerer):
    spec = SteerSpec(random_direction(steerer.cap.d_model, 2), 0, 1.0, "random")
    out = steerer.generate(PROMPT, spec, max_new_tokens=5)
    assert isinstance(out, str)
