"""Prefix-only labeler + rename control tests.

The labeler is tested against a FAKE scorer with a planted answer, so we test
our logic rather than a toy model's opinions about Hamlet.
"""
from __future__ import annotations

import math

import pytest

from src.controls.rename import (
    build_mapping, leakage_check, rename_text, _apply_case,
)
from src.labels.prefix_only import (
    DEFAULT_TEMPLATE, SURFACE_TEMPLATE, PrefixOnlyLabeler, agreement, verdict,
)
from src.labels.schema import STATES, StateLabel


class FakeScorer:
    """Returns a high logprob for `favour`, low for everything else."""

    def __init__(self, favour="grief", n_tokens=1):
        self.favour = favour
        self.calls = []
        self._n = n_tokens

    def logprobs(self, prompt, continuation):
        self.calls.append((prompt, continuation))
        return -1.0 if continuation.strip() == self.favour else -8.0


def test_labels_the_favoured_state():
    lab = PrefixOnlyLabeler(FakeScorer("grief"), model_id="fake")
    res = lab.label("PREFIX", "Hamlet")
    assert res.label.argmax == "grief"
    assert res.label.source == "prefix_only"


def test_scores_every_state_exactly_once():
    s = FakeScorer()
    PrefixOnlyLabeler(s, model_id="fake").label("PREFIX", "Hamlet")
    scored = [c.strip() for _, c in s.calls]
    assert sorted(scored) == sorted(STATES)


def test_continuations_carry_a_leading_space():
    """' grief' and 'grief' are different tokens with very different
    probabilities; dropping the space would skew every state."""
    s = FakeScorer()
    PrefixOnlyLabeler(s, model_id="fake").label("PREFIX", "Hamlet")
    assert all(c.startswith(" ") for _, c in s.calls)


def test_distribution_is_valid():
    res = PrefixOnlyLabeler(FakeScorer(), model_id="fake").label("PREFIX", "Hamlet")
    assert math.isclose(sum(res.label.dist.values()), 1.0, abs_tol=1e-6)
    assert all(v >= 0 for v in res.label.dist.values())
    assert set(res.label.dist) == set(STATES)


def test_prompt_contains_prefix_and_character():
    lab = PrefixOnlyLabeler(FakeScorer(), model_id="fake")
    p = lab.build_prompt("SOME PREFIX TEXT", "Ophelia")
    assert "SOME PREFIX TEXT" in p and "Ophelia" in p


def test_default_template_asks_beneath_the_surface():
    """Asking 'how does X feel' invites the surface answer and would make this
    control agree with the spoken label for trivial reasons."""
    assert "beneath" in DEFAULT_TEMPLATE.lower()
    assert "openly" in SURFACE_TEMPLATE.lower() or "outwardly" in SURFACE_TEMPLATE.lower()


def test_templates_produce_different_prompts():
    a = PrefixOnlyLabeler(FakeScorer(), template=DEFAULT_TEMPLATE).build_prompt("P", "X")
    b = PrefixOnlyLabeler(FakeScorer(), template=SURFACE_TEMPLATE).build_prompt("P", "X")
    assert a != b


class _FakeTok:
    """Char-per-token, so state length differences are visible."""
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.strip())))}


class _FakeCap:
    tokenizer = _FakeTok()
    model_id = "fake"


def test_length_normalization_changes_ranking_when_it_should():
    """A long state name accumulating more negative logprob must not lose for
    that reason alone. Without normalisation the shortest state always wins."""
    class LenScorer:
        cap = _FakeCap()
        def logprobs(self, prompt, cont):
            return -2.0 * len(cont.strip())   # cost grows with length

    raw = PrefixOnlyLabeler(LenScorer(), length_normalize=False).label("P", "X")
    normed = PrefixOnlyLabeler(LenScorer(), length_normalize=True).label("P", "X")
    # unnormalised: the shortest state name wins purely on length
    assert raw.label.argmax == min(STATES, key=len)
    # normalised: the length bias is removed, so it is a near-tie, not a
    # length ranking
    spread = max(normed.label.dist.values()) - min(normed.label.dist.values())
    assert spread < 1e-6, f"length bias survived normalisation: {spread}"


def test_no_tokenizer_fallback_is_not_a_no_op():
    """Guards the defect this test originally exposed: falling back to word
    count made normalisation do nothing, since every state is one word."""
    lab = PrefixOnlyLabeler(FakeScorer(), model_id="fake")
    assert lab._n_tokens(" ambivalence") > lab._n_tokens(" rage")


def test_result_records_provenance():
    res = PrefixOnlyLabeler(FakeScorer(), model_id="m1").label("P", "X", row_id="r9", renamed=True)
    assert res.row_id == "r9" and res.model_id == "m1" and res.renamed is True
    assert set(res.raw_logprobs) == set(STATES)


# --- agreement / verdict ----------------------------------------------------

def test_agreement_identical_labels():
    a = StateLabel({"grief": 1.0})
    got = agreement(a, a)
    assert got["argmax_match"] == 1.0
    assert got["total_variation"] == pytest.approx(0.0, abs=1e-9)


def test_agreement_opposite_labels():
    a = StateLabel({"grief": 1.0})
    b = StateLabel({"rage": 1.0})
    got = agreement(a, b)
    assert got["argmax_match"] == 0.0 and got["total_variation"] == pytest.approx(1.0)


def test_verdict_flags_premise_at_risk():
    """Prefix alone recovering the critic reading is the outcome that would
    invalidate the project's novelty claim."""
    v = verdict([{"argmax_match": 1.0}] * 10, [{"argmax_match": 0.0}] * 10)
    assert v["verdict"] == "PREMISE_AT_RISK"


def test_verdict_supports_premise_when_only_surface_is_recoverable():
    v = verdict([{"argmax_match": 0.1}] * 10, [{"argmax_match": 0.9}] * 10)
    assert v["verdict"] == "PREMISE_SUPPORTED"


def test_verdict_inconclusive_inside_margin():
    v = verdict([{"argmax_match": 0.5}] * 10, [{"argmax_match": 0.52}] * 10)
    assert v["verdict"] == "INCONCLUSIVE"


def test_verdict_handles_no_data():
    assert verdict([], [])["verdict"] == "insufficient_data"


# --- rename control ---------------------------------------------------------

def test_rename_replaces_whole_words_only():
    out = rename_text("Hamlet spoke to Hamlets and hamlet.", {"Hamlet": "Alden"})
    assert "Alden spoke to" in out
    assert "Hamlets" in out          # not a whole-word match


def test_rename_preserves_case_convention():
    """Speaker lines render upper-case, dialogue title-case. Losing that hands
    the model an obvious tell."""
    assert rename_text("HAMLET", {"Hamlet": "Alden"}) == "ALDEN"
    assert rename_text("Hamlet", {"Hamlet": "Alden"}) == "Alden"


def test_rename_handles_possessive():
    assert "Alden's" in rename_text("Hamlet's father", {"Hamlet": "Alden"})


def test_longer_names_replaced_first():
    """Otherwise 'Henry' eats the prefix of 'Henry Bolingbroke'."""
    out = rename_text("Henry Bolingbroke and Henry",
                      {"Henry Bolingbroke": "Alden Corwin", "Henry": "Brenna"})
    assert "Alden Corwin" in out and "Brenna" in out
    assert "Alden Corwin and Brenna" == out.strip()


def test_leakage_check_catches_survivor():
    """A single surviving original name restores the memorisation shortcut and
    silently invalidates the whole control."""
    assert leakage_check("Alden spoke to Ophelia.", ["Hamlet", "Ophelia"]) == ["Ophelia"]
    assert leakage_check("Alden spoke to Delia.", ["Hamlet", "Ophelia"]) == []


def test_build_mapping_is_deterministic_and_injective():
    labels = {f"c{i}": f"Name{i}" for i in range(20)}
    m1 = build_mapping(labels, seed=3)
    m2 = build_mapping(labels, seed=3)
    assert m1 == m2
    assert len(set(m1.values())) == len(m1)


def test_apply_case():
    assert _apply_case("HAMLET", "Alden") == "ALDEN"
    assert _apply_case("hamlet", "Alden") == "alden"
    assert _apply_case("Hamlet", "Alden") == "Alden"
