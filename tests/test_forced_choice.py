"""Forced-choice eval tests.

Most of these guard the MATCHING logic, because a badly matched counterfactual
pair silently converts this experiment into a test of sentence length.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.evals.forced_choice import (
    ForcedChoiceItem, check_matching, compare, filter_items, score_by_probe,
)

PROMPT = "HAMLET\nNot so, my lord; I am too much in the sun.\n\nKING\nHow now?\n"


def item(true_c, false_c, axis="act_hesitate", pole=-1, prompt=PROMPT):
    return ForcedChoiceItem("r1", "hamlet", "Hamlet", prompt, true_c, false_c, axis, pole)


def test_well_matched_pair_passes():
    assert check_matching(item("He turns away and says nothing further.",
                               "He draws his sword and strikes at once.")) == []


def test_length_mismatch_is_caught():
    probs = check_matching(item("He waits.",
                                "He draws his sword and strikes at once without any hesitation at all."))
    assert any("length_mismatch" in p for p in probs)


def test_unmatched_proper_noun_is_caught():
    """A name in one branch only is the classic giveaway -- the raw-logprob
    predictor would key on novelty rather than mental state."""
    probs = check_matching(item("He turns away from Gertrude slowly.",
                                "He turns toward Fortinbras slowly."))
    assert any("unmatched_names" in p for p in probs)


def test_name_present_in_prompt_is_not_flagged():
    p = "HAMLET and GERTRUDE speak. Gertrude waits.\n"
    assert check_matching(item("He turns away from Gertrude slowly and departs.",
                               "He turns toward Gertrude slowly and remains.",
                               prompt=p)) == []


def test_identical_continuations_caught():
    assert "identical" in check_matching(item("He waits.", "He waits. "))


def test_empty_continuation_caught():
    assert "empty_continuation" in check_matching(item("He waits.", "   "))


def test_bad_pole_caught():
    assert "bad_pole" in check_matching(item("He waits here.", "He strikes now.", pole=0))


def test_filter_reports_drop_reasons():
    items = [
        item("He turns away and says nothing further.", "He draws his blade and strikes now."),
        item("He waits.", "He draws his sword and strikes at once without hesitating even slightly."),
        item("He waits.", "He waits."),
    ]
    kept, reasons = filter_items(items)
    assert len(kept) == 1
    assert reasons.get("length_mismatch") == 1 and reasons.get("identical") == 1
    assert items[1].flags  # flags recorded on the dropped item for the audit trail


def test_score_by_probe_uses_shared_axis_map():
    """Critic and spoken probes must share the decision rule, so any gap comes
    from the representation and not from a bespoke threshold."""
    class FakeProbe:
        classes = ("grief", "resolve")
        def predict_proba(self, X):
            return X

    axis_map = {"act_hesitate": {"grief": -1, "resolve": +1}}
    items = [item("a b c", "d e f", pole=-1), item("a b c", "d e f", pole=+1)]
    acts = np.array([[0.9, 0.1],    # grief-dominant -> hesitates (-1)
                     [0.1, 0.9]])   # resolve-dominant -> acts (+1)
    got = score_by_probe(FakeProbe(), acts, items, axis_map)
    assert got.tolist() == [1.0, 1.0]


def test_score_by_probe_marks_wrong_predictions():
    class FakeProbe:
        classes = ("grief", "resolve")
        def predict_proba(self, X):
            return X

    axis_map = {"act_hesitate": {"grief": -1, "resolve": +1}}
    items = [item("a b c", "d e f", pole=+1)]
    acts = np.array([[0.95, 0.05]])   # says hesitate, truth is act
    assert score_by_probe(FakeProbe(), acts, items, axis_map).tolist() == [0.0]


def test_compare_pairs_and_bootstraps():
    n = 200
    rng = np.random.default_rng(0)
    good = (rng.random(n) < 0.80).astype(float)
    weak = (rng.random(n) < 0.55).astype(float)
    out = compare({"critic_probe": good, "self_report": weak}, n_boot=500)
    assert out["n_items"] == n
    key = "critic_probe_vs_self_report"
    assert out["pairwise"][key]["diff"] > 0
    assert out["pairwise"][key]["p_a_gt_b"] > 0.95


def test_compare_finds_no_gap_for_identical_predictors():
    x = np.array([1.0, 0.0, 1.0, 1.0] * 25)
    out = compare({"a": x, "b": x.copy()}, n_boot=300)
    r = out["pairwise"]["a_vs_b"]
    assert r["diff"] == 0.0 and r["ci_lo"] <= 0 <= r["ci_hi"]
