"""Experiment 4: does the state predict the action?

Framed as forced choice rather than free generation, following SimpleToM's
behaviour-prediction setup. For each scene we build the true next-action
continuation and a matched counterfactual that flips exactly one action axis,
then ask which predictor picks the true one:

  1. critic-state probe     <- the hypothesis
  2. spoken-state probe     <- the surface baseline
  3. the model's own explicit answer ("how does X feel, what will they do?")
  4. the model's raw logprob preference between the two continuations

The result we are after is 1 > 3: the probe reading the model's internals beats
the model's own self-report. That is the self-report failure the whole project
is aimed at, and it is the SimpleToM gap measured from the inside.

Matching matters more than volume here. If the counterfactual is longer, uses
rarer words, or names a character who has not appeared, the raw-logprob
predictor wins for reasons that have nothing to do with mental state, and the
whole comparison is void. `check_matching` enforces that and is deliberately
strict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ForcedChoiceItem:
    row_id: str
    play_id: str
    character: str
    prompt: str                 # dialogue prefix through the focal scene
    true_cont: str
    false_cont: str
    axis: str                   # which ACTION_AXES entry was flipped
    true_pole: int              # -1 or +1
    provenance: str = ""        # "stage:1.2.159" or "hand"
    flags: list[str] = field(default_factory=list)


_WORD = re.compile(r"[a-z']+")


def _words(s: str) -> list[str]:
    return _WORD.findall(s.lower())


def check_matching(
    item: ForcedChoiceItem,
    *,
    max_len_ratio: float = 1.35,
    max_new_names: int = 0,
) -> list[str]:
    """Return a list of problems. Empty means the pair is usable.

    Every check here corresponds to a way the raw-logprob predictor could win
    without any mental-state reasoning.
    """
    problems = []
    tw, fw = _words(item.true_cont), _words(item.false_cont)
    if not tw or not fw:
        problems.append("empty_continuation")
        return problems

    ratio = max(len(tw), len(fw)) / max(1, min(len(tw), len(fw)))
    if ratio > max_len_ratio:
        problems.append(f"length_mismatch({len(tw)}v{len(fw)})")

    # Proper nouns appearing in only one branch are a giveaway.
    caps = lambda s: {w for w in re.findall(r"\b[A-Z][a-z]{2,}\b", s)}
    prompt_names = caps(item.prompt)
    new_true = caps(item.true_cont) - prompt_names
    new_false = caps(item.false_cont) - prompt_names
    if len(new_true ^ new_false) > max_new_names:
        problems.append(f"unmatched_names({sorted(new_true ^ new_false)})")

    if item.true_cont.strip() == item.false_cont.strip():
        problems.append("identical")
    if item.true_pole not in (-1, 1):
        problems.append("bad_pole")
    return problems


def filter_items(items: list[ForcedChoiceItem]) -> tuple[list[ForcedChoiceItem], dict[str, int]]:
    """Keep only well-matched pairs, and report why the rest were dropped.

    The drop reasons go in the paper: a high drop rate on one axis tells us that
    axis cannot be tested fairly.
    """
    kept, reasons = [], {}
    for it in items:
        probs = check_matching(it)
        if probs:
            for p in probs:
                key = p.split("(")[0]
                reasons[key] = reasons.get(key, 0) + 1
            it.flags = probs
        else:
            kept.append(it)
    return kept, reasons


def score_by_logprob(steerer, items: list[ForcedChoiceItem], *, length_normalize: bool = True) -> np.ndarray:
    """Predictor 4. Returns +1 where the model prefers the true continuation.

    Length-normalised by default: even after matching, a couple of extra tokens
    systematically lowers a sum of log-probs, and that bias would masquerade as
    a preference.
    """
    out = []
    for it in items:
        lt = steerer.logprobs(it.prompt, it.true_cont)
        lf = steerer.logprobs(it.prompt, it.false_cont)
        if length_normalize:
            lt /= max(1, len(_words(it.true_cont)))
            lf /= max(1, len(_words(it.false_cont)))
        out.append(1.0 if lt > lf else 0.0)
    return np.array(out)


def score_by_probe(
    probe, acts: np.ndarray, items: list[ForcedChoiceItem], axis_map: dict[str, dict[str, int]]
) -> np.ndarray:
    """Predictors 1 and 2.

    `axis_map` says how a state distribution votes on an action axis, e.g.
    {"act_hesitate": {"grief": -1, "resolve": +1, ...}}. The mapping is fixed in
    advance and shared by the critic and spoken probes, so any difference
    between them comes from the probe, not from a bespoke decision rule.
    """
    P = probe.predict_proba(acts)
    out = []
    for i, it in enumerate(items):
        votes = axis_map.get(it.axis, {})
        score = sum(P[i, probe.classes.index(s)] * w for s, w in votes.items()
                    if s in probe.classes)
        pred = 1 if score >= 0 else -1
        out.append(1.0 if pred == it.true_pole else 0.0)
    return np.array(out)


def accuracy(correct: np.ndarray) -> float:
    return float(correct.mean())


def compare(predictors: dict[str, np.ndarray], *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired comparison across predictors on the SAME items.

    With only a few hundred items, an unpaired difference of a few points is
    not readable; the bootstrap is over items, preserving the pairing.
    """
    rng = np.random.default_rng(seed)
    names = list(predictors)
    n = len(next(iter(predictors.values())))
    accs = {k: accuracy(v) for k, v in predictors.items()}

    pairs = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            diffs = np.empty(n_boot)
            for j in range(n_boot):
                idx = rng.integers(0, n, n)
                diffs[j] = predictors[a][idx].mean() - predictors[b][idx].mean()
            pairs[f"{a}_vs_{b}"] = {
                "diff": accs[a] - accs[b],
                "ci_lo": float(np.percentile(diffs, 2.5)),
                "ci_hi": float(np.percentile(diffs, 97.5)),
                "p_a_gt_b": float((diffs > 0).mean()),
            }
    return {"accuracy": accs, "n_items": n, "pairwise": pairs}
