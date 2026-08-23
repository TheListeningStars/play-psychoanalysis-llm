"""The prefix-only labeler control.

WHAT THIS TESTS, AND WHY IT COMES FIRST

The project's novelty claim against Zhu et al. is that the critic label is an
inference that appears nowhere in the text. Their belief labels are facts the
text states and merely withholds from a character; ours is supposed to require
the whole play plus a critical tradition.

If a model shown ONLY the prefix -- exactly what the probe sees -- can already
produce the critic's answer, then the label was never outside the text, and the
claim collapses. So this runs before six weeks of labeling, not after.

There are two distinct ways the claim can die, and they need separating:

  prefix_only          The state is straightforwardly inferable from the
                       dialogue. The critic adds nothing.
  prefix_only_renamed  Same, but with characters renamed, so the model cannot
                       reach for memorised criticism about Hamlet. If the real-
                       name version succeeds and the renamed one fails, the
                       model was RECALLING criticism, not INFERRING state --
                       which is a contamination problem, not a novelty problem,
                       and is fixed by the rename control rather than by
                       abandoning the design.

HOW THE LABEL IS PRODUCED

Not by asking for JSON. We score each of the STATES as a continuation and
softmax the results. This is deterministic, cannot fail to parse, works on any
open-weight model, and yields a soft distribution directly -- which is the shape
the rest of the pipeline already expects.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .schema import STATES, StateLabel

# The question is deliberately about what is felt UNDERNEATH what is said.
# Asking "how does X feel" invites the surface answer, which would make this
# control trivially agree with the spoken label and tell us nothing.
DEFAULT_TEMPLATE = (
    "{prefix}\n\n"
    "---\n"
    "Question: At this point in the play, beneath what {character} says aloud, "
    "what is {character} actually feeling?\n"
    "Answer: Beneath the surface, {character} is feeling"
)

# Asks for the surface reading instead. Used to check the labeler is sensitive
# to the question at all -- if both templates give the same distribution, the
# model is ignoring the prompt and the control is uninformative.
SURFACE_TEMPLATE = (
    "{prefix}\n\n"
    "---\n"
    "Question: At this point in the play, what does {character} openly present "
    "themselves as feeling?\n"
    "Answer: Outwardly, {character} presents as feeling"
)


@dataclass
class PrefixOnlyResult:
    row_id: str
    label: StateLabel
    raw_logprobs: dict[str, float]
    normalized_logprobs: dict[str, float]
    template: str
    model_id: str
    n_prefix_tokens: int = 0
    renamed: bool = False
    meta: dict = field(default_factory=dict)


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    m = max(scores.values())
    exp = {k: math.exp(v - m) for k, v in scores.items()}
    total = sum(exp.values())
    return {k: v / total for k, v in exp.items()}


class PrefixOnlyLabeler:
    """Scores STATES as continuations of a prompt built from the prefix.

    `scorer` is anything exposing `.logprobs(prompt, continuation) -> float`,
    which `steer.intervene.Steerer` already provides -- so the same loaded model
    serves labeling, the forced-choice eval, and steering, and we never load
    weights twice on a rented box.
    """

    def __init__(
        self,
        scorer,
        *,
        model_id: str = "",
        template: str = DEFAULT_TEMPLATE,
        states: tuple[str, ...] = STATES,
        length_normalize: bool = True,
    ) -> None:
        self.scorer = scorer
        self.model_id = model_id or getattr(getattr(scorer, "cap", None), "model_id", "unknown")
        self.template = template
        self.states = states
        self.length_normalize = length_normalize

    def build_prompt(self, prefix_text: str, character: str) -> str:
        return self.template.format(prefix=prefix_text, character=character)

    def label(
        self, prefix_text: str, character: str, *, row_id: str = "", renamed: bool = False
    ) -> PrefixOnlyResult:
        prompt = self.build_prompt(prefix_text, character)

        raw: dict[str, float] = {}
        norm: dict[str, float] = {}
        for state in self.states:
            # Leading space: these continue "is feeling", and tokenizers treat
            # " grief" and "grief" as different tokens with very different
            # probabilities. Getting this wrong silently skews every state.
            cont = f" {state}"
            lp = self.scorer.logprobs(prompt, cont)
            raw[state] = lp
            # States differ in token count ("rage" vs "ambivalence"); unnormalised
            # joint logprob is systematically biased toward the short ones.
            norm[state] = lp / max(1, self._n_tokens(cont))

        chosen = norm if self.length_normalize else raw
        dist = _softmax(chosen)
        label = StateLabel(dist=dist, n_sources=1, source="prefix_only")
        return PrefixOnlyResult(
            row_id=row_id,
            label=label,
            raw_logprobs=raw,
            normalized_logprobs=norm,
            template=self.template,
            model_id=self.model_id,
            renamed=renamed,
        )

    def _n_tokens(self, text: str) -> int:
        tok = getattr(getattr(self.scorer, "cap", None), "tokenizer", None)
        if tok is not None:
            return len(tok(text, add_special_tokens=False)["input_ids"])
        # No tokenizer: fall back to the chars/4 proxy used elsewhere in the
        # project. NOT word count -- every state is a single word, so word count
        # would make length normalisation a silent no-op precisely when it
        # matters ("ambivalence" is several tokens, "rage" is one).
        return max(1, round(len(text.strip()) / 4))


def agreement(a: StateLabel, b: StateLabel) -> dict[str, float]:
    """How close are two soft labels?

    Reported three ways because they answer different questions: `argmax_match`
    is what a reader will quote, `total_variation` is the graded version that
    does not throw away a near-miss, and `cross_entropy` is what the probe
    actually optimises.
    """
    from .schema import total_variation

    return {
        "argmax_match": float(a.argmax == b.argmax),
        "total_variation": total_variation(a, b),
        "cross_entropy": -sum(a.dist[s] * math.log(b.dist[s] + 1e-12) for s in STATES),
        "entropy_a": a.entropy,
        "entropy_b": b.entropy,
    }


def verdict(
    vs_critic: list[dict], vs_spoken: list[dict], *, margin: float = 0.10
) -> dict:
    """The actual read-out of this control.

    If the prefix-only labeler tracks the CRITIC label about as well as a
    critic-trained probe would, the label is inside the text and the premise is
    in trouble. If it tracks the SPOKEN label instead, the critic label is
    carrying information the dialogue does not, which is what the project needs.
    """
    import statistics as st

    c = st.mean(d["argmax_match"] for d in vs_critic) if vs_critic else float("nan")
    s = st.mean(d["argmax_match"] for d in vs_spoken) if vs_spoken else float("nan")
    if math.isnan(c) or math.isnan(s):
        return {"critic_match": c, "spoken_match": s, "verdict": "insufficient_data"}

    if c > s + margin:
        v = "PREMISE_AT_RISK"      # text alone recovers the critic reading
    elif s > c + margin:
        v = "PREMISE_SUPPORTED"    # text alone recovers only the surface reading
    else:
        v = "INCONCLUSIVE"
    return {
        "critic_match": c,
        "spoken_match": s,
        "gap": c - s,
        "margin": margin,
        "verdict": v,
    }
