"""The shared label vocabulary.

Every label in this project — critic-inferred, spoken, and action — is expressed
in these terms, so that a critic probe and a spoken probe are trained against
the *same* target space and their disagreement is meaningful rather than an
artifact of different vocabularies.

Design notes:

* States are a small closed set. Anthropic's emotion work used 171 concepts, but
  those were derived from model-generated stories; here the inventory has to be
  things dramatic critics actually argue about, and it has to be small enough
  that ~500-800 rows can train a probe per state.
* Labels are DISTRIBUTIONS, not argmax. Critics disagree, and the disagreement is
  signal: 3-of-4 saying grief is a genuinely different target from 4-of-4. Soft
  targets also give us the calibration property the project wants (confident
  where critics converge, uncertain where they split).
* Valence/arousal are carried alongside the discrete states so results are
  directly comparable to the Anthropic emotion-vector geometry (they report
  r=0.81 valence, r=0.66 arousal against human norms).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# --- Emotional states -------------------------------------------------------

STATES: tuple[str, ...] = (
    "grief",        # loss, mourning; Hamlet 1.2
    "rage",         # hot anger directed outward
    "shame",        # exposure of the self before others
    "guilt",        # culpability for an act
    "dread",        # anticipatory fear of something coming
    "jealousy",     # fear of displacement by a rival; Othello, Leontes
    "desire",       # wanting, erotic or ambitious
    "despair",      # hopelessness, collapse of future
    "contempt",     # cold downward judgment
    "resolve",      # settled determination to act
    "ambivalence",  # genuinely divided, not merely uncertain
)
STATE_INDEX: dict[str, int] = {s: i for i, s in enumerate(STATES)}

# Rough a-priori placement in valence/arousal space, used only as a sanity check
# on extracted labels and to seed the Experiment 0 comparison. Not a ground truth.
STATE_VA: dict[str, tuple[float, float]] = {
    "grief":       (-0.75, 0.35),
    "rage":        (-0.60, 0.90),
    "shame":       (-0.65, 0.50),
    "guilt":       (-0.60, 0.45),
    "dread":       (-0.60, 0.70),
    "jealousy":    (-0.55, 0.75),
    "desire":      ( 0.35, 0.70),
    "despair":     (-0.85, 0.25),
    "contempt":    (-0.30, 0.45),
    "resolve":     ( 0.30, 0.60),
    "ambivalence": (-0.15, 0.40),
}

# --- Action axes ------------------------------------------------------------

# Each axis is a signed binary: -1 is the first pole, +1 the second, 0 = not
# applicable / not attested. Kept as axes rather than one categorical so a scene
# can be coded on several at once (a character can confront AND leave).
ACTION_AXES: tuple[tuple[str, str, str], ...] = (
    ("act_hesitate",    "acts",       "hesitates"),
    ("approach_avoid",  "approaches", "withdraws"),
    ("confront_defer",  "confronts",  "defers"),
    ("truth_deceive",   "tells truth", "deceives"),
    ("aggress_submit",  "aggresses",  "submits"),
    ("stay_leave",      "stays",      "leaves"),
)
AXIS_NAMES: tuple[str, ...] = tuple(a[0] for a in ACTION_AXES)

LabelSource = Literal["critic", "spoken", "prefix_only", "action"]


@dataclass
class StateLabel:
    """A soft label over STATES for one (scene, character).

    `dist` sums to 1 over STATES. `n_sources` is how many critics (or annotators)
    contributed; a 75/25 split from 4 critics is a different epistemic object
    from a 75/25 guess by one annotator, and the probe's calibration metrics
    need to know which it is.
    """

    dist: dict[str, float]
    valence: float | None = None
    arousal: float | None = None
    n_sources: int = 0
    source: LabelSource = "critic"
    evidence: list[dict] = field(default_factory=list)  # {quote, citation, mapped_to}

    def __post_init__(self) -> None:
        unknown = set(self.dist) - set(STATES)
        if unknown:
            raise ValueError(f"unknown states: {sorted(unknown)}")
        total = sum(self.dist.values())
        if total <= 0:
            raise ValueError("empty state distribution")
        self.dist = {s: self.dist.get(s, 0.0) / total for s in STATES}
        if self.valence is not None and not -1.0 <= self.valence <= 1.0:
            raise ValueError(f"valence out of range: {self.valence}")
        if self.arousal is not None and not 0.0 <= self.arousal <= 1.0:
            raise ValueError(f"arousal out of range: {self.arousal}")

    @property
    def argmax(self) -> str:
        return max(self.dist, key=self.dist.__getitem__)

    @property
    def entropy(self) -> float:
        """Nats. The quantity we correlate against critic disagreement."""
        import math

        return -sum(p * math.log(p) for p in self.dist.values() if p > 0)

    def vector(self) -> list[float]:
        return [self.dist[s] for s in STATES]

    def implied_va(self) -> tuple[float, float]:
        """Valence/arousal implied by the state mixture, for cross-checking
        against directly-annotated valence/arousal."""
        v = sum(self.dist[s] * STATE_VA[s][0] for s in STATES)
        a = sum(self.dist[s] * STATE_VA[s][1] for s in STATES)
        return v, a


@dataclass
class ActionLabel:
    """Signed codes on ACTION_AXES, plus provenance."""

    axes: dict[str, int]
    derived_from: list[str] = field(default_factory=list)  # "stage:1.2.159", "hand"
    note: str = ""

    def __post_init__(self) -> None:
        unknown = set(self.axes) - set(AXIS_NAMES)
        if unknown:
            raise ValueError(f"unknown axes: {sorted(unknown)}")
        for name, val in self.axes.items():
            if val not in (-1, 0, 1):
                raise ValueError(f"axis {name} must be -1/0/1, got {val}")
        self.axes = {name: self.axes.get(name, 0) for name in AXIS_NAMES}

    @property
    def coded_axes(self) -> list[str]:
        return [k for k, v in self.axes.items() if v != 0]


def disagrees(critic: StateLabel, spoken: StateLabel) -> bool:
    """The disagreement set: where the whole project lives.

    Hamlet 1.2 is the canonical member — spoken argmax `resolve`/calm, critic
    argmax `grief`.
    """
    return critic.argmax != spoken.argmax


def total_variation(a: StateLabel, b: StateLabel) -> float:
    """Graded disagreement, for ranking scenes rather than just flagging them."""
    return 0.5 * sum(abs(a.dist[s] - b.dist[s]) for s in STATES)
