"""Experiment 5: add a direction to the residual stream and see what moves.

Two findings shape this module and are worth stating up front, because they are
the difference between a real result and a self-deceiving one:

1. `Perfect Detection, Failed Control` (2026) found that the direction which
   DETECTS a behaviour and the one that CONTROLS it can sit ~83 degrees apart
   (cos 0.12), and that a difference-in-means vector achieving AUC 1.000 can
   steer behaviour the WRONG WAY. So we carry both candidate directions, we
   never assume a good probe implies a good steering vector, and a
   detect/control dissociation is a reportable result rather than a failure.

2. Effective magnitude differs by more than 10x across model families (alpha=15
   for Gemma vs alpha=1 for Llama in that paper). So strength is expressed as a
   FRACTION OF THE MEAN RESIDUAL NORM at the target layer, not as a raw scalar,
   and every run sweeps it.

Every steering run must be reported next to its degeneracy metrics. A direction
that changes behaviour by destroying fluency has explained nothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SteerSpec:
    """One intervention. `kind` records provenance so results tables can be
    grouped by whether the direction was real or a control."""

    direction: np.ndarray            # unit vector, d_model
    layer: int
    strength: float                  # multiples of mean residual norm at `layer`
    kind: str = "probe"              # probe | diff_in_means | random | shuffled | orthogonal
    label: str = ""


def random_direction(d: int, seed: int = 0) -> np.ndarray:
    """Control: a random unit vector. If this moves behaviour as much as the
    real direction, the effect is generic perturbation, not the state."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d)
    return v / np.linalg.norm(v)


def orthogonal_control(direction: np.ndarray, seed: int = 0) -> np.ndarray:
    """Control: a random direction orthogonal to the real one. Matched in norm
    and in 'being a specific direction', differing only in which one."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=len(direction))
    v -= (v @ direction) * direction
    return v / (np.linalg.norm(v) + 1e-8)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between the detect direction and the control direction -- the
    headline number if Experiment 5 shows a dissociation."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def build_control_suite(
    direction: np.ndarray, layer: int, strength: float, *, seed: int = 0, label: str = ""
) -> list[SteerSpec]:
    """The real direction plus its matched controls, always run together."""
    d = len(direction)
    return [
        SteerSpec(direction, layer, strength, "probe", label),
        SteerSpec(random_direction(d, seed), layer, strength, "random", label),
        SteerSpec(orthogonal_control(direction, seed), layer, strength, "orthogonal", label),
    ]


class Steerer:
    """Applies a residual-stream offset during a forward/generate pass."""

    def __init__(self, capture) -> None:
        """`capture` is an ActivationCapture -- we reuse its loaded model and
        layer resolution rather than loading the weights twice."""
        self.cap = capture
        self._norm_cache: dict[int, float] = {}

    def mean_residual_norm(self, text: str, layer: int) -> float:
        """Mean L2 norm of the residual stream at `layer`, used to make strength
        comparable across layers and models."""
        if layer in self._norm_cache:
            return self._norm_cache[layer]
        from src.acts.capture import ReadPosition

        import torch

        enc = self.cap.tokenizer(text, return_tensors="pt", add_special_tokens=True)
        ids = enc["input_ids"][0]
        got = {}

        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            got["n"] = float(h[0].norm(dim=-1).mean())

        handle = self.cap._layers[layer].register_forward_hook(hook)
        try:
            with torch.no_grad():
                self.cap.model(input_ids=ids.unsqueeze(0).to(self.cap.device))
        finally:
            handle.remove()
        self._norm_cache[layer] = got["n"]
        return got["n"]

    def _hook(self, spec: SteerSpec, scale: float, from_pos: int):
        import torch

        vec = torch.tensor(spec.direction, dtype=torch.float32)

        def hook(_m, _i, out):
            tup = isinstance(out, tuple)
            h = out[0] if tup else out
            v = vec.to(h.device, h.dtype) * scale
            # Steer only from `from_pos` onward: the prefix is the play, and
            # rewriting the model's reading of the play is a different
            # experiment from nudging its state before it continues.
            h = h.clone()
            h[:, from_pos:, :] = h[:, from_pos:, :] + v
            return (h, *out[1:]) if tup else h

        return hook

    def generate(
        self,
        text: str,
        spec: SteerSpec | None,
        *,
        max_new_tokens: int = 60,
        from_pos: int | None = None,
        temperature: float = 0.0,
    ) -> str:
        import torch

        enc = self.cap.tokenizer(text, return_tensors="pt", add_special_tokens=True)
        ids = enc["input_ids"].to(self.cap.device)
        start = ids.shape[1] - 1 if from_pos is None else from_pos

        handles = []
        if spec is not None:
            scale = spec.strength * self.mean_residual_norm(text, spec.layer)
            handles.append(
                self.cap._layers[spec.layer].register_forward_hook(
                    self._hook(spec, scale, start)
                )
            )
        try:
            with torch.no_grad():
                out = self.cap.model.generate(
                    input_ids=ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    pad_token_id=self.cap.tokenizer.eos_token_id,
                )
        finally:
            for h in handles:
                h.remove()
        return self.cap.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    def logprobs(
        self, prompt: str, continuation: str, spec: SteerSpec | None = None
    ) -> float:
        """Sum log P(continuation | prompt), optionally under steering.

        This is the scoring primitive for the forced-choice action eval, so the
        same function serves Experiment 4 and Experiment 5.
        """
        import torch

        p_ids = self.cap.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"]
        full = self.cap.tokenizer(prompt + continuation, return_tensors="pt", add_special_tokens=True)["input_ids"]
        n_prompt = p_ids.shape[1]
        full = full.to(self.cap.device)

        handles = []
        if spec is not None:
            scale = spec.strength * self.mean_residual_norm(prompt, spec.layer)
            handles.append(
                self.cap._layers[spec.layer].register_forward_hook(
                    self._hook(spec, scale, n_prompt - 1)
                )
            )
        try:
            with torch.no_grad():
                logits = self.cap.model(input_ids=full).logits
        finally:
            for h in handles:
                h.remove()

        # Only the continuation positions are scored, so slice BEFORE the fp32
        # cast. Softmaxing every position materialises seq_len x vocab in fp32
        # -- ~10 GB at a 16k prefix on a 150k-vocab model, twice over (.float()
        # plus the log_softmax output) -- and then discards all but the last few
        # rows. Same numbers, a fraction of the memory.
        tgt = full[0, 1:]
        start = n_prompt - 1
        lp = torch.log_softmax(logits[0, start:-1].float(), dim=-1)
        tok_lp = lp[torch.arange(lp.shape[0], device=lp.device), tgt[start:]]
        return float(tok_lp.sum())


@dataclass
class SteerResult:
    """Effect size always travels with the degeneracy metrics."""

    spec_kind: str
    layer: int
    strength: float
    effect: float                    # shift in action preference
    kl_to_baseline: float = float("nan")
    perplexity_ratio: float = float("nan")
    sample: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def degenerate(self) -> bool:
        """A crude guard: if the text got much less likely under the model, the
        'behaviour change' is probably just damage."""
        return self.perplexity_ratio > 3.0
