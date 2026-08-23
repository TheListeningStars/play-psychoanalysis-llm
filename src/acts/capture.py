"""Read the residual stream at a handful of chosen token positions.

Why not `output_hidden_states=True`: a full Hamlet prefix is ~30k tokens. At 64
layers x 5120 dims x 2 bytes that is ~20 GB of hidden states for ONE forward
pass, and we need hundreds. So we hook each decoder layer and slice to the
positions we care about inside the hook, before anything is retained. Peak extra
memory becomes n_layers x n_positions x d_model, which is a few MB.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# torch/transformers are imported lazily so that corpus and label code can run
# in the CPU-only local env, where transformers has its torch backend disabled.


def _resolve_layers(model) -> list:
    """Return the decoder layer modules, in order, across architectures."""
    for path in ("model.layers", "model.decoder.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, Iterable) and len(obj) > 0:  # type: ignore[arg-type]
            return list(obj)
    raise RuntimeError(
        f"could not locate decoder layers on {type(model).__name__}; "
        "add its attribute path to _resolve_layers"
    )


@dataclass
class ReadPosition:
    """One place in the prompt we want to read the model's state.

    `kind` records WHY we read here, because the plan sweeps over read positions
    and we need to attribute results to a choice:
      last_utt   - final token of the focal character's last speech in the scene
      scene_end  - final token of the scene
      readout    - final token of an appended probe string, e.g. "[Hamlet's state:"
    """

    kind: str
    token_idx: int
    char_end: int | None = None


class ActivationCapture:
    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        dtype: str = "bfloat16",
        layers: Sequence[int] | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu"
            )
        # bf16 on MPS is flaky; fall back so local smoke tests behave.
        torch_dtype = getattr(torch, dtype)
        if device == "mps" and dtype == "bfloat16":
            torch_dtype = torch.float32

        self.model_id = model_id
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        # transformers renamed `torch_dtype` -> `dtype` in 5.x. Signature
        # inspection does not work (from_pretrained takes **kwargs), so try the
        # modern name and fall back on the deprecation.
        kwargs = {}
        if device == "cuda":
            kwargs["device_map"] = "auto"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch_dtype, **kwargs
            )
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch_dtype, **kwargs
            )
        if device != "cuda":
            self.model.to(device)
        self.model.eval()

        self._layers = _resolve_layers(self.model)
        self.n_layers = len(self._layers)
        self.d_model = self.model.config.hidden_size
        self.layer_idxs = list(layers) if layers is not None else list(range(self.n_layers))

    # --- position finding ---------------------------------------------------

    def locate(self, text: str, char_end: int) -> int:
        """Token index whose span covers/ends at `char_end`.

        Char offsets come from the corpus (end of a character's last utterance);
        offset_mapping is the only reliable bridge to token indices, since
        tokenizers merge across whitespace and punctuation unpredictably.
        """
        enc = self.tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
        best = 0
        for i, (start, end) in enumerate(enc["offset_mapping"]):
            if end == 0 and start == 0:
                continue  # special token
            if start < char_end <= end or end <= char_end:
                best = i
        return best

    # --- the forward pass ---------------------------------------------------

    def capture(
        self,
        text: str,
        positions: Sequence[ReadPosition],
        *,
        max_tokens: int | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Return (acts, meta).

        acts has shape [n_selected_layers, n_positions, d_model], float32.

        `max_tokens` keeps only the LAST max_tokens tokens (the prefix-length
        ablation in the plan). Positions are re-indexed into the truncated
        window; a position that falls outside it is clamped to 0 and flagged in
        meta["truncated_out"], because silently reading the wrong token would be
        worse than a loud failure.
        """
        import torch

        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=True)
        ids = enc["input_ids"][0]
        n_tok = len(ids)
        offset = 0
        if max_tokens is not None and n_tok > max_tokens:
            offset = n_tok - max_tokens
            ids = ids[offset:]

        idxs, truncated_out = [], []
        for p in positions:
            j = p.token_idx - offset
            if j < 0:
                truncated_out.append(p.kind)
                j = 0
            idxs.append(min(j, len(ids) - 1))

        buf: dict[int, "torch.Tensor"] = {}
        sel = torch.tensor(idxs, device=self.device)

        def make_hook(layer_i: int):
            def hook(_mod, _inp, out):
                # Decoder layers may return a tuple (hidden, attn, cache...).
                hidden = out[0] if isinstance(out, tuple) else out
                buf[layer_i] = hidden[0].index_select(0, sel).detach().float().cpu()
            return hook

        handles = [self._layers[i].register_forward_hook(make_hook(i)) for i in self.layer_idxs]
        try:
            with torch.no_grad():
                self.model(input_ids=ids.unsqueeze(0).to(self.device))
        finally:
            for h in handles:
                h.remove()

        acts = np.stack([buf[i].numpy() for i in self.layer_idxs], axis=0)
        meta = {
            "model_id": self.model_id,
            "n_tokens": n_tok,
            "window_tokens": len(ids),
            "offset": offset,
            "layers": self.layer_idxs,
            "positions": [asdict(p) for p in positions],
            "truncated_out": truncated_out,
        }
        return acts.astype(np.float32), meta


class ActivationStore:
    """Activations go to disk once and are re-read for every layer/position
    sweep. Re-running forward passes for a sweep is the single easiest way to
    burn the GPU budget."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _key(self, model_id: str, row_id: str, max_tokens: int | None) -> Path:
        safe = model_id.replace("/", "__")
        window = "full" if max_tokens is None else str(max_tokens)
        return self.root / safe / window / f"{row_id}.npz"

    def has(self, model_id: str, row_id: str, max_tokens: int | None = None) -> bool:
        return self._key(model_id, row_id, max_tokens).exists()

    def put(self, model_id, row_id, acts, meta, max_tokens=None) -> None:
        path = self._key(model_id, row_id, max_tokens)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, acts=acts, meta=json.dumps(meta))

    def get(self, model_id, row_id, max_tokens=None) -> tuple[np.ndarray, dict]:
        with np.load(self._key(model_id, row_id, max_tokens)) as z:
            return z["acts"], json.loads(str(z["meta"]))
