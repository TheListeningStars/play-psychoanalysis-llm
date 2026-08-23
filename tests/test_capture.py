"""Activation capture tests.

Runs against tiny public models so it works without a GPU. The point is the
indexing and truncation logic, not the model.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.acts.capture import ActivationCapture, ActivationStore, ReadPosition

GPT2 = "sshleifer/tiny-gpt2"                    # exercises transformer.h
LLAMAISH = "HuggingFaceTB/SmolLM2-135M"         # exercises model.layers (Qwen/Llama/Gemma path)

TEXT = (
    "KING\nHow is it that the clouds still hang on you?\n\n"
    "HAMLET\nNot so, my lord; I am too much in the sun.\n\n"
    "QUEEN\nGood Hamlet, cast thy nighted color off.\n"
)


@pytest.fixture(scope="module")
def cap():
    return ActivationCapture(GPT2, device="cpu", dtype="float32")


def test_arch_resolved(cap):
    assert cap.n_layers > 0 and cap.d_model > 0


def test_locate_maps_char_to_token(cap):
    end = TEXT.index("the sun.") + len("the sun.")
    i = cap.locate(TEXT, end)
    ids = cap.tokenizer(TEXT)["input_ids"]
    assert 0 < i < len(ids)
    # the token found must sit at or before the char offset, never after
    offs = cap.tokenizer(TEXT, return_offsets_mapping=True)["offset_mapping"]
    assert offs[i][0] <= end


def test_capture_shape_and_finite(cap):
    n = len(cap.tokenizer(TEXT)["input_ids"])
    pos = [ReadPosition("last_utt", 10), ReadPosition("scene_end", n - 1)]
    acts, meta = cap.capture(TEXT, pos)
    assert acts.shape == (cap.n_layers, 2, cap.d_model)
    assert acts.dtype == np.float32
    assert np.isfinite(acts).all()
    assert meta["n_tokens"] == n


def test_positions_are_distinct(cap):
    """Catches an index_select bug that would silently read the same token
    for every position -- which would make all probe results garbage."""
    n = len(cap.tokenizer(TEXT)["input_ids"])
    acts, _ = cap.capture(TEXT, [ReadPosition("a", 3), ReadPosition("b", n - 1)])
    assert np.abs(acts[-1, 0] - acts[-1, 1]).mean() > 0


def test_truncation_flags_lost_positions(cap):
    """A position falling outside the window must be reported, not silently
    clamped to some arbitrary token."""
    n = len(cap.tokenizer(TEXT)["input_ids"])
    early = ReadPosition("early", 2)
    late = ReadPosition("late", n - 1)
    _, meta = cap.capture(TEXT, [early, late], max_tokens=5)
    assert meta["window_tokens"] == 5
    assert "early" in meta["truncated_out"]
    assert "late" not in meta["truncated_out"]


def test_no_truncation_when_window_is_large(cap):
    n = len(cap.tokenizer(TEXT)["input_ids"])
    _, meta = cap.capture(TEXT, [ReadPosition("x", 2)], max_tokens=n + 100)
    assert meta["truncated_out"] == [] and meta["offset"] == 0


def test_store_roundtrip(tmp_path, cap):
    acts, meta = cap.capture(TEXT, [ReadPosition("x", 4)])
    store = ActivationStore(tmp_path)
    assert not store.has(cap.model_id, "r1")
    store.put(cap.model_id, "r1", acts, meta)
    assert store.has(cap.model_id, "r1")
    got, got_meta = store.get(cap.model_id, "r1")
    assert np.array_equal(got, acts) and got_meta["model_id"] == cap.model_id


def test_store_separates_window_sizes(tmp_path, cap):
    """The prefix-length ablation writes several windows per row; they must not
    overwrite each other."""
    a_full, m_full = cap.capture(TEXT, [ReadPosition("x", 4)])
    a_win, m_win = cap.capture(TEXT, [ReadPosition("x", 4)], max_tokens=8)
    store = ActivationStore(tmp_path)
    store.put(cap.model_id, "r1", a_full, m_full)
    store.put(cap.model_id, "r1", a_win, m_win, max_tokens=8)
    assert store.get(cap.model_id, "r1")[1]["window_tokens"] != \
        store.get(cap.model_id, "r1", max_tokens=8)[1]["window_tokens"]


@pytest.mark.slow
def test_llama_style_architecture():
    """Qwen/Llama/Gemma all expose model.layers -- the branch we actually use in
    the real experiments, so it needs its own coverage."""
    cap = ActivationCapture(LLAMAISH, device="cpu", dtype="float32")
    assert cap.n_layers >= 8
    acts, _ = cap.capture(TEXT, [ReadPosition("x", 5), ReadPosition("y", 12)])
    assert acts.shape == (cap.n_layers, 2, cap.d_model)
    assert np.isfinite(acts).all()
    assert np.abs(acts[-1, 0] - acts[-1, 1]).mean() > 0
