"""Compute-budget estimator, driven by the real token distribution.

Run after any change to the corpus or the experiment grid:
    .venv/bin/python notebooks/compute_estimate.py

Prefill is compute-bound, so tokens/sec ~= achieved_flops / (2 * n_params).
400 TFLOPS is a realistic sustained bf16 figure for one H100 (peak is ~1000);
halve it for a pessimistic estimate.
"""
from __future__ import annotations

import json
from pathlib import Path

ACHIEVED_FLOPS = 400e12
MODELS = {"Llama-3.1-8B": 8e9, "Qwen3-32B": 32e9, "Llama-3.3-70B": 70e9}
WINDOWS = {"4k": 4000, "8k": 8000, "16k": 16000, "full": None}
TARGET_PLAYS = {
    "hamlet", "macbeth", "othello", "king-lear", "the-merchant-of-venice",
    "measure-for-measure", "the-winters-tale", "twelfth-night",
    "et-dukkehjem", "hedda-gabler",
}
ROOT = Path(__file__).resolve().parents[1]


def load(corpus: str) -> list[dict]:
    path = ROOT / "data" / "corpus" / f"{corpus}.jsonl"
    return [json.loads(line) for line in path.open()]


def tokens(row: dict, window: int | None) -> float:
    n = row["n_prefix_chars"] / 4          # chars/4 proxy
    return min(n, window) if window else n


def hours(passes: int, tok_per_pass: float, n_params: float) -> float:
    tps = ACHIEVED_FLOPS / (2 * n_params)
    return passes * tok_per_pass / tps / 3600


def main() -> None:
    rows = load("shake") + load("ibs")
    tgt = [r for r in rows if r["play_id"] in TARGET_PLAYS]
    n = len(tgt)
    med = sorted(r["n_prefix_chars"] / 4 for r in tgt)[n // 2]
    print(f"target set: {n} rows, median {med:,.0f} proxy-tokens\n")

    print("Activation capture (all windows, per model):")
    for m, p in MODELS.items():
        total = sum(hours(1, tokens(r, w), p) for w in WINDOWS.values() for r in tgt)
        print(f"  {m:<16} {total:5.1f} H100-h")

    p32 = MODELS["Qwen3-32B"]
    print("\nExperiments on Qwen3-32B:")
    print(f"  E4 forced choice (2 passes/row, full prefix) : {hours(n * 2, med, p32):5.1f} h")

    grid = 8 * 6 * 4 * 2   # layers x strengths x directions x 2 continuations
    print(f"  E5 full grid, full prefix                    : {hours(n * grid, med, p32):5.0f} h  <-- infeasible")
    print(f"  E5 full grid, 4k window                      : {hours(n * grid, 4000, p32):5.0f} h")
    print(f"  E5 4k, 150-row subset                        : {hours(150 * grid, 4000, p32):5.1f} h")
    coarse = 3 * 3 * 4 * 2
    print(f"  E5 4k, 150 rows, coarse 3x3 after pilot      : {hours(150 * coarse, 4000, p32):5.1f} h")


if __name__ == "__main__":
    main()
