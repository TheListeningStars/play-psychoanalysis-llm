#!/usr/bin/env bash
# RunPod / any CUDA box setup for this project.
#   bash scripts/runpod_setup.sh
#
# Assumes a PyTorch-CUDA base image. Verifies the GPU path before you spend
# money discovering it does not work.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== python =="
python -V

echo "== deps =="
pip install -q --upgrade pip
pip install -q -r requirements-gpu.txt

echo "== gpu =="
python - <<'PY'
import torch
assert torch.cuda.is_available(), "no CUDA device visible -- wrong pod image?"
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i} {p.name} {p.total_memory/1e9:.0f} GB")
print(f"  torch {torch.__version__}")
PY

echo "== corpus (rebuild from cache or refetch) =="
python -m src.corpus.instances shake
python -m src.corpus.instances ibs

echo "== anchors =="
python scripts/build_anchor_set.py

echo "== tests (skip the slow model download) =="
python -m pytest tests/ -q -m "not slow"

cat <<'MSG'

Setup complete. Suggested first run (Hamlet only, both variants):

  python scripts/run_prefix_only.py \
      --model Qwen/Qwen3-32B \
      --plays hamlet \
      --max-prefix-tokens 16000 \
      --renamed --surface-template \
      --out results/prefix_only

  python scripts/analyze_prefix_only.py --results results/prefix_only

Notes:
  * --max-prefix-tokens 16000 keeps the whole of Hamlet's early scenes and most
    later ones; the full prefix peaks near 44k tokens. Raise it if VRAM allows,
    and record what you used -- it is a reported parameter, not an incidental.
  * Truncation keeps the LAST n tokens. The focal scene is at the END of the
    prefix, so cutting from the front preserves what is being asked about.
  * --renamed will abort if any original character name survives the rename,
    since one survivor restores the memorisation shortcut and voids the control.
  * A 32B model in bf16 needs ~64 GB; one H100-80GB is enough. For 70B use two
    GPUs (device_map="auto" handles the split) or 4-bit.
MSG
