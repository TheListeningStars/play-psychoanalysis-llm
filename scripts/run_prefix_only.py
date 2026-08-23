"""Run the prefix-only labeler control.

    python scripts/run_prefix_only.py --model Qwen/Qwen3-32B --plays hamlet \
        --max-prefix-tokens 16000 --renamed --out results/prefix_only

What it answers: can a model seeing ONLY the prefix -- exactly what the probe
sees -- already produce the critic's reading? If yes, the label was never
outside the text and the project's novelty claim against Zhu et al. is in
trouble. Run this before investing weeks in the label pipeline.

Outputs one JSONL per (model, variant) plus a summary.json.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from src.acts.capture import ActivationCapture           # noqa: E402
from src.controls.rename import leakage_check, rename_play  # noqa: E402
from src.corpus.instances import build_rows, get_play, materialize  # noqa: E402
from src.labels.prefix_only import (                     # noqa: E402
    DEFAULT_TEMPLATE, SURFACE_TEMPLATE, PrefixOnlyLabeler,
)
from src.steer.intervene import Steerer                  # noqa: E402


def truncate_prefix(text: str, tokenizer, max_tokens: int | None) -> tuple[str, int]:
    """Keep the LAST max_tokens tokens.

    The focal scene sits at the END of the prefix, so truncating from the front
    preserves what the question is actually about. Cutting from the back would
    remove the scene being asked about.
    """
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if max_tokens is None or len(ids) <= max_tokens:
        return text, len(ids)
    return tokenizer.decode(ids[-max_tokens:]), max_tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--corpus", default="shake")
    ap.add_argument("--plays", nargs="+", default=["hamlet"])
    ap.add_argument("--max-prefix-tokens", type=int, default=16000)
    ap.add_argument("--limit", type=int, default=None, help="cap rows per play (smoke tests)")
    ap.add_argument("--renamed", action="store_true", help="also run the renamed variant")
    ap.add_argument("--surface-template", action="store_true",
                    help="also run the surface-reading template as a prompt-sensitivity check")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="results/prefix_only")
    args = ap.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.model} ...", flush=True)
    t0 = time.time()
    cap = ActivationCapture(args.model, device=args.device, dtype=args.dtype)
    scorer = Steerer(cap)
    print(f"loaded in {time.time()-t0:.0f}s on {cap.device}", flush=True)

    variants = [("default", DEFAULT_TEMPLATE, False)]
    if args.surface_template:
        variants.append(("surface", SURFACE_TEMPLATE, False))
    if args.renamed:
        variants.append(("renamed", DEFAULT_TEMPLATE, True))

    summary = {"model": args.model, "plays": args.plays, "variants": {},
               "max_prefix_tokens": args.max_prefix_tokens}

    for vname, template, do_rename in variants:
        labeler = PrefixOnlyLabeler(scorer, model_id=args.model, template=template)
        path = out_dir / f"{args.model.replace('/', '__')}__{vname}.jsonl"
        n_done = 0
        t_start = time.time()

        with path.open("w", encoding="utf-8") as fh:
            for play_id in args.plays:
                play = get_play(args.corpus, play_id)
                original_labels = [
                    m.get("label") for m in play.characters.values() if m.get("label")
                ]
                if do_rename:
                    play, _ = rename_play(play, seed=0)

                rows = build_rows(play)
                if args.limit:
                    rows = rows[: args.limit]

                for row in rows:
                    m = materialize(row, play)
                    prefix, n_tok = truncate_prefix(
                        m["prefix_text"], cap.tokenizer, args.max_prefix_tokens
                    )

                    if do_rename:
                        # A single surviving original name restores the
                        # memorisation shortcut and voids the control.
                        survivors = leakage_check(prefix, original_labels)
                        if survivors:
                            raise SystemExit(
                                f"rename leaked original names {survivors} in "
                                f"{play_id}:{row['scene_id']} -- control is invalid"
                            )

                    res = labeler.label(
                        prefix,
                        row["character_label"],
                        # scene_id already carries the play id ("hamlet:1.2"),
                        # so do NOT prepend play_id again or row_ids will never
                        # match the anchor set.
                        row_id=f"{row['scene_id']}:{row['character_id']}",
                        renamed=do_rename,
                    )
                    res.n_prefix_tokens = n_tok
                    rec = asdict(res)
                    rec["label"] = {
                        "dist": res.label.dist,
                        "argmax": res.label.argmax,
                        "entropy": res.label.entropy,
                        "source": res.label.source,
                    }
                    rec["scene_id"] = row["scene_id"]
                    rec["character_label"] = row["character_label"]
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_done += 1
                    if n_done % 10 == 0:
                        rate = n_done / (time.time() - t_start)
                        print(f"  [{vname}] {n_done} rows  {rate:.2f} rows/s", flush=True)

        elapsed = time.time() - t_start
        summary["variants"][vname] = {
            "path": str(path.relative_to(ROOT)),
            "n_rows": n_done,
            "seconds": round(elapsed, 1),
            "rows_per_sec": round(n_done / elapsed, 3) if elapsed else None,
        }
        print(f"[{vname}] wrote {n_done} rows to {path} in {elapsed:.0f}s", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
