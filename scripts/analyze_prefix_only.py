"""Turn a prefix-only run into a verdict on the project's premise.

    python scripts/analyze_prefix_only.py --results results/prefix_only

The question: does a model seeing ONLY the prefix already produce the critic's
reading, or only the surface reading?

  PREMISE_SUPPORTED  tracks the SPOKEN label -> the critic label carries
                     information the dialogue does not. This is what the
                     project needs.
  PREMISE_AT_RISK    tracks the CRITIC label -> the label was inside the text
                     all along, and the novelty claim against Zhu et al. fails.
  INCONCLUSIVE       neither, within the margin.

The renamed variant separates two very different ways of reaching the critic
answer. Recovering it with real names but NOT with renamed ones means the model
recalled criticism about Hamlet rather than inferring a state -- a contamination
problem the rename control fixes, not a fatal one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from src.labels.prefix_only import agreement, verdict  # noqa: E402
from src.labels.schema import StateLabel               # noqa: E402


def load_anchors(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {a["row_id"]: a for a in payload["anchors"]}


def load_results(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/prefix_only")
    ap.add_argument("--anchors", default="data/labels/anchors_hamlet.json")
    ap.add_argument("--margin", type=float, default=0.10)
    args = ap.parse_args()

    anchors = load_anchors(ROOT / args.anchors)
    res_dir = ROOT / args.results
    files = sorted(res_dir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no result files in {res_dir}")

    report: dict[str, dict] = {}
    for f in files:
        variant = f.stem.split("__")[-1]
        rows = load_results(f)
        matched = [r for r in rows if r.get("row_id") in anchors]

        vs_critic, vs_spoken, detail = [], [], []
        for r in matched:
            a = anchors[r["row_id"]]
            pred = StateLabel(dist=r["label"]["dist"], source="prefix_only")
            critic = StateLabel(dist=a["critic"]["dist"])
            spoken = StateLabel(dist=a["spoken"]["dist"], source="spoken")
            gc, gs = agreement(pred, critic), agreement(pred, spoken)
            vs_critic.append(gc)
            vs_spoken.append(gs)
            detail.append({
                "row_id": r["row_id"],
                "predicted": pred.argmax,
                "critic": critic.argmax,
                "spoken": spoken.argmax,
                "pred_entropy": round(pred.entropy, 3),
                "tv_to_critic": round(gc["total_variation"], 3),
                "tv_to_spoken": round(gs["total_variation"], 3),
            })

        report[variant] = {
            "file": f.name,
            "n_rows": len(rows),
            "n_matched_anchors": len(matched),
            **verdict(vs_critic, vs_spoken, margin=args.margin),
            "detail": detail,
        }

    print(json.dumps(report, indent=2))

    print("\n" + "=" * 72)
    for variant, r in report.items():
        print(f"{variant:<10} n={r['n_matched_anchors']:<3} "
              f"critic_match={r['critic_match']:.2f} spoken_match={r['spoken_match']:.2f} "
              f"-> {r['verdict']}")

    if "default" in report and "renamed" in report:
        d, n = report["default"], report["renamed"]
        drop = d["critic_match"] - n["critic_match"]
        print(f"\nrename effect on critic-match: {drop:+.2f}")
        if drop > 0.2:
            print("  -> the real-name advantage suggests RECALL of criticism, not inference.")
            print("     A contamination problem; the rename control addresses it.")
        elif abs(drop) <= 0.2:
            print("  -> renaming changes little; whatever is recovered is inferred, not recalled.")

    if all(r["n_matched_anchors"] == 0 for r in report.values()):
        print("\nWARNING: no result rows matched an anchor. Check --plays covered the "
              "anchor scenes and that row_id formats agree.")

    (res_dir / "verdict.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {res_dir / 'verdict.json'}")


if __name__ == "__main__":
    main()
