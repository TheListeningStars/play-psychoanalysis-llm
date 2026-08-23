import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
candidates = json.load(open(ROOT / "results/recon/_candidates_ranked.json"))
enriched = {e["name"]: e for e in json.load(open(ROOT / "results/recon/_shortlist_enriched.json"))}
all_rows = [json.loads(l) for l in open(ROOT / "results/recon/control_pool.jsonl")]
all_by_name = {r["name"]: r for r in all_rows}

SHORTLIST_ORDER = [n for n in enriched]

out_rows = []
# full candidate pool (structural+canonical filter passed), ranked
cand_names = {c["name"] for c in candidates}
for c in candidates:
    name = c["name"]
    e = enriched.get(name)
    row = {
        "id": c["id"],
        "name": name,
        "title": c["title"],
        "authors": c["authors"],
        "year": c["year"],
        "genre_dracor": c["genre"],
        "num_scenes": c["num_scenes"],
        "num_acts": c["num_acts"],
        "num_characters": c["num_characters"],
        "has_act_scene_division": c["has_act_scene_division"],
        "total_speech_acts": e["total_speech_acts"] if e else None,
        "total_speech_acts_is_exact": bool(e),
        "speech_paragraphs_proxy_numOfP": c["speech_paragraphs_proxy"],
        "num_substantial_speaking_characters_min8sa": e["num_substantial_characters"] if e else None,
        "obscurity_score": c["obscurity_score"],
        "play_has_wikidata_id": bool(c["play_wikidata_id"]),
        "wikipedia_link_count": c["wikipedia_link_count"],
        "author_has_wikidata_ref": c["author_has_wikidata_ref"],
        "flagged_semi_known_author": c["is_flagged_semi_known_author"],
        "shortlisted": bool(e),
    }
    out_rows.append(row)

out_rows.sort(key=lambda r: (not r["shortlisted"], -r["obscurity_score"], -(r["num_scenes"] or 0)))

with open(ROOT / "results/recon/control_pool.jsonl", "w") as f:
    for r in out_rows:
        f.write(json.dumps(r) + "\n")

print("wrote", len(out_rows), "candidate rows")
print("shortlisted:", sum(1 for r in out_rows if r["shortlisted"]))
