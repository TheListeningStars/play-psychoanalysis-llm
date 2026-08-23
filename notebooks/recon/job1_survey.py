"""Job 1: survey eng + am corpora for obscure-play control candidates.

Uses dracor.py's cached get_json for two extra (undocumented-in-dracor.py but
public) DraCor endpoints:
  - corpora/{corpus}/metadata      -> one call, full per-play structural metrics
  - corpora/{corpus}/plays/{id}/characters -> per-character speech-act counts
    (only called for the shortlist, to keep API traffic small)

Does not modify src/corpus/dracor.py; just reuses its cached _get/get_json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from corpus import dracor  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_MD = ROOT / "results" / "recon" / "control_pool.md"
OUT_JSONL = ROOT / "results" / "recon" / "control_pool.jsonl"

CANONICAL_AUTHORS = {
    "shakespeare", "marlowe", "jonson", "webster", "congreve", "sheridan", "wilde",
    # extra names that are canonical in their own tradition even though they
    # show up as "authors" of English-corpus texts (translations/adaptations);
    # a memorization control must not ride on a famous name.
    "corneille", "ariosto", "moliere", "molière", "racine", "davenant",
}
# titles that are themselves famous regardless of author (adaptations,
# source-plays for famous works, etc.) -- substring match, case-insensitive
FAMOUS_TITLE_MARKERS = {
    "macbeth", "hamlet", "othello", "king lear", "the tempest", "the cid",
}
# a few more well-known-enough-to-be-risky names worth flagging (not excluding
# outright, since the plan only names the seven above)
FLAG_AUTHORS = {
    "dryden", "behn", "goldsmith", "vanbrugh", "farquhar", "wycherley",
    "etherege", "otway", "fletcher", "beaumont", "massinger", "ford", "middleton",
    "heywood", "kyd", "dekker", "chapman", "gay", "steele", "addison", "colman",
    "howe", "boucicault", "howells", "james",
}


def author_info(play_entry: dict) -> tuple[list[str], bool, bool]:
    """Return (author display names, has_any_wikidata_ref, is_canonical)."""
    names = []
    has_wd = False
    is_canon = False
    for a in play_entry.get("authors", []):
        nm = a.get("fullname") or a.get("name") or a.get("shortname") or "?"
        names.append(nm)
        low = nm.lower()
        if any(c in low for c in CANONICAL_AUTHORS):
            is_canon = True
        for r in a.get("refs", []):
            if r.get("type") == "wikidata":
                has_wd = True
    return names, has_wd, is_canon


def is_flagged(names: list[str]) -> bool:
    low = " ".join(n.lower() for n in names)
    return any(f in low for f in FLAG_AUTHORS)


def survey(corpus: str) -> list[dict]:
    meta_list = dracor.get_json(f"corpora/{corpus}/metadata")
    plays = dracor.list_plays(corpus)
    by_name = {p["name"]: p for p in plays}
    rows = []
    for m in meta_list:
        name = m["name"]
        p = by_name.get(name, {})
        names, has_wd, is_canon = author_info(p)
        title_low = (m.get("title") or "").lower()
        if any(t in title_low for t in FAMOUS_TITLE_MARKERS):
            is_canon = True
        if name == "anon-the-true-chronicle-of-king-leir":
            # direct source play for King Lear (in the main 12); thematic
            # overlap makes it a bad *independent* control even though it is
            # itself obscure -- exclude on methodological grounds
            is_canon = True
        n_acts = m.get("numOfActs") or 0
        n_scenes = m.get("numOfScenes") or 0
        has_division = n_acts > 0 and n_scenes > 0
        scenes_only = n_acts == 0 and n_scenes > 0
        no_division = n_acts == 0 and n_scenes == 0
        wp = m.get("wikipediaLinkCount") or 0
        wd_play = m.get("wikidataId")
        obscure_score = 0
        obscure_score += 2 if not wd_play else 0
        obscure_score += 2 if wp == 0 else 0
        obscure_score += 1 if not has_wd else 0
        obscure_score += 1 if not is_flagged(names) else 0
        obscure_score -= 5 if is_canon else 0
        rows.append({
            "corpus": corpus,
            "id": m.get("id"),
            "name": name,
            "title": m.get("title"),
            "authors": names,
            "author_has_wikidata_ref": has_wd,
            "is_canonical_author": is_canon,
            "is_flagged_semi_known_author": is_flagged(names),
            "year": m.get("yearNormalized"),
            "genre": m.get("normalizedGenre"),
            "num_acts": n_acts,
            "num_scenes": n_scenes,
            "has_act_scene_division": has_division,
            "scenes_only_no_acts": scenes_only,
            "no_division_at_all": no_division,
            "num_characters": m.get("numOfSpeakers"),
            "num_person_groups": m.get("numOfPersonGroups"),
            "speech_paragraphs_proxy": m.get("numOfP"),
            "word_count_text": m.get("wordCountText"),
            "word_count_speech": m.get("wordCountSp"),
            "word_count_stage": m.get("wordCountStage"),
            "play_wikidata_id": wd_play,
            "wikipedia_link_count": wp,
            "obscurity_score": obscure_score,
        })
    return rows


def main():
    rows = survey("eng") + survey("am")
    print(f"total plays surveyed: {len(rows)}")

    usable = [r for r in rows if r["has_act_scene_division"]]
    print(f"with real act+scene division: {len(usable)}")
    no_div = [r for r in rows if r["no_division_at_all"]]
    scenes_only = [r for r in rows if r["scenes_only_no_acts"]]
    print(f"no division at all (unusable): {len(no_div)}")
    print(f"scenes only, no acts: {len(scenes_only)}")

    # structural comparability window
    candidates = [
        r for r in usable
        if not r["is_canonical_author"]
        and 4 <= r["num_scenes"] <= 35
        and (r["num_characters"] or 0) >= 6
    ]
    print(f"candidates after structure+canonical filter: {len(candidates)}")

    candidates.sort(key=lambda r: (-r["obscurity_score"], -(r["num_scenes"] or 0)))

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSONL, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {OUT_JSONL}")

    # save candidates separately for the markdown-writing step
    with open(ROOT / "results" / "recon" / "_candidates_ranked.json", "w") as f:
        json.dump(candidates[:60], f, indent=2)
    print(f"top candidate pool size for manual shortlist pass: {min(60, len(candidates))}")


if __name__ == "__main__":
    main()
