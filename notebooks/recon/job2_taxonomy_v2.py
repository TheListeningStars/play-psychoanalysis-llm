"""Job 2 v2: proper cross-schema stage-direction extraction.

Key correction over v1: shake's TEI puts `type=` and `who=` directly on
<stage>. eng and ibs TEI do NOT -- their <stage> elements are either (a)
nested inside an <sp who="..."> (implicit attribution to that speaker) or
(b) free-standing between speeches (attribution recoverable only by matching
character names inside the direction's own text). This script builds a
parent-map to detect nesting and does name-matching for free-standing stage
directions, so the "coverage" numbers reflect what's actually recoverable,
not an artifact of not knowing where the attribution data lives.
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from corpus import dracor  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NS = {"tei": "http://www.tei-c.org/ns/1.0"}

TARGET_PLAYS = [
    ("shake", "hamlet"), ("shake", "macbeth"), ("shake", "othello"),
    ("shake", "king-lear"), ("shake", "the-merchant-of-venice"),
    ("shake", "measure-for-measure"), ("shake", "the-winters-tale"),
    ("shake", "twelfth-night"),
    ("ibs", "et-dukkehjem"), ("ibs", "hedda-gabler"),
]

ENTRANCE_RE_EN = re.compile(r"\benter(s|eth)?\b", re.I)
EXIT_RE_EN = re.compile(r"\b(exit|exits|exeunt|exeat)\b", re.I)
# rough Norwegian/Danish (Ibsen-era orthography) entrance/exit cues
ENTRANCE_RE_NO = re.compile(r"\bkommer\b.*\bind\b|\btræder ind\b|\bkommer ind\b", re.I)
EXIT_RE_NO = re.compile(r"\bgår\b.*\b(ud|bort)\b|\bgår (hun|han) ud\b", re.I)

BUSINESS_VERBS = [
    "kneel", "embrace", "kiss", "strike", "strikes", "draw", "draws", "weep",
    "weeps", "laugh", "laughs", "faint", "faints", "die", "dies", "stab",
    "stabs", "fall", "falls", "kneels", "rise", "rises", "sit", "sits",
    "stand", "stands", "wave", "waves", "point", "points", "gives", "give",
    "takes", "take", "throw", "throws", "sword", "dagger", "cry", "cries",
    "sob", "sobs", "smile", "smiles", "turn", "turns", "wring", "shakes",
    "shake", "bow", "bows", "seize", "seizes", "embraces",
]
DELIVERY_CUES = [
    "aside", "to himself", "to herself", "softly", "angrily", "sadly",
    "coldly", "bitterly", "sarcastically", "ironically", "weeping",
    "smiling", "whispers", "whispering", "loudly", "quietly", "sternly",
    "gently", "sharply", "fiercely", "tenderly",
]

STOPWORDS_EN = set("""a an the and or of to in on at with by for from as is are
was were be been being he she it they them his her their this that
""".split())


def parent_map(root):
    return {c: p for p in root.iter() for c in p}


def text_of(el) -> str:
    return " ".join("".join(el.itertext()).split())


def get_scene_divs(root):
    divs = root.findall('.//tei:div[@type="scene"]', NS)
    return divs if divs else root.findall('.//tei:div[@type="act"]', NS)


def classify_untyped(text: str, lang: str) -> str:
    if lang == "no":
        has_e, has_x = bool(ENTRANCE_RE_NO.search(text)), bool(EXIT_RE_NO.search(text))
    else:
        has_e, has_x = bool(ENTRANCE_RE_EN.search(text)), bool(EXIT_RE_EN.search(text))
    if has_e and not has_x:
        return "entrance-like"
    if has_x and not has_e:
        return "exit-like"
    if has_e and has_x:
        return "both-like"
    low = text.lower()
    if lang == "en" and any(c in low for c in DELIVERY_CUES):
        return "delivery-like"
    if lang == "en" and any(re.search(rf"\b{v}\b", low) for v in BUSINESS_VERBS):
        return "business-like"
    return "other/unclassified"


def collect_play(corpus: str, name: str, lang: str) -> dict:
    tei = dracor.play_tei(corpus, name)
    root = ET.fromstring(tei)
    pmap = parent_map(root)
    scenes = get_scene_divs(root)
    all_stage = root.findall('.//tei:stage', NS)

    meta = dracor.play_meta(corpus, name)
    char_names = {c["id"]: c["name"].strip() for c in meta.get("characters", [])}
    # sort longer names first so e.g. "Lady Macbeth" matches before "Macbeth"
    name_to_id = sorted(
        ((nm, cid) for cid, nm in char_names.items() if nm and len(nm) > 2),
        key=lambda x: -len(x[0]),
    )

    type_counter = Counter()
    reclassified_texts = {"entrance-like": [], "exit-like": [], "business-like": [],
                           "delivery-like": [], "other/unclassified": [], "both-like": []}
    attributed_count = 0
    unattributable_count = 0

    stage_records = []  # (scene_idx, char_ids:set, category, text)
    scene_of = {}
    for si, sdiv in enumerate(scenes):
        for s in sdiv.findall('.//tei:stage', NS):
            scene_of[s] = si

    for s in all_stage:
        t = s.get("type")
        who = s.get("who")
        txt = text_of(s)
        char_ids = set()
        if who:
            char_ids |= {w.lstrip("#") for w in who.split()}
        else:
            p = pmap.get(s)
            if p is not None and p.tag.endswith("}sp") and p.get("who"):
                char_ids |= {w.lstrip("#") for w in p.get("who").split()}
            else:
                for nm, cid in name_to_id:
                    if re.search(rf"\b{re.escape(nm)}\b", txt, re.I):
                        char_ids.add(cid)
        if char_ids:
            attributed_count += 1
        else:
            unattributable_count += 1

        if t:
            type_counter[t] += 1
            category = t
        else:
            category = classify_untyped(txt, lang)
            type_counter[f"untyped:{category}"] += 1
            if category in reclassified_texts:
                reclassified_texts[category].append(txt)

        stage_records.append({
            "scene": scene_of.get(s, -1), "chars": char_ids,
            "category": category, "text": txt, "had_type_attr": bool(t),
        })

    # character-scene coverage
    coverage_rows = []
    for si, sdiv in enumerate(scenes):
        sp_counts = Counter()
        for sp in sdiv.findall('.//tei:sp', NS):
            for w in (sp.get("who") or "").split():
                sp_counts[w.lstrip("#")] += 1
        main_chars = [c for c, n in sp_counts.items() if n >= 3]
        recs_here = [r for r in stage_records if r["scene"] == si]
        for ch in main_chars:
            attributed = [r for r in recs_here if ch in r["chars"]]
            cats = {r["category"] for r in attributed}
            has_entry_exit = bool(cats & {"entrance", "exit", "entrance-like", "exit-like"})
            has_biz = bool(cats & {"business", "business-like"})
            has_del = bool(cats & {"delivery", "delivery-like"})
            coverage_rows.append({
                "play": name, "scene": si, "char": ch,
                "n_attributed": len(attributed),
                "has_entry_exit": has_entry_exit,
                "has_business": has_biz,
                "has_delivery": has_del,
                "has_any": bool(attributed),
            })

    return {
        "corpus": corpus, "name": name, "lang": lang,
        "n_scenes": len(scenes),
        "n_stage_total": len(all_stage),
        "type_counter": type_counter,
        "attributed_count": attributed_count,
        "unattributable_count": unattributable_count,
        "reclassified_texts": reclassified_texts,
        "coverage_rows": coverage_rows,
    }


def main():
    import random
    random.seed(42)
    results = []
    for corpus, name in TARGET_PLAYS:
        lang = "no" if corpus == "ibs" else "en"
        print("fetching", corpus, name)
        results.append(collect_play(corpus, name, lang))

    plays = dracor.list_plays("eng")
    names = [p["name"] for p in plays]
    random.shuffle(names)
    sample = names[:20]
    print("eng sample:", sample)
    for name in sample:
        try:
            print("fetching eng", name)
            results.append(collect_play("eng", name, "en"))
        except Exception as e:
            print("FAILED", name, e)

    with open(ROOT / "results" / "recon" / "_job2_v2_raw.pkl", "wb") as f:
        pickle.dump(results, f)
    print("saved", len(results), "plays")


if __name__ == "__main__":
    main()
