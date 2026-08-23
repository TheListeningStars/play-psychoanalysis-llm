"""Job 2: check the a-priori 6-axis action taxonomy against real stage directions.

Extracts every <stage> element (namespace tei) across the 12 target plays
(8 Shakespeare + 2 Ibsen; no Chekhov corpus is available among shake/ibs/eng/am)
plus a random sample of 20 `eng` plays, and:
  - tallies stage-direction @type frequencies
  - for business/delivery text, does keyword frequency analysis
  - computes per-(play, scene, main-character) coverage: does at least one
    stage direction attributable to that character in that scene give a
    usable label for each of the 6 proposed axes?
"""
from __future__ import annotations

import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from corpus import dracor  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NS = {"tei": "http://www.tei-c.org/ns/1.0"}

TARGET_PLAYS = [
    ("shake", "hamlet"),
    ("shake", "macbeth"),
    ("shake", "othello"),
    ("shake", "king-lear"),
    ("shake", "the-merchant-of-venice"),
    ("shake", "measure-for-measure"),
    ("shake", "the-winters-tale"),
    ("shake", "twelfth-night"),
    ("ibs", "et-dukkehjem"),      # A Doll's House
    ("ibs", "hedda-gabler"),
]
# NOTE: the plan mentions a Chekhov equivalent. Chekhov is not in any of the
# four corpora made available for this task (shake/ibs/eng/am) -- DraCor does
# have a separate `rus` corpus that would carry Chekhov, but it was out of
# scope here. Flagged in the report rather than silently substituted.

random.seed(42)


def local(tag: str) -> str:
    return tag.split("}")[-1]


def text_of(el) -> str:
    return " ".join("".join(el.itertext()).split())


def get_scene_divs(root):
    divs = root.findall('.//tei:div[@type="scene"]', NS)
    if divs:
        return divs
    # some plays only have act-level divs -- fall back so we still get *a*
    # scene-like unit rather than nothing
    return root.findall('.//tei:div[@type="act"]', NS)


def speakers_in_scene(scene_div) -> Counter:
    c = Counter()
    for sp in scene_div.findall('.//tei:sp', NS):
        who = sp.get("who") or ""
        for w in who.split():
            c[w.lstrip("#")] += 1
    return c


def stage_dirs_in_scene(scene_div):
    return scene_div.findall('.//tei:stage', NS)


def collect_play(corpus: str, name: str) -> dict:
    tei = dracor.play_tei(corpus, name)
    root = ET.fromstring(tei)
    scenes = get_scene_divs(root)
    all_stage = root.findall('.//tei:stage', NS)
    type_counter = Counter(s.get("type") for s in all_stage)
    business_texts = [text_of(s) for s in all_stage if s.get("type") == "business"]
    delivery_texts = [text_of(s) for s in all_stage if s.get("type") == "delivery"]
    untyped_texts = [text_of(s) for s in all_stage if s.get("type") is None]

    # character-scene coverage: main character = speaks >=3 times in scene
    rows = []
    for sdiv in scenes:
        speaker_counts = speakers_in_scene(sdiv)
        main_chars = [c for c, n in speaker_counts.items() if n >= 3]
        stage_els = stage_dirs_in_scene(sdiv)
        for ch in main_chars:
            attributed = [
                s for s in stage_els
                if ch in (s.get("who") or "").replace("#", "").split()
            ]
            types_present = {s.get("type") for s in attributed}
            rows.append({
                "play": name, "character": ch,
                "n_stage_dirs_attributed": len(attributed),
                "types_present": types_present,
                "has_entrance_or_exit": bool(types_present & {"entrance", "exit"}),
                "has_business": "business" in types_present,
                "has_delivery": "delivery" in types_present,
            })

    return {
        "corpus": corpus, "name": name,
        "n_scenes": len(scenes),
        "type_counter": type_counter,
        "business_texts": business_texts,
        "delivery_texts": delivery_texts,
        "untyped_texts": untyped_texts,
        "coverage_rows": rows,
    }


def sample_eng(n=20):
    plays = dracor.list_plays("eng")
    names = [p["name"] for p in plays]
    random.shuffle(names)
    return names[:n]


def main():
    results = []
    for corpus, name in TARGET_PLAYS:
        print("fetching", corpus, name)
        results.append(collect_play(corpus, name))

    eng_sample = sample_eng(20)
    print("eng sample:", eng_sample)
    for name in eng_sample:
        try:
            print("fetching eng", name)
            results.append(collect_play("eng", name))
        except Exception as e:
            print("  FAILED", name, e)

    import pickle
    with open(ROOT / "results" / "recon" / "_job2_raw.pkl", "wb") as f:
        pickle.dump(results, f)
    print("done, saved raw results for", len(results), "plays")


if __name__ == "__main__":
    main()
