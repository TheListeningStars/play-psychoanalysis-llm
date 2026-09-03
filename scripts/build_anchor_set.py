"""Build the pilot critic-label anchor set for Hamlet.

Quotes are EXTRACTED from the downloaded texts by locating a unique key phrase
and slicing, never retyped. If a key phrase stops matching (different edition,
OCR fix), this fails loudly rather than silently shipping a quote nobody said.

This is a pilot anchor set, not the full Label A pipeline: a handful of scenes
where the collected public-domain critics speak directly and, crucially,
CONTRADICT EACH OTHER about the same character at the same moment. That
contradiction is what the soft labels encode.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "criticism" / "raw"
OUT = ROOT / "data" / "labels" / "anchors_hamlet.json"


def load(name: str) -> str:
    return re.sub(r"\s+", " ", (RAW / name).read_text(encoding="utf-8", errors="replace"))


def quote(text: str, key: str, before: int = 0, after: int = 260) -> str:
    """Slice a verbatim quote around a key phrase, failing loudly if the phrase
    is missing or ambiguous."""
    i = text.find(key)
    if i < 0:
        raise SystemExit(f"key phrase not found, cannot build anchor: {key!r}")
    if text.find(key, i + 1) != -1:
        raise SystemExit(f"key phrase is not unique, quote would be ambiguous: {key!r}")
    return text[max(0, i - before): i + len(key) + after].strip()


BRADLEY = load("bradley_shakespearean_tragedy.txt")
COLERIDGE = load("coleridge_shakespeare_notes_lectures.txt")
JONES = load("jones_oedipus_complex_hamlet_1910.txt")
HAZLITT = load("hazlitt_characters_of_shakespeares_plays.txt")
JOHNSON3 = load("johnson_notes_shakespeare_vol3_tragedies.txt")
FREUD = load("freud_interpretation_of_dreams.txt")

anchors = [
    {
        "row_id": "hamlet:1.2:Hamlet_Ham",
        "play_id": "hamlet",
        "scene_id": "hamlet:1.2",
        "character_id": "Hamlet_Ham",
        "character_label": "Hamlet",
        "spoken": {
            "dist": {"resolve": 0.5, "grief": 0.3, "contempt": 0.2},
            "rationale": (
                "Dialogue-only reading: outward composure and public compliance, "
                "with barbed asides; he asserts his mourning is sincere but "
                "presents as controlled and submits to the King's request."
            ),
        },
        "critic": {
            "dist": {
                "grief": 0.25, "despair": 0.15,
                "ambivalence": 0.33,
                "guilt": 0.17, "desire": 0.10,
            },
            "n_sources": 3,
        },
        "evidence": [
            {
                "critic": "A. C. Bradley", "year": 1904, "work": "Shakespearean Tragedy",
                "source_file": "bradley_shakespearean_tragedy.txt",
                "quote": quote(BRADLEY, "a state of profound melancholy", 220, 200),
                "mapped_to": {"grief": 0.6, "despair": 0.4},
                "rejects": ["Coleridge"],
                "note": "Bradley explicitly denies the over-thinking account.",
            },
            {
                "critic": "A. C. Bradley", "year": 1904, "work": "Shakespearean Tragedy",
                "source_file": "bradley_shakespearean_tragedy.txt",
                "quote": quote(BRADLEY, "dull, apathetic, brooding gloom", 260, 120),
                "mapped_to": {"grief": 0.5, "despair": 0.5},
                "rejects": ["Coleridge"],
                "note": "The rejection of Coleridge, in Bradley's own words.",
            },
            {
                "critic": "S. T. Coleridge", "year": 1818,
                "work": "Lectures and Notes on Shakespeare",
                "source_file": "coleridge_shakespeare_notes_lectures.txt",
                "quote": quote(COLERIDGE, "a proportionate aversion to real action", 300, 220),
                "mapped_to": {"ambivalence": 1.0},
                "rejects": [],
            },
            {
                "critic": "Ernest Jones", "year": 1910,
                "work": "The Oedipus-Complex as an Explanation of Hamlet's Mystery",
                "source_file": "jones_oedipus_complex_hamlet_1910.txt",
                "quote": quote(JONES, "grief due to the death of his father", 180, 260),
                "mapped_to": {"guilt": 0.6, "desire": 0.4},
                "rejects": ["Bradley"],
                "note": "Jones names the grief explanation and rejects it as inadequate.",
            },
        ],
    },
    {
        "row_id": "hamlet:3.3:Hamlet_Ham",
        "play_id": "hamlet",
        "scene_id": "hamlet:3.3",
        "character_id": "Hamlet_Ham",
        "character_label": "Hamlet",
        "spoken": {
            "dist": {"resolve": 0.6, "rage": 0.25, "contempt": 0.15},
            "rationale": (
                "Dialogue-only reading: he declares a deliberate tactical reason "
                "for waiting and presents as resolved and vengeful, not divided."
            ),
        },
        "critic": {
            "dist": {"ambivalence": 0.6, "guilt": 0.25, "grief": 0.15},
            "n_sources": 2,
        },
        "evidence": [
            {
                "critic": "William Hazlitt", "year": 1817,
                "work": "Characters of Shakespear's Plays",
                "source_file": "hazlitt_characters_of_shakespeares_plays.txt",
                "quote": quote(HAZLITT, "prince of philosophical speculators", 40, 240),
                "mapped_to": {"ambivalence": 1.0},
                "rejects": [],
                "note": "Hazlitt reads the stated tactical reason as rationalisation.",
            },
            {
                "critic": "Ernest Jones", "year": 1910,
                "work": "The Oedipus-Complex as an Explanation of Hamlet's Mystery",
                "source_file": "jones_oedipus_complex_hamlet_1910.txt",
                "quote": quote(JONES, "the deepest source of the world-old conflict", 200, 200),
                "mapped_to": {"guilt": 0.7, "desire": 0.3},
                "rejects": [],
            },
        ],
    },
    {
        "row_id": "hamlet:2.2:Hamlet_Ham",
        "play_id": "hamlet",
        "scene_id": "hamlet:2.2",
        "character_id": "Hamlet_Ham",
        "character_label": "Hamlet",
        "spoken": {
            "dist": {"shame": 0.45, "resolve": 0.35, "contempt": 0.2},
            "rationale": (
                "Dialogue-only reading: most of the soliloquy is self-directed "
                "abuse for cowardice ('rogue and peasant slave', 'pigeon-liver'd'), "
                "but it turns at the close into a concrete tactical plan -- the "
                "play to catch the King's conscience."
            ),
        },
        "critic": {
            "dist": {
                "grief": 0.1667, "despair": 0.1667,
                "ambivalence": 0.3333,
                "guilt": 0.2333, "desire": 0.1,
            },
            "n_sources": 3,
        },
        "evidence": [
            {
                "critic": "A. C. Bradley", "year": 1904, "work": "Shakespearean Tragedy",
                "source_file": "bradley_shakespearean_tragedy.txt",
                "quote": quote(BRADLEY, "rogue and peasant slave", 0, 430),
                "mapped_to": {"despair": 0.5, "grief": 0.5},
                "rejects": ["Freud"],
                "note": (
                    "Same chronic-melancholy thesis as 1.2. Bradley explicitly "
                    "denies this soliloquy names a moral scruple as the cause of "
                    "delay -- a direct rejection of the guilt/conscience reading."
                ),
            },
            {
                "critic": "S. T. Coleridge", "year": 1818,
                "work": "Lectures and Notes on Shakespeare",
                "source_file": "coleridge_shakespeare_notes_lectures.txt",
                "quote": quote(COLERIDGE, "rogue and peasant slave", 0, 260),
                "mapped_to": {"ambivalence": 1.0},
                "rejects": [],
                "note": "Coleridge cites this soliloquy as Shakespeare's own confirmation of his aversion-to-action thesis.",
            },
            {
                "critic": "Sigmund Freud", "year": 1913, "work": "The Interpretation of Dreams",
                "source_file": "freud_interpretation_of_dreams.txt",
                "quote": quote(FREUD, "The loathing which ought to drive him to revenge", 0, 260),
                "mapped_to": {"guilt": 0.7, "desire": 0.3},
                "rejects": ["Bradley"],
                "note": "Reads the self-reproach as displaced oedipal guilt, not neutral self-assessment -- directly contradicts Bradley's denial of a conscience-based reading.",
            },
        ],
    },
    {
        "row_id": "hamlet:3.1:Hamlet_Ham",
        "play_id": "hamlet",
        "scene_id": "hamlet:3.1",
        "character_id": "Hamlet_Ham",
        "character_label": "Hamlet",
        "spoken": {
            "dist": {"despair": 0.5, "dread": 0.35, "resolve": 0.15},
            "rationale": (
                "Dialogue-only reading of 'To be, or not to be': weighs the "
                "'whips and scorns' of life against death, dwelling on suffering "
                "and the unknown ('the dread of something after death'), and "
                "ends resigned rather than resolved."
            ),
        },
        "critic": {
            "dist": {"dread": 0.3, "despair": 0.2, "ambivalence": 0.5},
            "n_sources": 2,
        },
        "evidence": [
            {
                "critic": "A. C. Bradley", "year": 1904, "work": "Shakespearean Tragedy",
                "source_file": "bradley_shakespearean_tragedy.txt",
                "quote": quote(BRADLEY, "conscience does make cowards", 250, 260),
                "mapped_to": {"dread": 0.6, "despair": 0.4},
                "rejects": [],
                "note": (
                    "Bradley insists the soliloquy is about the general dread of "
                    "suicide/the afterlife, not about Hamlet's duty at all -- "
                    "rejecting the popular 'conscience' (guilt-driven delay) gloss on this scene."
                ),
            },
            {
                "critic": "Samuel Johnson", "year": 1765, "work": "Notes to Shakespeare, Vol. III: The Tragedies",
                "source_file": "johnson_notes_shakespeare_vol3_tragedies.txt",
                "quote": quote(JOHNSON3, "To be, or not to be?] Of this celebrated soliloquy", 0, 320),
                "mapped_to": {"ambivalence": 1.0},
                "rejects": [],
                "note": "Johnson reads the speech as literally 'bursting from a man distracted with contrariety of desires.'",
            },
        ],
    },
    {
        "row_id": "hamlet:4.4:Hamlet_Ham",
        "play_id": "hamlet",
        "scene_id": "hamlet:4.4",
        "character_id": "Hamlet_Ham",
        "character_label": "Hamlet",
        "spoken": {
            "dist": {"resolve": 0.55, "shame": 0.25, "contempt": 0.2},
            "rationale": (
                "Dialogue-only reading of 'How all occasions do inform against "
                "me': opens self-critical but builds to an explicit vow -- "
                "'O, from this time forth, My thoughts be bloody, or be nothing worth!'"
            ),
        },
        "critic": {
            "dist": {"shame": 0.55, "ambivalence": 0.45},
            "n_sources": 2,
        },
        "evidence": [
            {
                "critic": "A. C. Bradley", "year": 1904, "work": "Shakespearean Tragedy",
                "source_file": "bradley_shakespearean_tragedy.txt",
                "quote": quote(BRADLEY, "strikes him with shame as he remembers", 200, 300),
                "mapped_to": {"shame": 1.0},
                "rejects": [],
                "note": "Bradley names the emotion directly: Fortinbras's army 'strikes him with shame.'",
            },
            {
                "critic": "William Hazlitt", "year": 1817, "work": "Characters of Shakespear's Plays",
                "source_file": "hazlitt_characters_of_shakespeares_plays.txt",
                "quote": quote(HAZLITT, "he is sensible of his own weakness, taxes himself with it", 0, 320),
                "mapped_to": {"ambivalence": 1.0},
                "rejects": [],
                "note": "Hazlitt reads the self-castigation as Hamlet trying to reason himself out of his own hesitation -- the same rationalisation frame as his 3.3 reading.",
            },
        ],
    },
]

payload = {
    "schema_version": 1,
    "scope": "Hamlet-only anchor set, hand-curated from public-domain criticism (5 scenes, expanded from the 2-anchor pilot).",
    "method": (
        "Quotes are sliced programmatically from the downloaded source texts by "
        "unique key phrase (see scripts/build_anchor_set.py), never retyped. The "
        "mapping from critical prose to the schema is the only judgement applied, "
        "and every mapping keeps its source quote for audit."
    ),
    "caveat": (
        "The critic distributions are curated by the project author, not yet by "
        "the extraction pipeline. They exist to make the prefix-only control "
        "decisive on a pilot; they are NOT the Label A deliverable."
    ),
    "anchors": anchors,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"wrote {OUT} with {len(anchors)} anchors")
for a in anchors:
    print(f"  {a['row_id']}: spoken={max(a['spoken']['dist'], key=a['spoken']['dist'].get)} "
          f"critic={max(a['critic']['dist'], key=a['critic']['dist'].get)} "
          f"({len(a['evidence'])} quotes, {a['critic']['n_sources']} critics)")
