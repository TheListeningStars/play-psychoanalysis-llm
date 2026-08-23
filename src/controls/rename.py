"""Rename characters consistently across a play.

Two jobs, both about memorisation:

1. As the second arm of the prefix-only control. If a model recovers the critic
   reading with real names but not with renamed ones, it was recalling
   criticism about Hamlet, not inferring a state from dialogue.
2. As the Experiment 6 contamination control, where the probe must survive the
   rename or it was reading play identity rather than character state.

The rename has to be applied to the UNIT LIST, not to rendered text. Rendering
first and regexing after would miss speaker labels (which are upper-cased) and
would risk partial matches inside other words. Working on units means each
field is replaced under its own rules.
"""
from __future__ import annotations

import re
from dataclasses import replace

# Deliberately plain, register-neutral names. Anything era-flavoured ("Aldous",
# "Percival") reintroduces a period signal, and anything modern ("Kayden")
# creates a jarring mismatch with the verse that could itself perturb the model.
SUBSTITUTES = [
    "Alden", "Brenna", "Corwin", "Delia", "Ewan", "Fenna", "Goran", "Halle",
    "Ivor", "Juna", "Kesler", "Lira", "Marek", "Nessa", "Orin", "Petra",
    "Quill", "Rhea", "Soren", "Talia", "Ulric", "Vesna", "Wren", "Xander",
    "Yarrow", "Zelda", "Aric", "Bryn", "Cade", "Doran", "Esme", "Faris",
    "Galen", "Hesper", "Idris", "Jora", "Kaeda", "Lorne", "Mira", "Noll",
]


def build_mapping(character_labels: dict[str, str], *, seed: int = 0) -> dict[str, str]:
    """character_id -> new label.

    Assigned longest-label-first so that when one name contains another
    ("Henry" inside "Henry Bolingbroke") the longer is replaced before the
    shorter can eat its prefix.
    """
    import random

    rng = random.Random(seed)
    pool = SUBSTITUTES[:]
    rng.shuffle(pool)

    ordered = sorted(character_labels.items(), key=lambda kv: -len(kv[1] or ""))
    mapping: dict[str, str] = {}
    for i, (char_id, label) in enumerate(ordered):
        if not label:
            continue
        mapping[char_id] = pool[i % len(pool)] if i < len(pool) else f"Person{i}"
    return mapping


def _name_pattern(label: str) -> re.Pattern:
    """Whole-word, case-insensitive, tolerant of the possessive.

    Uses a lookahead rather than \\b at the end so "Hamlet's" matches on
    "Hamlet" and the possessive is preserved by the replacement.
    """
    return re.compile(rf"\b{re.escape(label)}\b", re.IGNORECASE)


def _apply_case(original: str, replacement: str) -> str:
    """Preserve the original's casing convention.

    Speaker labels render upper-case (HAMLET) and dialogue mentions render
    title-case (Hamlet). Replacing without matching case would make the
    speaker lines visibly inconsistent and hand the model a tell.
    """
    if original.isupper():
        return replacement.upper()
    if original.islower():
        return replacement.lower()
    return replacement


def rename_text(text: str, label_map: dict[str, str]) -> str:
    """Replace every character label in `text`, longest first."""
    for label in sorted(label_map, key=len, reverse=True):
        new = label_map[label]
        text = _name_pattern(label).sub(lambda m: _apply_case(m.group(0), new), text)
    return text


def rename_play(play, *, seed: int = 0):
    """Return (renamed_play, id_to_new_label).

    `play` is a corpus.tei.Play. Units are rebuilt rather than mutated so the
    original stays usable in the same process -- both variants are needed in
    the same run for the comparison to be paired.
    """
    id_map = build_mapping(
        {cid: meta.get("label", cid) for cid, meta in play.characters.items()}, seed=seed
    )
    label_map = {
        play.characters[cid].get("label", cid): new
        for cid, new in id_map.items()
        if play.characters[cid].get("label")
    }

    new_units = []
    for u in play.units:
        new_units.append(
            replace(
                u,
                text=rename_text(u.text, label_map),
                speaker_label=(
                    _apply_case(u.speaker_label, label_map.get(u.speaker_label.strip(), u.speaker_label))
                    if u.speaker_label and u.speaker_label.strip() in label_map
                    else (rename_text(u.speaker_label, label_map) if u.speaker_label else u.speaker_label)
                ),
                inline_stages=[(off, t, rename_text(txt, label_map)) for off, t, txt in u.inline_stages],
            )
        )

    new_chars = {
        cid: {**meta, "label": id_map.get(cid, meta.get("label", cid))}
        for cid, meta in play.characters.items()
    }
    renamed = replace(play, units=new_units, characters=new_chars)
    return renamed, id_map


def leakage_check(text: str, original_labels: list[str]) -> list[str]:
    """Any original name still present after renaming.

    Must be empty. A single surviving "Hamlet" restores the memorisation
    shortcut and quietly invalidates the control.
    """
    return [lab for lab in original_labels if lab and _name_pattern(lab).search(text)]
