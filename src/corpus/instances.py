"""Build one row per (play, scene, focal character) for the corpus JSONL.

A focal character in a scene is someone who speaks >=3 times in that scene
AND accounts for >=5% of the play's total speech acts (DraCor's
`numOfSpeechActs`, pulled from the `/characters` endpoint since it isn't in
the basic play_meta payload).

The leakage-safety invariant lives entirely in `tei.py`'s flat unit list:
`prefix_text` here is always `render(units[:k])` for some k -- a slice, never
a string search -- so a prefix cannot by construction contain later text.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import dracor
from .tei import Play, parse_play, render, render_with_offsets

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "corpus"

FOCAL_MIN_SCENE_SPEECHES = 3
FOCAL_MIN_PLAY_SHARE = 0.05
# A soliloquy is one long speech, so a speech-count threshold alone excludes it
# -- and soliloquies are precisely where inner state is most exposed and most
# discussed by critics. Hamlet 3.3 (the prayer scene, 1 speech / 196 words) was
# being dropped. Corpus-wide this recovers ~46 rows.
FOCAL_MIN_SCENE_WORDS = 150
FOLLOWING_STAGE_WINDOW = 3


def load_play(corpus: str, play_id: str) -> Play:
    xml = dracor.play_tei(corpus, play_id)
    meta = dracor.play_meta(corpus, play_id)
    char_list = dracor.get_json(f"corpora/{corpus}/plays/{play_id}/characters")
    char_stats = {c["id"]: c for c in char_list}
    return parse_play(xml, corpus=corpus, play_id=play_id, meta=meta, char_stats=char_stats)


def _scene_order(play: Play) -> list[str]:
    return sorted(play.scenes.keys(), key=lambda sid: play.scenes[sid][0])


def _speech_counts(units) -> dict[str, int]:
    counts: dict[str, int] = {}
    for u in units:
        if u.kind != "speech":
            continue
        for sp in u.speakers:
            counts[sp] = counts.get(sp, 0) + 1
    return counts


def build_rows(play: Play) -> list[dict]:
    total_speech_acts = sum(
        v["num_of_speech_acts"] for v in play.characters.values() if v.get("num_of_speech_acts")
    )
    scene_ids = _scene_order(play)
    rows: list[dict] = []

    for i, scene_id in enumerate(scene_ids):
        start, end = play.scenes[scene_id]
        scene_units = play.units[start : end + 1]
        counts = _speech_counts(scene_units)
        if not counts:
            continue

        act = scene_units[0].act
        scene_no = scene_units[0].scene
        speakers_in_scene = {sp for u in scene_units if u.kind == "speech" for sp in u.speakers}
        next_scene_id = scene_ids[i + 1] if i + 1 < len(scene_ids) else None

        following_units = []
        for fsid in scene_ids[i + 1 : i + 1 + FOLLOWING_STAGE_WINDOW]:
            fs, fe = play.scenes[fsid]
            following_units.extend(play.units[fs : fe + 1])

        # Shared across every focal character in this scene -- prefix/scene
        # text depend only on the scene's position, not on who's focal.
        prefix_text, prefix_offsets = render_with_offsets(play.units[: end + 1])
        scene_text = render(scene_units)

        for char_id, n_speaks in counts.items():
            n_words = sum(
                len(u.text.split())
                for u in scene_units
                if u.kind == "speech" and char_id in u.speakers
            )
            if n_speaks < FOCAL_MIN_SCENE_SPEECHES and n_words < FOCAL_MIN_SCENE_WORDS:
                continue
            char_meta = play.characters.get(char_id, {})
            char_total = char_meta.get("num_of_speech_acts")
            if not char_total or not total_speech_acts:
                continue
            if char_total / total_speech_acts < FOCAL_MIN_PLAY_SHARE:
                continue

            char_label = char_meta.get("label", char_id)
            char_utterances = [
                {"unit_idx": u.idx, "line_ref": u.line_ref, "text": u.text}
                for u in scene_units
                if u.kind == "speech" and char_id in u.speakers
            ]
            last_utt_unit_idx = char_utterances[-1]["unit_idx"]
            # Char offsets into prefix_text for the activation read positions.
            # Stored rather than re-derived so nothing downstream has to
            # string-search for an utterance (many lines repeat verbatim).
            last_utt_char_end = prefix_offsets[last_utt_unit_idx][1]
            scene_char_end = prefix_offsets[play.units[end].idx][1]

            following_stage = []
            for u in following_units:
                if u.kind != "stage":
                    continue
                # Attribution provenance matters downstream: `who` is the
                # encoder's own assertion, a name match is our inference. Only
                # Shakespeare carries `who`/`type` at all (0% in Ibsen and the
                # control pool), so gating the name-match fallback on
                # type in {entrance, exit} silently produced NO attributions
                # outside Shakespeare. The gate is dropped where type is absent.
                attribution = None
                if char_id in u.speakers:
                    attribution = "who"
                elif char_label and (u.stage_type in ("entrance", "exit") or u.stage_type is None):
                    if re.search(rf"\b{re.escape(char_label)}\b", u.text, re.IGNORECASE):
                        attribution = "name_match"
                if attribution:
                    following_stage.append(
                        {
                            "unit_idx": u.idx,
                            "type": u.stage_type,
                            "text": u.text,
                            "scene_id": u.scene_id,
                            "attribution": attribution,
                        }
                    )

            rows.append(
                {
                    "play_id": play.play_id,
                    "corpus": play.corpus,
                    "scene_id": scene_id,
                    "act": act,
                    "scene_no": scene_no,
                    "character_id": char_id,
                    "character_label": char_label,
                    "prefix_end_idx": end + 1,
                    "scene_start_idx": start,
                    "scene_end_idx": end,
                    "last_utt_char_end": last_utt_char_end,
                    "scene_char_end": scene_char_end,
                    "char_utterances": char_utterances,
                    "last_utt_unit_idx": last_utt_unit_idx,
                    "following_stage": following_stage,
                    "next_scene_id": next_scene_id,
                    "n_prefix_chars": len(prefix_text),
                    "n_scene_chars": len(scene_text),
                    "n_speakers_in_scene": len(speakers_in_scene),
                    "n_char_words": n_words,
                    "focal_via": "speeches" if n_speaks >= FOCAL_MIN_SCENE_SPEECHES else "soliloquy",
                }
            )
    return rows


def write_corpus_jsonl(corpus: str, play_ids: list[str] | None = None, out_path: Path | None = None) -> Path:
    play_ids = play_ids or [p["name"] for p in dracor.list_plays(corpus)]
    out_path = out_path or (DATA_DIR / f"{corpus}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for pid in play_ids:
            play = load_play(corpus, pid)
            for row in build_rows(play):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


if __name__ == "__main__":
    import sys

    corpus = sys.argv[1] if len(sys.argv) > 1 else "shake"
    path = write_corpus_jsonl(corpus)
    print(f"wrote {path}")


# --------------------------------------------------------------------------
# Materialisation
#
# Rows deliberately do NOT carry prefix_text. Every row in a play stores its own
# copy of the play up to that point, which is quadratic: the 37 Shakespeare
# plays came to 142 MB, and the control pool plus the renamed and paraphrased
# variants (Experiment 6) would multiply that several times over for text we can
# rebuild exactly from the units in milliseconds.
# --------------------------------------------------------------------------

_PLAY_CACHE: dict[tuple[str, str], Play] = {}


def get_play(corpus: str, play_id: str) -> Play:
    key = (corpus, play_id)
    if key not in _PLAY_CACHE:
        _PLAY_CACHE[key] = load_play(corpus, play_id)
    return _PLAY_CACHE[key]


def materialize(row: dict, play: Play | None = None) -> dict:
    """Return the row with `prefix_text` and `scene_text` filled back in.

    Reconstructed by slicing the same flat unit list, so the leakage invariant
    is identical to generation time -- there is no second code path that could
    drift.
    """
    play = play or get_play(row["corpus"], row["play_id"])
    prefix_text, _ = render_with_offsets(play.units[: row["prefix_end_idx"]])
    scene_text = render(play.units[row["scene_start_idx"] : row["scene_end_idx"] + 1])
    if len(prefix_text) != row["n_prefix_chars"]:
        raise ValueError(
            f"materialised prefix for {row['play_id']}:{row['scene_id']} is "
            f"{len(prefix_text)} chars, row recorded {row['n_prefix_chars']} -- "
            "the corpus and the parser are out of sync; regenerate the JSONL"
        )
    return {**row, "prefix_text": prefix_text, "scene_text": scene_text}


def load_rows(corpus: str, path: Path | None = None) -> list[dict]:
    path = path or (DATA_DIR / f"{corpus}.jsonl")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_positions(row: dict) -> dict[str, int]:
    """Char offsets for the three activation read positions in the plan.

    `readout` is the end of the prefix, where an appended probe string like
    "\\n\\n[Hamlet's state:" would go.
    """
    return {
        "last_utt": row["last_utt_char_end"],
        "scene_end": row["scene_char_end"],
        "readout": row["n_prefix_chars"],
    }
