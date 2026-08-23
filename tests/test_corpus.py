"""Tests for the corpus pipeline (src/corpus/tei.py, src/corpus/instances.py).

Priority #1, by a wide margin: the leakage test. If a prefix ever contains
text from later in the play, every downstream probing result becomes fake
and looks great while being worthless. Everything else here is secondary.

Network note: these hit the DraCor API through `dracor.py`'s disk cache
(data/cache/). First run per play is a real HTTP call; every run after is
local and fast.
"""
from __future__ import annotations

import functools
import re

import pytest
from lxml import etree

from src.corpus import dracor
from src.corpus.instances import build_rows, materialize, read_positions, load_play
from src.corpus.tei import Play, render

TEI_NS = {"t": "http://www.tei-c.org/ns/1.0"}

# "a-dolls-house" (per the plan) doesn't exist as a play id in the `ibs`
# corpus -- DraCor's Ibsen corpus is Norwegian-original, and the play is
# `et-dukkehjem`. Used in place of it throughout.
PLAYS = [
    ("shake", "hamlet"),
    ("shake", "macbeth"),
    ("shake", "king-lear"),
    ("ibs", "et-dukkehjem"),
]


@functools.lru_cache(maxsize=None)
def _play(corpus: str, play_id: str) -> Play:
    return load_play(corpus, play_id)


@functools.lru_cache(maxsize=None)
def _rows(corpus: str, play_id: str) -> tuple[dict, ...]:
    return tuple(build_rows(_play(corpus, play_id)))


@functools.lru_cache(maxsize=None)
def _mrows(corpus: str, play_id: str) -> tuple[dict, ...]:
    """Rows with prefix_text/scene_text rebuilt. Rows no longer store the text
    (it was quadratic), so the leakage test runs through the same
    materialisation path production uses -- which makes it a stronger test, not
    a weaker one."""
    play = _play(corpus, play_id)
    return tuple(materialize(r, play) for r in _rows(corpus, play_id))


def _word_ngrams(text: str, n: int = 6) -> list[str]:
    words = text.split()
    return [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]


# --------------------------------------------------------------------------
# 1. Leakage test -- the one that matters.
# --------------------------------------------------------------------------


class TestNoLeakage:
    """For every row in >=3 plays, take distinctive >=6-token word sequences
    from several units strictly after prefix_end_idx and assert none of them
    appear in prefix_text. Checked via units[] slicing only -- never via a
    string search over the full play -- so this test would catch a
    regression to a search/regex-based prefix builder too."""

    @pytest.mark.parametrize("corpus,play_id", PLAYS)
    def test_no_future_text_in_prefix(self, corpus, play_id):
        play = _play(corpus, play_id)
        rows = _mrows(corpus, play_id)
        assert rows, f"no rows generated for {play_id}"

        checked_ngrams = 0
        for row in rows:
            later_units = play.units[row["prefix_end_idx"] :]
            # Check many later units per row, not just the very next one --
            # spread across the whole remaining tail of the play.
            sample = later_units[::max(1, len(later_units) // 25)][:30]
            for u in sample:
                if u.kind != "speech" or len(u.text.split()) < 6:
                    continue
                for ngram in _word_ngrams(u.text)[:4]:
                    checked_ngrams += 1
                    assert ngram not in row["prefix_text"], (
                        f"LEAKAGE in {play_id} scene={row['scene_id']} "
                        f"char={row['character_id']}: found future text "
                        f"from unit {u.idx} ('{ngram}') in prefix_text "
                        f"(prefix_end_idx={row['prefix_end_idx']})"
                    )
        assert checked_ngrams > 20, f"leakage test barely exercised for {play_id}"

    def test_at_least_three_plays_covered(self):
        assert len({p for _, p in PLAYS}) >= 3


# --------------------------------------------------------------------------
# 2. Monotonicity / partition of units into scenes.
# --------------------------------------------------------------------------


class TestMonotonicityAndPartition:
    @pytest.mark.parametrize("corpus,play_id", PLAYS)
    def test_unit_idx_gapless_and_increasing(self, corpus, play_id):
        play = _play(corpus, play_id)
        assert len(play.units) > 0
        for i, u in enumerate(play.units):
            assert u.idx == i, f"{play_id}: unit at position {i} has idx {u.idx}"

    @pytest.mark.parametrize("corpus,play_id", PLAYS)
    def test_scenes_contiguous_non_overlapping_and_total(self, corpus, play_id):
        play = _play(corpus, play_id)
        ranges = sorted(play.scenes.values())
        assert ranges, f"{play_id}: no scenes parsed"

        prev_end = -1
        covered = 0
        for start, end in ranges:
            assert start <= end
            assert start == prev_end + 1, (
                f"{play_id}: scene range [{start},{end}] doesn't immediately "
                f"follow previous end {prev_end} -- gap or overlap"
            )
            covered += end - start + 1
            prev_end = end
        assert prev_end == len(play.units) - 1
        assert covered == len(play.units)

    @pytest.mark.parametrize("corpus,play_id", PLAYS)
    def test_every_unit_in_exactly_one_scene(self, corpus, play_id):
        play = _play(corpus, play_id)
        owner: dict[int, str] = {}
        for scene_id, (start, end) in play.scenes.items():
            for i in range(start, end + 1):
                assert i not in owner, (
                    f"{play_id}: unit {i} claimed by both {owner.get(i)} and {scene_id}"
                )
                owner[i] = scene_id
        assert set(owner) == set(range(len(play.units)))


# --------------------------------------------------------------------------
# 3. Prefix containment across consecutive scenes.
# --------------------------------------------------------------------------


class TestPrefixContainment:
    @pytest.mark.parametrize("corpus,play_id", PLAYS)
    def test_prefix_is_strict_prefix_of_next(self, corpus, play_id):
        play = _play(corpus, play_id)
        scene_ids = sorted(play.scenes.keys(), key=lambda sid: play.scenes[sid][0])
        prefixes = [render(play.units[: play.scenes[sid][1] + 1]) for sid in scene_ids]
        for a, b in zip(prefixes, prefixes[1:]):
            assert b.startswith(a), "later scene's prefix does not extend earlier scene's prefix"
            assert len(b) > len(a)


# --------------------------------------------------------------------------
# 4. Speaker labels excluded from dialogue text.
# --------------------------------------------------------------------------


class TestSpeakerLabelExcluded:
    def test_hamlet_label_not_in_own_speech_text(self):
        play = _play("shake", "hamlet")
        hamlet_speeches = [
            u for u in play.units if u.kind == "speech" and (u.speaker_label or "").strip() == "HAMLET"
        ]
        assert len(hamlet_speeches) > 50  # Hamlet has a lot to say
        for u in hamlet_speeches:
            assert not u.text.startswith("HAMLET"), f"speaker label leaked into text: {u.text[:40]!r}"
            assert "HAMLET\n" not in u.text


# --------------------------------------------------------------------------
# 5. Prose extraction across <lb> milestones.
# --------------------------------------------------------------------------


class TestProseExtraction:
    def test_hamlet_1_1_1(self):
        play = _play("shake", "hamlet")
        unit = next(u for u in play.units if u.line_ref == "1.1.1")
        assert unit.text == "Who’s there?"  # curly apostrophe, U+2019


# --------------------------------------------------------------------------
# 6. Nested <stage> (inside <sp>) not double-counted as its own unit.
# --------------------------------------------------------------------------


class TestNoDoubleCountingNestedStage:
    @pytest.mark.parametrize("corpus,play_id", PLAYS)
    def test_unit_count_matches_direct_xpath(self, corpus, play_id):
        xml = dracor.play_tei(corpus, play_id)
        root = etree.fromstring(xml)
        # Direct children of ANY <div> (scene, or an act/part standing in for
        # one when there's no scene subdivision) -- exactly what the parser
        # walks. Excludes <stage> nested inside <sp> or inside another
        # <stage>, since those aren't direct children of a <div>.
        sp_count = len(root.xpath("//t:div/t:sp", namespaces=TEI_NS))
        stage_count = len(root.xpath("//t:div/t:stage", namespaces=TEI_NS))

        play = _play(corpus, play_id)
        assert len(play.units) == sp_count + stage_count

    def test_hamlet_has_nested_stage_directions(self):
        # Sanity: Hamlet really does have asides nested inside <sp> (the
        # scenario this test class exists to guard against double-counting).
        xml = dracor.play_tei("shake", "hamlet")
        root = etree.fromstring(xml)
        nested = root.xpath("//t:sp/t:stage", namespaces=TEI_NS)
        assert len(nested) > 50

        play = _play("shake", "hamlet")
        speeches_with_inline = [u for u in play.units if u.kind == "speech" and u.inline_stages]
        assert len(speeches_with_inline) > 50


# --------------------------------------------------------------------------
# 7. Multi-speaker `who` parsed as a list.
# --------------------------------------------------------------------------


class TestMultiSpeakerWho:
    def test_cornelius_and_voltemand_joint_speech(self):
        play = _play("shake", "hamlet")
        matches = [
            u
            for u in play.units
            if u.kind == "speech" and "Cornelius_Ham" in u.speakers and "Voltemand_Ham" in u.speakers
        ]
        assert matches, "expected a joint Cornelius/Voltemand <sp> in Hamlet 1.2"
        assert len(matches[0].speakers) == 2


# --------------------------------------------------------------------------
# Extra structural coverage: divergences the parser had to absorb.
# --------------------------------------------------------------------------


class TestStructuralDivergences:
    def test_king_lear_act4_scene4_mislabeled_as_act_is_recovered(self):
        # King Lear's TEI has a genuine encoding bug: act 4 scene 4 is
        # tagged <div type="act" n="4"> instead of type="scene", sitting as
        # a sibling of proper scene divs. The parser doesn't special-case on
        # `type` at all (any div nested inside a div is scene-like), so this
        # should resolve to a normal scene_id "king-lear:4.4" with act=4.
        play = _play("shake", "king-lear")
        assert "king-lear:4.4" in play.scenes
        start, _ = play.scenes["king-lear:4.4"]
        assert play.units[start].act == 4

    def test_ibsen_flat_act_with_no_scenes(self):
        # et-dukkehjem has no <div type="scene"> at all -- <sp>/<stage> sit
        # directly under each <div type="act">. Each act should collapse to
        # exactly one scene.
        play = _play("ibs", "et-dukkehjem")
        act_scene_ids = [sid for sid in play.scenes if sid.startswith("et-dukkehjem:")]
        assert len(act_scene_ids) == 3  # 3 acts, 1 scene each
        for u in play.units:
            assert u.act in (1, 2, 3)

    def test_ibsen_units_have_no_line_ref(self):
        # No xml:id / line numbering at all in the Ibsen TEI.
        play = _play("ibs", "et-dukkehjem")
        assert all(u.line_ref is None for u in play.units)

    def test_rows_have_expected_fields(self):
        rows = _rows("shake", "hamlet")
        assert rows
        expected_keys = {
            "play_id", "corpus", "scene_id", "act", "scene_no", "character_id",
            "character_label", "prefix_end_idx", "scene_start_idx", "scene_end_idx",
            "last_utt_char_end", "scene_char_end", "char_utterances",
            "last_utt_unit_idx", "following_stage", "next_scene_id",
            "n_prefix_chars", "n_scene_chars", "n_speakers_in_scene",
            "n_char_words", "focal_via",
        }
        assert expected_keys.issubset(rows[0].keys())
        # text is NOT stored on rows any more
        assert "prefix_text" not in rows[0] and "scene_text" not in rows[0]
        for row in rows:
            # focal via speeches OR via soliloquy length
            assert len(row["char_utterances"]) >= 3 or row["n_char_words"] >= 150
            assert row["prefix_end_idx"] == row["scene_end_idx"] + 1

    def test_materialize_roundtrip(self):
        play = _play("shake", "hamlet")
        for row in _rows("shake", "hamlet")[:5]:
            m = materialize(row, play)
            assert m["n_prefix_chars"] == len(m["prefix_text"])
            assert m["n_scene_chars"] == len(m["scene_text"])
            # the scene must be the tail of its own prefix
            assert m["prefix_text"].endswith(m["scene_text"][-200:])

    def test_read_positions_land_on_the_right_text(self):
        """The offsets are what the activation code turns into token indices.
        If they point at the wrong place, every probe reads the wrong token and
        nothing downstream would reveal it."""
        play = _play("shake", "hamlet")
        for row in _rows("shake", "hamlet")[:10]:
            m = materialize(row, play)
            pos = read_positions(row)
            assert pos["readout"] == len(m["prefix_text"])
            assert 0 < pos["last_utt"] <= pos["readout"]
            assert pos["scene_end"] == pos["readout"]
            # the char just before last_utt must be the end of that character's
            # final line in the scene
            tail = m["prefix_text"][: pos["last_utt"]]
            last_line = row["char_utterances"][-1]["text"].split()[-3:]
            assert " ".join(last_line).rstrip(" ,.;:!?") in tail[-400:]


class TestStageAttribution:
    """`following_stage` attribution and its provenance.

    Only Shakespeare carries `who`/`type` on <stage>; Ibsen and the obscure-play
    control pool carry neither. Gating the name-match fallback on
    type in {entrance, exit} therefore produced zero attributions outside
    Shakespeare -- a code choice that looked like a property of the data.
    """

    def test_shakespeare_prefers_the_encoders_own_attribution(self):
        rows = _rows("shake", "hamlet")
        provs = [s["attribution"] for r in rows for s in r["following_stage"]]
        assert provs, "no stage attributions at all in Hamlet"
        assert provs.count("who") > provs.count("name_match")

    def test_ibsen_recovers_attributions_via_name_match(self):
        rows = _rows("ibs", "et-dukkehjem")
        attributed = [r for r in rows if r["following_stage"]]
        assert attributed, "Ibsen still yields no stage attributions"
        # Ibsen has no `who` anywhere, so every attribution must be inferred
        assert all(s["attribution"] == "name_match"
                   for r in attributed for s in r["following_stage"])

    def test_attributed_stage_text_actually_names_the_character(self):
        """Guards the inference itself: a name_match attribution must contain
        the character's label as a whole word, or we are inventing action
        labels for characters who are not in the direction."""
        import re
        for corpus, play_id in (("shake", "hamlet"), ("ibs", "et-dukkehjem")):
            for r in _rows(corpus, play_id):
                for s in r["following_stage"]:
                    if s["attribution"] == "name_match":
                        assert re.search(
                            rf"\b{re.escape(r['character_label'])}\b",
                            s["text"], re.IGNORECASE,
                        ), f"{r['character_label']} not named in: {s['text'][:80]}"

    def test_following_stage_only_looks_forward(self):
        """The action label must come from AFTER the focal scene, or the
        dependent variable leaks into the prefix the probe reads."""
        for corpus, play_id in (("shake", "hamlet"), ("ibs", "et-dukkehjem")):
            for r in _rows(corpus, play_id):
                for s in r["following_stage"]:
                    assert s["unit_idx"] > r["scene_end_idx"], (
                        f"{play_id} {r['scene_id']}: following_stage unit "
                        f"{s['unit_idx']} is not after scene end {r['scene_end_idx']}"
                    )


class TestSoliloquyRule:
    """A speech-count threshold alone excludes soliloquies, which are exactly
    the scenes where inner state is most exposed and most written about.
    Hamlet 3.3 (one 196-word speech) was being dropped."""

    def test_hamlet_prayer_scene_is_included(self):
        rows = _rows("shake", "hamlet")
        match = [r for r in rows
                 if r["scene_id"] == "hamlet:3.3" and r["character_id"] == "Hamlet_Ham"]
        assert match, "Hamlet 3.3 soliloquy missing from the corpus"
        assert match[0]["focal_via"] == "soliloquy"

    def test_focal_via_is_recorded_for_every_row(self):
        for corpus, play_id in (("shake", "hamlet"), ("ibs", "et-dukkehjem")):
            for r in _rows(corpus, play_id):
                assert r["focal_via"] in ("speeches", "soliloquy")

    def test_soliloquy_rows_are_genuinely_long(self):
        """Guards against the word threshold letting in trivial rows."""
        for corpus, play_id in (("shake", "hamlet"), ("shake", "king-lear")):
            for r in _rows(corpus, play_id):
                if r["focal_via"] == "soliloquy":
                    assert r["n_char_words"] >= 150
                    assert len(r["char_utterances"]) < 3
