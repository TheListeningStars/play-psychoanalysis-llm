"""Anchor-set provenance tests.

The anchor set is the pilot critic label. Its whole value is that every mapping
is backed by a verbatim quote from a named public-domain critic. These tests
guard that property, because a quote that has silently drifted from its source
is worse than no quote -- it looks like evidence.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.labels.schema import STATES, StateLabel, disagrees, total_variation

ROOT = Path(__file__).resolve().parents[1]
ANCHORS = ROOT / "data" / "labels" / "anchors_hamlet.json"
RAW = ROOT / "data" / "criticism" / "raw"

pytestmark = pytest.mark.skipif(
    not ANCHORS.exists(), reason="anchor set not built (run scripts/build_anchor_set.py)"
)


@pytest.fixture(scope="module")
def payload():
    return json.loads(ANCHORS.read_text(encoding="utf-8"))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def test_anchors_exist(payload):
    assert payload["anchors"], "no anchors"


def test_every_quote_is_verbatim_in_its_source(payload):
    """The provenance guarantee. If this fails, a quote in the anchor file is
    not actually in the text it is attributed to."""
    for a in payload["anchors"]:
        for e in a["evidence"]:
            src = RAW / e["source_file"]
            assert src.exists(), f"missing source {e['source_file']}"
            text = _norm(src.read_text(encoding="utf-8", errors="replace"))
            assert _norm(e["quote"]) in text, (
                f"quote attributed to {e['critic']} not found verbatim in "
                f"{e['source_file']}: {e['quote'][:90]!r}"
            )


def test_evidence_maps_only_to_known_states(payload):
    for a in payload["anchors"]:
        for e in a["evidence"]:
            assert set(e["mapped_to"]) <= set(STATES), f"unknown state in {e['critic']}"


def test_label_distributions_are_valid(payload):
    for a in payload["anchors"]:
        for key in ("critic", "spoken"):
            lab = StateLabel(dist=a[key]["dist"])
            assert abs(sum(lab.dist.values()) - 1.0) < 1e-6


def test_every_anchor_cites_at_least_one_critic(payload):
    for a in payload["anchors"]:
        assert a["evidence"], f"{a['row_id']} has no evidence"
        assert all(e.get("critic") and e.get("year") for e in a["evidence"])


def test_n_sources_matches_distinct_critics(payload):
    """A soft label claiming 3 sources must actually rest on 3 people."""
    for a in payload["anchors"]:
        distinct = {e["critic"] for e in a["evidence"]}
        assert a["critic"]["n_sources"] == len(distinct), (
            f"{a['row_id']}: n_sources={a['critic']['n_sources']} but "
            f"{len(distinct)} distinct critics {sorted(distinct)}"
        )


def test_anchors_are_disagreement_cases(payload):
    """These anchors exist to make the prefix-only control decisive, which
    requires the critic and spoken readings to actually differ."""
    for a in payload["anchors"]:
        critic = StateLabel(dist=a["critic"]["dist"])
        spoken = StateLabel(dist=a["spoken"]["dist"], source="spoken")
        assert disagrees(critic, spoken), f"{a['row_id']} is not a disagreement case"
        assert total_variation(critic, spoken) > 0.3


def test_multi_critic_anchor_has_real_disagreement(payload):
    """The soft label must reflect genuine spread, not one critic's view padded
    out. At least one anchor should carry an explicit mutual rejection."""
    rejecting = [
        e for a in payload["anchors"] for e in a["evidence"] if e.get("rejects")
    ]
    assert rejecting, "no anchor records one critic rejecting another"
    for a in payload["anchors"]:
        if a["critic"]["n_sources"] >= 3:
            assert StateLabel(dist=a["critic"]["dist"]).entropy > 1.0, (
                f"{a['row_id']} claims 3+ critics but the label is near-certain"
            )


def test_anchor_row_ids_exist_in_the_corpus(payload):
    """A row_id that matches nothing would silently produce an empty verdict."""
    from src.corpus.instances import build_rows, get_play

    seen = set()
    for a in payload["anchors"]:
        play = get_play("shake", a["play_id"])
        for r in build_rows(play):
            seen.add(f"{r['scene_id']}:{r['character_id']}")
    for a in payload["anchors"]:
        assert a["row_id"] in seen, f"anchor {a['row_id']} matches no corpus row"
