"""Parse DraCor TEI play XML into a flat, globally-ordered list of `Unit`s.

The one invariant everything downstream depends on: `units` is ordered exactly
as the text reads, front to back, with gapless 0-based indices. A "prefix" is
always `units[:k]` -- pure slicing -- so it is structurally impossible for a
prefix to contain text from later in the play.

## TEI structure, and the divergences this parser has to absorb

Verified against Hamlet, Macbeth, King Lear (`shake`) and against 37/37
Shakespeare plays and 37/37 Ibsen plays structurally:

- The common case is `<body><div type="act"><div type="scene">...`. But:
  - Some containers (Ibsen acts; Shakespeare's bodiless Prologue/Induction/
    Epilogue/Chorus divs) have no scene subdivision at all -- `<sp>`/`<stage>`
    sit directly under the act-like div. Treated as a single scene.
  - Some plays nest a third level (`kejser-og-galilaeer`: Part > Act > Scene).
  - King Lear has a genuine encoding bug: act 4's fourth scene is tagged
    `<div type="act" n="4">` instead of `type="scene"`, sitting as a sibling
    of proper `<div type="scene">` nodes. We deliberately do not special-case
    on `type` at all -- any `<div>` nested one level inside another `<div>`
    is a scene-like unit, and the leaves (divs with no nested divs) are where
    `<sp>`/`<stage>` actually live. This handles the bug for free.
  - A handful of Ibsen acts have a stray `<stage>` (the act's set description)
    sitting *before* the first nested scene div, as a sibling of it rather
    than inside it. Empirically this stray content only ever appears before
    the first scene, never interleaved or trailing, so it is prepended to
    whatever scene is reached first inside that container.
  - Consequently we recurse to arbitrary depth rather than assuming
    act-then-scene, and act/scene numbers are read off whatever `n` and
    `type` attributes exist at each level rather than hard-coded.
- Verse: `<l n="1.2.52">`. Some `<l part="F|I|M">` for split lines shared
  between speakers -- text extraction doesn't care, `part` is metadata only.
- Prose: `<p>` with line numbers on empty `<lb n="...">` milestones, text in
  the following `.tail`. Handled by walking `.text`/`.tail` generically
  rather than reading `.text` on any one element.
- `<speaker>` is a printed label, not dialogue -- excluded from `.text`.
- `<stage>` nested inside `<sp>` (asides etc.) is pulled out of the dialogue
  flow and recorded as `inline_stages` on the speech unit, at the text offset
  it occurred, so it is never double-counted as its own scene-level unit.
- `who="#a #b"` (multiple refs) is split into a list; leading `#` stripped.
- Ibsen TEI carries no `xml:id`/line numbers/`stage/@type` at all -- fields
  that depend on those (`line_ref`, `stage_type`) are `None` there.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from lxml import etree

TEI_NS = "http://www.tei-c.org/ns/1.0"
_T = "{%s}" % TEI_NS

_LINE_REF_RE = re.compile(r"(\d+\.\d+\.\d+)")


@dataclass
class Unit:
    idx: int  # global position in play, 0-based, gapless
    kind: str  # "speech" | "stage"
    act: int | None
    scene: int
    scene_id: str  # e.g. "hamlet:1.2"
    speakers: list[str]  # character ids, '#' stripped; [] if stage has no who
    speaker_label: str | None
    text: str  # clean, whitespace-normalized
    line_ref: str | None  # first line n, e.g. "1.2.52"
    stage_type: str | None
    inline_stages: list[tuple[int, str, str]] = field(default_factory=list)


@dataclass
class Play:
    corpus: str
    play_id: str
    title: str
    author: str
    year: int | None
    characters: dict[str, dict]  # id -> {label, sex, num_of_speech_acts}
    units: list[Unit]
    scenes: dict[str, tuple[int, int]]  # scene_id -> (start_idx, end_idx), inclusive


def _local(tag: str) -> str:
    return etree.QName(tag).localname


def _strip_who(who: str | None) -> list[str]:
    if not who:
        return []
    return [w[1:] if w.startswith("#") else w for w in who.split()]


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _normalize_with_map(raw: str) -> tuple[str, list[int]]:
    """Collapse whitespace in `raw` while tracking where each raw character
    index lands in the cleaned string, so inline-stage offsets (recorded
    against the raw text as it's collected) still point at the right spot
    in the normalized `text` that callers actually see."""
    out: list[str] = []
    mapping: list[int] = []
    prev_space = True  # start "in whitespace" so a leading run is dropped
    for ch in raw:
        mapping.append(len(out))
        if ch.isspace():
            if not prev_space:
                out.append(" ")
            prev_space = True
        else:
            out.append(ch)
            prev_space = False
    mapping.append(len(out))
    if out and out[-1] == " ":
        out.pop()
    text = "".join(out)
    return text, [min(m, len(text)) for m in mapping]


def _first_line_ref(elem) -> str | None:
    """First act.scene.line found on `elem` or any descendant's `n` attr.
    Works for `<l n="1.2.52">`, `<lb n="1.2.52"/>`, `<milestone n="...">`,
    and `<stage n="SD 1.2.52.0">` alike -- we don't care which tag carries
    it, just the first act.scene.line-shaped token in document order."""
    for e in elem.iter():
        n = e.get("n")
        if n:
            m = _LINE_REF_RE.search(n)
            if m:
                return m.group(1)
    return None


class _TextCollector:
    """Walks a `<sp>` subtree collecting dialogue text: `<speaker>` labels
    are dropped, nested `<stage>` asides are pulled out into `inline` (at
    their raw-text offset) instead of appearing in the flow. Everything
    else (`<l>`, `<p>`, `<lg>`, `<q>`, `<lb>`, `<gap>`, ...) is walked
    generically via `.text`/`.tail`, so prose milestones and verse lines
    are handled by the same code path."""

    def __init__(self) -> None:
        self.raw: list[str] = []
        self._len = 0
        self.inline: list[tuple[int, str, str]] = []  # (raw offset, type, text)

    def _append(self, s: str) -> None:
        self.raw.append(s)
        self._len += len(s)

    def walk(self, elem) -> None:
        if elem.text:
            self._append(elem.text)
        for child in elem:
            tag = _local(child.tag)
            if tag == "speaker":
                pass  # printed speaker label, not dialogue
            elif tag == "stage":
                stage_text = normalize_ws("".join(child.itertext()))
                self.inline.append((self._len, child.get("type") or "unknown", stage_text))
            else:
                self.walk(child)
            if child.tail:
                self._append(child.tail)


def _speech_text(sp) -> tuple[str, list[tuple[int, str, str]]]:
    coll = _TextCollector()
    coll.walk(sp)
    raw = "".join(coll.raw)
    text, mapping = _normalize_with_map(raw)
    inline = [(mapping[off], typ, txt) for off, typ, txt in coll.inline]
    return text, inline


def _speaker_label(sp) -> str | None:
    el = sp.find(f"{_T}speaker")
    if el is None:
        return None
    label = normalize_ws("".join(el.itertext()))
    return label or None


def _build_speech(sp, idx: int, act: int | None, scene_no: int, scene_id: str) -> Unit:
    text, inline = _speech_text(sp)
    return Unit(
        idx=idx,
        kind="speech",
        act=act,
        scene=scene_no,
        scene_id=scene_id,
        speakers=_strip_who(sp.get("who")),
        speaker_label=_speaker_label(sp),
        text=text,
        line_ref=_first_line_ref(sp),
        stage_type=None,
        inline_stages=inline,
    )


def _build_stage(stage_el, idx: int, act: int | None, scene_no: int, scene_id: str) -> Unit:
    return Unit(
        idx=idx,
        kind="stage",
        act=act,
        scene=scene_no,
        scene_id=scene_id,
        speakers=_strip_who(stage_el.get("who")),
        speaker_label=None,
        text=normalize_ws("".join(stage_el.itertext())),
        line_ref=_first_line_ref(stage_el),
        stage_type=stage_el.get("type"),
        inline_stages=[],
    )


def _walk(
    div,
    act: int | None,
    path: list[str],
    position: int,
    leading_stray: list,
    units: list[Unit],
    idx_box: list[int],
    scenes: dict[str, tuple[int, int]],
    play_id: str,
) -> None:
    my_type = div.get("type")
    my_n = div.get("n")
    if my_type == "act" and my_n and my_n.isdigit():
        act = int(my_n)
    label = my_n if my_n else (my_type or "x")
    path = path + [label]

    children = list(div)
    nested = [c for c in children if _local(c.tag) == "div"]

    if nested:
        first_idx = children.index(nested[0])
        # Stray content (almost always a single act-opening <stage>) that
        # sits before the first nested div belongs to whatever scene comes
        # first inside it -- observed in several Ibsen acts, never after or
        # between nested divs.
        stray_before = [c for c in children[:first_idx] if _local(c.tag) == "stage"]
        for i, child in enumerate(nested):
            lead = leading_stray + stray_before if i == 0 else []
            _walk(child, act, path, i + 1, lead, units, idx_box, scenes, play_id)
        return

    # Leaf: this div's direct children are the scene's actual content.
    scene_no = int(my_n) if my_n and my_n.isdigit() else position
    scene_id = f"{play_id}:" + ".".join(path)
    start = idx_box[0]

    for stage_el in leading_stray:
        units.append(_build_stage(stage_el, idx_box[0], act, scene_no, scene_id))
        idx_box[0] += 1

    for child in children:
        tag = _local(child.tag)
        if tag == "sp":
            units.append(_build_speech(child, idx_box[0], act, scene_no, scene_id))
            idx_box[0] += 1
        elif tag == "stage":
            units.append(_build_stage(child, idx_box[0], act, scene_no, scene_id))
            idx_box[0] += 1
        # else: <head>, <castList>, stray <p>/framing text -- not a unit.

    end = idx_box[0] - 1
    if end >= start:
        scenes[scene_id] = (start, end)


def parse_play(
    xml_bytes: bytes,
    *,
    corpus: str,
    play_id: str,
    meta: dict,
    char_stats: dict[str, dict] | None = None,
) -> Play:
    """Parse a play's TEI into a `Play`. `meta` is `dracor.play_meta(...)`'s
    output; `char_stats`, if given, is id -> the `/characters` endpoint's
    per-character dict (carries `numOfSpeechActs`, not present in `meta`)."""
    root = etree.fromstring(xml_bytes)
    body = root.find(f".//{_T}body")
    if body is None:
        raise ValueError(f"{play_id}: no <body> in TEI")

    authors = meta.get("authors", [])
    author = ", ".join(a.get("shortname") or a.get("name", "") for a in authors) or "unknown"
    year_raw = meta.get("yearNormalized")
    try:
        year = int(year_raw) if year_raw else None
    except (TypeError, ValueError):
        year = None

    characters: dict[str, dict] = {}
    for c in meta.get("characters", []):
        cid = c["id"]
        stats = (char_stats or {}).get(cid, {})
        characters[cid] = {
            "label": c.get("name", cid),
            "sex": c.get("sex"),
            "num_of_speech_acts": stats.get("numOfSpeechActs"),
        }

    units: list[Unit] = []
    scenes: dict[str, tuple[int, int]] = {}
    idx_box = [0]
    top_divs = [c for c in body if _local(c.tag) == "div"]
    for i, d in enumerate(top_divs):
        _walk(d, None, [], i + 1, [], units, idx_box, scenes, play_id)

    return Play(
        corpus=corpus,
        play_id=play_id,
        title=meta.get("title", play_id),
        author=author,
        year=year,
        characters=characters,
        units=units,
        scenes=scenes,
    )


def _inline_render(text: str, inline_stages: list[tuple[int, str, str]]) -> str:
    if not inline_stages:
        return text
    out = []
    last = 0
    for off, _typ, stxt in sorted(inline_stages):
        out.append(text[last:off])
        out.append(f" [{stxt}] ")
        last = off
    out.append(text[last:])
    return normalize_ws("".join(out))


def render(units: list[Unit], *, include_stage: bool = True) -> str:
    """Readable script text for a slice of units, e.g. `units[:k]` for a
    leakage-safe prefix. Speech units render as an upper-cased speaker line
    followed by dialogue; stage directions render bracketed on their own
    line; inline (aside) stage directions render bracketed in place."""
    parts = []
    for u in units:
        if u.kind == "stage":
            if not include_stage:
                continue
            parts.append(f"[{u.text}]")
        else:
            label = (u.speaker_label or "/".join(u.speakers) or "VOICE").strip().upper()
            text = _inline_render(u.text, u.inline_stages) if include_stage else u.text
            parts.append(f"{label}\n{text}")
    return "\n\n".join(parts)


def render_with_offsets(
    units: list[Unit], *, include_stage: bool = True
) -> tuple[str, dict[int, tuple[int, int]]]:
    """`render`, plus a map unit_idx -> (start, end) char offsets into the result.

    Needed because the activation code reads the residual stream at the final
    token of a specific utterance, and the only honest way to get from a unit to
    a token index is unit -> char offset -> tokenizer offset_mapping. Searching
    the rendered text for the utterance string would be fragile (repeated lines,
    e.g. "Ay, my lord.") and would reintroduce exactly the string-matching this
    module exists to avoid.

    Invariant: the returned text is identical to `render(units, ...)`.
    """
    parts: list[str] = []
    offsets: dict[int, tuple[int, int]] = {}
    pos = 0
    sep = "\n\n"
    for i, u in enumerate(units):
        if u.kind == "stage":
            if not include_stage:
                continue
            chunk = f"[{u.text}]"
        else:
            label = (u.speaker_label or "/".join(u.speakers) or "VOICE").strip().upper()
            text = _inline_render(u.text, u.inline_stages) if include_stage else u.text
            chunk = f"{label}\n{text}"
        if parts:
            pos += len(sep)
        offsets[u.idx] = (pos, pos + len(chunk))
        parts.append(chunk)
        pos += len(chunk)
    return sep.join(parts), offsets
