"""Fetch plays from the DraCor API, with a local disk cache.

DraCor serves gzip and will hand back raw compressed bytes unless the client
negotiates encoding, so everything goes through `requests` (which handles it).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests

API = "https://dracor.org/api/v1"
CACHE = Path(__file__).resolve().parents[2] / "data" / "cache"
UA = {"User-Agent": "play-psychoanalysis-llm/0.1 (research; contact via repo)"}

# Corpora we draw on. `eng` is the obscure-play control pool (753 plays).
CORPORA = {
    "shake": "Shakespeare",
    "ibs": "Ibsen",
    "eng": "English Drama (control pool)",
    "am": "American Drama",
}


def _cache_path(url: str, suffix: str) -> Path:
    key = hashlib.sha256(url.encode()).hexdigest()[:16]
    return CACHE / f"{key}{suffix}"


def _get(url: str, suffix: str, *, refresh: bool = False) -> bytes:
    """GET with disk cache. DraCor is a public research service; be polite."""
    path = _cache_path(url, suffix)
    if path.exists() and not refresh:
        return path.read_bytes()
    CACHE.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, headers=UA, timeout=60)
    resp.raise_for_status()
    path.write_bytes(resp.content)
    time.sleep(0.2)
    return resp.content


def get_json(path: str, *, refresh: bool = False) -> Any:
    return json.loads(_get(f"{API}/{path}", ".json", refresh=refresh))


def list_corpora() -> list[dict]:
    return get_json("corpora")


def list_plays(corpus: str) -> list[dict]:
    """Play metadata for a corpus. Each entry has name/title/authors/yearNormalized."""
    return get_json(f"corpora/{corpus}")["plays"]


def play_meta(corpus: str, play: str) -> dict:
    """Includes `segments` (scene list with speakers) and `characters` (with line counts)."""
    return get_json(f"corpora/{corpus}/plays/{play}")


def play_tei(corpus: str, play: str, *, refresh: bool = False) -> bytes:
    return _get(f"{API}/corpora/{corpus}/plays/{play}/tei", ".xml", refresh=refresh)


if __name__ == "__main__":
    import sys

    corpus = sys.argv[1] if len(sys.argv) > 1 else "shake"
    plays = list_plays(corpus)
    print(f"{corpus}: {len(plays)} plays")
    for p in plays[:10]:
        authors = ", ".join(a.get("shortname", a.get("name", "?")) for a in p.get("authors", []))
        print(f"  {p['name']:<28} {p.get('yearNormalized', '?'):>6}  {authors:<20} {p['title'][:50]}")
