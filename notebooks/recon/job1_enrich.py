import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from corpus import dracor

SHORTLIST = [
    ("eng", "harding-sicily-and-naples"),
    ("eng", "freeman-imperiale"),
    ("eng", "gomersall-lodovick-sforza"),
    ("eng", "anon-caesar-and-pompey"),
    ("eng", "greville-alaham"),
    ("eng", "a-the-valiant-welshman"),
    ("eng", "dancer-agrippa-king-of-alba"),
    ("eng", "anon-romulus-and-hersilia"),
    ("eng", "cartwright-the-heroic-lover"),
    ("eng", "bedloe-the-excommunicated-prince"),
    ("eng", "cartwright-the-royal-slave"),
    ("eng", "anon-the-contention-between-liberality-and-prodigality"),
    ("eng", "daniel-hymen-s-triumph"),
    ("eng", "rutter-the-shepherds-holiday"),
    ("eng", "gough-the-strange-discovery"),
    ("eng", "mayne-the-city-match"),
    ("eng", "hawkins-apollo-shroving"),
    ("eng", "nabbes-tottenham-court"),
    ("eng", "woodes-the-conflict-of-conscience"),
    ("eng", "udall-jacob-and-esau"),
]

out = []
for corpus, name in SHORTLIST:
    chars = dracor.get_json(f"corpora/{corpus}/plays/{name}/characters")
    meta = dracor.play_meta(corpus, name)
    total_speech_acts = sum(c.get("numOfSpeechActs", 0) for c in chars)
    substantial = [c for c in chars if c.get("numOfSpeechActs", 0) >= 8]
    seg_titles = [s.get("title") for s in meta["segments"]]
    out.append({
        "corpus": corpus, "name": name, "title": meta.get("title"),
        "year": meta.get("yearNormalized"), "genre": meta.get("normalizedGenre"),
        "num_segments": len(meta["segments"]),
        "total_speech_acts": total_speech_acts,
        "num_characters_total": len(chars),
        "num_substantial_characters": len(substantial),
        "substantial_char_names": [c["name"] for c in substantial],
        "sample_segment_titles": seg_titles[:3] + (["..."] if len(seg_titles) > 3 else []),
    })
    print(name, "OK", total_speech_acts, len(substantial), "/", len(chars))

Path("results/recon/_shortlist_enriched.json").write_text(json.dumps(out, indent=2))
