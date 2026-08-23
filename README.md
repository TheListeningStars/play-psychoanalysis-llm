# Separating surface expression, internal representation, and functional state in LLMs

Using dramatic criticism as ground truth that originates **outside** the model.

## The question

When an LLM expresses an emotion, can we separate three things without trusting
its self-report?

1. **Surface** — what it says
2. **Representation** — what is encoded internally
3. **Functional state** — what it actually does next

Plays supply all three, because a play has no narrator. Nobody states how a
character feels; critics infer it, and it pays off in later action.

| Layer | In a play |
|---|---|
| Surface | the dialogue |
| Representation | what critics say is going on |
| Functional state | the action that follows |

Hamlet insists he is composed. Critics say he is grieving. Then he stalls. His
grief is stated nowhere in the text, so the label genuinely comes from outside.

## Why this is not already done

**Zhu et al. (ICML 2024)** decoded character *beliefs* from activations and
steered them. But their labels are facts the text states and merely withholds
from a character — the answer is written down somewhere.

**Anthropic (2026)** found 171 emotion directions in Claude with real causal
effects, but concluded they are **local**: they track the feeling of the phrase
being produced, not a state the model carries. Their probe for hidden/unspoken
emotion did not transfer to natural documents. Critically, they tested on short
stories the model wrote itself, where a character's persisting state and the
momentary feeling are produced by one process and cannot be pulled apart.

Real drama, with a century of critics arguing about it, is where they separate.

## Status

Week 1 complete. See `plan` in `~/.claude/plans/` and `RUNBOOK.md`.

- **Corpus**: 1,612 Shakespeare + 870 Ibsen rows from [DraCor](https://dracor.org),
  one per (play, scene, focal character). Prefixes are built by slicing a flat,
  globally-ordered unit list, so a prefix cannot contain later text by
  construction — and a leakage test enforces it.
- **Criticism**: 14 public-domain sources (Bradley, Coleridge, Hazlitt, Jones,
  Freud, Johnson, Shaw, Archer, …). See `data/criticism/SOURCES.md`.
- **Next**: the prefix-only labeler control (`RUNBOOK.md`) — it can invalidate
  the premise before six weeks are spent on labeling, so it runs first.

## Layout

```
src/corpus/      DraCor client, TEI parser, row builder
src/labels/      label schema; prefix-only labeler control
src/acts/        activation capture; Anthropic-style emotion vectors (Exp 0)
src/probes/      soft-label probes, group-by-play CV, calibration, selectivity
src/steer/       activation steering with matched controls (Exp 5)
src/evals/       forced-choice action prediction (Exp 4)
src/controls/    rename / contamination controls (Exp 6)
scripts/         runnable entry points + RunPod setup
```

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # CPU work
bash scripts/runpod_setup.sh                                        # GPU box
.venv/bin/python -m pytest tests/ -q
```

Note: `transformers` 5.x requires torch >= 2.4. An older torch causes
transformers to silently disable its torch backend, so models fail to load with
a confusing error.
