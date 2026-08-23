# Runbook: the prefix-only labeler control

## What this decides

The project's novelty claim against Zhu et al. (2024) is that the critic label is
an inference appearing **nowhere in the text**. Their belief labels are facts the
text states and merely withholds from a character.

If a model shown *only the prefix* — exactly what the probe will see — already
produces the critic's reading, the label was never outside the text and the claim
collapses. **So this runs before the six-week label pipeline, not after.**

Two distinct ways it can fail, which the renamed variant separates:

| Outcome | Meaning |
|---|---|
| Tracks the **spoken** label | `PREMISE_SUPPORTED` — critic label carries information the dialogue does not. |
| Tracks the **critic** label, real names only | Model is **recalling** criticism about Hamlet. Contamination, fixable by the rename control. |
| Tracks the **critic** label, renamed too | `PREMISE_AT_RISK` — the state is plainly inferable. The design needs rethinking. |

## On the pod

```bash
git clone <repo> && cd play-psychoanalysis-llm
bash scripts/runpod_setup.sh          # deps, GPU check, corpus, anchors, tests
```

Setup refuses to continue if CUDA is not visible, and runs the test suite before
you spend GPU time.

## The run

```bash
python scripts/run_prefix_only.py \
    --model Qwen/Qwen3-32B \
    --plays hamlet \
    --max-prefix-tokens 16000 \
    --renamed --surface-template \
    --out results/prefix_only

python scripts/analyze_prefix_only.py --results results/prefix_only
```

Roughly 40 rows per variant for Hamlet, three variants. Cost is trivial — a few
minutes of H100 time; the model load dominates.

## How the label is produced

Not by asking for JSON. Each of the 11 schema states is scored as a continuation
of "*Beneath the surface, {character} is feeling…*" and the logprobs are
softmaxed. This is deterministic, cannot fail to parse, works on any open-weight
model, and yields a **soft distribution** natively — the shape the rest of the
pipeline expects.

Scores are length-normalised by token count. Without it the shortest state name
("rage") wins on length alone against "ambivalence".

## Things that will silently ruin the result

- **Truncation direction.** `--max-prefix-tokens` keeps the **last** n tokens.
  The focal scene is at the END of the prefix; cutting from the back would
  remove the thing being asked about.
- **Rename leakage.** One surviving "Hamlet" restores the memorisation shortcut.
  The runner aborts if `leakage_check` finds any original name.
- **Row-id format.** `scene_id` already contains the play id (`hamlet:1.2`).
  Prepending `play_id` again yields `hamlet:hamlet:1.2:…`, which matches no
  anchor and produces an empty verdict. The analyzer warns if nothing matched.
- **The surface template.** `--surface-template` is a prompt-sensitivity check.
  If the "beneath the surface" and "outwardly presents as" templates return the
  same distribution, the model is ignoring the question and the whole control is
  uninformative. **Check this before believing any verdict.**

## Reading the output

`results/prefix_only/verdict.json` carries per-variant `critic_match`,
`spoken_match`, the gap, and per-row detail with total-variation distances to
both labels. `total_variation` is the graded reading — prefer it to
`argmax_match` when n is small, since argmax throws away near-misses.

## Caveat on the anchor set

`data/labels/anchors_hamlet.json` is a **pilot**: two Hamlet scenes, curated by
the author from public-domain criticism. Quotes are sliced programmatically from
the source texts by unique key phrase (`scripts/build_anchor_set.py`), never
retyped, and `tests/test_anchors.py` asserts every quote is verbatim in the file
it is attributed to. It exists to make this control decisive on a pilot. It is
**not** the Label A deliverable.

The 1.2 anchor is a genuine three-way disagreement with explicit mutual
rejection — Bradley calls it "a state of profound melancholy" and rejects
Coleridge's over-thinking account ("not a condition of excessive but useless
mental activity … but rather one of dull, apathetic, brooding gloom"); Jones in
turn names the grief explanation and rejects it as "inefficacious". That is
exactly the spread the soft labels encode.
