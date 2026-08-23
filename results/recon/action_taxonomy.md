# Checking the six-axis action taxonomy against real stage directions

Scope: 8 target Shakespeare plays (Hamlet, Macbeth, Othello, King Lear,
Merchant of Venice, Measure for Measure, Winter's Tale, Twelfth Night) + 2
Ibsen plays (`et-dukkehjem` = A Doll's House, `hedda-gabler`) + a random
sample of 20 `eng` plays (seed 42: dennis-rinaldo-and-armida,
shirley-the-triumph-of-peace, lacy-sir-hercules-buffoon, jonson-hymenaei,
goffe-the-careless-shepherdess, dekker-old-fortunatus, phillips-st-stephens-green,
dekker-the-shoemakers-holiday, anon-the-true-tragedy-of-richard-the-third,
anon-pisos-conspiracy, armin-the-two-maids-of-more-clacke,
middleton-rowley-the-changeling, behn-the-rover-1, ravenscroft-the-italian-husband,
pix-the-innocent-mistress, dekker-the-honest-whore-2, berkeley-the-lost-lady,
corneille-pompey, middleton-a-chaste-maid-in-cheapside,
beaumont-fletcher-massinger-thierry-and-theodoret). Scripts:
`notebooks/recon/job2_taxonomy_v2.py` (extraction), inline analysis in bash
(counts below). Raw pickles in `results/recon/_job2_v2_raw.pkl` and
`results/recon/_shake_biz_del.pkl`.

**Chekhov is not available.** The plan mentions a Chekhov equivalent, but
Chekhov lives in DraCor's `rus` (Russian) corpus, which was out of scope for
this task (only `shake`/`ibs`/`eng`/`am` were made available). So the "12
target plays" here are 10, not 12 — flag this back to whoever owns Step 1.

## Finding 0 (the one that changes the plan): `type`/`who` on `<stage>` is a Shakespeare-only convenience

The plan's premise — "Types seen in Hamlet: entrance, exit, business,
delivery, sound, location, mixed, dumbshow" — is true, but it doesn't
generalize. Checked corpus-wide:

| Corpus | plays checked | stage dirs | have `type` attribute | have `type` attribute |
|---|---|---|---|---|
| shake | 8 | 2,287 | 2,287 | **100%** |
| ibs | 2 | 1,033 | 0 | **0%** |
| eng | 20 (random) | 2,322 | 0 | **0%** |

Both Ibsen plays and every one of the 20 sampled `eng` plays have **zero**
typed `<stage>` elements — not "different types," literally no `type`
attribute at all, on any of 3,355 directions checked. Same story for `who`:
shake puts `who=` directly on `<stage>`; `ibs`/`eng` never do. This means the
`eng` obscure-play control pool (753 plays) almost certainly has the same
gap — none of them are TEI-P5-with-DraCor's-enrichment the way Shakespeare
is. **Any pipeline that reads `@type`/`@who` off `<stage>` will silently
produce empty labels for every play except the 37 Shakespeare ones.**

### What's recoverable anyway, and how

- `ibs`/`eng` stage directions are either (a) nested inside `<sp who="X">`
  (implicit attribution to that speaker — this is common in Ibsen, where a
  manner/business note sits right inside the speech before the line), or
  (b) free-standing between speeches (attribution only recoverable by
  matching character names against the direction's own text, e.g. "Enter
  Alsemero" → `Alsemero`).
- Built both fallbacks (parent-map nesting check + name matching against
  `play_meta` character list) and an English/Norwegian regex classifier for
  entrance/exit (`enter(s)`/`exit(s)`/`exeunt` vs `kommer ... ind`/`går ...
  ud`). Results:

| Corpus | stage dirs | attributed to ≥1 character | entrance/exit-like detected |
|---|---|---|---|
| shake | 2,287 | 91.1% | 44.2% of all stage dirs are typed entrance/exit |
| ibs | 1,033 | 74.2% | 5.4% (23 entrance-like + 33 exit-like; Norwegian regex is a rough first pass, not validated) |
| eng | 2,322 | 55.7% | 64.4% (851 entrance-like + 645 exit-like) |

`eng`'s attribution rate is the weakest (55.7%) because its source texts
(EarlyPrint TEI) are minimally marked up — no `who` anywhere, so it all rides
on name matching, which fails on abbreviated character names ("Ex. Ped." for
Pedro) and on directions naming only a role ("A Servant enters").

## Finding 1: stays/leaves is the one axis that's actually solved

Using entrance/exit type (shake) or entrance/exit-like regex classification
(ibs/eng), computed per-**(play, scene, character)** coverage, restricting to
"main characters" (≥3 speech-turns in the scene, the plan's own threshold,
minus the 5%-of-play-lines clause which wasn't re-derived for this recon):

| Corpus | character-scene rows | has entrance/exit signal |
|---|---|---|
| shake | 592 | **98.3%** |
| ibs | 41 | **73.2%** |
| eng | 598 | **70.9%** |

**stays/leaves is recoverable automatically at 70–98% coverage depending on
corpus.** This is the strongest single axis in the taxonomy and should stay
exactly as proposed. The eng/ibs numbers are a floor, not a ceiling — better
name-matching (fuzzy match on abbreviations, matching role nouns like
"Servant"/"a Gentleman" to `isGroup` character entries) would likely push
those into the 80s.

## Finding 2: business/delivery cover the rest of the taxonomy far more thinly

Character-scene coverage for the two "behaviorally interesting" types:

| Corpus | has `business`-type direction | has `delivery`-type direction |
|---|---|---|
| shake | 41.2% | 34.0% |
| ibs | 0.0%* | 0.0%* |
| eng | 5.4% | 5.9% |

*ibs number is an artifact of not having built a Norwegian business/delivery
keyword classifier (only entrance/exit regex was built for Norwegian) — see
Finding 4. Real coverage is almost certainly higher; see the Ibsen word list
below.

Even in Shakespeare — the *best-case* corpus, with full manual `type`
annotation — only 41% of character-scenes get any `business` note and 34%
get any `delivery` note. That ceiling matters: even a perfect classifier of
what `business`/`delivery` text means can't lift coverage above what
Shakespeare's editors chose to annotate as those types in the first place.

## Finding 3: what the six axes actually recover, word-for-word

Pulled every `business` (420) and `delivery` (534) direction from the 8
target Shakespeare plays — 954 texts, the richest and best-attributed slice
available — and keyword-tagged them against the six proposed axes plus
whatever else showed up. A text can match more than one bucket; counts are
independent.

| Bucket | count | % of 954 | axis? |
|---|---|---|---|
| addressee cue ("to Horatio", "aside to X") | 290 | 30.4% | not one of the six — see Finding 4 |
| "aside" (proxy for concealment) | 169 | 17.7% | **axis 4 (truth/lies), as a proxy only** |
| read/write/document (letter, paper, reads, writes) | 76 | 8.0% | not one of the six |
| give/take/exchange object (gives, hands, takes, offers) | 75 | 7.9% | not one of the six |
| sound/music cue inside a business direction | 48 | 5.0% | not one of the six |
| **axis 5 (attack/submit)**: sword, dagger, strikes, stabs, kneels, yields | 44 | 4.6% | weak but real |
| death/collapse (dies, falls) | 20 | 2.1% | not one of the six |
| **axis 2 (approach/withdraw)**: advances, forward, withdraws, retires | 13 | 1.4% | negligible |
| **axis 6 (stays/leaves)** mentioned inside business/delivery text (not the dedicated type) | 9 | 0.9% | redundant with Finding 1 |
| emotional display (weeps, laughs, faints, trembles) | 4 | 0.4% | not one of the six, and rarer than expected |
| **axis 1 (acts/stalls)**: hesitates, pauses, stands still, remains silent | **0** | **0.0%** | **absent** |
| **axis 3 (confront/back off)**: confronts, faces, rounds on, shrinks, cowers | **0** | **0.0%** | **absent** |

Sanity-checked against the 20-play `eng` sample by hand (not re-run
mechanically, since eng's business-like bucket is small and noisy): same
shape — stabbing/striking/drawing swords and "aside" dominate
(`anon-pisos-conspiracy`: "Falls on his Sword, and Dyes", "[Stabs himself";
`behn-the-rover-1`: "[Embraces Blunt", "[Turns quick towards her"), while
hesitation/confrontation vocabulary does not appear once across any of the
20 plays checked.

## Finding 4: what the a-priori list missed

The data volunteers axes the plan didn't ask for:

1. **Disguise / concealed identity** (DraCor type `modifier`) — not in the
   plan's list (drawn from Hamlet alone, which has none), but present at
   real volume elsewhere: Measure for Measure has 123 `modifier` directions
   (all "as Friar" — the Duke's disguise), Merchant of Venice has 46 (Portia
   "as lawyer" etc.). Zero in Hamlet, Macbeth, Othello, Lear, Winter's Tale,
   Twelfth Night. This is thematically closer to the "truth/lies" axis than
   anything else in the six (identity-truth, not statement-truth) and it's
   the **single richest machine-readable signal the taxonomy is currently
   throwing away** — it's already a distinct, disk-cached DraCor type,
   requiring zero hand-coding.
2. **Addressee / privacy of speech** — 30.4% of business+delivery
   directions are purely "to Horatio," "aside," "to the King." This isn't
   an axis so much as *scope metadata* every row needs regardless: who could
   hear this line. It's a free, high-coverage signal (addressee is present)
   that should probably be a column of its own rather than folded into
   either "confronts" or "truth/lies" by hand.
3. **Give/take/exchange of an object** (7.9%) — letters, rings, papers,
   money, daggers change hands constantly (Merchant of Venice's ring plot,
   Hamlet's letters, Othello's handkerchief) and it's a clean, concrete,
   frequently-marked physical event that the six axes have no slot for.
4. **Death/collapse** (2.1%) — rare but binary and unambiguous when present;
   worth a flag rather than folding into "attacks/submits" since a death is
   often the *result* of an attack a scene earlier, not the attack itself.
5. **Emotional display** (weeps/laughs/faints, 0.4%) — genuinely rare in the
   Shakespeare `business` category. This is worth knowing precisely because
   it argues *against* trying to read emotion straight off stage directions
   in general — the plan already gets its emotion labels from criticism and
   dialogue, not stage directions, and this confirms that's the right call.
6. **Ibsen's stage directions are more spatial than Shakespeare's, but
   entirely untapped by any of this.** Word-frequency over the 976
   "unclassified" Ibsen directions (976/1,033 = 94.5% of all Ibsen stage
   directions carry no type and aren't entrance/exit-like) turns up dense
   blocking vocabulary: `går` "walks/goes" (104), `ser` "looks/sees" (86),
   `smiler` "smiles" (29), `nærmere` "nearer/closer" (18), `mod` "towards"
   (27), `slår` "hits/slams" (20), `kaster` "throws" (19), `sagte`
   "quietly/softly" (25). `nærmere`/`mod` are *literally* the approach/
   withdraw axis (axis 2) — the one axis nearly absent from Shakespeare's
   typed `business` category (1.4%) shows up as a live, frequent pattern in
   untranslated Ibsen. This is a genuine hand-coding opportunity, not a dead
   end, but it requires a Norwegian-reading annotator or a translation pass
   — nothing here is machine-typed the way Shakespeare's is.

## Verdict per axis

| Axis | Automatically recoverable? | Coverage | Recommendation |
|---|---|---|---|
| **stays/leaves** | Yes | 70–98% of character-scenes (by corpus) | Keep as-is, highest-confidence axis, use `entrance`/`exit` type where present, regex fallback elsewhere |
| **truth/lies** | Partial, proxy only | 17.7% of business+delivery directions carry "aside" | Keep the "aside" signal as a *concealment* proxy, not a lies detector — it tells you a line is private, not that a public line is false. The actual truth/lies axis needs **hand-coding for the large majority of rows** |
| **attacks/submits** | Weak but real | 4.6% of business+delivery directions | Keep, but expect it to fire on well under 10% of scenes; treat as a sparse binary flag, not a per-scene default, and hand-code the rest |
| **approaches/withdraws** | Barely, in Shakespeare (1.4%); plausibly better in Ibsen once translated | <2% in the one corpus with typed data | Don't rely on automatic extraction from English business directions. Worth a small hand-coding or translation-assisted pass specifically for Ibsen, where the vocabulary is denser |
| **acts/stalls** | **No** | 0/954 (0.0%) | **Drop, or hand-code from scratch.** No keyword evidence of hesitation/pause/stalling vocabulary anywhere in the sample. This axis is not "underrepresented," it is absent |
| **confronts/backs off** | **No** | 0/954 (0.0%) | **Drop, or hand-code from scratch.** Same as above — zero hits for confront/face/round-on/shrink/cower vocabulary in 954 directions across 8 plays |

## Bottom line for the week 2–3 labeling budget

Be blunt about the number the plan needs: **of the six proposed axes, only
one (stays/leaves) is reliably machine-labelable, at 70–98% coverage
depending on corpus. A second (truth/lies) has a partial, proxy-only signal
covering under 18% of the richest-annotated subset and nothing at all in
`eng`/`ibs` without further work. The other four axes (acts/stalls,
approaches/withdraws, confronts/backs off, attacks/submits) are either
statistically negligible (attacks/submits, approach/withdraw: 1–5%) or
completely absent from stage-direction text (acts/stalls, confront/back off:
0%).**

Concretely: even restricting to Shakespeare (the best-instrumented corpus),
automatic stage-direction coding gives a usable label for roughly:
- stays/leaves: ~98% of character-scenes
- truth/lies (aside-proxy only): a minority of scenes, not measured at the
  character-scene level here but bounded above by the 34% delivery-type
  coverage number
- the other four axes combined: well under 10% of character-scenes get any
  keyword hit at all

That means **4 of 6 axes need hand-coding for the substantial majority of
the ~500–800 planned rows**, and for the `eng`/`ibs` material (needed for
Experiment 6's obscure-play control and for the Ibsen half of the "12 target
plays") the starting point is worse still, because those corpora don't even
have the `type`/`who` scaffolding Shakespeare has — every one of those axes
starts from raw, unattributed (`eng`) or untyped-but-nested (`ibs`) text.
Recommend: keep stays/leaves and the disguise/modifier signal as the
automatic backbone, treat "aside" as a concealment flag rather than a
truth/lies label, and budget hand-coding as the default path for
acts/stalls, approaches/withdraws, confronts/backs off, and attacks/submits
— this is not a fallback for edge cases, it is the primary path for 4 of 6
axes, on all three corpora. This should directly inform hand-labeling
capacity planning for weeks 2–3 rather than being treated as a modest top-up
on top of automatic extraction.
