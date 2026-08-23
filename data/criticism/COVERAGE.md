# Coverage matrix — 12 target plays

Counts are of **distinct critics with real content on that play** in
`data/criticism/raw/` (not files — Johnson's two volumes count as one critic,
for instance). "Scene specificity" is a qualitative call: **high** = multiple
critics anchor claims to specific acts/scenes; **medium** = mostly
character-level with occasional scene anchoring; **low** = one critic,
character-level only, thin.

| Play | Distinct critics | Who | Scene specificity | Disagreement available? |
|---|---|---|---|---|
| **Hamlet** | 6 | Bradley, Hazlitt, Coleridge, Johnson, Dowden, Freud, Jones (7 if counting Freud/Jones separately — see note) | **High.** Jones and Freud both anchor to 1.2, 3.1, 3.4, 5.1. Bradley anchors to the same scenes with a different diagnosis. | **Yes — the best-covered disagreement in the corpus.** Bradley (melancholy/grief) vs. Coleridge (paralysis by excess thought) vs. Freud/Jones (repressed Oedipal desire) is a genuine three-way split on the *same* scenes, which is exactly what Step 2 wants. This is the play to pilot the labeling pipeline on. |
| **Macbeth** | 5 | Bradley, Hazlitt, Coleridge, Johnson, Dowden (lighter) | **Medium-high.** Bradley and Hazlitt discuss specific speeches (dagger soliloquy, "tomorrow and tomorrow"); Coleridge/Johnson terser. | Some — Bradley's "imagination overpowering conscience" reading vs. Johnson's more moralizing, less sympathetic notes. Thinner than Hamlet but usable. |
| **Othello** | 5 | Bradley, Hazlitt, Coleridge, Johnson, Dowden (lighter) | **Medium-high.** Bradley's Othello lecture is close-scene (3.3 temptation scene especially). | Some — Bradley reads Othello as noble-but-credulous; older (Johnson-era, Rymer-adjacent) criticism was harsher on his jealousy as a character flaw. Usable but not as rich as Hamlet. |
| **King Lear** | 5 | Bradley, Hazlitt, Coleridge, Johnson, Dowden | **Medium-high.** Bradley on the storm scenes and the ending; Coleridge's notes are scene-anchored but terse. | Some — differing readings of whether Lear's suffering is redemptive (Bradley-adjacent Romantic view) vs. simply bleak; less sharply opposed than the Hamlet split. |
| **Merchant of Venice** | 3 | Hazlitt, Coleridge, Johnson | **Medium.** All three have dedicated chapters/notes but they are shorter than the tragedy chapters. No psychoanalytic-tradition critic in this corpus treats it at all (Bradley excludes comedies by design). | Limited — three critics, but not sharply opposed; more "different emphasis" than real disagreement. |
| **Measure for Measure** | 3 | Hazlitt, Coleridge, Johnson | **Medium.** Same profile as Merchant of Venice. | Limited, same caveat. |
| **The Winter's Tale** | 3 | Hazlitt, Coleridge, Johnson | **Medium.** Same profile. | Limited, same caveat. |
| **Twelfth Night** | 3 | Hazlitt, Coleridge, Johnson | **Medium.** Same profile. | Limited, same caveat. |
| **A Doll's House** | 2 | Shaw (deep on the final-act discussion/door-slam), Archer (thin — mostly biography) | **Low-medium.** Only Shaw is genuinely scene-anchored (Act 3). | Weak — effectively one real voice. Need to look harder before treating this play as first-class, or accept it will contribute few, low-confidence rows. |
| **Hedda Gabler** | 2 (3 counting Brandes-as-quoted-by-Archer) | Archer (deep, quotes Brandes disagreeing on Lovborg), Shaw (character-level, comparative) | **Medium-high** for Archer specifically (manuscript-burning scene, final pistol shot); Shaw's treatment of Hedda Gabler in *Quintessence* is more general. | **Yes, genuinely** — Archer explicitly reports and rebuts Brandes's harsher reading of Lovborg. This is the strongest non-Shakespeare disagreement pair in the corpus. |
| **The Seagull** | 1 | Gerhardie | **Low.** Character/method-level ("undramatic drama"), not scene-anchored; one direct quote of the closing lines. | **No.** Only one critic found. This is the weakest-covered play in the set. |
| **Salome / Doctor Faustus** (one slot) | Salome: 1 (Ransome, deep + secondhand Ross); Faustus: 1 (Symonds/Ellis, deep) | See SOURCES.md | **High** for either candidate individually — both have a single critic doing real scene-level work (Salome: final scene with the head; Faustus: 1.1, 5.1 Helen scene, 5.2 final soliloquy). | **No** for either — only one critic each. Neither supports a disagreement label on its own. |

## Note on the Hamlet critic count

Freud's Hamlet passage and Jones's 1910 paper make essentially the same
argument (Freud's is the seed, Jones's is the full elaboration Freud cites
approvingly) — they are not independent critics for the purposes of measuring
genuine disagreement, though they are independent *texts* and both are worth
keeping verbatim. Treat Hamlet as "3 independent positions" (Bradley,
Coleridge, Freud/Jones-as-one-camp) rather than literally 6-7 critics, when
deciding how much real disagreement-mass exists.

## Honest read on the 12-play target list

- **Keep as-is and strong:** Hamlet, Macbeth, Othello, King Lear. This
  corpus alone can probably carry a first pass on all four — Hamlet
  especially, which has the sharpest, best-documented critical disagreement
  of any play in the set.
- **Keep but expect thinner labels:** Merchant of Venice, Measure for
  Measure, Winter's Tale, Twelfth Night. Three critics each, real but modest
  scene engagement, low disagreement. Fine as supporting/control plays;
  don't expect them to produce many high-confidence soft-label splits.
- **Keep, but coverage rests on very few voices:** Hedda Gabler (2-3 voices,
  one genuine disagreement pair — good), A Doll's House (essentially 1 real
  voice — Shaw). If more Ibsen critics are needed later, more searching is
  warranted (e.g., other pre-1929 Archer/Gosse material, contemporary
  1889-1891 London/Copenhagen reviews).
- **Weakest play — reconsider or supplement:** The Seagull, with exactly one
  PD critic (Gerhardie) doing mostly character/method-level commentary. If
  Chekhov coverage doesn't improve, either (a) accept The Seagull will
  contribute few, low-confidence critic-labels and lean harder on the
  dialogue/action labels for it, or (b) swap it for a Chekhov play with
  better luck, or drop Chekhov from the "well-studied plays" set and treat
  it more like the obscure-play control tier.
- **12th slot (Salome vs. Doctor Faustus):** both are viable now, each with
  exactly one deep pre-1929 critic and no disagreement support. Faustus
  (Symonds/Ellis) is marginally stronger for scene-by-scene structure
  (three separate scenes discussed: opening, Helen, final soliloquy) and sits
  inside the Bradley/Hazlitt/Coleridge Renaissance-tragedy tradition, which
  may make cross-referencing easier. Salome (Ransome) is more sustained on a
  single climactic scene. Recommend Doctor Faustus as the primary pick,
  keeping Salome as backup, unless the project specifically wants Wilde's
  decadence/symbolism angle.
- **Overall:** the 12-play list is viable, but coverage is bimodal — dense
  and disagreement-rich for the four Shakespeare tragedies (especially
  Hamlet), thin-but-present for the four Shakespeare "problem"/comedy plays,
  and single-critic for three of the four non-Shakespeare plays. If Step 2's
  hard-stop check ("at least 80 disagreement scenes") is measured across all
  12 plays evenly, it will likely fail on Seagull/Doll's House/Faustus-or-
  Salome; if it's measured on Hamlet+Macbeth+Othello+Lear+Hedda Gabler, it
  has a real chance.
