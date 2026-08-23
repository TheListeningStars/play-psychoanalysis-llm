# Obscure-play control pool (Experiment 6)

Source: DraCor `eng` (753 plays) + `am` (40 plays) corpora, surveyed via
`corpora/{corpus}/metadata` (one call per corpus, gives per-play structural
metrics) and, for the shortlist only, `corpora/{corpus}/plays/{name}/characters`
(exact per-character speech-act counts). Script: `notebooks/recon/job1_survey.py`,
`job1_enrich.py`, `job1_finalize.py`. Full ranked candidate table:
`results/recon/control_pool.jsonl` (60 rows: the 20 shortlisted + 40 runners-up,
all of which passed the structural+canonical filter).

## Corpus-wide numbers first

- 793 plays total (eng 753 + am 40).
- **441/793 (56%) have real act+scene division** (`numOfActs>0` and
  `numOfScenes>0`, i.e. genuine `<div type="scene">` segments, not just acts).
- **117/793 (15%) have no division at all** — through-written, single block.
  Unusable for a per-scene design.
- **192 of the eng plays with numOfActs=5 have numOfScenes=0** — they mark acts
  but never subdivide into scenes (checked directly, e.g.
  `anon-alphonsus-emperor-of-germany`: 5 segments, all `type="act"`). These look
  structurally fine at a glance (`numOfActs=5`) but are **not usable** for a
  study that needs one row per scene — flagged as `has_act_scene_division=false`.
- Of the 441 with real division, applying the structural filter (4–35 scenes,
  ≥6 characters) and excluding canonical/flagged authors and famous
  adaptations leaves **333 candidates**.
- Genre coverage where DraCor bothered to tag it (357/753 eng plays are
  untagged): 211 Comedy, 119 Tragedy, 66 Tragicomedy. A large share of good
  structural fits are genre-untagged; genre for those was checked by hand
  against title/subject matter.
- Obscurity proxies used: play-level Wikidata id (only 364/753 eng plays have
  one — mostly assigned to plays with any real modern attention), Wikipedia
  langlink count (358/753 nonzero, max 27 — i.e. even the "biggest" plays in
  this corpus have only ~27 Wikipedia language editions, vs. hundreds for
  Hamlet), and author Wikidata presence. All 20 shortlisted plays have
  **zero** Wikipedia langlinks and **no** play-level Wikidata id.

## The shortlist (20)

All 20 have genuine act/scene division, ≥8 characters with a substantial
speaking part (≥8 speech acts), zero Wikipedia langlinks, no play-level
Wikidata id, and are not by any of the explicitly-excluded canonical authors
(Shakespeare, Marlowe, Jonson, Webster, Congreve, Sheridan, Wilde) or famous
adaptations (Davenant's *Macbeth*, Corneille/Ariosto translations, the *King
Lear* source play — all excluded on sight, see "Explicitly excluded" below).

Sorted by rough seriousness (tragedy/history first, tragicomedy, then comedy)
so the genre spread is visible at a glance.

| Play | Author | Year | Scenes | Chars (subst./total) | Speech acts | DraCor genre | Notes |
|---|---|---|---|---|---|---|---|
| Sicily and Naples | Samuel Harding | 1640 | 28 | 18/23 | 907 | Tragedy | Clean 5-act tragedy, largest speech-act count of the tragedies. Strong pick. |
| Imperiale | Ralph Freeman | 1639 | 27 | 17/27 | 351 | Tragedy | Large cast, real act/scene grid. |
| Lodovick Sforza | Robert Gomersall | 1628 | 27 | 11/26 | 263 | Tragedy | Historical tragedy (Sforza dynasty), good structural fit. |
| Caesar and Pompey (Caesar's Revenge) | Anonymous | 1592 | 20 | 12/28 | 272 | Tragedy | Fully anonymous — best-case obscurity. Roman tragedy, thematically rich (ambition, betrayal, death). |
| Alaham | Fulke Greville | 1600 | 18 | 8/19 | 384 | Tragedy | **Flag:** Greville himself is a minor-but-real name in Elizabethan literary history (Sidney's biographer). The play was a closet drama, never staged, genuinely obscure in its own right — kept, but lowest-confidence obscurity in the tragedy set. |
| The Valiant Welshman | "R. A." | 1615 | 25 | 10/39 | 305 | untagged (chronicle history) | History/tragedy hybrid, huge cast (39), fully anonymous-ish author. |
| Agrippa, King of Alba | John Dancer | 1675 | 25 | 7/10 | 297 | untagged (tragedy — subtitle "The False Tiberinus") | Thin cast (10) but obscure author, obscure play. |
| Romulus and Hersilia, or The Sabine War | Anonymous | 1683 | 16 | 12/18 | 497 | untagged (tragedy/history) | Anonymous, strong speech-act density for its length. |
| The Heroic Lover, or The Infanta of Spain | George Cartwright | 1661 | 21 | 11/19 | 291 | untagged (heroic tragedy) | Distinct from William Cartwright below; obscure minor Restoration author. |
| The Excommunicated Prince | William Bedloe | 1679 | 18 | 11/24 | 242 | untagged (tragedy) | **Flag:** Bedloe himself was a real historical figure (Popish Plot informer), not as a playwright — negligible risk of the *play* being memorized, but worth knowing. |
| The Royal Slave | William Cartwright | 1636 | 28 | 14/27 | 415 | Tragicomedy | Court tragicomedy, good cast size. |
| The Contention between Liberality and Prodigality | Anonymous | 1601 | 26 | 15/25 | 455 | Tragicomedy | Anonymous morality-adjacent tragicomedy, large substantial cast (15). |
| Hymen's Triumph | Samuel Daniel | 1614 | 23 | 8/12 | 200 | Tragicomedy | **Flag:** Samuel Daniel was a genuine Elizabethan court poet with modest ongoing scholarly attention — more "minor canonical" than "obscure." Weakest obscurity claim on this list; keep as backup, not top-tier. |
| The Shepherds' Holiday | Joseph Rutter | 1633 | 22 | 14/19 | 612 | Tragicomedy | Pastoral tragicomedy, obscure author, good speech density. |
| The Strange Discovery | John Gough | 1640 | 35 | 16/28 | 632 | Tragicomedy | Longest in the set (35 scenes, more than any of the 12 target plays) — usable but an outlier; consider capping scenes used if length-matching to the main set matters. |
| The City Match | Jasper Mayne | 1637 | 33 | 16/22 | 1155 | Comedy | Highest speech-act count of the whole shortlist — dense dialogue, good for exercising the emotion inventory even as a comedy. |
| Apollo Shroving | William Hawkins | 1627 | 29 | 20/23 | 868 | Comedy | Most substantial characters (20 of 23) of any candidate — best cast-comparability to Hamlet-scale ensembles. |
| Tottenham Court | Thomas Nabbes | 1633 | 31 | 17/20 | 791 | Comedy | Obscure city comedy, strong speech density. |
| The Conflict of Conscience | Nathaniel Woodes | 1572 | 16 | 10/17 | 326 | tagged Comedy by DraCor, **but is actually a Tudor morality play about religious despair and damnation** | **Genre-tag mismatch worth knowing about**: despite the "Comedy" label, the actual content (a man's conscience destroyed by apostasy, ending in despair) is serious and should count toward the "tragedy/serious" side of genre spread, not comedy. Good candidate specifically because it exercises despair/guilt/dread. |
| Jacob and Esau | Nicholas Udall | 1553 | 34 | 8/10 | 560 | untagged (biblical comedy-drama) | Sibling rivalry, deception, blessing-stealing, reconciliation — good emotional range (envy, guilt, joy) despite small cast (10). |

**Genre balance of the 20:** 9 serious/tragedy-or-history, 5 tragicomedy, 6
comedy-tagged — but one of the "comedies" (*Conflict of Conscience*) is
functionally a despair/damnation drama, so the real serious-to-light split is
closer to 10:5:5. This satisfies "not only comedies of manners."

## Explicitly excluded (and why)

- **Shakespeare, Marlowe, Jonson, Webster, Congreve, Sheridan, Wilde** — per
  instructions, memorized by construction.
- **Davenant's `Macbeth`** (`davenant-macbeth`, eng) — a Restoration adaptation
  of a play already in the main 12. Excluded on title match regardless of
  Davenant's own (lower) fame.
- **Corneille's `The Cid` (two translations) and `Pompey`**, **Ariosto's
  `Supposes`** — Corneille and Ariosto are canonical in their own national
  traditions (Corneille especially, `Le Cid` is a staple of French literary
  history); a model is far more likely to have seen these than a genuinely
  obscure English author, even in translation.
- **`anon-the-true-chronicle-of-king-leir`** — despite being genuinely obscure
  as a text, this is the direct source play for Shakespeare's *King Lear*
  (which is in the main 12). Excluded on methodological grounds: any grief/rage
  signal here would be confounded by thematic overlap with Lear, not an
  independent test of memorization.
- **George Peele (`the-arraignment-of-paris`)** — good structural fit (16
  scenes, 34 characters) but Peele is a name Elizabethan-drama courses
  regularly cover; left out of the top 20, kept in the 60-row runner-up pool
  as a backup only.
- **John Lyly plays** — same reasoning as Peele (Lyly is a standard name in
  Elizabethan drama survey courses); excluded from the top 20.
- **Richard Brome** (`the-english-moor`) — a Jonson collaborator with real
  (if minor) modern scholarly attention; kept out of the top 20, in the
  runner-up pool.
- **Gammer Gurton's Needle** — DraCor's obscurity metadata (no Wikidata id,
  zero Wikipedia langlinks) says "obscure," but this is misleading: it is
  regularly cited in English-literature surveys as one of the first English
  comedies (alongside *Gorboduc* and *Ralph Roister Doister*) and has real
  odds of appearing in a model's pretraining data via literary-history
  discussion even without its own Wikipedia page. **This is the single
  clearest case where the automated proxy (Wikidata/Wikipedia presence)
  underestimates real-world fame** — flagging it explicitly rather than
  including it. If a memorization score comes back suspiciously high for a
  play with these proxy signals, this is the shape of the failure mode to
  expect elsewhere in the 753-play pool too.

## Recommendation

Use the 20 above as the working set; the plan needs ~15, so this gives 5 of
slack for whatever fails a closer look (e.g. `The Excommunicated Prince` or
`Agrippa, King of Alba`'s thin cast) or fails the memorization-score control
itself once that's measured empirically in Experiment 6. Priority order if
trimming to 15: drop the three flagged/weakest-obscurity entries first
(*Hymen's Triumph*, *Alaham*, *The Excommunicated Prince*), then drop the two
thinnest casts (*Agrippa, King of Alba* at 7 substantial characters, *Jacob
and Esau* at 8) if still over budget.

**Caveat that applies to the whole pool, not just this shortlist:** obscurity
here is a proxy (no Wikidata/Wikipedia trace at the *play* level), not a
verified measurement. The plan's own Experiment 6 control is "measure
per-play memorization score" — that measurement, once run against the actual
target model, is the real check. Treat this shortlist as "best prior guess
at low memorization," to be confirmed or pruned by that measurement, not a
substitute for it.
