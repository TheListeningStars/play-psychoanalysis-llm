# Sources

Every row below is a full text sitting in `data/criticism/raw/`, one `.txt` + one
sidecar `.meta.json` per source. All are public domain in the US as of the
retrieval date (2026-08-23). "Scene depth" is an honest qualitative call, not a
metric: **deep** = the critic quotes and glosses specific lines/scenes;
**character** = the critic discusses the person's disposition across the whole
play without anchoring to particular scenes; **thin** = a play gets a
paragraph or less.

| Author | Title | Year | PD basis | Plays covered | Scene depth | File |
|---|---|---|---|---|---|---|
| A. C. Bradley | *Shakespearean Tragedy* | 1904 | pre-1929, Gutenberg #16966 | Hamlet, Othello, King Lear, Macbeth | **Deep.** Named lectures per play; close readings of e.g. the Ghost scenes, 3.4 (closet scene), Othello 3.3, Lear's storm. The field's reference character-psychology source. | `bradley_shakespearean_tragedy.txt` |
| William Hazlitt | *Characters of Shakespear's Plays* | 1817 | pre-1929, Gutenberg #5085 | Macbeth, Othello, Hamlet, King Lear, Measure for Measure, Twelfth Night, Merchant of Venice, Winter's Tale | **Character-to-deep**, varies by chapter. Tragedy chapters (Hamlet, Lear, Macbeth, Othello) quote and discuss specific speeches; comedy chapters lean more character-general. Covers all 8 target Shakespeare plays. | `hazlitt_characters_of_shakespeares_plays.txt` |
| Samuel Taylor Coleridge | *Shakespeare, Ben Jonson, Beaumont and Fletcher* (Notes and Lectures) | 1874 ed. (delivered 1811-19) | pre-1929, Gutenberg #25585 | Twelfth Night, Measure for Measure, King Lear, Hamlet, Macbeth, Winter's Tale, Othello, (Merchant of Venice in passing) | **Deep but terse.** Marginal-note style keyed to specific lines, not continuous essays. Source of the canonical "Hamlet paralyzed by excess of thought" reading that Freud/Jones explicitly argue against. All 8 target Shakespeare plays present. | `coleridge_shakespeare_notes_lectures.txt` |
| Samuel Johnson | *Notes to Shakespeare*, Vol. 1 (Comedies) | 1765 notes | pre-1929, Gutenberg #7780 | Measure for Measure, Twelfth Night, Winter's Tale, Merchant of Venice | **Deep, line-anchored, but terse** (often one sentence per note). Oldest critical voice in the corpus; frequently less sympathetic to characters than the Romantics. | `johnson_notes_shakespeare_vol1_comedies.txt` |
| Samuel Johnson | *Notes to Shakespeare*, Vol. 3 (Tragedies) | 1765 notes | pre-1929, Gutenberg #15566 | Hamlet, Macbeth, Othello, King Lear | Same style as Vol. 1. | `johnson_notes_shakespeare_vol3_tragedies.txt` |
| Sigmund Freud (trans. A. A. Brill) | *The Interpretation of Dreams* | 1913 (Brill trans.) | pre-1929, Gutenberg #66048 | Hamlet (2 pages), Macbeth (1 sentence) | **Deep but short.** The founding passage of psychoanalytic Hamlet criticism (ch. V): delay read as repressed desire, not melancholy; explicitly cites and endorses Jones (1910). Primary-source value is high even though the passage itself is brief. | `freud_interpretation_of_dreams.txt` |
| Ernest Jones | "The Œdipus-Complex as an Explanation of Hamlet's Mystery: A Study in Motive" (*American Journal of Psychology* 21, 1910) | 1910 | pre-1929, hosted PD on archive.org (ex-JSTOR "Early Journal Content") | Hamlet only | **Very deep.** Explicit scene-by-scene: 1.2, 2.2 (Hecuba speech), 3.1 (nunnery), 3.4 (closet), 4.4 (Fortinbras), 5.1 (graveyard). Directly disputes Bradley/Coleridge/Goethe readings on the same scenes — this is the strongest single source for manufactured disagreement in the whole corpus. OCR has some artifacts; verify exact quotes against source before using. | `jones_oedipus_complex_hamlet_1910.txt` |
| Edward Dowden | *Shakspere: A Critical Study of His Mind and Art* | 1875/1881 | pre-1929, archive.org | Hamlet, King Lear, Macbeth (Othello lighter); general developmental account of Shakespeare's career | **Character-level, more abstract than Bradley/Jones.** Frames each tragedy as evidence of Shakespeare's own spiritual "period." Weaker for scene-anchored quotes. | `dowden_shakspere_critical_study_1881.txt` |
| J. A. Symonds (general intro) / Havelock Ellis (ed., notes) | *Christopher Marlowe* (Mermaid Series) | 1887 | pre-1929, archive.org | Doctor Faustus, Tamburlaine, The Jew of Malta, Edward II | **Deep.** Symonds's introduction discusses the opening study scene (1.1), the Helen of Troy scene (5.1) vs. the prose source, and "the awful and intense scene with which the poem closes" (5.2, final soliloquy), plus a direct Marlowe-vs-Goethe comparison. Strongest PD source found for either Faustus or Salome. | `symonds_ellis_marlowe_mermaid_1887.txt` |
| Arthur Ransome | *Oscar Wilde: A Critical Study* | 1912 | pre-1929, Gutenberg #36017 | Salome (deep); other Wilde works (brief) | **Deep.** Sustained treatment of the play's final movement — moon symbolism, the young Syrian's suicide, the executioner bringing up the severed head, Salome's final address/kiss. Quotes Robert Ross (secondhand) on stage history. The intended standalone Ross "A Note on Salome" (1930) could not be sourced in an unrestricted download; this substitutes for it reasonably well. | `ransome_oscar_wilde_critical_study_1912.txt` |
| George Bernard Shaw | *The Quintessence of Ibsenism: Now Completed to the Death of Ibsen* | 1917 (rev.; orig. essay 1891) | pre-1929, archive.org | A Doll's House, Ghosts, Hedda Gabler, Rosmersholm, The Wild Duck, and most other Ibsen plays | **Character/thesis-level, with real scene engagement for A Doll's House** — discusses the final-act "discussion" between Nora and Helmer (the door slam) as Ibsen's dramaturgical invention. Polemical (defends Ibsen as a moralist); useful precisely because it argues a thesis other critics contest. | `shaw_quintessence_of_ibsenism_1917.txt` |
| William Archer (translator, intro.) | *Hedda Gabler*, with Introduction by William Archer (trans. with Edmund Gosse) | 1907 (introduction) | pre-1929, Gutenberg #4093 | Hedda Gabler | **Deep.** ~5,000-word introduction discussing Hedda's motives, the manuscript-burning scene, and the final pistol shot. Explicitly reports and disagrees with Georg Brandes's harsher reading of Eilert Lovborg — a ready-made critic-disagreement pair. One of the strongest non-Shakespeare sources in the corpus. | `ibsen_hedda_gabler_archer_intro_1907.txt` |
| William Archer (ed., trans.) | *Ibsen's Prose Dramas*, Vol. I (The League of Youth, The Pillars of Society, A Doll's House) | 1890 | pre-1929, archive.org | A Doll's House, The Pillars of Society, The League of Youth | **Thin for A Doll's House specifically** — the front-matter "Biographical Introduction" is mostly Ibsen biography, not scene commentary. Kept for completeness/authority as the standard authorized translation; lean on Shaw for actual Doll's House scene criticism. | `archer_ibsen_prose_dramas_vol1_1890.txt` |
| William Gerhardie | *Anton Chehov: A Critical Study* | 1923 | pre-1929, archive.org | The Seagull, Uncle Vanya, Three Sisters, The Cherry Orchard, Chekhov's dramatic method generally | **Thin-to-character.** Believed to be the first English-language book on Chekhov, and the only substantial pre-1929 English critical source found for Chekhov's plays. Discusses "undramatic drama" as a method more than individual scenes; does quote the Seagull's closing lines directly. This is the weakest link in the corpus for The Seagull specifically. | `gerhardie_anton_chehov_critical_study_1923.txt` |

## Sources investigated and rejected (not downloaded)

- **Robert Ross, "A Note on Salome"** (written for the 1930 John Lane/Bodley
  Head edition). Only located inside an access-restricted (borrow-only)
  archive.org scan; no unrestricted full-text copy found. Ross's own words
  survive in this corpus only secondhand, as quotes embedded in Ransome
  (1912) — see above.
- **Harley Granville-Barker, *Prefaces to Shakespeare***. The 1930 "Second
  Series" volume is unrestricted on archive.org and is public domain (see
  reconnaissance note), but it covers Romeo and Juliet, Antony and Cleopatra,
  and Cymbeline — none of which are target plays. His Hamlet preface was not
  published until 1936 and could not be confirmed/located as public domain;
  not used.
- **Ibsen's Prose Dramas Vol. V (Rosmersholm / Lady from the Sea / Hedda
  Gabler)**, the original 1891 Archer-edited volume containing the first
  English Hedda Gabler translation. Not found as a distinct archive.org item
  in this search (only Vols. I-IV and VI turned up); superseded anyway by the
  1907 Gutenberg edition used above, which has the same Archer introduction
  content.
