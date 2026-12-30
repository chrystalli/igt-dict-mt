# Experiments

Each phase is one file in `configs/experiments/` and one command:

    igt-dict-mt list --grids                 # phases, their grids and numbers of runs
    igt-dict-mt run 6d --dry-run             # the commands, without running them
    igt-dict-mt run 6d --languages kalamang --seeds 1
    igt-dict-mt run 6d --hardware gpu96

| Phase | Question | Inputs | Runs | GPU |
|---|---|---|---|---|
| 1 | Does full interlinear glossed text (IGT) help? | c0 against c3 | 24 | 5090 |
| 2a | Which part of the gloss helps: stems, grammatical labels, or both? | c2, c4, c5; c6 is a control | 66 | 5090 |
| 2b | Does splitting words into morphemes help? | c1 | 54 | 5090 |
| 2c | Can a dictionary made from glossed training sentences replace the gloss? | c7 | 18 | 5090 |
| 2d | Why does the linguist’s gloss score above the dictionary? | c8, c9 and shuffled glosses | 18 | 5090 |
| 3 | Learning rates, chosen on validation | all later phases use these | 60 | 5090 |
| 3b | Settings other inputs had borrowed; Warlpiri cross-validation |  | 59 | 5090 (48) + H100 (11) |
| 3c | Akan and Hausa at their own rates. **NLLB already knew both languages.** |  | 64 | 5090 |
| 4a | Into the low-resource language: English alone, with glosses, with a dictionary turned round | r0, r3, r7 | 27 | 5090 |
| 4b | A gloss line made of the language’s own stems, given (an upper bound) or written by the model first | r4, r8, r17 | 42 | 5090 |
| 4c | The same items placed after their English words | r13 | 9 | H100 |
| 5a | New projects with no glosses: machine glosses for four Bible languages | PolyGloss | 156 | 5090 (132) + H100 (24) |
| 5b | A linguist glosses 50 to 200 sentences, a machine the rest | ByT5, Gemma | 228 | H100 (171) + 5090 (57) |
| 5c | Two glossers combined |  | 24 | H100 |
| 6a | Published dictionaries: Kalamang, Sanzhi Dargwa | c10, c11, r10, r11 | 116 | 5090 (113) + H100 (3) |
| 6b | Several candidate meanings per word instead of one | c12, c14 | 21 | 5090 (12) + H100 (9) |
| 6c | Three more languages with dictionaries: Palula, Fwe, Ulwa |  | 163 | H100 |
| 6d | A dictionary’s example sentences as extra training pairs | the largest gains into the language | 231 | H100 |
| 6e | The same for Teop |  | 42 | H100 |
| 7a | NLLB-200 1.3B |  | 53 | H100 |
| 7b | 1.3B and 3.3B with published dictionaries |  | 196 | H100 |
| 9 | At most 800 pairs and no linguist: a dictionary from word alignments | c15, r15, r16 | 147 | H100 |
| 10 | Word features added to the embeddings instead of written as text | e*, er* | 129 | H100 |

Phase 8 trained nothing: it scores finished runs again with stricter intervals (`scripts/rescore_strict.py`, which reads the
runs listed in `configs/headline_comparisons.json` and skips comparisons whose runs you have not trained).

## Expected scores

`expected_scores.csv` lists, for every grid, language and condition, the chrF++ our runs reached at the last epoch, as the
mean over seeds, and the range between seeds on test. Training on a GPU is not exactly repeatable, so expect to land
within about that range, not on the number. A rerun is a success if the *differences* between conditions agree.

## Hardware

The runs used two GPUs: an NVIDIA RTX 5090 (32 GB) and an NVIDIA H100 NVL (96 GB). The table and the `gpu` column of
`expected_scores.csv` say which. The training settings are the same on both; only the decoding batch and the memory cap
differ (`configs/hardware/`). Scores still differ a little between GPUs, so compare two conditions on the same one. Larger
models (phases 7a, 7b) need about 43 GB (1.3B) and 77 GB (3.3B).

## Reading a comparison

- One score is noisy: the test sets have 34 to about 490 sentences. Compare two conditions on the same sentences and seeds.
- `scripts/phase_report.py` gives the paired bootstrap: 1,000 resamples of the test sentences, seeds averaged. A
  difference is **supported** if all seeds agree in sign and the 95% interval excludes zero.
- We call a supported gain of 7% of the baseline a success and 10% a strong one. Under about 3% is noise.
- **Upper bounds.** `c1`-`c6`, `r3`, `r4`, `r13` and `r17` give the model a linguist's analysis of the *test* sentence. A
  project does not have that for new text. `c0`, `c7`, `c10`-`c12`, `c14`, `c15`, `r0`, `r7`, `r8`, `r10`, `r11` and `r15`
  use only what a project can have.
- Everything was chosen on validation. The test set was read once, at the last epoch.

The conditions are described in `src/igt_dict_mt/conditions.py`.

## Known limits

- Some corpus rows are in another language, because the corpora file such examples under a paper's main language. We found
  52: 14 in Warlpiri, 12 in Palula, 10 in Japhug, 9 in Akan, 6 in Hausa and 1 in Fwe. Leaving them out of the test sets
  moves the relative gains by 0.1 to 0.3 percentage points (median).
- `c12` against `c11` and `r12` against `r11` (phase 6b) change more than the number of candidates. The candidates are also
  ranked differently, and `r12` skips more English function words (*have*, *will*, *who*, *up*), so read them as a comparison
  of two whole inputs.
- `c0` keeps the sentence's punctuation, while the inputs with glosses drop tokens that are only punctuation. `e0_words`
  (phase 10) is the sentence without them and without glosses.
- `scripts/build_dict_examples.py` keeps a dictionary example only if at least 15% of its English words are common ones
  (*the*, *is*, *you*). This is meant to skip translations in other languages, but it also drops correct short ones ("Lie down
  here."). It skipped 124 to 399 per language, 1,228 in all and mostly English, and kept 13,618. The filter is unchanged so that the training data stays
  the same. No kept example has a translation that repeats or nearly repeats (90% similar) a validation or test translation.
- Machine glosses (phases 5a to 5c) and word alignments (phase 9) come from tools that do not repeat exactly. If you make
  them again, `igt-dict-mt verify-splits` reports that they differ, and scores will differ a little.
