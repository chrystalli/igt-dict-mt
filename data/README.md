# Data

**The corpora are not in this repository.** GlossLM collects sentences from many publications, and its split corpus states
no licence of its own. Bible translations have their own licences too. So this repository holds the code that rebuilds our
splits, and `checksums.json`, which tells you whether you got the same ones.

    igt-dict-mt verify-splits

## Included

| Folder | What | Licence |
|---|---|---|
| `dictionaries/` | six published dictionaries and word lists | CC BY 4.0, sources in `dictionaries/README.md` |
| `focus2/` | verse references and letter counts for four Bible languages, no text | - |
| `checksums.json` | SHA-256 of the rows of every split file the experiments used | - |

## Rebuild

Run from the repository root. Steps 1 to 4 give exactly our files.

**1. Glossed corpora** (downloads `lecslab/glosslm-corpus-split` from Hugging Face at a fixed revision):

    igt-dict-mt build-splits

**2. Teop**, from DoReCo CLDF v2.0 (https://doi.org/10.5281/zenodo.19366409), unzipped:

    python scripts/build_doreco_splits.py <folder with examples.csv>

**3. Folds and capped sets:**

    python scripts/build_cv_folds.py --language warlpiri
    python scripts/build_cv_folds.py --language kalamang
    python scripts/build_cap_splits.py 800 japhug sanzhi fwe ulwa kalamang palula warlpiri

**4. Dictionary examples** (phases 6d, 6e), from the Dictionaria releases named in `dictionaries/README.md`, unzipped as
`<dir>/<language>/<release>/cldf/examples.csv`:

    python scripts/build_dict_examples.py <dir>
    python scripts/build_dict_examples.py <dir> --languages teop
    python scripts/build_dict_examples.py <dir> --languages palula --out data/dictex_notext --drop-shared-texts
    python scripts/build_dict_examples.py <dir> --languages palula --out data/dictex_glossed --glossed
    python scripts/build_dict_examples.py <dir> --languages palula --out data/dictex_glossed_notext --glossed --drop-shared-texts
    python scripts/build_dict_examples.py <dir> --languages kalamang --splits data/cv/kalamang/f1 --out data/dictex_cv/kalamang/f1

The last line once for each fold, `f1` to `f5`.

**5. Word alignments** (phases 4c, 6b, 9) need [eflomal](https://github.com/robertostling/eflomal), which does not repeat
exactly. It needs Linux: we ran it in WSL, in an environment of its own; on Linux, leave out the `wsl` in the command shown in
`scripts/align_eflomal.py`.

**6. Machine glosses** (phases 5a to 5c): `scripts/gloss_byt5.py`, `scripts/gloss_gemma.py` (a separate environment with
transformers 5.5 or later, which the pinned 4.31 of `requirements.txt` cannot share) and `scripts/combine_glosses.py`, then `scripts/build_silver_splits.py`.

**7. Bible languages** (phase 5a): the verse files of https://github.com/BibleNLP/ebible, then
`scripts/focus2_polygloss.py` and `scripts/build_silver_splits.py focus2 --out-dir data/focus2_splits`. Beami and Kamano
are CC BY-SA 4.0. **Achi and Western Apache are CC BY-ND 4.0: do not publish adapted text, which includes our glossed
inputs.** `.gitignore` keeps all rebuilt data out of git.

A few single sentences from these sources appear in `tests/` as examples: from open-access books (CC BY 4.0) and one verse
pair from the Kamano Bible (CC BY-SA 4.0, Tyndale Bible Translators, eBible.org).

## Format

One JSON object per line: `surface` (the sentence), `translation`, `segmented`, `igt_words` and `igt_glosses` (one gloss per
word), `split`, `group` (related sentences never straddle two splits), `gloss_source`.
