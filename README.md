# igt-dict-mt

Machine translation for low-resource languages using interlinear glossed text (IGT), dictionaries and example sentences.

A linguist who documents a language often leaves behind more than translated sentences: word-by-word glosses, a dictionary,
example sentences. This repository measures which of these help a translation model, in both directions, when there are only
a few hundred to a few thousand sentences. The model so far is [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M),
fine-tuned.

    Los perros ladran                                    the sentence
    Los / the.PL / perros / dog-PL / ladran / bark-3PL   the sentence with a gloss after each word

It holds the code and settings to run every finished experiment again: 23 phases, about 1,950 training runs, 14 languages.

## Quick start

Python 3.11 and an NVIDIA GPU with about 24 GB of free memory for the 600M model.

    git clone https://github.com/chrystalli/igt-dict-mt.git && cd igt-dict-mt
    python -m venv .venv
    source .venv/bin/activate              # Windows: .venv\Scripts\activate
    pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    pip install -r requirements.txt
    pip install -e . --no-deps
    pytest                                 # no GPU needed

Rebuild the data of the first experiments, check it, and try the pipeline:

    igt-dict-mt build-splits
    igt-dict-mt verify-splits                   # "not built" is fine for data you have not made yet
    igt-dict-mt audit                           # statistics the report script reads
    igt-dict-mt train --config configs/train.yaml --config configs/hardware/gpu32.yaml --config configs/smoke.yaml language=warlpiri condition=c0_text

Run an experiment:

    igt-dict-mt list
    igt-dict-mt run 1 --languages warlpiri      # text against full glosses
    python scripts/phase_report.py experiments/runs/p1_c0_vs_c3 --base c0_text --treat c3_full_igt

Our runs used an RTX 5090 (32 GB) and an H100 (96 GB); [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) says which for each phase.
On the RTX 5090 a Warlpiri run takes about 4 minutes, and a Japhug run from 20 minutes to over 2 hours. NLLB-200 1.3B and
3.3B need the larger GPU.

## Guide

| | |
|---|---|
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | what each phase asks, how to run it, how to read it |
| [docs/expected_scores.csv](docs/expected_scores.csv) | the scores our runs reached |
| [data/README.md](data/README.md) | rebuilding the data, and its licences |
| `configs/` | `train.yaml` (the recipe), `experiments/` (one file per phase), `hardware/`, `models/`, `languages.yaml` |
| `src/igt_dict_mt/` | the package: data, inputs (`conditions.py`), dictionaries, training, scoring |
| `scripts/` | building data and comparing finished runs |

## Add a language

1. Add it to `configs/languages.yaml` with its Glottocode, if GlossLM has it, and run `igt-dict-mt build-splits --languages <name>`.
2. `igt-dict-mt check-letters <name>` shows letters the NLLB tokenizer cannot write. Swap them with a `char_map`.
3. Copy a file in `configs/experiments/`, change the languages, and run it.

## Cite

See [CITATION.cff](CITATION.cff), or "Cite this repository" on GitHub. Please also cite the corpora and dictionaries you use.

## Licence

The code is under the [Apache License 2.0](LICENSE). The dictionaries keep their own licence, CC BY 4.0. NLLB-200's weights
are CC BY-NC 4.0, so models fine-tuned from them may not be used commercially.
