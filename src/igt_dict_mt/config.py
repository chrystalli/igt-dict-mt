"""Typed configuration loaded from YAML, with ``key=value`` command-line overrides.

Every value that affects a result lives in a config file; the fully resolved
config is written next to each run as ``config.yaml`` and is never edited.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .paths import resolve


@dataclass
class DataConfig:
    hf_dataset: str = "lecslab/glosslm-corpus-split"
    hf_revision: str | None = None
    hf_split: str = "train"
    out_dir: str = "data/splits"
    seed: int = 42
    ratios: list[float] = field(default_factory=lambda: [0.8, 0.1, 0.1])
    fuzzy_threshold: float | None = 0.9
    drop_ungrammatical: bool = True
    require_alignment: bool = True
    max_eval_group_frac: float = 0.05


@dataclass
class TrainConfig:
    # What to run
    language: str = "akan"
    condition: str = "c0_text"
    seed: int = 1
    run_id: str | None = None             # default: <language>_<condition>_s<seed>
    run_dir: str = "experiments/runs"
    splits_dir: str = "data/splits"
    subset: str = "all"                   # all | segmented (only examples with gold segmentation, for c1 comparisons)

    # Translation direction: to_english (source language -> English, references = translation) or
    # from_english (English -> source language, references = surface text; r* conditions only)
    direction: str = "to_english"
    # Swap target letters the tokenizer cannot write for ones it keeps, and back after decoding
    # (the language's char_map in configs/languages.yaml; from_english only; see igt_dict_mt.charmap)
    char_map: bool = False
    # c14_chosen : glob of choice files written by scripts/choose_gemma.py, one candidate per
    # word for every split (training sentences chosen with the other folds' candidates and examples)
    choices: str | None = None
    # c15_aligned / r15_aligned: word-alignment tables of this run's training split (scripts/align_eflomal.py collect)
    alignments: str | None = None
    step_links: str | None = None  # r16_aligned_two_step: scripts/align_eflomal.py train_links

    # Model and tokenisation
    model: str = "facebook/nllb-200-distilled-600M"
    src_lang: str = "eng_Latn"            # "auto" = language's NLLB code when it has one
    tgt_lang: str = "eng_Latn"            # "new" = add an untrained token "<language>_new" (embedding = mean of NLLB's language codes)
    igt_format: str = "slash"            # slash ("w / g / w / g") | bracket ("w [g] w [g]")
    max_source_length: int = 256
    max_target_length: int = 256

    # Optimisation
    num_train_epochs: int = 5
    learning_rate: float = 5e-5
    lr_scheduler_type: str = "cosine"     # use "constant_with_warmup" for curve-shape comparisons
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    train_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    precision: str = "fp16"               # fp16 | bf16 | fp32
    dataloader_num_workers: int = 0
    gpu_memory_fraction: float | None = None  # cap this process's CUDA memory (e.g. 0.7); OOM is raised instead of exhausting the card
    progress_bars: bool = False           # tqdm bars clutter logs of unattended grid runs

    # Embedding conditions (e*/er*; igt_dict_mt.features): the new layers' own AdamW group (no weight decay,
    # same schedule), the label table, and limits on feature words and label atoms
    feature_learning_rate: float = 1e-3
    feature_label_dim: int = 64
    feature_min_atom_count: int = 2       # label atoms seen fewer times in the training split share one unknown row
    feature_max_atoms: int = 8            # label atoms per word beyond this are dropped
    feature_max_pieces: int = 16          # subwords per feature word beyond this are dropped

    # Evaluation
    eval_batch_size: int = 16
    num_beams: int = 1
    max_new_tokens: int = 256
    eval_validation_every_epoch: bool = True
    # When set, validation is decoded only at these epochs (-1 = last; the last epoch is always
    # decoded). Decoding dominates run time, so tuning grids decode a few epochs only.
    validation_eval_epochs: list[int] | None = None
    eval_at_start: bool = True            # epoch-0 (zero-shot) point on the curve
    test_eval_epochs: list[int] = field(default_factory=lambda: [-1])  # -1 = last epoch

    # Outputs
    save_model: bool = False
    checkpoint_dir: str = "checkpoints"   # git-ignored

    # Debug / smoke tests
    max_train_samples: int | None = None
    max_eval_samples: int | None = None

    def resolved_run_id(self) -> str:
        return self.run_id or f"{self.language}_{self.condition}_s{self.seed}"

    def run_path(self) -> Path:
        return resolve(self.run_dir) / self.resolved_run_id()


def _coerce(value: str) -> Any:
    """Parse a command-line override string with YAML rules (ints, floats, lists, null)."""
    return yaml.safe_load(value)


def from_dict(cls, data: dict):
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    data = dict(data)
    for k, v in data.items():
        # YAML 1.1 reads "1e-3" (no decimal point) as a string; a float field takes it as the number it is
        if isinstance(v, str) and str(fields[k].type).startswith("float"):
            data[k] = float(v)
    return cls(**data)


def load_config(cls, paths: list[str | Path] | None = None, overrides: list[str] | None = None):
    """Merge YAML files left to right, then ``key=value`` overrides."""
    data: dict = {}
    for p in paths or []:
        with open(resolve(p), encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        data.update(loaded)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, value = item.split("=", 1)
        data[key.strip()] = _coerce(value.strip())
    return from_dict(cls, data)


def to_yaml(cfg) -> str:
    return yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False, allow_unicode=True)


def load_languages(path: str | Path = "configs/languages.yaml") -> dict[str, dict]:
    with open(resolve(path), encoding="utf-8") as fh:
        return yaml.safe_load(fh)["languages"]
