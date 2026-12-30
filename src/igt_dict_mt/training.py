"""Fine-tune NLLB on one (language, condition, seed) and log a learning curve.

What a run directory contains (``experiments/runs/<run_id>/``):

* ``config.yaml``    - fully resolved config (never edited after the run)
* ``manifest.yaml``  - status, git commit, data hashes, environment, headline
* ``metrics.csv``    - one row per evaluation: epoch, step, tokens seen, scores
* ``validation/`` and ``test/`` - line-aligned ``src.txt``, ``ref.txt``,
  ``ids.txt`` and ``hyp.epochNN.txt`` for every evaluated epoch; two-step
  conditions (``r8_two_step``) also write ``target.txt`` (the full training-style
  target) and ``out.epochNN.txt`` (the whole output; ``hyp`` holds its sentence part)

Validation and test are decoded by :func:`igt_dict_mt.evaluation.generate` from
a callback at the end of each epoch. Nothing is selected on the test set.
"""

from __future__ import annotations

import csv
from collections import Counter
import hashlib
import logging
import math
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

from .charmap import CharMap, check_absent, load_char_map, roundtrip_report, tokenizer_roundtrip
from .conditions import (
    DESCRIPTIONS,
    MIXED_STEMS,
    NEEDS_ALIGNED,
    NEEDS_CANDIDATES,
    NEEDS_CHOICES,
    NEEDS_DICTIONARY,
    NEEDS_LINKS,
    NEEDS_PUBLISHED,
    NEEDS_REVERSE_DICTIONARY,
    NEEDS_STEP_LINES,
    TWO_STEP,
    build_input,
    check_direction,
    minority_stem_items,
    supports,
    two_step_sentence,
    two_step_target,
)
from .config import TrainConfig, load_languages, to_yaml
from .data.examples import Example
from .features import EMBEDDING, uses_labels, uses_stems
from .io import read_jsonl, sha256_file, write_json, write_lines
from .manifest import environment, git_info, now, write_manifest
from .metrics import corpus_scores
from .paths import rel, resolve

log = logging.getLogger(__name__)

METRIC_FIELDS = [
    "run_id", "language", "condition", "seed", "split", "epoch", "step",
    "src_tokens_seen", "tgt_tokens_seen", "train_loss", "learning_rate",
    "bleu", "chrf", "chrfpp", "n", "wall_seconds",
]


def split_path(cfg: TrainConfig, split: str) -> Path:
    return resolve(cfg.splits_dir) / cfg.language / f"{split}.jsonl.gz"


def load_split(cfg: TrainConfig, split: str) -> list[Example]:
    examples = [Example.from_dict(d) for d in read_jsonl(split_path(cfg, split))]
    if cfg.subset == "segmented":
        examples = [e for e in examples if e.segmented is not None]
    elif cfg.subset != "all":
        raise ValueError(f"Unknown subset {cfg.subset!r}; use 'all' or 'segmented'")
    bad = [e.uid for e in examples if not supports(e, cfg.condition)]
    if bad:
        hint = " Use subset=segmented for c1_segmented." if cfg.condition == "c1_segmented" else ""
        raise ValueError(f"{len(bad)} {split} examples cannot be built as {cfg.condition} (e.g. {bad[:3]}).{hint}")
    return examples


def resolve_src_lang(cfg: TrainConfig) -> str:
    if cfg.src_lang != "auto":
        return cfg.src_lang
    spec = load_languages()[cfg.language]
    code = spec.get("nllb_code") or spec.get("fallback_src_lang")
    if not code:
        raise ValueError(f"src_lang=auto but {cfg.language} has no nllb_code or fallback_src_lang")
    return code


NEW_LANG_SUFFIX = "_new"


def resolve_tgt_lang(cfg: TrainConfig) -> tuple[str, bool]:
    """Target-language token and whether it is a new, added token.

    ``tgt_lang: new`` adds ``<language>_new`` so that a language NLLB does not know gets
    its own neutral token instead of borrowing another language's code.
    """
    if cfg.direction == "to_english":
        if cfg.tgt_lang != "eng_Latn":
            raise ValueError(f"direction to_english needs tgt_lang eng_Latn, got {cfg.tgt_lang!r}")
        return cfg.tgt_lang, False
    if resolve_src_lang(cfg) != "eng_Latn":
        raise ValueError("direction from_english needs src_lang eng_Latn")
    if cfg.tgt_lang == "new":
        return f"{cfg.language}{NEW_LANG_SUFFIX}", True
    if cfg.tgt_lang == "eng_Latn":
        raise ValueError("direction from_english needs a target-language tgt_lang ('new' or an NLLB code)")
    return cfg.tgt_lang, False


def init_new_lang_embedding(model, tokenizer, token: str) -> dict:
    """Give an added language token the mean embedding of NLLB's language codes.

    NLLB ties the encoder, decoder and output embeddings, so one row serves all three.
    The checkpoint's embedding matrix has spare rows beyond the tokenizer's vocabulary;
    the matrix is only resized if the new id does not fit.
    """
    import torch

    new_id = tokenizer.convert_tokens_to_ids(token)
    emb = model.get_input_embeddings()
    resized = False
    if new_id >= emb.weight.shape[0]:
        model.resize_token_embeddings(new_id + 1)
        emb, resized = model.get_input_embeddings(), True
    code_ids = sorted(set(tokenizer.lang_code_to_id.values()))
    with torch.no_grad():
        emb.weight[new_id] = emb.weight[code_ids].mean(dim=0)
    out = model.get_output_embeddings()
    tied = out is not None and out.weight.data_ptr() == emb.weight.data_ptr()
    if out is not None and not tied:
        with torch.no_grad():
            out.weight[new_id] = out.weight[code_ids].mean(dim=0)
    return {"token": token, "id": new_id, "init": f"mean of {len(code_ids)} NLLB language-code embeddings",
            "output_embeddings_tied": tied, "resized": resized}


def optimizer_steps(n_train: int, batch_size: int, accumulation: int, epochs: int) -> int:
    """Optimizer steps for exactly ``epochs`` passes over the data (rounded down).

    transformers 4.31 plans ``floor(batches / accumulation)`` steps per epoch
    but carries accumulation across epoch boundaries, so with 91 batches and
    accumulation 8 its default 20 x 11 = 220 steps cover only 19.3 epochs.
    Setting ``max_steps`` to ``floor(epochs * batches / accumulation)`` makes
    every run see ``epochs`` passes (to within one accumulation window).
    """
    batches = math.ceil(n_train / batch_size)
    return (epochs * batches) // accumulation


def resolve_test_epochs(cfg: TrainConfig) -> set[int]:
    return {cfg.num_train_epochs if e == -1 else e for e in cfg.test_eval_epochs}


def validation_due(cfg: TrainConfig, epoch: int) -> bool:
    """Whether validation is decoded after ``epoch`` (0 = before training).

    The last epoch is always decoded. ``validation_eval_epochs`` (when set) replaces
    ``eval_validation_every_epoch``; epoch 0 follows ``eval_at_start`` as before.
    """
    if epoch == cfg.num_train_epochs:
        return True
    if cfg.validation_eval_epochs is not None:
        wanted = {cfg.num_train_epochs if e == -1 else e for e in cfg.validation_eval_epochs}
        return epoch in wanted or epoch == 0
    return cfg.eval_validation_every_epoch


def resolve_char_map(cfg: TrainConfig) -> CharMap | None:
    """The language's letter map when the run asks for one (``char_map: true``).

    From English it maps the target language's output (and is swapped back before scoring); into
    English it maps the low-resource-language source text only, so its letters reach the model intact.
    """
    if not cfg.char_map:
        return None
    cmap = load_char_map(cfg.language)
    if cmap is None:
        raise ValueError(f"char_map: true, but {cfg.language} has no char_map in configs/languages.yaml")
    return cmap


def _example_texts(e: Example):
    yield from (e.surface, e.translation, e.translation_raw, e.glosses, e.segmented or "")
    yield from e.igt_words
    yield from e.igt_glosses
    yield from e.dict_targets or ()


def _map_target_text(e: Example, cmap: CharMap) -> Example:
    """A copy of ``e`` whose target-language fields that inputs can contain are in mapped letters.

    Those are ``r7``'s dictionary words and the segmentation and words that ``r4``'s minority-stem
    gloss line takes its stems from; English text and gloss labels are left alone.
    """
    return replace(
        e,
        dict_targets=None if e.dict_targets is None else [cmap.apply(t) for t in e.dict_targets],
        segmented=None if e.segmented is None else cmap.apply(e.segmented),
        igt_words=[cmap.apply(w) for w in e.igt_words],
    )


def _map_source_text(e: Example, cmap: CharMap) -> Example:
    """Into English: a copy of ``e`` whose low-resource-language text (sentence, segmentation, words) is in
    mapped letters; glosses and the English translation are left alone."""
    return replace(
        e,
        surface=cmap.apply(e.surface),
        segmented=None if e.segmented is None else cmap.apply(e.segmented),
        igt_words=[cmap.apply(w) for w in e.igt_words],
    )


MINORITY_STEM_CONDITIONS = frozenset({"r4_minority_gloss", "r8_two_step", "r13_interleaved_gloss",
                                      "r17_minority_gloss_only"})


def minority_stem_stats(examples: list[Example]) -> dict:
    """How complete the minority-stem gloss lines are: words whose morphemes did not line up are given as written."""
    words = as_written = sentences_complete = 0
    for e in examples:
        items, n = minority_stem_items(e)
        words += len(items)
        as_written += n
        sentences_complete += n == 0
    return {"sentences": len(examples), "sentences_complete": sentences_complete, "words": words,
            "words_as_written": as_written}


class _Data:
    """Inputs, references and ids for one split, plus its output folder.

    ``src`` and ``ref`` are in the language's own spelling: they are written to
    ``src.txt``/``ref.txt`` and scored against. ``model_src`` and ``model_ref`` are what
    the model reads and learns to write. They differ only under a char map, which
    changes low-resource-language text alone: from English the references and ``r7``'s dictionary
    words, into English the source sentence and its words.
    ``sha256`` is the hash of what the model reads.
    """

    def __init__(self, name: str, examples: list[Example], cfg: TrainConfig, out_dir: Path, write: bool = True,
                 cmap: CharMap | None = None):
        self.name = name
        self.ids = [e.uid for e in examples]
        self.src = [build_input(e, cfg.condition, cfg.igt_format) for e in examples]
        self.ref = [e.surface if cfg.direction == "from_english" else e.translation for e in examples]
        self.two_step = cfg.condition in TWO_STEP
        if self.two_step:
            bad = [e.uid for e in examples if "//" in e.surface]
            if bad:
                raise ValueError(f"{cfg.condition}: the separator '//' occurs in target sentences {bad[:5]}")
            self.target = [two_step_target(e, cfg.igt_format) for e in examples]
        else:
            self.target = self.ref
        if cmap is None:
            self.model_examples = examples
            self.model_src, self.model_ref = self.src, self.target
        elif cfg.direction == "from_english":
            self.model_examples = [_map_target_text(e, cmap) for e in examples]
            self.model_src = [build_input(e, cfg.condition, cfg.igt_format) for e in self.model_examples]
            self.model_ref = [cmap.apply(t) for t in self.target]
        else:   # into English: the low-resource-language source is mapped; the English target is not
            self.model_examples = [_map_source_text(e, cmap) for e in examples]
            self.model_src = [build_input(e, cfg.condition, cfg.igt_format) for e in self.model_examples]
            self.model_ref = self.target
        self.features = None   # embedding conditions: per source, its tokens' feature ids (set in run())
        self.dir = out_dir / name
        self.sha256 = hashlib.sha256("\n".join(self.model_src).encode("utf-8")).hexdigest()
        if write:
            write_lines(self.dir / "src.txt", self.src)
            write_lines(self.dir / "ref.txt", self.ref)
            write_lines(self.dir / "ids.txt", self.ids)
            if self.two_step:
                write_lines(self.dir / "target.txt", self.target)


# --- the steps of a run ------------------------------------------------------------------------------------------
def _initial_manifest(cfg: TrainConfig, splits: dict[str, list[Example]], run_id: str, src_lang: str,
                      tgt_lang: str) -> dict:
    """The manifest as written before training starts (status ``running``); later steps add to it."""
    manifest = {
        "id": run_id,
        "status": "running",
        "created": now(),
        "finished": None,
        "git": git_info(),
        "model": cfg.model,
        "language": cfg.language,
        "condition": cfg.condition,
        "condition_description": DESCRIPTIONS[cfg.condition],
        "seed": cfg.seed,
        "subset": cfg.subset,
        "direction": cfg.direction,
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "igt_format": cfg.igt_format,
        "gloss_source": "corpus column 'glosses' (gold, human-annotated)",
        "data": {
            s: {"path": rel(split_path(cfg, s)), "sha256": sha256_file(split_path(cfg, s)), "n_used": len(v)}
            for s, v in splits.items()
        },
        "hyperparams": {k: v for k, v in asdict(cfg).items() if k not in ("language", "condition", "seed", "run_id")},
        "environment": environment(),
        "headline": None,
        "known_issues": "",
    }
    return manifest


def _attach_inputs(cfg: TrainConfig, splits: dict[str, list[Example]], manifest: dict) -> None:
    """Prepare what the condition's inputs need and record where the glosses came from.

    Dictionary conditions get their per-example lookups here (``c7``/``r7``: a training-gloss dictionary with the
    leak-free fold scheme; ``c10``/``c11``/``r10``/``r11``: a published dictionary; ``c12``/``r12``: ranked candidate
    lists from both, :mod:`igt_dict_mt.candidates`); minority-stem conditions get
    statistics of their lines, and ``r13`` the positions of its items (:mod:`igt_dict_mt.interleave`). ``gloss_source`` says, in words, what each input is built from, and ``gloss_sources``
    counts rows by who made their analysis, so a run on silver rows can never pass for a gold one.
    """
    if cfg.condition in NEEDS_DICTIONARY:
        from .lexicon import attach_dictionary_glosses

        manifest["gloss_source"] = ("dictionary built from training-split glosses only (igt_dict_mt.lexicon); "
                                    "training inputs looked up in dictionaries of the other 10 folds")
        manifest["dictionary"] = attach_dictionary_glosses(splits, folds=10)
        if cfg.condition in MIXED_STEMS:
            manifest["gloss_source"] = (
                "mixed: gold lexical glosses (corpus column 'glosses') for word forms "
                + ("seen" if cfg.condition == "c8_gold_seen" else "not seen")
                + " by the training-gloss dictionary, dictionary stems for the others; seen = exact normalised "
                "form in the dictionary the lookup used (other 10 folds for training inputs)")
    if cfg.condition in NEEDS_PUBLISHED:
        from .published import PublishedDictionary, attach_published_glosses, attach_published_targets

        kind, combine = NEEDS_PUBLISHED[cfg.condition]
        dict_dir = load_languages()[cfg.language].get("dictionary")
        if not dict_dir:
            raise ValueError(f"{cfg.condition}: {cfg.language} has no dictionary in configs/languages.yaml")
        pub = PublishedDictionary.from_cldf(resolve(dict_dir), rules=cfg.language)
        attach = attach_published_glosses if kind == "glosses" else attach_published_targets
        manifest["gloss_source"] = (f"published dictionary {dict_dir} (igt_dict_mt.published)"
                                    + (", combined with a training-gloss dictionary; training inputs use the "
                                       "other 10 folds" if combine else ", alone"))
        manifest["dictionary"] = {"path": dict_dir,
                                  "sha256": {f: sha256_file(resolve(dict_dir) / f) for f in ("entries.csv", "senses.csv")},
                                  **attach(splits, pub, combine, folds=10)}
    if cfg.condition in NEEDS_CANDIDATES:
        from .candidates import PublishedCandidates, attach_candidates

        dict_dir = load_languages()[cfg.language].get("dictionary")
        pub = PublishedCandidates.from_cldf(resolve(dict_dir), rules=cfg.language) if dict_dir else None
        manifest["gloss_source"] = ("ranked candidate lists (igt_dict_mt.candidates): training-split glosses"
                                    + (f" and published dictionary {dict_dir}" if dict_dir else "")
                                    + "; training inputs use the other 10 folds")
        manifest["dictionary"] = {"path": dict_dir,
                                  "sha256": ({f: sha256_file(resolve(dict_dir) / f) for f in ("entries.csv", "senses.csv")}
                                             if dict_dir else None),
                                  **attach_candidates(splits, pub, NEEDS_CANDIDATES[cfg.condition], folds=10)}
    if cfg.condition in NEEDS_ALIGNED:
        from .candidates import attach_aligned, load_alignments

        if not cfg.alignments:
            raise ValueError(f"{cfg.condition} needs ``alignments`` (scripts/align_eflomal.py collect)")
        manifest["gloss_source"] = (f"eflomal word alignments of the training sentence pairs {cfg.alignments}, no "
                                    "glosses; training inputs use the run that left their fold out")
        manifest["dictionary"] = {"path": cfg.alignments, "sha256": sha256_file(resolve(cfg.alignments)),
                                  **attach_aligned(splits, load_alignments(resolve(cfg.alignments)),
                                                   NEEDS_ALIGNED[cfg.condition], folds=10)}
    if cfg.condition in NEEDS_STEP_LINES:
        from .candidates import attach_step_lines, load_alignments

        if not cfg.step_links:
            raise ValueError(f"{cfg.condition} needs ``step_links`` (scripts/align_eflomal.py train_links)")
        manifest["gloss_source"] = (f"no glosses: training target line from eflomal links of each training pair "
                                    f"{cfg.step_links}; never an input")
        manifest["dictionary"] = {"path": cfg.step_links, "sha256": sha256_file(resolve(cfg.step_links)),
                                  **attach_step_lines(splits, load_alignments(resolve(cfg.step_links)))}
    if cfg.condition in NEEDS_CHOICES:
        import glob

        from .candidates import PublishedCandidates
        from .choose import attach_choices

        dict_dir = load_languages()[cfg.language].get("dictionary")
        pub = PublishedCandidates.from_cldf(resolve(dict_dir), rules=cfg.language) if dict_dir else None
        paths = sorted(glob.glob(str(resolve(cfg.choices)))) if cfg.choices else []
        if not paths:
            raise ValueError(f"{cfg.condition}: no choice files match choices={cfg.choices!r}")
        manifest["gloss_source"] = ("one candidate per word chosen in context by a language model "
                                    "(scripts/choose_gemma.py; igt_dict_mt.choose) from c12's candidate lists; training inputs chosen with "
                                    "the other 10 folds' candidates and examples")
        manifest["dictionary"] = {"path": dict_dir, "choices_sha256": {Path(x).name: sha256_file(x) for x in paths},
                                  **attach_choices(splits, pub, paths, NEEDS_CHOICES[cfg.condition], folds=10)}
    if cfg.condition in NEEDS_REVERSE_DICTIONARY:
        from .lexicon import attach_reverse_dictionary

        manifest["gloss_source"] = ("reverse dictionary (English stem -> target word) built from training-split "
                                    "glosses only (igt_dict_mt.lexicon); training inputs looked up in dictionaries "
                                    "of the other 10 folds")
        manifest["dictionary"] = attach_reverse_dictionary(splits, folds=10)
    elif cfg.direction == "from_english" and cfg.condition == "r0_english":
        manifest["gloss_source"] = "none (English only)"
    elif cfg.condition == "e0_words":
        manifest["gloss_source"] = "none (the IGT words as text, no glosses; control for the embedding conditions)"
    elif cfg.condition in ("r3_english_gloss", "r3_shuffled_gloss"):
        manifest["gloss_source"] += "; the target sentence's gold gloss line given with the English at test time (oracle ceiling)"
    elif cfg.condition in MINORITY_STEM_CONDITIONS:
        manifest["gloss_source"] = (
            "corpus columns 'glosses' and segmented transcription (gold): each lexical gloss component replaced "
            "by its own morpheme, labels in standard spelling (igt_dict_mt.glosses.minority_stem_gloss); "
            + ("used as the training target before the sentence, never as input" if cfg.condition in TWO_STEP
               else "given with the English at test time too (oracle ceiling)"))
        manifest["minority_stem_lines"] = {s: minority_stem_stats(v) for s, v in splits.items()}
    if cfg.condition in NEEDS_LINKS:
        from .interleave import attach_interleaved, links_path

        path = links_path(cfg.language)
        manifest["gloss_source"] += ("; each item placed after the English word it matches by stem or is aligned to "
                                     f"({path}: eflomal over all sentences), the rest after ' // ' (igt_dict_mt.interleave)")
        manifest["interleave"] = {"links": path, "sha256": sha256_file(resolve(path)),
                                  **attach_interleaved(splits, path)}
    if _embedding_active(cfg):
        manifest["gloss_source"] += ("; each word's feature added to its subword embeddings in the encoder, not written "
                                     "as text (igt_dict_mt.features)")
    sources = {s: dict(sorted(Counter(e.gloss_source for e in v).items())) for s, v in splits.items()}
    manifest["gloss_sources"] = sources
    if any(k != "gold" for c in sources.values() for k in c):
        manifest["gloss_source"] = (f"{manifest['gloss_source']} -- NOT all gold: rows' analyses by source "
                                    f"(igt_dict_mt.glossing): {sources}")


def _load_tokenizer(cfg: TrainConfig, src_lang: str, tgt_lang: str, new_lang_token: bool):
    """NLLB's tokenizer; a language NLLB does not know gets its own added token (``tgt_lang: new``)."""
    from transformers import AutoTokenizer

    if new_lang_token:
        return AutoTokenizer.from_pretrained(cfg.model, src_lang=src_lang, tgt_lang=tgt_lang,
                                             additional_special_tokens=[tgt_lang])
    return AutoTokenizer.from_pretrained(cfg.model, src_lang=src_lang, tgt_lang=tgt_lang)


def _record_char_map(cfg: TrainConfig, cmap: CharMap, splits: dict[str, list[Example]], data: dict, tokenizer,
                     tgt_lang: str, manifest: dict, run_id: str) -> None:
    """Check the letter map against the data and the real tokenizer, and record what it changes."""
    # Swapping back is exact only if no replacement letter occurs in the data, and the map
    # must leave no letter lost through the real tokenizer (apart from listed known losses).
    check_absent(cmap, (t for v in splits.values() for e in v for t in _example_texts(e)))
    tokenizer.tgt_lang = tgt_lang
    encode_decode = tokenizer_roundtrip(tokenizer)
    if cfg.direction == "from_english":
        applies = ("target-language text only: training targets, r7 dictionary words and decoded "
                   "outputs (swapped back before hyp files are written and scored)")
        checked = {s: d.ref for s, d in data.items()}
    else:
        applies = ("low-resource-language source text only (sentence, segmentation, words); glosses, "
                   "the English target and the outputs are not mapped")
        checked = {s: [e.surface for e in splits[s]] for s in data}
    manifest["char_map"] = {
        **cmap.to_dict(),
        "applies_to": applies,
        "files": "src.txt, ref.txt and hyp.epochNN.txt are in the language's own spelling; "
                 "input_sha256 is of what the model read",
        "roundtrip_of": "references" if cfg.direction == "from_english" else "source sentences",
        "roundtrip": {s: roundtrip_report(cmap, t, encode_decode) for s, t in checked.items()},
    }
    for s, r in manifest["char_map"]["roundtrip"].items():
        log.info("[%s] char_map %s: best possible chrF++ %.1f without the map, %.1f with it",
                 run_id, s, r["without_map"]["best_chrfpp"], r["with_map"]["best_chrfpp"])


def _training_arguments(cfg: TrainConfig, run_id: str, steps: int):
    """Hugging Face trainer arguments: the recipe of every run (optimiser, schedule, batch, precision)."""
    from transformers import Seq2SeqTrainingArguments

    return Seq2SeqTrainingArguments(
        output_dir=str(resolve(cfg.checkpoint_dir) / "_trainer" / run_id),
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        per_device_train_batch_size=cfg.train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=max(steps, 1),  # see optimizer_steps(): exact epochs even when batches % accumulation != 0
        fp16=cfg.precision == "fp16",
        bf16=cfg.precision == "bf16",
        optim="adamw_torch",
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=10,
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
        dataloader_num_workers=cfg.dataloader_num_workers,
        remove_unused_columns=False,
        disable_tqdm=not cfg.progress_bars,
    )


def _embedding_active(cfg: TrainConfig) -> bool:
    """Whether the run adds features through embeddings (``e0_words`` is an embedding condition without any)."""
    return cfg.condition in EMBEDDING and (uses_stems(cfg.condition) or uses_labels(cfg.condition))


def check_save_model(cfg: TrainConfig) -> None:
    """Refuse ``save_model`` where the saved model could not be used: the feature layers and their lookup table are not
    part of a Hugging Face checkpoint, so it would load without them and ignore the features it was trained on."""
    if cfg.save_model and _embedding_active(cfg):
        raise ValueError(f"save_model is not supported for {cfg.condition}: its feature embeddings (igt_dict_mt.features) "
                         "cannot be restored from a saved checkpoint")


def _feature_trainer(wrapper, feature_learning_rate: float):
    """A Seq2SeqTrainer that hands each batch's features to the encoder wrapper and gives the new layers their own
    AdamW group (rate ``feature_learning_rate``, no weight decay, the same schedule); every other parameter is grouped
    exactly as the Trainer groups it."""
    from transformers import Seq2SeqTrainer, Trainer
    from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
    from transformers.trainer_pt_utils import get_parameter_names

    class FeatureTrainer(Seq2SeqTrainer):
        def compute_loss(self, model, inputs, return_outputs=False):
            inputs = dict(inputs)
            feat_ids, atom_ids = inputs.pop("feat_ids"), inputs.pop("atom_ids")
            with wrapper.using(feat_ids, atom_ids):
                return super().compute_loss(model, inputs, return_outputs=return_outputs)

        def create_optimizer(self):
            if self.optimizer is None:
                new = {id(p) for p in wrapper.feature_parameters()}
                decay = {n for n in get_parameter_names(self.model, ALL_LAYERNORM_LAYERS) if "bias" not in n}
                params = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
                groups = [
                    {"params": [p for n, p in params if id(p) not in new and n in decay],
                     "weight_decay": self.args.weight_decay},
                    {"params": [p for n, p in params if id(p) not in new and n not in decay], "weight_decay": 0.0},
                    {"params": [p for n, p in params if id(p) in new], "weight_decay": 0.0,
                     "lr": feature_learning_rate},
                ]
                if len(groups[2]["params"]) != len(new):
                    raise RuntimeError("not every feature parameter reached the optimizer")
                cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
                self.optimizer = cls(groups, **kwargs)
            return self.optimizer

    return FeatureTrainer


def _gpu_peak_memory(cfg: TrainConfig) -> dict:
    """Peak GPU memory of the run, against its cap (``gpu_memory_fraction``)."""
    import torch

    return {
        "allocated": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "cap": round(cfg.gpu_memory_fraction * torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        if cfg.gpu_memory_fraction else None,
    }


def run(cfg: TrainConfig) -> Path:
    """Train and evaluate one run; returns the run directory.

    Steps: resolve the languages and letter map; load the splits; write the manifest (status ``running``);
    attach dictionaries or line statistics (:func:`_attach_inputs`); build every split's inputs and references
    (:class:`_Data`); load the tokenizer and check the letter map; tokenize; fine-tune with an evaluation callback
    after each epoch (validation and test decoded at the epochs the config names, test never used to choose);
    finally write ``final_metrics.json`` and the finished manifest (status ``complete`` or ``failed`` with the error).
    """
    import torch
    import transformers
    from datasets import Dataset
    from transformers import AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Seq2SeqTrainer, TrainerCallback

    from .evaluation import generate

    check_direction(cfg.condition, cfg.direction)
    check_save_model(cfg)
    tgt_lang, new_lang_token = resolve_tgt_lang(cfg)
    cmap = resolve_char_map(cfg)
    run_id = cfg.resolved_run_id()
    run_dir = cfg.run_path()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(to_yaml(cfg), encoding="utf-8")
    transformers.set_seed(cfg.seed)
    if torch.cuda.is_available():
        if cfg.gpu_memory_fraction:
            torch.cuda.set_per_process_memory_fraction(cfg.gpu_memory_fraction, 0)
        torch.cuda.reset_peak_memory_stats()

    splits = {s: load_split(cfg, s) for s in ("train", "validation", "test")}
    if cfg.max_train_samples:
        splits["train"] = splits["train"][: cfg.max_train_samples]
    if cfg.max_eval_samples:
        splits["validation"] = splits["validation"][: cfg.max_eval_samples]
        splits["test"] = splits["test"][: cfg.max_eval_samples]
    src_lang = resolve_src_lang(cfg)
    manifest = _initial_manifest(cfg, splits, run_id, src_lang, tgt_lang)
    write_manifest(run_dir, manifest)

    try:
        _attach_inputs(cfg, splits, manifest)
        # Training inputs are not written out (rebuildable from split + condition); their hash is recorded.
        data = {s: _Data(s, v, cfg, run_dir, write=(s != "train"), cmap=cmap) for s, v in splits.items()}
        manifest["input_sha256"] = {s: d.sha256 for s, d in data.items()}
        tokenizer = _load_tokenizer(cfg, src_lang, tgt_lang, new_lang_token)
        if cmap is not None:
            _record_char_map(cfg, cmap, splits, data, tokenizer, tgt_lang, manifest, run_id)
            write_manifest(run_dir, manifest)
        vocab = None
        if _embedding_active(cfg):
            from .features import FeatureVocab

            # built from what the model reads (letter-mapped target words into Japhug); atoms from training only
            vocab = FeatureVocab.build(cfg.condition, {s: d.model_examples for s, d in data.items()},
                                       min_atom_count=cfg.feature_min_atom_count, max_atoms=cfg.feature_max_atoms)
            manifest["features"] = {"coverage": {s: vocab.coverage(d.model_examples) for s, d in data.items()}}

        def token_features(d: _Data, enc) -> list[tuple[list[int], list[list[int]]]]:
            return [vocab.token_features(e, enc.word_ids(i)) for i, e in enumerate(d.model_examples)]

        def tokenize(d: _Data) -> Dataset:
            tokenizer.src_lang = src_lang
            full = tokenizer(d.model_src, truncation=False)["input_ids"]
            n_trunc = sum(len(x) > cfg.max_source_length for x in full)
            enc = tokenizer(d.model_src, max_length=cfg.max_source_length, truncation=True)
            tokenizer.tgt_lang = tgt_lang
            full_labels = tokenizer(text_target=d.model_ref, truncation=False)["input_ids"]
            labels = tokenizer(text_target=d.model_ref, max_length=cfg.max_target_length, truncation=True)["input_ids"]
            manifest.setdefault("truncated_sources", {})[d.name] = n_trunc
            manifest.setdefault("truncated_targets", {})[d.name] = sum(len(x) > cfg.max_target_length for x in full_labels)
            cols = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}
            if vocab is not None:
                feats = token_features(d, enc)
                cols["feat_ids"] = [f for f, _ in feats]
                cols["atom_ids"] = [a for _, a in feats]
            return Dataset.from_dict(cols)

        train_ds = tokenize(data["train"])
        for split in ("validation", "test"):
            lengths = [len(x) for x in tokenizer(data[split].model_src, truncation=False)["input_ids"]]
            manifest["truncated_sources"][split] = sum(n > cfg.max_source_length for n in lengths)
            if vocab is not None:
                tokenizer.src_lang = src_lang
                enc = tokenizer(data[split].model_src, max_length=cfg.max_source_length, truncation=True)
                data[split].features = token_features(data[split], enc)
        src_tokens_per_epoch = sum(len(x) for x in train_ds["input_ids"])
        tgt_tokens_per_epoch = sum(len(x) for x in train_ds["labels"])
        manifest["tokens_per_epoch"] = {"src": src_tokens_per_epoch, "tgt": tgt_tokens_per_epoch}
        steps = optimizer_steps(len(train_ds), cfg.train_batch_size, cfg.gradient_accumulation_steps, cfg.num_train_epochs)
        manifest["optimizer_steps"] = steps
        manifest["data_epochs_seen"] = round(
            steps * cfg.gradient_accumulation_steps / math.ceil(len(train_ds) / cfg.train_batch_size), 4
        ) if steps else 0

        model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model)
        if new_lang_token:
            manifest["new_lang_token"] = init_new_lang_embedding(model, tokenizer, tgt_lang)
        wrapper = None
        if vocab is not None:
            from .features import install

            wrapper, record = install(model, vocab, tokenizer, label_dim=cfg.feature_label_dim,
                                      max_pieces=cfg.feature_max_pieces, seed=cfg.seed)
            manifest["features"].update(record, feature_learning_rate=cfg.feature_learning_rate)
            write_manifest(run_dir, manifest)
        args = _training_arguments(cfg, run_id, steps)

        metrics_path = run_dir / "metrics.csv"
        with open(metrics_path, "w", encoding="utf-8", newline="") as fh:
            csv.DictWriter(fh, fieldnames=METRIC_FIELDS).writeheader()
        test_epochs = resolve_test_epochs(cfg)
        started = time.time()
        final: dict[str, dict] = {}

        def evaluate(model, epoch: int, step: int, log_history: list[dict]) -> None:
            todo = []
            if validation_due(cfg, epoch):
                todo.append("validation")
            if epoch in test_epochs:
                todo.append("test")
            losses = [h["loss"] for h in log_history if "loss" in h]
            lrs = [h["learning_rate"] for h in log_history if "learning_rate" in h]
            for split in todo:
                d = data[split]
                hyps = generate(
                    model, tokenizer, d.model_src,
                    src_lang=src_lang, tgt_lang=tgt_lang,
                    batch_size=cfg.eval_batch_size, num_beams=cfg.num_beams,
                    max_new_tokens=cfg.max_new_tokens, max_source_length=cfg.max_source_length,
                    precision=cfg.precision, features=d.features,
                )
                if cmap is not None and cfg.direction == "from_english":
                    hyps = [cmap.reverse(h) for h in hyps]
                if d.two_step:
                    write_lines(d.dir / f"out.epoch{epoch:02d}.txt", hyps)
                    parts = [two_step_sentence(h) for h in hyps]
                    hyps = [p for p, _ in parts]
                    missing = sum(not found for _, found in parts)
                    manifest.setdefault("two_step", {})[split] = {
                        "epoch": epoch, "outputs_without_separator": missing,
                        "note": "outputs without ' // ' are scored as they are"}
                    log.info("[%s] epoch %d %s: %d outputs without the separator", run_id, epoch, split, missing)
                write_lines(d.dir / f"hyp.epoch{epoch:02d}.txt", hyps)
                scores = corpus_scores(hyps, d.ref)
                row = {
                    "run_id": run_id, "language": cfg.language, "condition": cfg.condition, "seed": cfg.seed,
                    "split": split, "epoch": epoch, "step": step,
                    "src_tokens_seen": epoch * src_tokens_per_epoch,
                    "tgt_tokens_seen": epoch * tgt_tokens_per_epoch,
                    "train_loss": round(losses[-1], 5) if losses else "",
                    "learning_rate": lrs[-1] if lrs else "",
                    "bleu": round(scores["bleu"], 3), "chrf": round(scores["chrf"], 3),
                    "chrfpp": round(scores["chrfpp"], 3), "n": scores["n"],
                    "wall_seconds": round(time.time() - started, 1),
                }
                with open(metrics_path, "a", encoding="utf-8", newline="") as fh:
                    csv.DictWriter(fh, fieldnames=METRIC_FIELDS).writerow(row)
                final[split] = {**scores, "epoch": epoch}
                log.info("[%s] epoch %d %s BLEU %.2f chrF++ %.2f", run_id, epoch, split, scores["bleu"], scores["chrfpp"])

        class EpochEval(TrainerCallback):
            """Evaluate after each epoch, numbering epochs by counting them.

            ``state.epoch`` is fractional at the last epoch when training ends
            a few micro-batches before the epoch does, so it is not used as
            the label (rounding it mislabelled the final epoch as N-1).
            """

            def __init__(self):
                self.epochs_done = 0

            def on_train_begin(self, args, state, control, **kwargs):
                if cfg.eval_at_start:
                    evaluate(kwargs["model"], 0, 0, state.log_history)

            def on_epoch_end(self, args, state, control, **kwargs):
                self.epochs_done += 1
                evaluate(kwargs["model"], self.epochs_done, state.global_step, state.log_history)

        collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)
        trainer_cls = Seq2SeqTrainer
        if wrapper is not None:
            from .features import FeatureCollator

            if tokenizer.padding_side != "right":
                raise ValueError("embedding conditions assume right padding")
            collator = FeatureCollator(collator, cfg.feature_max_atoms)
            trainer_cls = _feature_trainer(wrapper, cfg.feature_learning_rate)
        trainer = trainer_cls(
            model=model,
            args=args,
            train_dataset=train_ds,
            data_collator=collator,
            callbacks=[EpochEval()],
        )
        if cfg.num_train_epochs > 0:
            trainer.train()
        else:
            evaluate(trainer.model, 0, 0, [])

        if cfg.save_model:
            out = resolve(cfg.checkpoint_dir) / run_id
            trainer.save_model(str(out))
            tokenizer.save_pretrained(str(out))
            manifest["saved_model"] = rel(out)

        if wrapper is not None:
            from .features import projection_norms

            manifest["features"]["trained_norms"] = projection_norms(wrapper)
        write_json(run_dir / "final_metrics.json", final)
        manifest["status"] = "complete"
        if "test" in final:
            t = final["test"]
            manifest["headline"] = f"test BLEU {t['bleu']:.2f} / chrF++ {t['chrfpp']:.2f} at epoch {t['epoch']}"
        del trainer, model
        torch.cuda.empty_cache()
    except BaseException as err:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(err).__name__}: {err}"
        manifest["traceback"] = traceback.format_exc(limit=8)
        raise
    finally:
        manifest["finished"] = now()
        if torch.cuda.is_available():
            manifest["gpu_peak_memory_gb"] = _gpu_peak_memory(cfg)
        write_manifest(run_dir, manifest)
    return run_dir
