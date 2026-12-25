"""Build leak-free split files for each configured language.

Output per language, under ``data/splits/<language>/``:

* ``train.jsonl.gz``, ``validation.jsonl.gz``, ``test.jsonl.gz`` - one
  :class:`Example` per line.
* ``split_report.json`` - provenance, what was dropped or merged, group
  statistics and the cross-split overlap audit (must be zero for exact keys).
"""

from __future__ import annotations

import datetime as _dt
import logging
from collections import Counter
from pathlib import Path

from ..config import DataConfig
from ..io import sha256_file, write_json, write_jsonl
from ..paths import rel
from ..text import SURFACE_RULES
from .examples import Example, build_examples
from .splits import (
    SPLITS,
    UnionFind,
    assign_splits,
    audit_overlap,
    cross_split_pairs,
    group_examples,
    overlap_is_clean,
)

log = logging.getLogger(__name__)


def load_glosslm_rows(cfg: DataConfig) -> list[dict]:
    """Load the GlossLM corpus split named in the config as a list of dicts."""
    from datasets import load_dataset  # heavy import kept local

    kwargs = {"split": cfg.hf_split}
    if cfg.hf_revision:
        kwargs["revision"] = cfg.hf_revision
    ds = load_dataset(cfg.hf_dataset, **kwargs)
    return ds.to_list()


def select_language(rows: list[dict], glottocodes: list[str], id_prefixes: list[str] | None = None) -> list[dict]:
    """Select rows by Glottocode, never by substring of the language name.

    A test such as ``'akan' in language.lower()``, which also
    matched Kita Maninkakan, Paakantyi, Eastern Maninkakan and Peranakan
    Indonesian (and a substring match on 'hausa' would match Hausa States Fulfulde).

    ``id_prefixes`` (``glosslm_id_prefixes`` in configs/languages.yaml) also selects rows by the start of their GlossLM
    id, whatever their Glottocode: IMTVault ids begin with the LangSci book (``langsci372-…``), and some books' rows
    carry no Glottocode or a wrong one (Ulwa: most have none, some are labelled Tok Pisin, English or Apma).
    """
    wanted = set(glottocodes)
    prefixes = tuple(id_prefixes or ())
    return [r for r in rows if r.get("glottocode") in wanted
            or (prefixes and str(r.get("id") or "").startswith(prefixes))]


def build_language(rows: list[dict], language: str, glottocodes: list[str], cfg: DataConfig, out_root: Path,
                   reference_cleaning: str = "standard", surface_cleaning: list[str] | None = None,
                   id_prefixes: list[str] | None = None) -> dict:
    lang_rows = select_language(rows, glottocodes, id_prefixes)
    if reference_cleaning not in ("standard", "strict", "strict_codes"):
        raise ValueError(f"{language}: unknown reference_cleaning {reference_cleaning!r}")
    surface_cleaning = list(surface_cleaning or [])
    bad = [r for r in surface_cleaning if r not in SURFACE_RULES]
    if bad:
        raise ValueError(f"{language}: unknown surface_cleaning {bad}; expected some of {SURFACE_RULES}")
    examples, stats = build_examples(lang_rows, language, drop_ungrammatical=cfg.drop_ungrammatical,
                                     strict_references=reference_cleaning in ("strict", "strict_codes"),
                                     reference_codes=reference_cleaning == "strict_codes",
                                     surface_rules=tuple(surface_cleaning))
    if cfg.require_alignment:
        before = len(examples)
        examples = [e for e in examples if e.aligned]
        stats["dropped_not_aligned"] = before - len(examples)

    groups, links = group_examples(examples, fuzzy_threshold=cfg.fuzzy_threshold)
    threshold = cfg.fuzzy_threshold or 1.0
    # Assign, then look for related pairs that still straddle splits (the
    # grouping search and the audit see different token frequencies, so a rare
    # pair can slip through). Merge their groups and reassign until clean.
    for attempt in range(10):
        splits = assign_splits(
            groups,
            seed=cfg.seed,
            ratios=tuple(cfg.ratios),
            max_eval_group_frac=cfg.max_eval_group_frac,
        )
        leaks = cross_split_pairs(examples, splits, threshold)
        if not leaks:
            break
        links["post_assignment_merges"] += len(leaks)
        uf = UnionFind(max(groups) + 1)
        for i, j in leaks:
            uf.union(groups[i], groups[j])
        groups = [uf.find(g) for g in groups]
    else:
        raise RuntimeError(f"{language}: related examples still straddle splits after 10 reassignments")
    for ex, g, s in zip(examples, groups, splits):
        ex.group = g
        ex.split = s

    by_split: dict[str, list[Example]] = {s: [] for s in SPLITS}
    for ex in examples:
        by_split[ex.split].append(ex)
    for s in SPLITS:
        by_split[s].sort(key=lambda e: e.uid)

    audits = {
        "test_vs_train": audit_overlap(by_split["train"], by_split["test"], fuzzy_threshold=cfg.fuzzy_threshold or 0.9),
        "validation_vs_train": audit_overlap(by_split["train"], by_split["validation"], fuzzy_threshold=cfg.fuzzy_threshold or 0.9),
        "test_vs_validation": audit_overlap(by_split["validation"], by_split["test"], fuzzy_threshold=cfg.fuzzy_threshold or 0.9),
    }
    clean = all(overlap_is_clean(a) for a in audits.values())
    if not clean:
        raise RuntimeError(f"{language}: exact-key overlap across splits after grouping: {audits}")

    out_dir = out_root / language
    files = {}
    for s in SPLITS:
        path = out_dir / f"{s}.jsonl.gz"
        write_jsonl(path, (e.to_dict() for e in by_split[s]))
        files[s] = {"path": rel(path), "n": len(by_split[s]), "sha256": sha256_file(path)}

    group_sizes = Counter(groups)
    report = {
        "language": language,
        "glottocodes": glottocodes,
        "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "hf_dataset": cfg.hf_dataset,
            "hf_revision": cfg.hf_revision,
            "hf_split": cfg.hf_split,
            "gloss_source": "corpus column 'glosses' (gold, human-annotated)",
        },
        "settings": {
            "seed": cfg.seed,
            "ratios": list(cfg.ratios),
            "fuzzy_threshold": cfg.fuzzy_threshold,
            "drop_ungrammatical": cfg.drop_ungrammatical,
            "require_alignment": cfg.require_alignment,
            "max_eval_group_frac": cfg.max_eval_group_frac,
            **({"reference_cleaning": reference_cleaning} if reference_cleaning != "standard" else {}),
            **({"surface_cleaning": surface_cleaning} if surface_cleaning else {}),
            **({"glosslm_id_prefixes": list(id_prefixes)} if id_prefixes else {}),
        },
        "counts": dict(sorted(stats.items())),
        "languages_selected": dict(Counter(r.get("language") for r in lang_rows)),
        "groups": {
            "n_groups": len(group_sizes),
            "n_multi_example_groups": sum(1 for v in group_sizes.values() if v > 1),
            "largest_group": max(group_sizes.values()) if group_sizes else 0,
            "links": dict(sorted(links.items())),
        },
        "splits": files,
        "with_segmentation": {s: sum(e.segmented is not None for e in by_split[s]) for s in SPLITS},
        "overlap_audit": audits,
        "overlap_clean": clean,
    }
    write_json(out_dir / "split_report.json", report)
    log.info("%s: %s", language, {s: len(v) for s, v in by_split.items()})
    return report


def build_all(cfg: DataConfig, out_root: Path, languages: dict[str, dict], only: list[str] | None = None) -> dict:
    rows = load_glosslm_rows(cfg)
    reports = {}
    for name, spec in languages.items():
        if only and name not in only:
            continue
        if spec.get("corpus", "glosslm") != "glosslm":
            continue
        reports[name] = build_language(rows, name, spec["glottocodes"], cfg, out_root,
                                       spec.get("reference_cleaning", "standard"), spec.get("surface_cleaning"),
                                       spec.get("glosslm_id_prefixes"))
    return reports
