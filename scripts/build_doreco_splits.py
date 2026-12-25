"""Build leak-free Teop splits from the DoReCo CLDF release, holding out whole texts.

Reads DoReCo CLDF v2.0 ``examples.csv`` (zenodo 19366409; Mosel, *Teop DoReCo dataset*, 2024, annotation CC BY)
and writes ``data/splits/<language>/{train,validation,test}.jsonl.gz`` and ``split_report.json`` in the Example
schema, so every later step (dictionary inputs, examples, grids) reads them as any language's splits.

    python scripts/build_doreco_splits.py <doreco cldf dir> [--language teop --glottocode teop1238]

* One Example per DoReCo utterance with an English translation: ``surface`` the cleaned transcription,
  ``translation`` cleaned as the language's ``reference_cleaning``; no glosses are used (``aligned: false``),
  ``igt_words`` are the surface words, so word-by-word dictionary inputs (c10, r10) can be built.
* Splits by whole texts (``File_ID``), fixed beforehand: the texts shuffled with ``--seed`` (42); texts go to test
  until it holds at least 10% of the utterances, then to validation likewise, skipping any text that would take
  that split past 20%; the rest train.
* Duplicate groups (``group_examples``, exact keys and fuzzy 0.9, as every language's splits): a training utterance
  in the same group as a validation or test utterance is dropped from training (counted in the report); the
  overlap audit must then be clean.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from igt_dict_mt.config import load_languages  # noqa: E402
from igt_dict_mt.data.examples import Example  # noqa: E402
from igt_dict_mt.data.splits import SPLITS, audit_overlap, group_examples, overlap_is_clean  # noqa: E402
from igt_dict_mt.io import sha256_file, write_json, write_jsonl  # noqa: E402
from igt_dict_mt.paths import rel  # noqa: E402
from igt_dict_mt.text import clean_surface, clean_translation, collapse_ws  # noqa: E402

csv.field_size_limit(10**8)


def assign_texts(sizes: dict[str, int], seed: int, low: float = 0.10, high: float = 0.20) -> dict[str, str]:
    """Text -> split by the plan's rule."""
    total = sum(sizes.values())
    order = sorted(sizes)
    random.Random(seed).shuffle(order)
    out, filled = {}, Counter()
    for split in ("test", "validation"):
        for t in order:
            if t in out or filled[split] >= low * total:
                continue
            if filled[split] + sizes[t] > high * total:
                continue
            out[t] = split
            filled[split] += sizes[t]
    for t in order:
        out.setdefault(t, "train")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cldf", type=Path)
    ap.add_argument("--language", default="teop")
    ap.add_argument("--glottocode", default="teop1238")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "splits")
    args = ap.parse_args()
    spec = load_languages()[args.language]
    cleaning = spec.get("reference_cleaning", "standard")
    stats: Counter = Counter()
    examples: list[Example] = []
    text_of: list[str] = []
    for r in csv.DictReader(open(args.cldf / "examples.csv", encoding="utf-8")):
        if r["Language_ID"] != args.glottocode:
            continue
        stats["utterances"] += 1
        surface = collapse_ws(clean_surface(r["Primary_Text"]))
        translation = clean_translation(r["Translated_Text"], strict=cleaning in ("strict", "strict_codes"),
                                        codes=cleaning == "strict_codes")
        if not surface or not translation:
            stats["dropped_empty"] += 1
            continue
        examples.append(Example(
            uid=f"{args.language}:doreco:{r['ID']}", language=args.language, glottocode=args.glottocode,
            source="doreco", glosslm_ids=[r["ID"]], surface=surface, segmented=None, glosses="",
            translation=translation, translation_raw=r["Translated_Text"], igt_words=surface.split(),
            igt_glosses=[], aligned=False))
        text_of.append(r["File_ID"])
    sizes = Counter(text_of)
    by_text = assign_texts(dict(sizes), args.seed)
    splits = [by_text[t] for t in text_of]
    groups, links = group_examples(examples, fuzzy_threshold=0.9)
    eval_groups = {g for g, s in zip(groups, splits) if s != "train"}
    keep = []
    for ex, g, s, t in zip(examples, groups, splits, text_of):
        if s == "train" and g in eval_groups:
            stats["dropped_train_in_eval_group"] += 1
            continue
        ex.group, ex.split = g, s
        keep.append(ex)
    # a group spanning validation and test: keep it whole in test
    val_test = {g for g in {e.group for e in keep if e.split == "validation"}
                if any(e.group == g and e.split == "test" for e in keep)}
    for ex in keep:
        if ex.group in val_test and ex.split == "validation":
            stats["dropped_validation_in_test_group"] += 1
    keep = [e for e in keep if not (e.group in val_test and e.split == "validation")]
    by_split = {s: sorted((e for e in keep if e.split == s), key=lambda e: e.uid) for s in SPLITS}
    audits = {
        "test_vs_train": audit_overlap(by_split["train"], by_split["test"], fuzzy_threshold=0.9),
        "validation_vs_train": audit_overlap(by_split["train"], by_split["validation"], fuzzy_threshold=0.9),
        "test_vs_validation": audit_overlap(by_split["validation"], by_split["test"], fuzzy_threshold=0.9),
    }
    clean = all(overlap_is_clean(a) for a in audits.values())
    if not clean:
        raise SystemExit(f"overlap across splits: {audits}")
    out_dir = args.out / args.language
    files = {}
    for s in SPLITS:
        path = out_dir / f"{s}.jsonl.gz"
        write_jsonl(path, (e.to_dict() for e in by_split[s]))
        files[s] = {"path": rel(path), "n": len(by_split[s]), "sha256": sha256_file(path)}
    report = {
        "language": args.language, "glottocodes": [args.glottocode],
        "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source": {"corpus": "DoReCo CLDF v2.0 (zenodo 19366409)", "file": "cldf/examples.csv",
                   "citation": "Mosel, Ulrike. 2024. Teop DoReCo dataset. DOI 10.34847/nkl.9322sdf2 (annotation CC BY)",
                   "gloss_source": "none used (aligned: false)"},
        "settings": {"seed": args.seed, "split_by": "whole texts (File_ID)", "eval_share": [0.10, 0.20],
                     "fuzzy_threshold": 0.9, "reference_cleaning": cleaning},
        "texts": {t: {"utterances": sizes[t], "split": by_text[t]} for t in sorted(sizes)},
        "counts": dict(sorted(stats.items())),
        "groups": {"n_groups": len(set(groups)), "links": dict(sorted(links.items()))},
        "splits": files, "overlap_audit": audits, "overlap_clean": clean,
    }
    write_json(out_dir / "split_report.json", report)
    print({s: len(v) for s, v in by_split.items()}, dict(stats))
    print({t: (sizes[t], by_text[t]) for t in sorted(sizes)})


if __name__ == "__main__":
    main()
