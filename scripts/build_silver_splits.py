"""Build Example-schema split directories with silver (machine) glosses.

``focus2``: the four Bible languages, glossed by PolyGloss zero-shot (``scripts/focus2_polygloss.py``).
Verse text must not be committed (two texts are CC BY-ND), so ``--out-dir`` must be outside
it, and runs point ``splits_dir`` at ``<out-dir>/<variant>``. Variants:

=========================  ===========================================  ==========================================
variant                    training glosses                             validation and test glosses
=========================  ===========================================  ==========================================
polygloss                  made with the English verse                  made with the English verse (oracle lines)
polygloss_test_notrans     made with the English verse                  made without it (what a project has for
                                                                        new low-resource-language text)
polygloss_notrans          made without it                              made without it (matched noise)
=========================  ===========================================  ==========================================

Every variant holds the same verses, translations and references; only the analyses differ. A verse
whose analysis cannot be paired with its words gets ``?`` glosses (counted in ``silver_report.json``).

``mix``: Japhug or Warlpiri (Part B). The human seed (50/100/200 nested training sentences, from
``glossing.human_seeds``) keeps its gold analysis and the rest takes a glosser's (``scripts/gloss_byt5.py``,
``scripts/gloss_gemma.py``). Writes ``data/silver/splits/<setting>`` and ``<setting>_test_notrans`` with
gloss accuracy against gold in ``silver_report.json``.

    python scripts/build_silver_splits.py mix --language japhug --glosses data/silver/glosses/byt5_n50/japhug.jsonl
    python scripts/build_silver_splits.py focus2 --with-dir <polygloss out> --without-dir <polygloss --no-translation out> \\
        --out-dir <dir outside the repo>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("IGT_DICT_MT_ROOT", str(ROOT))  # configs come from this checkout, not the working folder

from igt_dict_mt.config import load_languages  # noqa: E402
from igt_dict_mt.data.examples import Example  # noqa: E402
from igt_dict_mt.glossing import silver_example  # noqa: E402
from igt_dict_mt.io import write_json, write_jsonl  # noqa: E402

SPLITS = ("train", "validation", "test")
FOCUS2_LANGUAGES = ("beami", "kamano", "achi", "western_apache")
VARIANTS = {   # variant -> (glosses for train, glosses for validation/test): "with" or "without" the translation
    "polygloss": ("with", "with"),
    "polygloss_test_notrans": ("with", "without"),
    "polygloss_notrans": ("without", "without"),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_glosses(path: Path) -> dict[tuple[str, str], dict]:
    rows = {}
    for line in path.open(encoding="utf-8"):
        d = json.loads(line)
        rows[(d["split"], d["ref"])] = d
    return rows


def verse_example(lang: str, glottocode: str, split: str, d: dict) -> Example:
    english = " ".join(d["english"].split())
    return Example(
        uid=f"{lang}:ebible:{d['ref'].replace(' ', '_')}", language=lang, glottocode=glottocode, source="ebible",
        glosslm_ids=[], surface=" ".join(d["verse"].split()), segmented=None, glosses="", translation=english,
        translation_raw=d["english"], split=split,
    )


def build_focus2(with_dir: Path, without_dir: Path | None, splits_json: Path, out_dir: Path,
                 languages: list[str], variants: list[str]) -> dict:
    out_dir = out_dir.resolve()
    if ROOT.resolve() == out_dir or ROOT.resolve() in out_dir.parents:
        raise SystemExit("--out-dir must be outside the repository: the splits hold verse text")
    refs = json.loads(splits_json.read_text(encoding="utf-8"))["languages"]
    registry = load_languages()
    report = {"inputs": {}, "variants": {}}
    for variant in variants:
        sources = VARIANTS[variant]
        if "without" in sources and without_dir is None:
            raise SystemExit(f"variant {variant} needs --without-dir")
        report["variants"][variant] = {"glosses": {"train": sources[0], "validation/test": sources[1]}, "languages": {}}
    for lang in languages:
        glottocode = registry[lang]["glottocodes"][0]
        files = {"with": with_dir / f"{lang}.jsonl"}
        if without_dir is not None:
            files["without"] = without_dir / f"{lang}.jsonl"
        glossed = {k: read_glosses(p) for k, p in files.items()}
        report["inputs"][lang] = {k: {"file": p.name, "sha256": _sha256(p)} for k, p in files.items()}
        texts: dict[tuple[str, str], tuple[str, str]] = {}
        for variant in variants:
            rows_by_split, stats = {}, {}
            for split in SPLITS:
                kind = VARIANTS[variant][0 if split == "train" else 1]
                missing = [r for r in refs[lang][split] if (split, r) not in glossed[kind]]
                if missing:
                    raise SystemExit(f"{lang} {split}: {len(missing)} verses not glossed ({kind} translation), "
                                     f"e.g. {missing[:3]}")
                c, rows = Counter(), []
                for r in refs[lang][split]:
                    d = glossed[kind][(split, r)]
                    base = verse_example(lang, glottocode, split, d)
                    key = (base.surface, base.translation)
                    if texts.setdefault((split, r), key) != key:
                        raise SystemExit(f"{lang} {split} {r}: verse or translation differs between gloss files")
                    ex, ok = silver_example(base, d["segmentation"], d["glosses"], "polygloss")
                    c["verses"] += 1
                    c["placeholder_rows"] += not ok
                    c["hit_max_new_tokens"] += bool(d.get("hit_max_new_tokens"))
                    c["segmentation_spells_verse"] += bool(d.get("segmentation_spells_verse"))
                    rows.append(ex)
                rows_by_split[split] = rows
                stats[split] = dict(c)
            lang_dir = out_dir / variant / lang
            for split, rows in rows_by_split.items():
                write_jsonl(lang_dir / f"{split}.jsonl.gz", (e.to_dict() for e in rows))
            report["variants"][variant]["languages"][lang] = stats
    for variant in variants:
        write_json(out_dir / variant / "silver_report.json", {"variant": variant, **report["variants"][variant],
                                                              "inputs": report["inputs"]})
    return report


MIX_SEED_SIZES = (50, 100, 200)
MIX_SEED_RNG = 12345


def _seed_for(setting: str, train: list[Example]) -> tuple[str, list[str]]:
    """``byt5_n50`` -> ("byt5", the nested seed of 50); ``*_nfull`` -> every aligned training row; ``*_n0`` -> none."""
    glosser, n = setting.rsplit("_n", 1)
    if n == "full":
        return glosser, sorted(e.uid for e in train if e.aligned)
    if n == "0":
        return glosser, []
    from igt_dict_mt.glossing import human_seeds

    return glosser, human_seeds(train, MIX_SEED_SIZES, seed=MIX_SEED_RNG)[int(n)]


def build_mix(language: str, glosses_path: Path, gold_dir: Path, out_dir: Path) -> dict:
    """Japhug/Warlpiri (Part B): the seed keeps its gold analysis, the rest takes the glosser's.

    Writes ``<out>/<setting>/<lang>`` (validation/test glossed with the translation: oracle lines, and
    the dictionary and line-first conditions, which never read test glosses) and
    ``<out>/<setting>_test_notrans/<lang>`` (validation/test glossed without it: c3 at test time). A
    ``full`` glosser saw every training gloss, so its training rows stay gold and only the
    ``_test_notrans`` variant is written.
    """
    from igt_dict_mt.glossing import gloss_accuracy, mix
    from igt_dict_mt.io import read_jsonl

    setting = glosses_path.parent.name
    gold = {s: [Example.from_dict(d) for d in read_jsonl(gold_dir / language / f"{s}.jsonl.gz")] for s in SPLITS}
    glosser, seed = _seed_for(setting, gold["train"])
    pred: dict[tuple[str, str, bool], dict] = {}
    for line in glosses_path.open(encoding="utf-8"):
        d = json.loads(line)
        pred[(d["split"], d["uid"], d["translation_in_prompt"])] = d
    report = {"setting": setting, "language": language, "glosser": glosser, "seed_size": len(seed),
              "glosses_sha256": _sha256(glosses_path), "variants": {}, "gloss_accuracy": {}}

    def silver(split: str, with_translation: bool) -> tuple[list[Example], int]:
        rows, fallback = [], 0
        for e in gold[split]:
            d = pred.get((split, e.uid, with_translation))
            if d is None:
                raise SystemExit(f"{setting} {language}: no {split} analysis for {e.uid} "
                                 f"(translation_in_prompt={with_translation})")
            s, ok = silver_example(e, d["segmentation"], d["glosses"], glosser)
            rows.append(s)
            fallback += not ok
        return rows, fallback

    full = setting.endswith("_nfull")
    if full:
        train_rows, train_fallback = list(gold["train"]), 0
    else:
        seed_set = set(seed)
        machine = {}
        train_fallback = 0
        for e in gold["train"]:
            if e.uid in seed_set:
                continue
            d = pred.get(("train", e.uid, True))
            if d is None:
                raise SystemExit(f"{setting} {language}: no train analysis for {e.uid}")
            s, ok = silver_example(e, d["segmentation"], d["glosses"], glosser)
            machine[e.uid] = s
            train_fallback += not ok
        train_rows = mix(gold["train"], machine, seed)
        report["gloss_accuracy"]["train_machine_rows"] = gloss_accuracy(
            list(machine.values()), [e for e in gold["train"] if e.uid not in seed_set])
    kinds = [False] if full else [True, False]
    for with_translation in kinds:
        variant = setting if with_translation else f"{setting}_test_notrans"
        v_rows = {"train": train_rows}
        stats = {"train": {"rows": len(train_rows), "placeholder_rows": train_fallback,
                           "gloss_sources": dict(Counter(e.gloss_source for e in train_rows))}}
        for split in ("validation", "test"):
            rows, fb = silver(split, with_translation)
            v_rows[split] = rows
            stats[split] = {"rows": len(rows), "placeholder_rows": fb}
            key = f"{split}_{'with' if with_translation else 'without'}_translation"
            report["gloss_accuracy"][key] = gloss_accuracy(rows, gold[split])
        for split, rows in v_rows.items():
            write_jsonl(out_dir / variant / language / f"{split}.jsonl.gz", (e.to_dict() for e in rows))
        report["variants"][variant] = stats
        write_json(out_dir / variant / language / "silver_report.json", report)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mx = sub.add_parser("mix", help="Japhug/Warlpiri: human seed + glosser output (Part B)")
    mx.add_argument("--language", required=True, choices=["warlpiri", "japhug"])
    mx.add_argument("--glosses", required=True, type=Path, help="<glosses dir>/<setting>/<language>.jsonl")
    mx.add_argument("--gold-dir", type=Path, default=ROOT / "data" / "splits")
    mx.add_argument("--out-dir", type=Path, default=ROOT / "data" / "silver" / "splits")
    f2 = sub.add_parser("focus2", help="the four Bible languages, PolyGloss zero-shot")
    f2.add_argument("--with-dir", required=True, type=Path, help="PolyGloss output made with the English verse")
    f2.add_argument("--without-dir", type=Path, help="PolyGloss output made with --no-translation")
    f2.add_argument("--splits", type=Path, default=ROOT / "data" / "focus2" / "splits.json")
    f2.add_argument("--out-dir", required=True, type=Path)
    f2.add_argument("--languages", default=",".join(FOCUS2_LANGUAGES))
    f2.add_argument("--variants", default=",".join(VARIANTS))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.cmd == "mix":
        rep = build_mix(args.language, args.glosses, args.gold_dir, args.out_dir)
        print(json.dumps({"variants": rep["variants"],
                          "gloss_accuracy": {k: {m: v[m] for m in ("word_accuracy", "morpheme_accuracy",
                                                                   "stem_accuracy", "segmentation_f1", "rows_unaligned")}
                                             for k, v in rep["gloss_accuracy"].items()}}, indent=1))
    if args.cmd == "focus2":
        rep = build_focus2(args.with_dir, args.without_dir, args.splits, args.out_dir,
                           args.languages.split(","), args.variants.split(","))
        print(json.dumps({v: r["languages"] for v, r in rep["variants"].items()}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
