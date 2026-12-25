"""Command-line entry point: ``igt-dict-mt <command>`` or ``python -m igt_dict_mt.cli <command>``.

Commands
--------
build-splits  Build leak-free train/validation/test files from GlossLM.
audit         Copy ceiling and gloss profile per language (no model needed).
train         Fine-tune and evaluate one run.
list          The experiments, one per phase, and their numbers of runs.
run           Run an experiment (one process per run; finished runs are skipped).
verify-splits Check rebuilt data against the checksums of the splits the experiments used.
compare       Paired bootstrap + gain-vs-stem-overlap for two runs.
check-letters Letters of a language the NLLB tokenizer cannot write, and the best possible score.
results       A table of all finished runs (experiments/RESULTS.md).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import DataConfig, TrainConfig, load_config, load_languages
from .paths import resolve


def _cmd_build_splits(args) -> int:
    from .data.build import build_all

    cfg = load_config(DataConfig, [args.config], args.overrides)
    langs = load_languages(args.languages_file)
    only = args.languages.split(",") if args.languages else None
    reports = build_all(cfg, resolve(cfg.out_dir), langs, only)
    for name, r in reports.items():
        sizes = {s: v["n"] for s, v in r["splits"].items()}
        a = r["overlap_audit"]["test_vs_train"]
        print(f"{name:10s} {sizes}  test-vs-train exact surface/translation/gloss = "
              f"{a['exact_surface']}/{a['exact_translation']}/{a['exact_gloss']}  "
              f"near surface/translation = {a['near_surface']}/{a['near_translation']}")
    return 0


def _cmd_audit(args) -> int:
    from .audit import copy_ceiling, gloss_profile
    from .data.examples import Example
    from .io import read_jsonl, write_json

    cfg = load_config(DataConfig, [args.config], [])
    langs = load_languages(args.languages_file)
    only = args.languages.split(",") if args.languages else list(langs)
    for name in only:
        lang_dir = resolve(cfg.out_dir) / name
        if not (lang_dir / "test.jsonl.gz").exists():
            continue
        out = {}
        for split in ("train", "validation", "test"):
            exs = [Example.from_dict(d) for d in read_jsonl(lang_dir / f"{split}.jsonl.gz")]
            out[split] = {"copy_ceiling": copy_ceiling(exs)}
            if split == "train":
                out[split]["gloss_profile"] = gloss_profile(exs)
        write_json(lang_dir / "audit.json", out)
        t = out["test"]["copy_ceiling"]
        print(f"{name:10s} test copy ceiling: BLEU {t['stems_as_translation_bleu']:.2f}  "
              f"chrF++ {t['stems_as_translation_chrfpp']:.2f}  "
              f"ref content words in stems {t['mean_ref_content_words_in_stems']:.1%}")
    return 0


def _cmd_train(args) -> int:
    from .training import run

    cfg = load_config(TrainConfig, args.config, args.overrides)
    run_dir = run(cfg)
    print(run_dir)
    return 0


def _cmd_list(args) -> int:
    import yaml

    from .grid import EXPERIMENTS, expand, load_grids

    for p in sorted(resolve(EXPERIMENTS).glob("*.yaml")):
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
        grids = load_grids(str(p))
        print(f"{doc['phase']:>3}  {doc['title']:<34} {len({(g['name'], r['run_id']) for g in grids for r in expand(g)}):>4} runs")
        if args.grids:
            for g in grids:
                print(f"       {g['name']:<44} {len(expand(g)):>3} runs  {', '.join(g['languages'])}")
    return 0


def _cmd_run(args) -> int:
    from .grid import run_phase

    results = run_phase(args.phase, only=args.grid, languages=args.languages.split(",") if args.languages else None,
                        seeds=[int(s) for s in args.seeds.split(",")] if args.seeds else None,
                        hardware=args.hardware, dry_run=args.dry_run)
    for name, status in results:
        print(f"{name}: {status}")
    return 1 if any(status.startswith("failed") for _, status in results) else 0


def _cmd_verify(args) -> int:
    from .verify import verify_splits

    return verify_splits(args.root)


def _cmd_compare(args) -> int:
    from .compare import compare_runs

    res = compare_runs(args.base, args.treat, split=args.split, epoch=args.epoch, language=args.language,
                       n_bootstrap=args.bootstrap)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_check_letters(args) -> int:
    from transformers import AutoTokenizer

    from .charmap import check_absent, letters_lost_in_words, load_char_map, roundtrip_report, tokenizer_roundtrip
    from .data.examples import Example
    from .io import read_jsonl, write_json

    langs = load_languages(args.languages_file)
    cmap = load_char_map(args.language, langs)
    splits = {s: [Example.from_dict(d) for d in read_jsonl(resolve(args.splits_dir) / args.language / f"{s}.jsonl.gz")]
              for s in ("train", "validation", "test")}
    tokenizer = AutoTokenizer.from_pretrained(args.model, src_lang="eng_Latn", tgt_lang="eng_Latn")
    encode_decode = tokenizer_roundtrip(tokenizer)
    words = [w for v in splits.values() for e in v for w in e.surface.split()]
    lost = letters_lost_in_words(words, encode_decode)
    hit = sum(any(ch in lost for ch in w) for w in words)
    print(f"{args.language}: {len(words)} words in all splits, {hit} ({hit / len(words):.1%}) contain a letter "
          f"the tokenizer loses or changes")
    for ch, r in lost.items():
        code = f"U+{ord(ch):04X}" if len(ch) == 1 else ""
        print(f"  {ch!r:>8} {code:7} {r['name']:<45} {r['word_tokens']:>6} words   e.g. {r['example']}")
    if cmap is not None:
        check_absent(cmap, (t for v in splits.values() for e in v
                            for t in (e.surface, e.translation, e.translation_raw, e.glosses, e.segmented or "",
                                      *e.igt_words, *e.igt_glosses)))
        print("char_map:", ", ".join(f"{k} -> {v}" for k, v in cmap.forward.items()),
              f"(known losses: {', '.join(cmap.known_losses) or 'none'})")
    else:
        print("char_map: none")
    report = {"lost_letters": lost, "char_map": cmap.to_dict() if cmap else None, "splits": {}}
    for s, v in splits.items():
        r = roundtrip_report(cmap, [e.surface for e in v], encode_decode)
        report["splits"][s] = r
        line = f"  {s:10} best possible chrF++ {r['without_map']['best_chrfpp']:5.1f}"
        if "with_map" in r:
            line += f", with the map {r['with_map']['best_chrfpp']:5.1f}"
            line += f" ({r['with_map']['references_with_every_letter']}/{r['n']} references keep every letter)"
        print(line)
    if args.json:
        write_json(resolve(args.json), report)
    return 0


def _cmd_results(args) -> int:
    from .registry import write_results

    print(write_results())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="igt-dict-mt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build-splits", help="build leak-free splits from GlossLM")
    b.add_argument("--config", default="configs/data.yaml")
    b.add_argument("--languages-file", default="configs/languages.yaml")
    b.add_argument("--languages", help="comma-separated subset, default all")
    b.add_argument("overrides", nargs="*", help="key=value overrides")
    b.set_defaults(func=_cmd_build_splits)

    a = sub.add_parser("audit", help="copy ceiling and gloss profile per language")
    a.add_argument("--config", default="configs/data.yaml")
    a.add_argument("--languages-file", default="configs/languages.yaml")
    a.add_argument("--languages")
    a.set_defaults(func=_cmd_audit)

    t = sub.add_parser("train", help="train and evaluate one run")
    t.add_argument("--config", action="append", default=None, help="YAML config; repeat to layer")
    t.add_argument("overrides", nargs="*", help="key=value overrides, e.g. language=hausa condition=c3_full_igt")
    t.set_defaults(func=_cmd_train)

    ls = sub.add_parser("list", help="the experiments, one per phase")
    ls.add_argument("--grids", action="store_true", help="also list each phase's grids")
    ls.set_defaults(func=_cmd_list)

    r = sub.add_parser("run", help="run an experiment")
    r.add_argument("phase", help="phase number, e.g. 6d")
    r.add_argument("--grid", action="append", help="only this grid; may be repeated")
    r.add_argument("--languages", help="comma-separated subset")
    r.add_argument("--seeds", help="comma-separated subset, e.g. 1")
    r.add_argument("--hardware", default="gpu32", help="profile in configs/hardware/ (default gpu32)")
    r.add_argument("--dry-run", action="store_true", help="print the commands instead")
    r.set_defaults(func=_cmd_run)

    v = sub.add_parser("verify-splits", help="check rebuilt data against the published checksums")
    v.add_argument("--root", default="data")
    v.set_defaults(func=_cmd_verify)

    c = sub.add_parser("compare", help="compare two runs on the same test set")
    c.add_argument("base")
    c.add_argument("treat")
    c.add_argument("--epoch", type=int, required=True)
    c.add_argument("--split", default="test")
    c.add_argument("--language", help="enables the gain-vs-stem-overlap analysis")
    c.add_argument("--bootstrap", type=int, default=1000)
    c.set_defaults(func=_cmd_compare)

    k = sub.add_parser("check-letters", help="letters the NLLB tokenizer cannot write, and the best possible score")
    k.add_argument("language")
    k.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    k.add_argument("--splits-dir", default="data/splits")
    k.add_argument("--languages-file", default="configs/languages.yaml")
    k.add_argument("--json", help="also write the report to this file")
    k.set_defaults(func=_cmd_check_letters)

    i = sub.add_parser("results", help="table of all finished runs")
    i.set_defaults(func=_cmd_results)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if getattr(args, "config", None) is None and args.command == "train":
        args.config = ["configs/train.yaml", "configs/hardware/gpu32.yaml"]
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
