"""Pooled cross-validation comparison.

For each arm and seed, the test outputs of the k folds (``<grid prefix>_f<k>/<language>_<condition>_s<seed>``) are
joined into one test set, each sentence translated by the model that never trained on it, and scored with corpus
chrF++. A comparison ``A-B`` is A minus B: per seed, and as the seed mean with a 95% CI from the paired bootstrap
over the pooled sentences (1000 resamples, seed 12345, as scripts/silver_compare.py). ``supported``: all seeds
agree in sign and the CI excludes 0; ``clears_bar``: supported and at least 10% of B's pooled mean. Per-fold
differences (seed means) and per-fold validation scores are reported as description only.

    python scripts/cv_compare.py --language warlpiri --folds 5 \\
        --arm c0=experiments/runs/cv_warlpiri:c0_text --arm c7_gold=experiments/runs/cv_warlpiri:c7_dict_stems \\
        --arm c7_silver=experiments/runs/cv_warlpiri_gemma_n100:c7_dict_stems \\
        --compare c7_silver-c0 --compare c7_gold-c0 --compare c7_silver-c7_gold --out experiments/cv/warlpiri.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import phase_report as pr  # noqa: E402
from igt_dict_mt.io import read_lines  # noqa: E402
from igt_dict_mt.manifest import read_manifest  # noqa: E402

BAR = pr.BAR


def run_dir(prefix: str, fold: int, lang: str, cond: str, seed: int) -> Path:
    d = Path(f"{prefix}_f{fold}") / f"{lang}_{cond}_s{seed}"
    m = read_manifest(d) if d.is_dir() else None
    if not m or m.get("status") != "complete":
        raise FileNotFoundError(f"{d} is not a complete run")
    return d


def pooled(prefix: str, folds: int, lang: str, cond: str, seed: int, epoch: int):
    """(ids, hyps, refs) over the folds, sorted by id."""
    rows = []
    for k in range(1, folds + 1):
        d = run_dir(prefix, k, lang, cond, seed)
        ids, refs = read_lines(d / "test" / "ids.txt"), read_lines(d / "test" / "ref.txt")
        hyps = read_lines(d / "test" / f"hyp.epoch{epoch:02d}.txt")
        assert len(ids) == len(refs) == len(hyps), d
        rows += [(i, h, r, k) for i, h, r in zip(ids, hyps, refs)]
    rows.sort()
    assert len({r[0] for r in rows}) == len(rows), "a sentence is tested in more than one fold"
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows]


def comparison(stats: dict, a: str, b: str, seeds: list[int], idx: np.ndarray) -> dict:
    """A minus B on the pooled test set, read as every comparison in the project (phase_report)."""
    return pr.seed_mean_comparison({s: (stats[a, s], stats[b, s]) for s in seeds}, idx, BAR)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--epoch", type=int, default=20)
    ap.add_argument("--arm", action="append", required=True, help="label=<grid prefix>:<condition>")
    ap.add_argument("--compare", action="append", required=True, help="A-B")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    arms = {}
    for spec in args.arm:
        label, right = spec.split("=", 1)
        prefix, cond = right.rsplit(":", 1)
        arms[label] = (prefix, cond)

    stats, fold_stats, ids0, folds_of = {}, {}, None, None
    out = {"language": args.language, "folds": args.folds, "seeds": seeds, "epoch": args.epoch, "n_bootstrap": 1000,
           "bootstrap_seed": 12345, "bar": BAR, "arms": {k: f"{p}:{c}" for k, (p, c) in arms.items()},
           "test": {"scores": {}}, "per_fold": {}, "validation_per_fold": {}}
    for label, (prefix, cond) in arms.items():
        for s in seeds:
            ids, hyps, refs, fold_of = pooled(prefix, args.folds, args.language, cond, s, args.epoch)
            if ids0 is None:
                ids0, refs0, folds_of = ids, refs, fold_of
            if ids != ids0 or refs != refs0:
                raise ValueError(f"{label} seed {s}: pooled test sentences differ from the first arm's")
            stats[label, s] = pr.Stats("chrfpp", hyps, refs)
            for k in range(1, args.folds + 1):
                sel = [i for i, f in enumerate(fold_of) if f == k]
                fold_stats[label, s, k] = pr.Stats("chrfpp", [hyps[i] for i in sel], [refs[i] for i in sel])
            out["test"]["scores"].setdefault(label, {})[s] = round(stats[label, s].score, 2)
            for k in range(1, args.folds + 1):
                m = json.load(open(run_dir(prefix, k, args.language, cond, s) / "final_metrics.json"))
                out["validation_per_fold"].setdefault(label, {}).setdefault(f"f{k}", {})[s] = m["validation"]["chrfpp"]
        out["test"]["scores"][label]["mean"] = round(float(np.mean([stats[label, s].score for s in seeds])), 2)
    for label, v in out["validation_per_fold"].items():
        for k, d in v.items():
            d["mean"] = round(float(np.mean([d[s] for s in seeds])), 2)
    out["test"]["n"] = len(ids0)
    idx = np.random.default_rng(12345).integers(0, len(ids0), size=(1000, len(ids0)))
    out["test"]["comparisons"] = {}
    for name in args.compare:
        a, b = name.split("-", 1)
        out["test"]["comparisons"][name] = comparison(stats, a, b, seeds, idx)
        out["per_fold"][name] = {
            f"f{k}": round(float(np.mean([fold_stats[a, s, k].score - fold_stats[b, s, k].score for s in seeds])), 2)
            for k in range(1, args.folds + 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for name, c in out["test"]["comparisons"].items():
        print(name, c["mean"], c["ci95"], c["per_seed"], "supported" if c["supported"] else "",
              "clears bar" if c["clears_bar"] else "", out["per_fold"][name])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
