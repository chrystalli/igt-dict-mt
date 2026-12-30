"""Summarise a finished grid as JSON: seed curves, paired bootstrap CIs, copy ceilings.

    python scripts/phase_report.py experiments/runs/p1_c0_vs_c3 --base c0_text --treat c3_full_igt

A grid that reuses another grid's runs as baselines names that folder with
``--with-grid`` (repeatable); languages are those with runs in the main grid:

    python scripts/phase_report.py experiments/runs/p2_components \\
        --with-grid experiments/runs/p1_c0_vs_c3 \\
        --base c0_text --treat c2_lexical c4_gloss_only c5_grammar_only c3_full_igt
    python scripts/phase_report.py experiments/runs/p2_components \\
        --with-grid experiments/runs/p1_c0_vs_c3 --out summary_vs_c3.json \\
        --base c3_full_igt --treat c2_lexical c4_gloss_only c5_grammar_only

Writes ``<grid dir>/summary.json`` (or ``--out``). Reads only run records
(``metrics.csv``, ``manifest.yaml``, test hypotheses) of the named grids and
the split audits.

Bootstrap: test sentences are resampled with replacement (paired: the same
resample for every system). For each resample the corpus score of every run is
recomputed from summed sentence statistics, which equals sacrebleu's corpus
score. The seed-averaged difference is ``mean_s(score(treat_s) - score(base_s))``
with seeds paired by number. A difference counts as supported when all seeds agree in sign and the seed-averaged 95% CI excludes 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sacrebleu.metrics import BLEU, CHRF  # noqa: E402

from igt_dict_mt.audit import stem_overlap  # noqa: E402
from igt_dict_mt.data.examples import Example  # noqa: E402
from igt_dict_mt.io import read_jsonl, read_lines  # noqa: E402
from igt_dict_mt.manifest import read_manifest  # noqa: E402
from igt_dict_mt.metrics import sentence_chrfpp, spearman  # noqa: E402

METRICS = {"chrfpp": lambda: CHRF(word_order=2), "bleu": BLEU}


def load_runs(grid: Path) -> list[dict]:
    runs = []
    for d in sorted(p for p in grid.iterdir() if p.is_dir()):
        man = read_manifest(d)
        if not man or man.get("status") != "complete":
            continue
        with open(d / "metrics.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        runs.append({"dir": d, "manifest": man, "rows": rows})
    return runs


def num(x: str) -> float | None:
    return float(x) if x not in ("", None) else None


class Stats:
    """Sentence-level sufficient statistics for one metric, one hypothesis file."""

    def __init__(self, metric: str, hyps: list[str], refs: list[str]):
        self.m = METRICS[metric]()
        self.stats = np.asarray(self.m._extract_corpus_statistics(hyps, [refs]), dtype=np.float64)
        self.score = self.m._compute_score_from_stats(self.stats.sum(0).tolist()).score

    def resampled(self, idx: np.ndarray) -> np.ndarray:
        sums = self.stats[idx].sum(axis=1)  # (B, k)
        return np.array([self.m._compute_score_from_stats(row.tolist()).score for row in sums])


def strict_clean(s: str) -> str:
    """Sensitivity check only: strip annotation that the split cleaner leaves in references.

    Trailing source citations (``' (26-kWrNukWGndZWr) (S=S)``), ``(Lit. ...)`` notes,
    coindexing subscripts (``his_i``), square brackets (content kept), ``*`` and backticks.
    Applied identically to hypotheses and references; models are not retrained.
    """
    s = re.sub(r"\s*(['’]\s*)?(\([^()]*\)\s*)+$",
               lambda m: "" if (m.group(1) or re.search(r"\d|S=S|^\s*\(As\)", m.group(0))) else m.group(0), s)
    s = re.sub(r"\s*\(Lit\..*$", "", s)
    s = re.sub(r"_[ijk]\b|[₁₂₃]", "", s)
    for ch in "[]*`":
        s = s.replace(ch, "")
    return re.sub(r"\s+", " ", s).strip().strip("'’").strip()


def ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


BAR = 0.07  # the success bar: a supported gain of at least 7% of the baseline


def seed_mean_comparison(pairs: dict[int, tuple["Stats", "Stats"]], idx: np.ndarray, bar: float = BAR) -> dict:
    """A minus B over seeds, the project's reading of every comparison.

    ``pairs`` maps each seed to (A's Stats, B's Stats) on the same sentences; ``idx`` holds the bootstrap resamples
    of sentence indices, shared by every seed and comparison so they stay paired. Returns the per-seed differences,
    their mean, the 95% interval of the seed-mean difference over resamples, B's mean (``base_mean``), the mean
    relative to it, ``supported`` (all seeds agree in sign and the interval excludes 0) and ``clears_bar``
    (supported and at least ``bar`` of B's mean).
    """
    boot, per = [], {}
    for s, (ta, tb) in pairs.items():
        boot.append(ta.resampled(idx) - tb.resampled(idx))
        per[s] = round(ta.score - tb.score, 2)
    lo, hi = ci(np.mean(boot, axis=0))
    signs = {np.sign(round(d, 6)) for d in per.values()}
    mean = float(np.mean(list(per.values())))
    base = float(np.mean([tb.score for _, tb in pairs.values()]))
    supported = len(signs) == 1 and 0 not in signs and (lo > 0 or hi < 0)
    return {"per_seed": per, "mean": round(mean, 2), "ci95": [round(lo, 2), round(hi, 2)], "base_mean": round(base, 2),
            "relative": round(mean / base, 4) if base else None, "supported": supported,
            "clears_bar": bool(supported and base and mean / base >= bar)}


def strict_comparison(refs, lang_runs, base, treat, pairs, last, idx) -> dict:
    """Base vs treatment at the last test epoch with strictly cleaned English hypotheses and references."""
    s_refs = [strict_clean(r) for r in refs]
    boot, per_seed = [], {}
    for s in pairs:
        b = Stats("chrfpp", [strict_clean(h) for h in read_lines(lang_runs[base][s]["dir"] / "test" / f"hyp.epoch{last:02d}.txt")], s_refs)
        tt = Stats("chrfpp", [strict_clean(h) for h in read_lines(lang_runs[treat][s]["dir"] / "test" / f"hyp.epoch{last:02d}.txt")], s_refs)
        boot.append(tt.resampled(idx) - b.resampled(idx))
        per_seed[s] = {"base": b.score, "treat": tt.score, "delta": tt.score - b.score}
    lo, hi = ci(np.mean(boot, axis=0))
    return {
        "epoch": last,
        "references_changed": sum(a != b for a, b in zip(refs, s_refs)),
        "per_seed": per_seed,
        "seed_mean_base": float(np.mean([v["base"] for v in per_seed.values()])),
        "seed_mean_treat": float(np.mean([v["treat"] for v in per_seed.values()])),
        "seed_mean_delta": float(np.mean([v["delta"] for v in per_seed.values()])),
        "seed_mean_ci95": [lo, hi],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid", type=Path)
    ap.add_argument("--base", default="c0_text")
    ap.add_argument("--treat", nargs="+", default=["c3_full_igt"])
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=12345)
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--with-grid", type=Path, action="append", default=[],
                    help="another grid folder whose runs may serve as base or treatment (repeatable)")
    ap.add_argument("--out", default="summary.json", help="file name written inside the grid folder")
    args = ap.parse_args()

    def resolve(p: Path) -> Path:
        return p if p.is_absolute() else ROOT / p

    grid = resolve(args.grid)
    own = load_runs(grid)
    extra = [r for g in args.with_grid for r in load_runs(resolve(g))]
    runs = own + extra
    by_key: dict = {}
    for r in runs:
        key = (r["manifest"]["language"], r["manifest"]["condition"], int(r["manifest"]["seed"]))
        if key in by_key:
            raise ValueError(f"run {key} found in both {by_key[key]['dir']} and {r['dir']}")
        by_key[key] = r
    own_langs = {r["manifest"]["language"] for r in own}
    n_train = {r["manifest"]["language"]: r["manifest"]["data"]["train"]["n_used"] for r in runs}
    languages = sorted(own_langs, key=lambda lang: n_train[lang])
    conditions = [args.base, *args.treat]
    runs = [r for r in runs if r["manifest"]["language"] in own_langs and r["manifest"]["condition"] in conditions]
    directions = {r["manifest"].get("direction", "to_english") for r in runs}
    if len(directions) != 1:
        raise ValueError(f"runs of both translation directions in one report: {sorted(directions)}")
    direction = directions.pop()
    # Gloss stems, their copy ceiling and the English reference cleaning describe English
    # references; they do not apply when the references are target-language text.
    to_english = direction == "to_english"

    out: dict = {
        "grid": grid.name,
        "direction": direction,
        "with_grids": [resolve(g).name for g in args.with_grid],
        "base": args.base,
        "treat": args.treat,
        "n_bootstrap": args.n_bootstrap,
        "git_commits": sorted({str(r["manifest"]["git"]["commit"]) for r in runs}),
        "any_dirty": any(r["manifest"]["git"]["dirty"] for r in runs),
        "n_runs": len(runs),
        "languages": {},
    }

    for lang in languages:
        seeds = sorted({k[2] for k in by_key if k[0] == lang})
        lang_runs = {c: {s: by_key[(lang, c, s)] for s in seeds if (lang, c, s) in by_key} for c in conditions}
        any_run = next(iter(lang_runs[args.base].values()))
        man = any_run["manifest"]
        audit = (json.loads((ROOT / args.splits_dir / lang / "audit.json").read_text(encoding="utf-8"))
                 if to_english else {})
        L: dict = {
            "n_train": man["data"]["train"]["n_used"],
            "n_validation": man["data"]["validation"]["n_used"],
            "n_test": man["data"]["test"]["n_used"],
            "src_lang": man["src_lang"],
            "seeds": seeds,
            "copy_ceiling_test": audit.get("test", {}).get("copy_ceiling") if to_english else None,
            "runs": {},
            "curves": {},
            "comparisons": {},
        }

        # Per-run records and curves.
        for c in conditions:
            for s, r in lang_runs[c].items():
                m = r["manifest"]
                L["runs"][f"{c}/s{s}"] = {
                    "run_id": m["id"],
                    "commit": m["git"]["commit"],
                    "dirty": m["git"]["dirty"],
                    "wall_minutes": round((np.datetime64(m["finished"][:19]) - np.datetime64(m["created"][:19])).astype(int) / 60, 1),
                    "gpu_peak_memory_gb": m.get("gpu_peak_memory_gb"),
                    "optimizer_steps": m.get("optimizer_steps"),
                    "tokens_per_epoch": m.get("tokens_per_epoch"),
                    "truncated_sources": m.get("truncated_sources"),
                }
            for split in ("validation", "test"):
                epochs = sorted({int(row["epoch"]) for r in lang_runs[c].values() for row in r["rows"] if row["split"] == split})
                curve = []
                for e in epochs:
                    pts = {s: next((row for row in r["rows"] if row["split"] == split and int(row["epoch"]) == e), None)
                           for s, r in lang_runs[c].items()}
                    pts = {s: p for s, p in pts.items() if p}
                    curve.append({
                        "epoch": e,
                        "chrfpp": {s: num(p["chrfpp"]) for s, p in pts.items()},
                        "bleu": {s: num(p["bleu"]) for s, p in pts.items()},
                        "src_tokens_seen": {s: num(p["src_tokens_seen"]) for s, p in pts.items()},
                        "tgt_tokens_seen": {s: num(p["tgt_tokens_seen"]) for s, p in pts.items()},
                        "train_loss": {s: num(p["train_loss"]) for s, p in pts.items()},
                    })
                L["curves"].setdefault(c, {})[split] = curve

        # Best validation epoch per run (all epochs) and per run restricted to test epochs.
        test_epochs = [p["epoch"] for p in L["curves"][args.base]["test"]]
        L["best_validation_epoch"] = {}
        for c in conditions:
            for s in lang_runs[c]:
                val = [(p["chrfpp"].get(s), p["epoch"]) for p in L["curves"][c]["validation"] if p["chrfpp"].get(s) is not None]
                best_any = max(val)
                best_test = max(v for v in val if v[1] in test_epochs)
                L["best_validation_epoch"][f"{c}/s{s}"] = {"any_epoch": best_any[1], "val_chrfpp": best_any[0], "among_test_epochs": best_test[1]}

        # Paired bootstrap at every test epoch.
        refs = read_lines(any_run["dir"] / "test" / "ref.txt")
        ids = read_lines(any_run["dir"] / "test" / "ids.txt")
        for c in conditions:
            for r in lang_runs[c].values():
                if read_lines(r["dir"] / "test" / "ids.txt") != ids:
                    raise ValueError(f"{r['dir'].name} was tested on different sentences")
        rng = np.random.default_rng(args.bootstrap_seed)
        idx = rng.integers(0, len(refs), size=(args.n_bootstrap, len(refs)))

        examples = {d["uid"]: Example.from_dict(d) for d in read_jsonl(ROOT / args.splits_dir / lang / "test.jsonl.gz")}
        overlaps = [stem_overlap(examples[i]) for i in ids] if to_english else None

        for t in args.treat:
            pairs = [s for s in seeds if s in lang_runs[args.base] and s in lang_runs[t]]
            if not pairs:
                L["comparisons"][t] = None  # no finished run of this treatment yet
                continue
            comp = []
            for e in test_epochs:
                row: dict = {"epoch": e}
                for metric in METRICS:
                    sb = {s: Stats(metric, read_lines(lang_runs[args.base][s]["dir"] / "test" / f"hyp.epoch{e:02d}.txt"), refs) for s in pairs}
                    st = {s: Stats(metric, read_lines(lang_runs[t][s]["dir"] / "test" / f"hyp.epoch{e:02d}.txt"), refs) for s in pairs}
                    per_seed, boot = {}, []
                    for s in pairs:
                        d = st[s].resampled(idx) - sb[s].resampled(idx)
                        boot.append(d)
                        lo, hi = ci(d)
                        per_seed[s] = {"base": sb[s].score, "treat": st[s].score, "delta": st[s].score - sb[s].score, "ci95": [lo, hi]}
                    avg = np.mean(boot, axis=0)
                    deltas = [v["delta"] for v in per_seed.values()]
                    lo, hi = ci(avg)
                    signs = {np.sign(round(d, 6)) for d in deltas}
                    row[metric] = {
                        "per_seed": per_seed,
                        "seed_mean_base": float(np.mean([v["base"] for v in per_seed.values()])),
                        "seed_mean_treat": float(np.mean([v["treat"] for v in per_seed.values()])),
                        "seed_mean_delta": float(np.mean(deltas)),
                        "seed_mean_ci95": [lo, hi],
                        "seeds_agree_in_sign": len(signs) == 1 and 0 not in signs,
                        "supported": len(signs) == 1 and 0 not in signs and (lo > 0 or hi < 0),
                    }
                # Do per-sentence gains track how much of the reference the stems already contain?
                if to_english:
                    gains = np.mean([
                        np.array(sentence_chrfpp(read_lines(lang_runs[t][s]["dir"] / "test" / f"hyp.epoch{e:02d}.txt"), refs))
                        - np.array(sentence_chrfpp(read_lines(lang_runs[args.base][s]["dir"] / "test" / f"hyp.epoch{e:02d}.txt"), refs))
                        for s in pairs
                    ], axis=0)
                    row["gain_vs_stem_overlap_spearman"] = spearman(overlaps, gains.tolist())
                comp.append(row)
            # First test epoch after 0 at which the base comes within the treatment (seed-averaged CI includes 0).
            within = [r["epoch"] for r in comp if r["epoch"] > 0 and r["chrfpp"]["seed_mean_ci95"][0] <= 0 <= r["chrfpp"]["seed_mean_ci95"][1]]
            # Sensitivity: same comparison at the last test epoch with strictly cleaned hypotheses and references.
            strict = strict_comparison(refs, lang_runs, args.base, t, pairs, test_epochs[-1], idx) if to_english else None
            L["comparisons"][t] = {"by_epoch": comp, "base_first_within_ci_epoch": within[0] if within else None,
                                   "strict_reference_cleaning": strict}
        L["mean_stem_overlap_test"] = float(np.mean(overlaps)) if to_english else None
        out["languages"][lang] = L
        print(f"{lang}: done", flush=True)

    path = grid / args.out
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
