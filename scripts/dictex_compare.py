"""Dictionary example sentences as extra training pairs: the fixed reading.

Test and validation at the final epoch (20; step-matched arms 51-61), chrF++, seed means, paired bootstrap as scripts/phase_report.py (1000
resamples, seed 12345, a fresh generator per language and split). Supported = the three seeds agree in sign
and the 95% CI excludes 0; the bar is a supported gain of at least 7% of the baseline (10% highly deployable).

Usage (from the repo root):
    python scripts/dictex_compare.py --out experiments/runs/dictex_comparison.json
    python scripts/dictex_compare.py --langs teop --out experiments/runs/dictex_teop_comparison.json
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

RUNS = ROOT / "experiments" / "runs"
SEEDS = (1, 2, 3)
LANGS = ("kalamang", "palula", "sanzhi", "teop")

# arm name: (grid suffix, condition)
ARMS = {
    "r0": ("from_orig", "r0_english"), "r0+ex": ("from_ex", "r0_english"), "r0 steps": ("from_steps", "r0_english"),
    "r11": ("from_orig", "r11_english_pub_r7"), "r11+ex": ("from_ex", "r11_english_pub_r7"),
    "c0": ("to_orig", "c0_text"), "c0+ex": ("to_ex", "c0_text"), "c0 steps": ("to_steps", "c0_text"),
    "c11": ("to_orig", "c11_pub_c7_stems"), "c11+ex": ("to_ex", "c11_pub_c7_stems"),
    # Palula only
    "r0+ex notext": ("from_ex_notext", "r0_english"), "r11+ex notext": ("from_ex_notext", "r11_english_pub_r7"),
    "c0+ex notext": ("to_ex_notext", "c0_text"), "c11+ex notext": ("to_ex_notext", "c11_pub_c7_stems"),
    # Teop: the published dictionary is r10/c10, Kalamang's lookup rules
    "r10": ("from_orig", "r10_english_pub"), "r10+ex": ("from_ex", "r10_english_pub"),
    "c10": ("to_orig", "c10_pub_stems"), "c10+ex": ("to_ex", "c10_pub_stems"),
    "c7": ("to_c7", "c7_dict_stems"), "c7x": ("to_c7x", "c7_dict_stems"), "c7x notext": ("to_c7x_notext", "c7_dict_stems"),
}
COMPARISONS = [  # (baseline, treatment, role)
    ("r0", "r0+ex", "primary"), ("c0", "c0+ex", "primary"),
    ("r0 steps", "r0+ex", "content, not steps"), ("c0 steps", "c0+ex", "content, not steps"),
    ("r0", "r0 steps", "steps alone"), ("c0", "c0 steps", "steps alone"),
    ("r11", "r11+ex", "with dictionary"), ("c11", "c11+ex", "with dictionary"),
    ("r0", "r11", "dictionary alone"), ("c0", "c11", "dictionary alone"),
    ("r10", "r10+ex", "with dictionary"), ("c10", "c10+ex", "with dictionary"),
    ("r0", "r10", "dictionary alone"), ("c0", "c10", "dictionary alone"),
    ("r0", "r0+ex notext", "shared-text check"), ("c0", "c0+ex notext", "shared-text check"),
    ("r11", "r11+ex notext", "shared-text check"), ("c11", "c11+ex notext", "shared-text check"),
    ("c7", "c7x", "example glosses"), ("c7", "c7x notext", "example glosses, shared-text check"),
]


def final_hyp(d: Path) -> Path:
    """The last epoch's outputs: epoch 20, or the step-matched runs' 51-61."""
    return max(d.glob("hyp.epoch*.txt"), key=lambda f: int(f.stem.split("epoch")[1]))


def run_dir(lang: str, arm: str, seed: int) -> Path | None:
    grid, cond = ARMS[arm]
    d = RUNS / f"dictex_{lang}_{grid}" / f"{lang}_{cond}_s{seed}"
    return d if d.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--langs", nargs="+", default=list(LANGS))
    args = ap.parse_args()
    report: dict = {}
    for lang in args.langs:
        for split in ("test", "validation"):
            arms = {a for a in ARMS if all(run_dir(lang, a, s) for s in SEEDS)}
            refs = read_lines(run_dir(lang, "r0", 1) / split / "ref.txt")
            crefs = read_lines(run_dir(lang, "c0", 1) / split / "ref.txt")
            st = {}
            for a in arms:
                want = refs if ARMS[a][0].startswith("from") else crefs
                for s in SEEDS:
                    p = run_dir(lang, a, s)
                    assert read_lines(p / split / "ref.txt") == want, (p, split)
                    st[a, s] = pr.Stats("chrfpp", read_lines(final_hyp(p / split)), want)
            means = {a: float(np.mean([st[a, s].score for s in SEEDS])) for a in arms}
            rng = np.random.default_rng(12345)
            idx = {n: rng.integers(0, n, size=(1000, n)) for n in sorted({len(refs), len(crefs)})}
            rows = []
            for base, treat, role in COMPARISONS:
                if base not in arms or treat not in arms:
                    continue
                n = len(refs) if ARMS[base][0].startswith("from") else len(crefs)
                per = [st[treat, s].score - st[base, s].score for s in SEEDS]
                lo, hi = pr.ci(np.mean([st[treat, s].resampled(idx[n]) - st[base, s].resampled(idx[n])
                                        for s in SEEDS], axis=0))
                d = float(np.mean(per))
                sup = len({np.sign(round(x, 6)) for x in per}) == 1 and (lo > 0 or hi < 0)
                rel = d / means[base]
                verdict = ("highly deployable" if sup and rel >= 0.10 else "clears" if sup and rel >= 0.07
                           else "supported" if sup else "not supported")
                rows.append({"comparison": f"{treat} - {base}", "role": role, "diff": round(d, 2),
                             "rel": round(rel, 4), "ci": [round(lo, 2), round(hi, 2)],
                             "seeds": [round(x, 2) for x in per], "supported": bool(sup), "verdict": verdict})
            report.setdefault(lang, {})[split] = {"n": {"into_language": len(refs), "into_english": len(crefs)},
                                                  "means": {a: round(m, 2) for a, m in sorted(means.items())},
                                                  "comparisons": rows}
            print(f"\n{lang} {split} (n into language {len(refs)}, into English {len(crefs)})")
            print("  " + "  ".join(f"{a}={m:.1f}" for a, m in sorted(means.items())))
            for r in rows:
                print(f"  {r['comparison']:<22} {r['diff']:+6.2f} {r['rel']:+7.1%} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]"
                      f"  seeds {r['seeds']}  {r['verdict']:<17} ({r['role']})")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
