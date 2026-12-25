"""Word features through embeddings: the fixed reading.

Test and validation at epoch 20, chrF++, seed means, paired bootstrap as scripts/phase_report.py (1000 resamples,
seed 12345, a fresh generator per language, direction and split). Supported = the three seeds agree in sign and the
95% CI excludes 0. The bar is a supported gain of at least 7% of the baseline (10% highly deployable, or a strong
diagnostic for Translator's-tool and gold inputs).

- Primary: each embedding condition minus the inline condition with the same information (`e - inline`).
  superior = supported above and validation agreeing in sign; inferior = supported below; level = not supported.
- Use: each condition against its text-only baseline (`c0` into English, `r0` into the language), and the
  embedding conditions into English also against `e0` (the features alone, the text held fixed).
- Mechanism: `e0 - c0`, `e25 - e2` beside `c3 - c2`; source tokens per training sentence and training seconds per
  run; trained projection norms; share of test words with a feature.
- Stability: a run whose validation chrF++ at epoch 20 is more than 5 points below its `e0`/`r0` seed counterpart.

Usage (from the repo root):
    python scripts/phase6_compare.py --out experiments/runs/p6_comparison.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import phase_report as pr  # noqa: E402
from igt_dict_mt.io import read_lines  # noqa: E402

RUNS = ROOT / "experiments" / "runs"
SEEDS = (1, 2, 3)
EPOCH = 20
COLLAPSE = 5.0

COND = {  # short name: condition id
    "c0": "c0_text", "c2": "c2_lexical", "c3": "c3_full_igt", "c5": "c5_grammar_only", "c7": "c7_dict_stems",
    "c10": "c10_pub_stems", "c11": "c11_pub_c7_stems", "e0": "e0_words", "e2": "e2_gold_stems",
    "e5": "e5_labels", "e25": "e25_gloss", "e7": "e7_dict_stems", "e10": "e10_pub_stems", "e11": "e11_pub_c7_stems",
    "r0": "r0_english", "r7": "r7_english_dict", "r10": "r10_english_pub", "r11": "r11_english_pub_r7",
    "er7": "er7_english_dict", "er10": "er10_english_pub", "er11": "er11_english_pub_r7",
}
# (language, direction): arms
ARMS = {
    ("warlpiri", "to_english"): ["c0", "c2", "c3", "c5", "c7", "e0", "e2", "e5", "e25", "e7"],
    ("japhug", "to_english"): ["c0", "c2", "c3", "c5", "c7", "e0", "e2", "e5", "e25", "e7"],
    ("kalamang", "to_english"): ["c0", "c10", "c11", "e0", "e10", "e11"],
    ("warlpiri", "from_english"): ["r0", "r7", "er7"],
    ("japhug", "from_english"): ["r0", "r7", "er7"],
    ("kalamang", "from_english"): ["r0", "r10", "r11", "er10", "er11"],
}
INLINE = {"e0": "c0", "e2": "c2", "e5": "c5", "e25": "c3", "e7": "c7", "e10": "c10", "e11": "c11",
          "er7": "r7", "er10": "r10", "er11": "r11"}
KIND = {"e0": "control", "e2": "upper bound", "e5": "upper bound", "e25": "upper bound", "e7": "Translator's tool",
        "e10": "deployable", "e11": "Translator's tool", "er7": "Translator's tool", "er10": "deployable",
        "er11": "Translator's tool"}
for _c, _i in list(KIND.items()):
    if _c in INLINE:
        KIND[INLINE[_c]] = _i


def index_runs() -> dict[tuple[str, str, int], Path]:
    """(language, condition id, seed) -> run directory, over the p6_* grids except the rate grids."""
    out = {}
    for d in sorted(RUNS.glob("p6_*/*_s[0-9]")):
        if d.parent.name.startswith("p6_rates_"):
            continue
        m = re.fullmatch(r"([a-z]+)_(.+)_s(\d)", d.name)
        key = (m.group(1), m.group(2), int(m.group(3)))
        assert key not in out, (key, d, out.get(key))
        out[key] = d
    return out


def manifest(d: Path) -> dict:
    return yaml.safe_load((d / "manifest.yaml").read_text(encoding="utf-8"))


def train_seconds(d: Path) -> float | None:
    m = re.search(r"'train_runtime': ([0-9.]+)", (d / "train.log").read_text(encoding="utf-8", errors="replace"))
    return float(m.group(1)) if m else None


def compare(st, means, base, treat, n, idx) -> dict:
    per = [st[treat, s].score - st[base, s].score for s in SEEDS]
    lo, hi = pr.ci(np.mean([st[treat, s].resampled(idx) - st[base, s].resampled(idx) for s in SEEDS], axis=0))
    d = float(np.mean(per))
    sup = len({np.sign(round(x, 6)) for x in per}) == 1 and (lo > 0 or hi < 0)
    rel = d / means[base]
    return {"comparison": f"{treat} - {base}", "diff": round(d, 2), "rel": round(rel, 4),
            "ci": [round(lo, 2), round(hi, 2)], "seeds": [round(x, 2) for x in per], "supported": bool(sup),
            "n": n}


def verdict_use(r: dict, kind: str) -> str:
    if not r["supported"]:
        return "within noise" if abs(r["rel"]) <= 0.03 else "not supported"
    if r["diff"] < 0:
        return "supported, lower"
    if r["rel"] >= 0.10:
        return "highly deployable" if kind == "deployable" else (
            "upper bound, 10% or more" if kind == "upper bound" else "strong diagnostic")
    return "clears the bar" if r["rel"] >= 0.07 else "supported, under the bar"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    runs = index_runs()
    report: dict = {"epoch": EPOCH, "n_bootstrap": 1000, "bootstrap_seed": 12345, "bar": pr.BAR,
                    "rate_choice": json.loads((RUNS / "p6_rate_choice.json").read_text(encoding="utf-8"))["rates"],
                    "groups": {}}
    for (lang, direction), arms in ARMS.items():
        group = {}
        base = "c0" if direction == "to_english" else "r0"
        for split in ("test", "validation"):
            dirs = {(a, s): runs[lang, COND[a], s] for a in arms for s in SEEDS}
            refs = read_lines(dirs[base, 1] / split / "ref.txt")
            st = {}
            for (a, s), d in dirs.items():
                assert read_lines(d / split / "ref.txt") == refs, (d, split)
                assert manifest(d).get("status") == "complete", d
                st[a, s] = pr.Stats("chrfpp", read_lines(d / split / f"hyp.epoch{EPOCH:02d}.txt"), refs)
            means = {a: float(np.mean([st[a, s].score for s in SEEDS])) for a in arms}
            n = len(refs)
            idx = np.random.default_rng(12345).integers(0, n, size=(1000, n))
            rows = []
            for e, inline in INLINE.items():
                if e in arms and inline in arms:
                    rows.append({**compare(st, means, inline, e, n, idx), "role": "embedding - inline", "kind": KIND[e]})
            for a in arms:
                if a != base:
                    r = compare(st, means, base, a, n, idx)
                    rows.append({**r, "role": "against baseline", "kind": KIND.get(a, "control"),
                                 "verdict": verdict_use(r, KIND.get(a, "control"))})
            if "e0" in arms:
                for a in arms:
                    if a.startswith("e") and a != "e0":
                        rows.append({**compare(st, means, "e0", a, n, idx), "role": "features alone", "kind": KIND[a]})
            if "e25" in arms:
                rows.append({**compare(st, means, "e2", "e25", n, idx), "role": "labels on stems, embedding", "kind": ""})
                rows.append({**compare(st, means, "c2", "c3", n, idx), "role": "labels on stems, inline", "kind": ""})
            group[split] = {"n": n, "means": {a: round(m, 2) for a, m in means.items()},
                            "per_seed": {a: [round(st[a, s].score, 2) for s in SEEDS] for a in arms},
                            "comparisons": rows}
        # primary verdicts: test supported + validation sign
        val = {r["comparison"]: r for r in group["validation"]["comparisons"]}
        for r in group["test"]["comparisons"]:
            v = val[r["comparison"]]
            r["validation_diff"] = v["diff"]
            r["validation_supported"] = v["supported"]
            if r["role"] == "embedding - inline":
                same = np.sign(v["diff"]) == np.sign(r["diff"])
                r["verdict"] = ("superior" if r["supported"] and r["diff"] > 0 and same else
                                "superior on test only" if r["supported"] and r["diff"] > 0 else
                                "inferior" if r["supported"] else "level")
                if r["verdict"] == "superior" and r["rel"] >= pr.BAR:
                    r["verdict"] += ", clears the bar over inline"
        # mechanism and stability
        mech = {}
        for a in arms:
            ms = [manifest(runs[lang, COND[a], s]) for s in SEEDS]
            ntrain = ms[0]["sizes"]["train"] if "sizes" in ms[0] else None
            tok = [m["tokens_per_epoch"]["src"] for m in ms]
            f = ms[0].get("features") or {}
            mech[a] = {
                "src_tokens_per_epoch": tok[0],
                "train_seconds": [train_seconds(runs[lang, COND[a], s]) for s in SEEDS],
                "feature_learning_rate": f.get("feature_learning_rate"),
                "test_share_with_stem_feature": (f.get("coverage") or {}).get("test", {}).get("share_with_stem_feature"),
                "test_share_with_known_atom": (f.get("coverage") or {}).get("test", {}).get("share_with_known_atom"),
                "trained_norms": [m.get("features", {}).get("trained_norms") for m in ms] if f else None,
            }
        ctrl = "e0" if direction == "to_english" else "r0"
        collapsed = []
        for a in arms:
            if a.startswith("e") and a != "e0":
                for i, s in enumerate(SEEDS):
                    gap = group["validation"]["per_seed"][ctrl][i] - group["validation"]["per_seed"][a][i]
                    if gap > COLLAPSE:
                        collapsed.append({"arm": a, "seed": s, "below_control": round(gap, 2)})
        group["mechanism"] = mech
        group["collapsed"] = collapsed
        report["groups"][f"{lang} {direction}"] = group
        print(f"\n== {lang} {direction}  test n={group['test']['n']}")
        print("  " + "  ".join(f"{a}={m:.2f}" for a, m in group["test"]["means"].items()))
        for r in group["test"]["comparisons"]:
            print(f"  {r['role']:<27} {r['comparison']:<11} {r['diff']:+6.2f} {r['rel']:+7.1%} "
                  f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] seeds {r['seeds']} val {r['validation_diff']:+.2f}"
                  f"{'*' if r['validation_supported'] else ''}  {r.get('verdict', '')}")
        for a, m in mech.items():
            print(f"  {a:<5} src tokens/epoch {m['src_tokens_per_epoch']:>7}  train s {m['train_seconds']}"
                  + (f"  flr {m['feature_learning_rate']} stem {m['test_share_with_stem_feature']} "
                     f"atom {m['test_share_with_known_atom']}" if m['feature_learning_rate'] else ""))
        print("  collapsed:", collapsed or "none")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
