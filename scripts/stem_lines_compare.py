"""English -> target with minority-stem gloss lines against the earlier inputs.

r4 reads English + the gold minority-stem line (a ceiling); r8 reads English only and writes the line, " // ",
then the sentence (only the sentence is scored). Baselines: r0 (English only), r3 (gold line with English
stems) and r7 (training-gloss dictionary), from each language's own baseline grid. phase_report.py cannot do
this in one call: both baseline grids hold Japhug r0 runs (with and without the letter map).

Usage (from the repo root):
    python scripts/stem_lines_compare.py experiments/runs/r4_minority_gloss experiments/runs/r8_two_step \\
        --base japhug=experiments/runs/r2_japhug_letters --base warlpiri=experiments/runs/r1_from_english \\
        --out experiments/runs/r8_two_step/stem_lines_comparison.json

Test and validation at epoch 20, the fixed reading. Same paired bootstrap as scripts/phase_report.py (1000
resamples, seed 12345, a fresh generator for each language and split). r8 diagnostics: outputs without the
separator; chrF++ of its predicted lines against the gold lines (target.txt); whether its sentences follow its
lines (chrF++ of each sentence against the stems of its own line and of the gold line); looping outputs.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import phase_report as pr  # noqa: E402
from igt_dict_mt.glosses import stems  # noqa: E402
from igt_dict_mt.io import read_lines  # noqa: E402
from igt_dict_mt.manifest import read_manifest  # noqa: E402

EPOCH, SEEDS, SEP = 20, (1, 2, 3), " // "
BASE_CONDS = ("r0_english", "r3_english_gloss", "r7_english_dict")
NEW_CONDS = ("r4_minority_gloss", "r8_two_step")
COMPARISONS = {  # name: (base, treatment)
    "r8 - r0": ("r0_english", "r8_two_step"),  # the success test
    "r4 - r0": ("r0_english", "r4_minority_gloss"),  # the ceiling
    "r4 - r8": ("r8_two_step", "r4_minority_gloss"),  # what a better line predictor could still add
    "r4 - r3": ("r3_english_gloss", "r4_minority_gloss"),  # minority vs English stems, both oracles
    "r8 - r7": ("r7_english_dict", "r8_two_step"),  # the two inputs usable on new text
}


def words(s: str) -> list[str]:
    return [w for w in re.sub(r"[\[\]().,;:!?'\"`«»“”‘’…]", " ", s).split() if w]


def split_output(s: str) -> tuple[str | None, str]:
    """(line, sentence); line is None when the separator is missing (the whole output is the sentence)."""
    if SEP not in s:
        return None, s
    line, sentence = s.rsplit(SEP, 1)
    return line, sentence


def line_stems(line: str | None) -> str:
    return " ".join(stems([w for w in (line or "").split(" / ") if w.strip()]))


def run_dir(grid: Path, lang: str, cond: str, seed: int) -> Path | None:
    d = grid / f"{lang}_{cond}_s{seed}"
    m = read_manifest(d) if d.is_dir() else None
    return d if m and m.get("status") == "complete" else None


def chrf(hyps: list[str], refs: list[str]) -> float:
    return round(pr.Stats("chrfpp", hyps, refs).score, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grids", type=Path, nargs="+", help="grid folders holding the r4 and r8 runs")
    ap.add_argument("--base", action="append", required=True, help="language=grid folder with its r0/r3/r7 runs")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    bases = {k: Path(v) for k, v in (b.split("=", 1) for b in args.base)}

    out: dict = {"epoch": EPOCH, "seeds": list(SEEDS), "n_bootstrap": 1000, "bootstrap_seed": 12345,
                 "grids": [g.name for g in args.grids], "base_grids": {k: v.name for k, v in bases.items()},
                 "languages": {}}
    for lang, base_grid in bases.items():
        dirs = {}
        for c in BASE_CONDS:
            for s in SEEDS:
                if (d := run_dir(base_grid, lang, c, s)):
                    dirs[c, s] = d
        for c in NEW_CONDS:
            for s in SEEDS:
                found = [d for g in args.grids if (d := run_dir(g, lang, c, s))]
                if len(found) > 1:
                    raise ValueError(f"{lang} {c} s{s} in more than one grid")
                if found:
                    dirs[c, s] = found[0]
        L = out["languages"][lang] = {"runs": {f"{c}/s{s}": str(d.relative_to(d.parents[2])).replace("\\", "/")
                                               for (c, s), d in dirs.items()}, "splits": {}}
        for split in ("test", "validation"):
            refs = read_lines(next(iter(dirs.values())) / split / "ref.txt")
            hyps, stats = {}, {}
            for (c, s), d in dirs.items():
                if read_lines(d / split / "ref.txt") != refs:
                    raise ValueError(f"{d} has different {split} references")
                hyps[c, s] = read_lines(d / split / f"hyp.epoch{EPOCH:02d}.txt")
                stats[c, s] = {m: pr.Stats(m, hyps[c, s], refs) for m in ("chrfpp", "bleu")}
            S = L["splits"][split] = {"n": len(refs), "scores": {}, "comparisons": {}, "loops": {}, "mean_words": {},
                                      "r8": {}}
            for (c, s), st in sorted(stats.items()):
                S["scores"].setdefault(c, {})[s] = {m: round(v.score, 2) for m, v in st.items()}
            for c, v in S["scores"].items():
                v["mean"] = {m: round(float(np.mean([x[m] for x in v.values()])), 2) for m in ("chrfpp", "bleu")}
            ref_w = [words(r) for r in refs]
            S["mean_words"]["reference"] = round(float(np.mean([len(w) for w in ref_w])), 2)
            for (c, s), h in sorted(hyps.items()):
                S["loops"].setdefault(c, {})[s] = sum(len(words(x)) > 3 * len(rw) + 5 for x, rw in zip(h, ref_w))
                S["mean_words"].setdefault(c, {})[s] = round(float(np.mean([len(words(x)) for x in h])), 2)

            idx = np.random.default_rng(12345).integers(0, len(refs), size=(1000, len(refs)))
            for name, (a, b) in COMPARISONS.items():
                pairs = [s for s in SEEDS if (a, s) in stats and (b, s) in stats]
                if not pairs:
                    continue
                boot, per = [], {}
                for s in pairs:
                    ta, tb = stats[a, s]["chrfpp"], stats[b, s]["chrfpp"]
                    boot.append(tb.resampled(idx) - ta.resampled(idx))
                    per[s] = round(tb.score - ta.score, 2)
                lo, hi = pr.ci(np.mean(boot, axis=0))
                signs = {np.sign(round(d, 6)) for d in per.values()}
                mean = float(np.mean(list(per.values())))
                base = float(np.mean([stats[a, s]["chrfpp"].score for s in pairs]))
                S["comparisons"][name] = {
                    "base": a, "treat": b, "seeds": pairs, "per_seed": per, "mean": round(mean, 2),
                    "ci95": [round(lo, 2), round(hi, 2)], "relative": round(mean / base, 4), "base_mean": round(base, 2),
                    "supported": len(signs) == 1 and 0 not in signs and (lo > 0 or hi < 0)}

            # r8: its own lines, and whether its sentences follow them.
            gold = [split_output(t) for t in read_lines(next(d for (c, _), d in dirs.items() if c == "r8_two_step")
                                                       / split / "target.txt")] if any(c == "r8_two_step" for c, _ in dirs) else []
            if gold:
                gold_lines = [g[0] or "" for g in gold]
                gold_stems = [line_stems(g[0]) for g in gold]
                S["r8"]["gold_sentence_vs_gold_line_stems"] = chrf([g[1] for g in gold], gold_stems)
                S["r8"]["gold_line_stems_vs_reference"] = chrf(gold_stems, refs)
                for s in SEEDS:
                    if ("r8_two_step", s) not in dirs:
                        continue
                    outs = [split_output(o) for o in read_lines(dirs["r8_two_step", s] / split / f"out.epoch{EPOCH:02d}.txt")]
                    own_stems = [line_stems(o[0]) for o in outs]
                    sents = [o[1] for o in outs]
                    S["r8"][s] = {
                        "no_separator": sum(o[0] is None for o in outs),
                        "line_chrfpp": chrf([o[0] or "" for o in outs], gold_lines),
                        "line_words_match_gold": round(float(np.mean([len((o[0] or "").split(" / ")) == len(g.split(" / "))
                                                                      for o, g in zip(outs, gold_lines)])), 4),
                        "own_line_stems_vs_reference": chrf(own_stems, refs),
                        "sentence_vs_own_line_stems": chrf(sents, own_stems),
                        "sentence_vs_gold_line_stems": chrf(sents, gold_stems),
                    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    for lang, L in out["languages"].items():
        for split, S in L["splits"].items():
            print(f"== {lang} {split} (n={S['n']}, reference words {S['mean_words']['reference']})")
            for c, v in S["scores"].items():
                print(f"  {c:20} chrF++ {v['mean']['chrfpp']:5.1f}  BLEU {v['mean']['bleu']:5.1f}  "
                      f"seeds {[v[s]['chrfpp'] for s in SEEDS if s in v]}  loops {list(S['loops'][c].values())}  "
                      f"words {list(S['mean_words'][c].values())}")
            for k, v in S["comparisons"].items():
                print(f"  {k:8} {v['mean']:+6.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] ({v['relative']:+.1%})"
                      f" {'*' if v['supported'] else ' '} seeds {v['per_seed']}")
            for k, v in S["r8"].items():
                print(f"  r8 {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
