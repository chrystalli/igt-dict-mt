"""Japhug English -> target with the letter map (r2) against without it (r1).

Usage (from the repo root):
    python scripts/letter_map_compare.py experiments/runs/r1_from_english experiments/runs/r2_japhug_letters \
        experiments/runs/r2_japhug_letters/letter_map_comparison.json
Same paired bootstrap as scripts/phase_report.py (1000 resamples, seed 12345).
"""
import sys

if {"-h", "--help"} & set(sys.argv[1:]):
    raise SystemExit(print(__doc__))

import json, re, sys, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path[:0] = ["src", "scripts"]
import phase_report as pr
from igt_dict_mt.manifest import read_manifest

R1, R2, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
LANG, EPOCH, SEEDS = "japhug", 20, (1, 2, 3)
CONDS = ["r0_english", "r3_english_gloss", "r7_english_dict"]
RESTORED = set("ʰʑʐɴɢ")

def run_dir(grid, c, s):
    d = grid / f"{LANG}_{c}_s{s}"
    m = read_manifest(d)
    return d if m and m.get("status") == "complete" else None

def lines(p):
    return p.read_text(encoding="utf-8").splitlines()

def words(s):
    return [w for w in re.sub(r"[\[\]().,;:!?'\"`«»“”‘’…]", " ", s).split() if w]

rng = np.random.default_rng(12345)
out = {"epoch": EPOCH, "splits": {}}
for split in ("test", "validation"):
    refs = lines(R1 / f"{LANG}_r0_english_s1" / split / "ref.txt")
    idx = rng.integers(0, len(refs), size=(1000, len(refs))) if split == "test" else np.random.default_rng(12345).integers(0, len(refs), size=(1000, len(refs)))
    hyps, stats = {}, {}
    for g, grid in (("r1", R1), ("r2", R2)):
        for c in CONDS:
            for s in SEEDS:
                d = run_dir(grid, c, s)
                if d is None:
                    continue
                assert lines(d / split / "ref.txt") == refs, f"{d} has different references"
                hyps[g, c, s] = lines(d / split / f"hyp.epoch{EPOCH:02d}.txt")
                stats[g, c, s] = {m: pr.Stats(m, hyps[g, c, s], refs) for m in ("chrfpp", "bleu")}
    S = out["splits"][split] = {"n": len(refs), "scores": {}, "comparisons": {}, "letters": {}, "loops": {}}
    for (g, c, s), st in stats.items():
        S["scores"].setdefault(f"{g}/{c}", {})[s] = {m: round(v.score, 2) for m, v in st.items()}
    for k, v in S["scores"].items():
        v["mean"] = {m: round(float(np.mean([x[m] for x in v.values()])), 2) for m in ("chrfpp", "bleu")}

    def compare(a, b, name):
        pairs = [s for s in SEEDS if a + (s,) in stats and b + (s,) in stats]
        if not pairs:
            return
        boot, per = [], {}
        for s in pairs:
            ta, tb = stats[a + (s,)]["chrfpp"], stats[b + (s,)]["chrfpp"]
            boot.append(tb.resampled(idx) - ta.resampled(idx))
            per[s] = round(tb.score - ta.score, 2)
        lo, hi = pr.ci(np.mean(boot, axis=0))
        signs = {np.sign(round(d, 6)) for d in per.values()}
        mean = float(np.mean(list(per.values())))
        base = float(np.mean([stats[a + (s,)]["chrfpp"].score for s in pairs]))
        S["comparisons"][name] = {"seeds": pairs, "per_seed": per, "mean": round(mean, 2), "ci95": [round(lo, 2), round(hi, 2)],
                                  "relative": round(mean / base, 4), "base_mean": round(base, 2),
                                  "supported": len(signs) == 1 and 0 not in signs and (lo > 0 or hi < 0)}

    for g in ("r1", "r2"):
        for c in ("r3_english_gloss", "r7_english_dict"):
            compare((g, "r0_english"), (g, c), f"{g}: {c} - r0_english")
    for c in CONDS:
        compare(("r1", c), ("r2", c), f"map effect: {c} (r2 - r1)")

    # Exact words: all reference words, and words with a restored letter (multiset match per sentence)
    ref_w = [[unicodedata.normalize("NFC", w).lower() for w in words(r)] for r in refs]
    for (g, c, s), h in hyps.items():
        tot = Counter(); hit = Counter()
        for rw, hy in zip(ref_w, h):
            hw = Counter(unicodedata.normalize("NFC", w).lower() for w in words(hy))
            for w in rw:
                k = "restored" if set(w) & RESTORED else "other"
                tot[k] += 1
                if hw[w] > 0:
                    hit[k] += 1; hw[w] -= 1
        S["letters"].setdefault(f"{g}/{c}", {})[s] = {k: round(hit[k] / tot[k], 4) for k in tot} | {"n_restored_words": tot["restored"]}
        S["loops"].setdefault(f"{g}/{c}", {})[s] = sum(len(words(x)) > 3 * len(rw) + 5 for x, rw in zip(h, ref_w))
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for split, S in out["splits"].items():
    print(f"== {split} (n={S['n']})")
    for k, v in S["scores"].items():
        print(f"  {k:22} chrF++ {v['mean']['chrfpp']:5.1f}  BLEU {v['mean']['bleu']:5.1f}  seeds {[v[s]['chrfpp'] for s in SEEDS if s in v]}")
    for k, v in S["comparisons"].items():
        print(f"  {k:40} {v['mean']:+6.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] ({v['relative']:+.1%}) {'*' if v['supported'] else ''} seeds {v['per_seed']}")
    for k, v in S["letters"].items():
        print(f"  exact words {k:22} restored-letter words {[v[s]['restored'] for s in sorted(v)]} other {[v[s]['other'] for s in sorted(v)]}  (n restored {next(iter(v.values()))['n_restored_words']})")
    print("  loops", S["loops"])
