"""Compare any runs, arm against arm, with the paired bootstrap.

An arm is a label for one condition in one grid folder, optionally for one language only (``label@language``)
when languages take their baseline from different grids:

    python scripts/silver_compare.py --languages warlpiri,japhug \\
        --arm r0@warlpiri=experiments/runs/r1_from_english:r0_english \\
        --arm r0@japhug=experiments/runs/r2_japhug_letters:r0_english \\
        --arm r7_byt5_n50=experiments/runs/s_mix_byt5_n50:r7_english_dict \\
        --compare r7_byt5_n50-r0 --out experiments/runs/s_mix_byt5_n50/comparison.json

Runs are ``<grid>/<language>_<condition>_s<seed><suffix>`` (``grid:condition:suffix`` for swept runs), complete
only. An arm whose seeds live in more than one grid lists them with ``+`` (``gridA+gridB:condition:suffix``, e.g.
seed 1 in a sweep, seeds 2-3 in a seeds grid); a seed complete in two of them is an error. Test and validation at ``--epoch`` (20, the fixed reading), chrF++ and BLEU per seed and mean; a comparison
``A-B`` is A minus B, per seed and on the seed-averaged paired bootstrap (1000 resamples, seed 12345, a fresh
generator per language and split, as scripts/phase_report.py). ``supported``: all seeds agree in sign and the 95%
CI excludes 0. ``clears_bar``: supported, and the gain is at least 10% of B's mean (the success bar).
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
from igt_dict_mt.io import read_lines  # noqa: E402
from igt_dict_mt.manifest import read_manifest  # noqa: E402

BAR = pr.BAR


_ARM_RIGHT = re.compile(r"^(?P<grids>.+?):(?P<cond>[A-Za-z0-9_]+)(?::(?P<suffix>[^:/\\]*))?$")


def parse_arm(spec: str) -> tuple[str, str | None, list[Path], str, str]:
    """``label[@lang]=grid[+grid...]:condition[:suffix]`` -> (label, lang, grids, condition, suffix).

    Grid paths may carry a Windows drive letter (``D:/...``)."""
    left, right = spec.split("=", 1)
    label, _, lang = left.partition("@")
    m = _ARM_RIGHT.match(right)
    if not m:
        raise ValueError(f"cannot parse arm {spec!r}")
    grids = [Path(g) for g in m["grids"].split("+")]
    return label, lang or None, grids, m["cond"], m["suffix"] or ""


def words(s: str) -> list[str]:
    return [w for w in re.sub(r"[\[\]().,;:!?'\"`«»“”‘’…]", " ", s).split() if w]


def find_runs(grids: Path | list[Path], lang: str, cond: str, suffix: str, seeds: list[int]) -> dict[int, Path]:
    grids = [grids] if isinstance(grids, Path) else list(grids)
    out = {}
    for s in seeds:
        found = []
        for grid in grids:
            d = grid / f"{lang}_{cond}_s{s}{suffix}"
            m = read_manifest(d) if d.is_dir() else None
            if m and m.get("status") == "complete":
                found.append(d)
        if len(found) > 1:
            raise ValueError(f"seed {s} of {lang} {cond} is complete in more than one grid: {found}")
        if found:
            out[s] = found[0]
    return out


def compare(languages: list[str], arms: list[str], comparisons: list[str], epoch: int = 20,
            seeds: list[int] = (1, 2, 3)) -> dict:
    parsed = [parse_arm(a) for a in arms]
    out: dict = {"epoch": epoch, "seeds": list(seeds), "n_bootstrap": 1000, "bootstrap_seed": 12345, "bar": BAR,
                 "arms": arms, "languages": {}}
    for lang in languages:
        dirs: dict[tuple[str, int], Path] = {}
        for label, alang, grids, cond, suffix in parsed:
            if alang not in (None, lang):
                continue
            if any(k[0] == label for k in dirs):
                raise ValueError(f"arm {label} given twice for {lang}")
            for s, d in find_runs(grids, lang, cond, suffix, list(seeds)).items():
                dirs[label, s] = d
        if not dirs:
            continue
        L = out["languages"][lang] = {"runs": {f"{a}/s{s}": d.as_posix() for (a, s), d in sorted(dirs.items())},
                                      "splits": {}}
        for split in ("test", "validation"):
            refs = read_lines(next(iter(dirs.values())) / split / "ref.txt")
            stats = {}
            S = L["splits"][split] = {"n": len(refs), "scores": {}, "loops": {}, "comparisons": {}}
            ref_w = [words(r) for r in refs]
            for (a, s), d in sorted(dirs.items()):
                if read_lines(d / split / "ref.txt") != refs:
                    raise ValueError(f"{d} has different {split} references from the other arms")
                h = read_lines(d / split / f"hyp.epoch{epoch:02d}.txt")
                stats[a, s] = {m: pr.Stats(m, h, refs) for m in ("chrfpp", "bleu")}
                S["scores"].setdefault(a, {})[s] = {m: round(v.score, 2) for m, v in stats[a, s].items()}
                S["loops"].setdefault(a, {})[s] = sum(len(words(x)) > 3 * len(rw) + 5 for x, rw in zip(h, ref_w))
            for a, v in S["scores"].items():
                v["mean"] = {m: round(float(np.mean([x[m] for k, x in v.items() if k != "mean"])), 2)
                             for m in ("chrfpp", "bleu")}
            idx = np.random.default_rng(12345).integers(0, len(refs), size=(1000, len(refs)))
            for name in comparisons:
                a, b = name.split("-", 1)
                pairs = [s for s in seeds if (a, s) in stats and (b, s) in stats]
                if not pairs:
                    continue
                S["comparisons"][name] = {"seeds": pairs, **pr.seed_mean_comparison(
                    {s: (stats[a, s]["chrfpp"], stats[b, s]["chrfpp"]) for s in pairs}, idx, BAR)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--languages", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--compare", action="append", default=[])
    ap.add_argument("--epoch", type=int, default=20)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    res = compare(args.languages.split(","), args.arm, args.compare, args.epoch, [int(s) for s in args.seeds.split(",")])
    if args.out:
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for lang, L in res["languages"].items():
        for split, S in L["splits"].items():
            print(f"== {lang} {split} (n={S['n']})")
            for a, v in S["scores"].items():
                seeds = [v[s]["chrfpp"] for s in sorted(k for k in v if k != "mean")]
                print(f"  {a:24} chrF++ {v['mean']['chrfpp']:5.1f}  BLEU {v['mean']['bleu']:5.1f}  seeds {seeds}  "
                      f"loops {list(S['loops'][a].values())}")
            for name, c in S["comparisons"].items():
                flag = "*" if c["supported"] else " "
                bar = " clears the bar" if c["clears_bar"] else ""
                print(f"  {name:32} {c['mean']:+6.1f}{flag} [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}] "
                      f"({c['relative']:+.0%}) per seed {list(c['per_seed'].values())}{bar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
