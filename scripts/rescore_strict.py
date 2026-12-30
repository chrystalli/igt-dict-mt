"""Rescore the headline comparisons with stricter intervals (sensitivity check, no new runs).

Three 95% intervals for every comparison, all for the seed mean of (A - B) in test chrF++:

* ``sentence``: the project's reading. Test sentences are resampled with replacement, the
  same resample for every seed and arm (``default_rng(12345)``, 1000 resamples). This is the published
  interval, so it is compared with ours (below).
* ``group``: whole duplicate groups are resampled instead of single sentences (``Example.group``: sentences that
  share a surface form, translation or gloss line, or are near-identical; for cross-validation, groups of the
  fold files). Related test sentences move together, so the interval reflects how many independent items the
  test set really has.
* ``group_seed``: two levels. Each resample draws the groups as above and, independently for each arm, three
  seeds with replacement; the difference is mean over A's drawn seeds minus mean over B's drawn seeds. The
  interval then covers seed-to-seed spread as well as the test sample. With three seeds this is a rough
  estimate (a bootstrap over three values understates their spread), so it is reported beside the others.

Reading per interval: ``supported`` = all three seeds agree in sign and the interval excludes 0; ``clears bar``
= supported, above, and the seed-mean gain is at least 7% of B's seed mean (``phase_report.BAR``).

The comparisons, the run folders each one reads and our result for each are listed in
``configs/headline_comparisons.json``. Train those runs first (phases 1, 2c, 3, 3b, 3c, 4b, 5b, 6a and 7a). A comparison whose
runs are not all there is skipped and named. Models you trained yourself will not give exactly our numbers, so a
difference is printed and recorded, not treated as an error; ``--exact`` makes it one (for our own outputs).

    python scripts/rescore_strict.py --out experiments/rescore
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("IGT_DICT_MT_ROOT", str(ROOT))

from igt_dict_mt.io import read_lines  # noqa: E402
from phase_report import BAR, Stats, ci  # noqa: E402

RUNS = ROOT / "experiments" / "runs"
COMPARISONS = ROOT / "configs" / "headline_comparisons.json"
N_BOOT = 1000
SEEDS = (1, 2, 3)


# ---------------------------------------------------------------- headline comparisons and their run folders
def headline() -> list[dict]:
    """The listed comparisons, each arm as {seed: [run folders]} (one folder, or one per cross-validation fold)."""
    listed = json.loads(COMPARISONS.read_text(encoding="utf-8"))
    return [{**c, **{arm: {int(s): [RUNS / r for r in runs] for s, runs in c[arm].items()} for arm in ("a", "b")}}
            for c in listed]


def missing_runs(c: dict) -> list[Path]:
    """The comparison's run folders that hold no test output."""
    return [d for arm in ("a", "b") for runs in c[arm].values() for d in runs if not list(d.glob("test/hyp.epoch*.txt"))]


# ---------------------------------------------------------------- data
def read(p: Path) -> list[str]:
    return read_lines(p)


def run_outputs(dirs: list[Path]) -> tuple[list[str], list[str], list[str]]:
    ids, refs, hyps = [], [], []
    for d in dirs:
        t = d / "test"
        hyp = sorted(t.glob("hyp.epoch*.txt"))[-1]
        i, r, h = read(t / "ids.txt"), read(t / "ref.txt"), read(hyp)
        if not (len(i) == len(r) == len(h)):
            raise ValueError(f"{d}: ids/ref/hyp lengths differ")
        ids += i
        refs += r
        hyps += h
    if len(dirs) > 1:  # pooled cross-validation folds, sorted by id as scripts/cv_compare.py
        ids, hyps, refs = map(list, zip(*sorted(zip(ids, hyps, refs))))
    return ids, refs, hyps


_GROUPS: dict[str, dict[str, str]] = {}


def groups_for(lang: str, cv: bool) -> dict[str, str]:
    key = f"{lang}:{'cv' if cv else 'split'}"
    if key not in _GROUPS:
        files = sorted((ROOT / "data" / "cv" / lang).glob(f"f*/{lang}/test.jsonl.gz")) if cv \
            else [ROOT / "data" / "splits" / lang / "test.jsonl.gz"]
        m = {}
        for f in files:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    m[r["uid"]] = f"{f.parent.parent.name}:{r['group']}"
        _GROUPS[key] = m
    return _GROUPS[key]


def weighted_scores(st: Stats, w: np.ndarray) -> np.ndarray:
    sums = w @ st.stats  # (B, k)
    return np.array([st.m._compute_score_from_stats(row.tolist()).score for row in sums])


# ---------------------------------------------------------------- reading
def reading(per_seed: list[float], mean: float, lo: float, hi: float, base: float) -> dict:
    signs = {np.sign(round(d, 6)) for d in per_seed}
    supported = len(signs) == 1 and 0 not in signs and (lo > 0 or hi < 0)
    clears = bool(supported and mean > 0 and mean / base >= BAR)
    cls = ("clears bar" if clears else "supported above" if supported and mean > 0
           else "supported below" if supported else "not supported")
    return {"ci95": [round(lo, 2), round(hi, 2)], "supported": supported, "clears_bar": clears, "class": cls}


def score_one(c: dict, exact: bool = False) -> dict:
    cv = c["section"] == "Cross-validation"
    outs = {}
    for arm in ("a", "b"):
        for s in SEEDS:
            outs[arm, s] = run_outputs(c[arm][s])
    ids, refs = outs["a", 1][0], outs["a", 1][1]
    for k, (i, r, _) in outs.items():
        if i != ids or r != refs:
            raise ValueError(f"{c['label']} {c['language']} {k}: test ids or references differ")
    st = {k: Stats("chrfpp", h, refs) for k, (_, _, h) in outs.items()}
    n = len(ids)
    per = [st["a", s].score - st["b", s].score for s in SEEDS]
    mean = float(np.mean(per))
    base = float(np.mean([st["b", s].score for s in SEEDS]))

    # sentence bootstrap, exactly as the published readings
    idx = np.random.default_rng(12345).integers(0, n, size=(N_BOOT, n))
    boot = np.mean([st["a", s].resampled(idx) - st["b", s].resampled(idx) for s in SEEDS], axis=0)
    sent = reading(per, mean, *ci(boot), base)

    # group bootstrap
    gmap = groups_for(c["language"], cv)
    missing = [u for u in ids if u not in gmap]
    if missing:
        raise ValueError(f"{c['label']} {c['language']}: {len(missing)} test ids without a group, e.g. {missing[:2]}")
    keys = sorted(set(gmap[u] for u in ids))
    gidx = np.array([keys.index(gmap[u]) for u in ids])
    G = len(keys)
    rng = np.random.default_rng(54321)
    draws = rng.integers(0, G, size=(N_BOOT, G))
    gcount = np.zeros((N_BOOT, G))
    np.add.at(gcount, (np.repeat(np.arange(N_BOOT), G), draws.ravel()), 1)
    w = gcount[:, gidx]  # (B, n) weight of every sentence in every resample
    ws = {k: weighted_scores(v, w) for k, v in st.items()}
    gboot = np.mean([ws["a", s] - ws["b", s] for s in SEEDS], axis=0)
    grp = reading(per, mean, *ci(gboot), base)

    # groups + seeds (independent seed draws per arm)
    sa = rng.integers(0, 3, size=(N_BOOT, 3))
    sb = rng.integers(0, 3, size=(N_BOOT, 3))
    A = np.stack([ws["a", s] for s in SEEDS], axis=1)  # (B, 3)
    B = np.stack([ws["b", s] for s in SEEDS], axis=1)
    rows = np.arange(N_BOOT)[:, None]
    gsboot = A[rows, sa].mean(1) - B[rows, sb].mean(1)
    gs = reading(per, mean, *ci(gsboot), base)

    pub = c["published"]
    same = abs(pub["mean"] - round(mean, 2)) <= 0.011 and pub["ci95"] == sent["ci95"]
    if exact and not same:
        raise ValueError(f"{c['label']} {c['language']}: does not reproduce {pub['mean']} {pub['ci95']}; got "
                         f"{mean:.2f} {sent['ci95']}")
    multi = sum(1 for u in ids if sum(1 for v in ids if gmap[v] == gmap[u]) > 1)
    return {"section": c["section"], "label": c["label"], "language": c["language"], "n": n, "groups": G,
            "in_shared_groups": multi, "per_seed": [round(x, 2) for x in per], "mean": round(mean, 2),
            "base_mean": round(base, 2), "relative": round(mean / base, 4), "sentence": sent, "group": grp,
            "group_seed": gs, "published": pub, "same_as_published": same, "runs": {arm: {s: [str(p.relative_to(ROOT)).replace("\\", "/") for p in c[arm][s]]
                                             for s in SEEDS} for arm in ("a", "b")}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "rescore")
    ap.add_argument("--exact", action="store_true", help="stop if a result differs from the published one")
    args = ap.parse_args()
    res, skipped = [], []
    for c in headline():
        if missing := missing_runs(c):
            skipped.append({"label": c["label"], "language": c["language"], "section": c["section"],
                            "missing_runs": [str(d.relative_to(ROOT)).replace("\\", "/") for d in missing]})
            print(f"{c['language']:9} {c['label'][:44]:44} skipped: {len(missing)} runs missing, e.g. "
                  f"{skipped[-1]['missing_runs'][0]}", flush=True)
            continue
        r = score_one(c, args.exact)
        res.append(r)
        print(f"{r['language']:9} {r['label'][:44]:44} {r['mean']:+6.2f} ({r['relative']:+.0%}) n={r['n']:4} g={r['groups']:4} "
              f"| sent {r['sentence']['ci95']} {r['sentence']['class']:15} | grp {r['group']['ci95']} {r['group']['class']:15} "
              f"| grp+seed {r['group_seed']['ci95']} {r['group_seed']['class']}"
              + ("" if r["same_as_published"] else f" | ours: {r['published']['mean']:+.2f} {r['published']['ci95']}"),
              flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "strict.json").write_text(json.dumps({"n_bootstrap": N_BOOT, "sentence_rng": 12345, "group_rng": 54321,
                                                      "bar": BAR, "comparisons": res, "skipped": skipped}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
