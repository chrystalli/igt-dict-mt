"""Rescore the headline comparisons with stricter intervals (sensitivity check, no new runs).

Three 95% intervals for every comparison, all for the seed mean of (A - B) in test chrF++:

* ``sentence``: the project's reading. Test sentences are resampled with replacement, the
  same resample for every seed and arm (``default_rng(12345)``, 1000 resamples). Must reproduce the published
  intervals exactly; the script stops if it does not.
* ``group``: whole duplicate groups are resampled instead of single sentences (``Example.group``: sentences that
  share a surface form, translation or gloss line, or are near-identical; for cross-validation, groups of the
  fold files). Related test sentences move together, so the interval reflects how many independent items the
  test set really has.
* ``group_seed``: two levels. Each resample draws the groups as above and, independently for each arm, three
  seeds with replacement; the difference is mean over A's drawn seeds minus mean over B's drawn seeds. The
  interval then covers seed-to-seed spread as well as the test sample. With three seeds this is a rough
  estimate (a bootstrap over three values understates their spread), so it is reported beside the others.

Reading per interval: ``supported`` = all three seeds agree in sign and the interval excludes 0; ``clears bar``
= supported, above, and the seed-mean gain is at least 10% of B's seed mean.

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
N_BOOT = 1000
SEEDS = (1, 2, 3)


# ---------------------------------------------------------------- headline comparisons and their run folders
def _p(rel: str) -> Path:
    rel = rel.replace("\\", "/")
    return ROOT / rel if rel.startswith("experiments/") else RUNS / rel


def from_scores(path: str, lang: str, a: str, b: str) -> tuple[dict, dict]:
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    runs = d["languages"][lang]["runs"]
    return ({int(s): [_p(r)] for s, r in runs[a].items()}, {int(s): [_p(r)] for s, r in runs[b].items()})


def from_cv(path: str, lang: str, a: str, b: str, folds: int = 5) -> tuple[dict, dict]:
    arms = json.loads((ROOT / path).read_text(encoding="utf-8"))["arms"]

    def dirs(arm):
        prefix, cond = arms[arm].rsplit(":", 1)
        return {s: [ROOT / f"{prefix}_f{k}" / f"{lang}_{cond}_s{s}" for k in range(1, folds + 1)] for s in SEEDS}

    return dirs(a), dirs(b)


def by_grids(lang: str, cond: str, lr: str, seed_grids: dict[int, str]) -> dict:
    suffix = "" if lr == "5e-5" else "_learning_rate" + {"1e-4": "0.0001", "3e-4": "0.0003", "1e-3": "0.001"}[lr]
    return {s: [RUNS / g / f"{lang}_{cond}_s{s}{suffix}"] for s, g in seed_grids.items()}


def p3c(lang: str, cond: str, lr: str, later: str) -> dict:
    if lr == "5e-5":
        return by_grids(lang, cond, lr, {1: "p1_c0_vs_c3", 2: "p1_c0_vs_c3", 3: "p1_c0_vs_c3"})
    return by_grids(lang, cond, lr, {1: "p3c_rates_akan_hausa", 2: later, 3: later})


P7 = "experiments/phase7/scores.json"
PD1 = "experiments/pd1/scores.json"


def headline() -> list[dict]:
    """(section, label, language, published interval source, A runs, B runs)."""
    out = []

    def add(section, label, lang, a_b, published):
        a, b = a_b
        out.append({"section": section, "label": label, "language": lang, "a": a, "b": b, "published": published})

    for lang in ("warlpiri", "japhug"):
        r0 = "r0_600m_30ep" if lang == "japhug" else "r0_600m"
        for a, b, label in (("c3_600m", "c0_600m", "full IGT - text-only"),
                            ("c7_600m", "c0_600m", "dictionary stems - text-only"),
                            ("r7_600m", "r0_600m", "dictionary - English only"),
                            ("r8_600m", r0, "line first - English only")):
            add("600M, tuned rates (into English: c; into the language: r)", label, lang,
                from_scores(P7, lang, a, b), (P7, lang, f"{a}-{b}"))
    for lang, c0, c3, c7 in (("akan", ("1e-3", "p3c_seeds_akan_c0"), ("1e-4", "p3c_seeds_akan_c3"),
                              ("3e-4", "p3c_seeds_akan")),
                             ("hausa", ("3e-4", "p3c_seeds_hausa"), ("5e-5", None), ("1e-3", "p3c_seeds_hausa_c7"))):
        base = p3c(lang, "c0_text", *c0)
        add("Akan and Hausa, tuned rates (Phase 3c)", "full IGT - text-only", lang,
            (p3c(lang, "c3_full_igt", c3[0], c3[1]), base), ("experiments/phase3c/comparisons.json", lang, "c3_full_igt"))
        add("Akan and Hausa, tuned rates (Phase 3c)", "dictionary stems - text-only", lang,
            (p3c(lang, "c7_dict_stems", *c7), base), ("experiments/phase3c/comparisons.json", lang, "c7_dict_stems"))
    for lang in ("warlpiri", "japhug"):
        for a, b, label in (("c3_1p3b", "c0_1p3b", "full IGT - text-only"),
                            ("c7_1p3b", "c0_1p3b", "dictionary stems - text-only"),
                            ("r7_1p3b", "r0_1p3b", "dictionary - English only"),
                            ("r8_1p3b", "r0_1p3b", "line first - English only")):
            add("1.3B pilot", label, lang, from_scores(P7, lang, a, b), (P7, lang, f"{a}-{b}"))
    for lang in ("kalamang", "sanzhi"):
        for a, b, label in (("c2", "c0", "gold stems - text-only"),
                            ("c10", "c0", "published dictionary - text-only"),
                            ("c11", "c0", "combined dictionary - text-only"),
                            ("r10", "r0", "published dictionary turned round - English only"),
                            ("r11", "r0", "combined dictionary - English only")):
            add("Published dictionaries (step 2)", label, lang, from_scores(PD1, lang, a, b), (PD1, lang, f"{a}-{b}"))
    add("Cross-validation", "silver dictionary stems (Gemma, 100 seed) - text-only", "warlpiri",
        from_cv("experiments/cv/warlpiri.json", "warlpiri", "c7_silver", "c0"),
        ("experiments/cv/warlpiri.json", "warlpiri", "c7_silver-c0"))
    add("Cross-validation", "dictionary stems - text-only", "warlpiri",
        from_cv("experiments/cv/warlpiri.json", "warlpiri", "c7_gold", "c0"),
        ("experiments/cv/warlpiri.json", "warlpiri", "c7_gold-c0"))
    for a, label in (("r10", "published dictionary turned round - English only"),
                     ("r11", "combined dictionary - English only")):
        add("Cross-validation", label, "kalamang", from_cv("experiments/cv/kalamang.json", "kalamang", a, "r0"),
            ("experiments/cv/kalamang.json", "kalamang", f"{a}-r0"))
    return out


def published_ci(src) -> tuple[float, list[float]]:
    path, lang, key = src
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    if path.endswith("comparisons.json"):
        c = next(c for c in d if c["language"] == lang and c["split"] == "test" and c["subset"] == "full"
                 and c["input"] == key and c["base"] == "c0_text")["tuned"]
    elif "/cv/" in path:
        c = d["test"]["comparisons"][key]
    else:
        c = d["languages"][lang]["splits"]["test"]["comparisons"][key]
    return c["mean"], c["ci95"]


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


def score_one(c: dict) -> dict:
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

    pub_mean, pub_ci = published_ci(c["published"])
    if abs(pub_mean - round(mean, 2)) > 0.011 or [round(x, 2) for x in pub_ci] != sent["ci95"]:
        raise ValueError(f"{c['label']} {c['language']}: does not reproduce {pub_mean} {pub_ci}; got "
                         f"{mean:.2f} {sent['ci95']}")
    multi = sum(1 for u in ids if sum(1 for v in ids if gmap[v] == gmap[u]) > 1)
    return {"section": c["section"], "label": c["label"], "language": c["language"], "n": n, "groups": G,
            "in_shared_groups": multi, "per_seed": [round(x, 2) for x in per], "mean": round(mean, 2),
            "base_mean": round(base, 2), "relative": round(mean / base, 4), "sentence": sent, "group": grp,
            "group_seed": gs, "runs": {arm: {s: [str(p.relative_to(ROOT)).replace("\\", "/") for p in c[arm][s]]
                                             for s in SEEDS} for arm in ("a", "b")}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "rescore")
    args = ap.parse_args()
    res = []
    for c in headline():
        r = score_one(c)
        res.append(r)
        print(f"{r['language']:9} {r['label'][:44]:44} {r['mean']:+6.2f} ({r['relative']:+.0%}) n={r['n']:4} g={r['groups']:4} "
              f"| sent {r['sentence']['ci95']} {r['sentence']['class']:15} | grp {r['group']['ci95']} {r['group']['class']:15} "
              f"| grp+seed {r['group_seed']['ci95']} {r['group_seed']['class']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "strict.json").write_text(json.dumps({"n_bootstrap": N_BOOT, "sentence_rng": 12345, "group_rng": 54321,
                                                      "bar": BAR, "comparisons": res}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
