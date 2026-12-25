"""Leak-free cross-validation folds for one language.

Pools the language's train, validation and test splits (``data/splits/<language>``), keeps their duplicate
groups (``Example.group``), and gives every group one test fold (``splits.assign_folds``). For fold k the
fold's sentences are test; whole groups from the rest fill validation up to the original validation size;
the rest is training (``splits.fold_splits``). Related sentences that still straddle a fold's splits
(the same search as the split audit) merge their groups and every fold is reassigned, as in
``data/build.py``. Every sentence is a test sentence exactly once.

Writes ``<out-dir>/<language>/f<k>/<language>/{train,validation,test}.jsonl.gz`` (a ``splits_dir`` for runs)
and ``<out-dir>/<language>/folds.json`` (sizes, overlap audits, file hashes, test uids per fold).

    python scripts/build_cv_folds.py --language warlpiri --folds 5
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("IGT_DICT_MT_ROOT", str(ROOT))

from igt_dict_mt.data.examples import Example  # noqa: E402
from igt_dict_mt.data.splits import (  # noqa: E402
    SPLITS, UnionFind, assign_folds, audit_overlap, cross_split_pairs, fold_splits, overlap_is_clean,
)
from igt_dict_mt.io import read_jsonl, write_json, write_jsonl  # noqa: E402

THRESHOLD = 0.9  # the split builder's fuzzy threshold (data/splits/<language>/split_report.json)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "cv")
    args = ap.parse_args()

    src = {s: [Example.from_dict(d) for d in read_jsonl(args.splits_dir / args.language / f"{s}.jsonl.gz")]
           for s in SPLITS}
    n_validation = len(src["validation"])
    examples = sorted((e for s in SPLITS for e in src[s]), key=lambda e: e.uid)
    assert len({e.uid for e in examples}) == len(examples), "duplicate uids across the splits"
    groups = [e.group for e in examples]
    assert all(g is not None for g in groups), "examples without a group id"

    merges = 0
    for attempt in range(10):
        folds = assign_folds(groups, k=args.folds, seed=args.seed)
        per_fold = [fold_splits(groups, folds, k, n_validation=n_validation, seed=args.seed + k)
                    for k in range(args.folds)]
        leaks = set().union(*(cross_split_pairs(examples, sp, THRESHOLD) for sp in per_fold))
        if not leaks:
            break
        merges += len(leaks)
        uf = UnionFind(max(groups) + 1)
        for i, j in leaks:
            uf.union(groups[i], groups[j])
        groups = [uf.find(g) for g in groups]
    else:
        raise RuntimeError("related sentences still straddle a fold's splits after 10 reassignments")

    out = args.out_dir / args.language
    report = {"language": args.language, "folds": args.folds, "seed": args.seed, "fuzzy_threshold": THRESHOLD,
              "n_examples": len(examples), "n_groups": len(set(groups)), "post_assignment_merges": merges,
              "n_validation_target": n_validation, "source": {s: sha256(args.splits_dir / args.language /
                                                                        f"{s}.jsonl.gz") for s in SPLITS},
              "fold": {}}
    for k, sp in enumerate(per_fold):
        by = {s: [] for s in SPLITS}
        for e, s in zip(examples, sp):
            d = e.to_dict()
            d["split"] = s
            by[s].append(Example.from_dict(d))
        audits = {"test_vs_train": audit_overlap(by["train"], by["test"], fuzzy_threshold=THRESHOLD),
                  "validation_vs_train": audit_overlap(by["train"], by["validation"], fuzzy_threshold=THRESHOLD),
                  "test_vs_validation": audit_overlap(by["validation"], by["test"], fuzzy_threshold=THRESHOLD)}
        if not all(overlap_is_clean(a) for a in audits.values()):
            raise RuntimeError(f"fold {k + 1}: overlap audit not clean: {audits}")
        d = out / f"f{k + 1}" / args.language
        files = {}
        for s in SPLITS:
            p = d / f"{s}.jsonl.gz"
            write_jsonl(p, (e.to_dict() for e in by[s]))
            files[s] = {"n": len(by[s]), "sha256": sha256(p)}
        report["fold"][f"f{k + 1}"] = {"splits": files, "audit": audits,
                                       "test_uids": [e.uid for e in by["test"]]}
    tests = [u for f in report["fold"].values() for u in f["test_uids"]]
    assert sorted(tests) == sorted(e.uid for e in examples), "every sentence must be tested exactly once"
    write_json(out / "folds.json", report)
    for k, f in report["fold"].items():
        print(k, {s: v["n"] for s, v in f["splits"].items()})
    print("groups", report["n_groups"], "merges", merges)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
