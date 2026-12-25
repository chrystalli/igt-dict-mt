"""Training splits capped at a project's size: at most N training pairs, validation and test unchanged.

    python scripts/build_cap_splits.py 800 japhug sanzhi fwe ulwa kalamang palula warlpiri

Writes data/cap<N>/<language>/{train,validation,test}.jsonl.gz. A language with N or fewer training pairs keeps
all of them. The capped training set is a fixed random sample (seed N, over the uids in sorted order), so it is the
same on every machine; validation and test are copied unchanged, so scores compare with the full-data runs.
"""
import sys

if {"-h", "--help"} & set(sys.argv[1:]):
    raise SystemExit(print(__doc__))

import random
import shutil
import sys
from pathlib import Path

from igt_dict_mt.data.examples import Example
from igt_dict_mt.io import read_jsonl, write_jsonl


def main(n: int, langs: list[str]) -> None:
    out_root = Path(f"data/cap{n}")
    for lang in langs:
        src = Path("data/splits") / lang
        out = out_root / lang
        out.mkdir(parents=True, exist_ok=True)
        train = [Example.from_dict(d) for d in read_jsonl(src / "train.jsonl.gz")]
        train.sort(key=lambda e: e.uid)
        keep = train if len(train) <= n else random.Random(n).sample(train, n)
        keep.sort(key=lambda e: e.uid)
        write_jsonl(out / "train.jsonl.gz", [e.to_dict() for e in keep])
        for split in ("validation", "test"):
            shutil.copyfile(src / f"{split}.jsonl.gz", out / f"{split}.jsonl.gz")
        print(f"{lang}: {len(keep)} of {len(train)} training pairs -> {out}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
