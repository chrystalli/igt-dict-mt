"""Check rebuilt data against ``data/checksums.json``.

The corpora are not redistributed here. The checksums are of the rows the experiments used, so a rebuilt
split that matches is the same split, sentence for sentence and in the same order.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from .paths import resolve


def content_sha256(path) -> str:
    """Hash of the rows, whatever the order of their fields. ``gloss_source: gold`` is the default and may be absent."""
    data = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        data = gzip.decompress(data)
    if not str(path).endswith(".jsonl.gz"):
        return hashlib.sha256(data).hexdigest()
    h = hashlib.sha256()
    for line in data.splitlines():
        row = json.loads(line)
        if row.get("gloss_source") == "gold":
            del row["gloss_source"]
        h.update(json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n")
    return h.hexdigest()


def verify_splits(root: str = "data") -> int:
    """Print one line per set of files; returns 1 if any file that exists differs."""
    expected = json.loads(resolve("data/checksums.json").read_text(encoding="utf-8"))
    differ = 0
    for folder, files in expected.items():
        have = {f: resolve(root) / folder / f for f in files}
        found = {f: p for f, p in have.items() if p.exists()}
        bad = [f for f, p in found.items() if content_sha256(p) != files[f]]
        differ += len(bad)
        state = "not built" if not found else f"DIFFERS: {', '.join(bad)}" if bad else \
            "ok" if len(found) == len(files) else f"ok, {len(files) - len(found)} files missing"
        print(f"{folder:<56} {state}")
    return 1 if differ else 0
