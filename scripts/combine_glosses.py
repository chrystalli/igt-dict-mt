"""Combined glosser K3: keep a word's Gemma gloss only where ByT5 agrees.

For every row both glossers wrote (same split, sentence and translation setting), each word keeps Gemma's analysis
when its English stems match ByT5's for that word (the 4-letter rule of the dictionary checks), or when neither
gloss has a stem (both give grammatical labels only). Every other word becomes ``?(word)``, the form Gemma's lookup
fallback already writes for unknown words. Rows whose word counts differ between the glossers become ``?`` for
every word. No model runs; the seed is the one both glossers used.

    python scripts/combine_glosses.py --language warlpiri --seed-size 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("IGT_DICT_MT_ROOT", str(ROOT))

from igt_dict_mt.glossing import _stem_match, _stems, join_interleaved  # noqa: E402
from igt_dict_mt.io import write_json  # noqa: E402
from igt_dict_mt.text import is_punct_token, strip_boundaries  # noqa: E402


def words(s: str) -> list[str]:
    return [w for w in s.split() if not is_punct_token(w)]


def agree(a: str, b: str) -> bool:
    """Two gloss words agree: some stem of one matches some stem of the other, or neither has a stem."""
    sa, sb = _stems(a), _stems(b)
    if not sa and not sb:
        return True
    return any(_stem_match(x, y) for x in sa for y in sb)


def combine_row(gemma: dict, byt5: dict) -> tuple[str, str, int, int]:
    """(segmentation, glosses, words kept, words) for one sentence."""
    gseg, ggl, bgl = words(gemma["segmentation"]), gemma["glosses"].split(), byt5["glosses"].split()
    n = len(gseg)
    if not (n == len(ggl) == len(bgl)):
        return " ".join(strip_boundaries(w) for w in gseg), " ".join("?" for _ in gseg), 0, n
    seg, gl, kept = [], [], 0
    for s, g, b in zip(gseg, ggl, bgl):
        if g != "?" and agree(g, b) and join_interleaved(s, g) is not None:
            seg.append(s)
            gl.append(g)
            kept += 1
        else:
            seg.append(strip_boundaries(s))
            gl.append("?")
    return " ".join(seg), " ".join(gl), kept, n


def read(path: Path) -> dict[tuple, dict]:
    out = {}
    for line in path.open(encoding="utf-8"):
        d = json.loads(line)
        out[(d["split"], d["uid"], d["translation_in_prompt"])] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", required=True, choices=["warlpiri", "japhug"])
    ap.add_argument("--seed-size", required=True, choices=["50", "100", "200"])
    ap.add_argument("--glosses-dir", type=Path, default=ROOT / "data" / "silver" / "glosses")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    n = args.seed_size
    gp, bp = args.glosses_dir / f"gemma_n{n}" / f"{args.language}.jsonl", args.glosses_dir / f"byt5_n{n}" / f"{args.language}.jsonl"
    gemma, byt5 = read(gp), read(bp)
    if set(gemma) != set(byt5):
        raise SystemExit(f"the glossers wrote different rows: {len(set(gemma) ^ set(byt5))} differ")
    setting = f"k3_n{n}"
    out_dir = args.glosses_dir / setting
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    rows = []
    for key in sorted(gemma, key=lambda k: (k[0], k[1], not k[2])):
        g, b = gemma[key], byt5[key]
        seg, gl, kept, total = combine_row(g, b)
        part = f"{key[0]}_{'with' if key[2] else 'without'}"
        counts[f"{part}_words"] += total
        counts[f"{part}_kept"] += kept
        rows.append({"uid": key[1], "split": key[0], "translation_in_prompt": key[2], "glosser": setting,
                     "output": " ".join(join_interleaved(s, x) or f"?({s})" for s, x in zip(seg.split(), gl.split())),
                     "segmentation": seg, "glosses": gl, "words_kept": kept, "words": total,
                     "gemma_fallback": g.get("fallback")})
    with (out_dir / f"{args.language}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {"glosser": setting, "language": args.language, "seed_size": n,
                "rule": "Gemma's word kept where its stems match ByT5's (4-letter rule) or neither has a stem; else ?(word)",
                "gemma": {"path": str(gp.relative_to(ROOT)), "sha256": hashlib.sha256(gp.read_bytes()).hexdigest()},
                "byt5": {"path": str(bp.relative_to(ROOT)), "sha256": hashlib.sha256(bp.read_bytes()).hexdigest()},
                "rows": len(rows), "counts": dict(counts),
                "kept_share": {k[:-5]: round(counts[k] / counts[k[:-5] + "_words"], 4)
                               for k in counts if k.endswith("_kept") and counts[k[:-5] + "_words"]}}
    write_json(out_dir / f"{args.language}.manifest.json", manifest)
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
