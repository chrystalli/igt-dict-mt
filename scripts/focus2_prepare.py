"""Focus 2: line up eBible verses with English, check letters against NLLB's tokenizer, and build splits.

Reads the eBible corpus files (BibleNLP/ebible ``corpus/*.txt`` plus ``metadata/vref.txt``)
from ``--ebible-dir`` and writes, to ``--out-dir``:

- ``letters.json``: per language, the letters NLLB's tokenizer loses, a letter map that
  swaps each for one it keeps, and the best possible chrF++ without and with the map.
- ``splits.json``: book-level train / validation / test splits as verse references.

No verse text is written: two of the texts are CC BY-ND, so the repository keeps only
references and counts. Rebuild the text from the eBible files with the references.

    python scripts/focus2_prepare.py --ebible-dir <dir> --out-dir data/focus2
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from igt_dict_mt.charmap import CharMap, check_absent, letters_lost_in_words, roundtrip_report, tokenizer_roundtrip  # noqa: E402

ENGLISH = "eng-engwebp.txt"   # World English Bible, public domain
LANGUAGES = {
    "beami": {"file": "beo-beo.txt", "glottocode": "beam1240", "licence": "CC BY-SA 4.0"},
    "kamano": {"file": "kbq-kbq.txt", "glottocode": "kama1370", "licence": "CC BY-SA 4.0"},
    "achi": {"file": "acr-acrNNT.txt", "glottocode": "achi1256", "licence": "CC BY-ND 4.0"},
    "western_apache": {"file": "apw-apwNT.txt", "glottocode": "west2615", "licence": "CC BY-ND 4.0"},
}
# Each lost letter -> one the tokenizer keeps and the language's text never uses (checked below).
CHAR_MAPS = {
    "beami": {"“": "「", "”": "」", "‘": "『", "’": "』", "–": "―"},
    "kamano": {},
    "achi": {"“": "「", "”": "」", "«": "『", "»": "』", "—": "―"},
    # ’ is Western Apache's glottal stop; ʼ (U+02BC) is the standard letter for it.
    "western_apache": {"’": "ʼ", "ǫ": "ő", "Ǫ": "Ő", "Ṉ": "Ň", "ǵ": "ǧ", "—": "―"},
}
NT_BOOKS = ["MAT", "MRK", "LUK", "JHN", "ACT", "ROM", "1CO", "2CO", "GAL", "EPH", "PHP", "COL", "1TH", "2TH",
            "1TI", "2TI", "TIT", "PHM", "HEB", "JAS", "1PE", "2PE", "1JN", "2JN", "3JN", "JUD", "REV"]
# Book-level splits, the same for every language. A book (or chapter range) belongs to one split only.
# Matthew and Luke retell much of Mark, so they never serve as validation or test while Mark trains.
SPLITS = {
    "train": {"MRK": None, "GAL": None},
    "validation": {"PHP": None, "COL": None},
    "test": {"ACT": (1, 13)},
    "held_out": {"ACT": (14, 28)},   # the rest of the test book: never trained on
}
NEAR_DUPLICATE = 0.9


def read_lines(p: Path) -> list[str]:
    return [l.rstrip("\n") for l in p.open(encoding="utf-8")]


# Beami writes "-" for a verse whose text is in the next verse: the verse after a "-" is about
# 1.8 times as long as its English, against 1.1 for the verse before (199 cases).
PLACEHOLDERS = {"-"}


def align(vref: list[str], eng: list[str], tgt: list[str]) -> tuple[list[dict], Counter]:
    """One unit per verse or verse bridge.

    A ``<range>`` line joins its verse to the one before (eBible convention); a placeholder
    line joins its verse to the one after.
    """
    units, last_i, dropped = [], None, Counter()
    pending = None   # placeholder verses waiting for the next verse: {"first", "english", "i"}
    for i, (r, e, t) in enumerate(zip(vref, eng, tgt)):
        if t == "<range>":
            if units and last_i == i - 1:
                units[-1]["last"] = r
                units[-1]["english"] = (units[-1]["english"] + " " + e).strip()
                last_i = i
            else:
                dropped["range_without_verse"] += 1
            continue
        if t.strip() in PLACEHOLDERS:
            if pending and pending["i"] == i - 1:
                pending["english"] = (pending["english"] + " " + e).strip()
                pending["i"] = i
            else:
                if pending:
                    dropped["placeholder_without_next_verse"] += 1
                pending = {"first": r, "english": e.strip(), "i": i}
            continue
        joined = pending if pending and pending["i"] == i - 1 else None
        if pending and not joined:
            dropped["placeholder_without_next_verse"] += 1
        pending = None
        if not t.strip():
            if joined:
                dropped["placeholder_without_next_verse"] += 1
            continue
        if not e.strip():
            dropped["english_empty"] += 1
            continue
        u = {"first": r, "last": r, "english": e.strip(), "target": t.strip()}
        if joined:
            u["first"] = joined["first"]
            u["english"] = (joined["english"] + " " + u["english"]).strip()
        units.append(u)
        last_i = i
    if pending:
        dropped["placeholder_without_next_verse"] += 1
    return units, dropped


def split_of(ref: str) -> str:
    book, cv = ref.split()
    chapter = int(cv.split(":")[0])
    for name, books in SPLITS.items():
        if book in books and (books[book] is None or books[book][0] <= chapter <= books[book][1]):
            return name
    return "reserve" if book in NT_BOOKS else "old_testament"


def ref_label(u: dict) -> str:
    if u["first"] == u["last"]:
        return u["first"]
    a, b = u["first"].split(), u["last"].split()
    return f"{u['first']}-{b[1] if a[0] == b[0] else u['last']}"


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def drop_overlap(train: list[dict], other: list[dict]) -> tuple[list[dict], Counter]:
    """Drop evaluation verses whose English or target equals, or nearly equals, a training verse."""
    tr_t = {_norm(u["target"]) for u in train}
    tr_e = {_norm(u["english"]) for u in train}
    tr_list = sorted(tr_t, key=len)
    kept, why = [], Counter()
    for u in other:
        t, e = _norm(u["target"]), _norm(u["english"])
        if t in tr_t or e in tr_e:
            why["exact"] += 1
            continue
        near = False
        for s in tr_list:
            if abs(len(s) - len(t)) > (1 - NEAR_DUPLICATE) * max(len(s), len(t)):
                continue
            m = SequenceMatcher(None, s, t, autojunk=False)
            if m.real_quick_ratio() >= NEAR_DUPLICATE and m.quick_ratio() >= NEAR_DUPLICATE and m.ratio() >= NEAR_DUPLICATE:
                near = True
                break
        if near:
            why["near"] += 1
            continue
        kept.append(u)
    return kept, why


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ebible-dir", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "focus2"))
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from transformers import AutoTokenizer

    d, out = Path(args.ebible_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vref, eng = read_lines(d / "vref.txt"), read_lines(d / ENGLISH)
    tok = AutoTokenizer.from_pretrained(args.model, src_lang="eng_Latn", tgt_lang="eng_Latn")
    encode_decode = tokenizer_roundtrip(tok)

    letters, splits = {}, {"definition": {k: {b: (list(v) if v else "whole book") for b, v in books.items()}
                                          for k, books in SPLITS.items()},
                           "english": ENGLISH, "near_duplicate_ratio": NEAR_DUPLICATE, "languages": {}}
    for lang, spec in LANGUAGES.items():
        tgt = read_lines(d / spec["file"])
        if not (len(tgt) == len(vref) == len(eng)):
            raise ValueError(f"{spec['file']}: {len(tgt)} lines, vref.txt has {len(vref)}")
        units, dropped = align(vref, eng, tgt)

        # Letters
        words = [w for u in units for w in u["target"].split()]
        lost = letters_lost_in_words(words, encode_decode)
        for r in lost.values():
            r.pop("example", None)   # keeps verse text out of the repository
        cmap = CharMap(CHAR_MAPS[lang]) if CHAR_MAPS[lang] else None
        if cmap:
            check_absent(cmap, (u["target"] for u in units))
        nt = [u for u in units if u["first"].split()[0] in NT_BOOKS]
        rt = roundtrip_report(cmap, [u["target"] for u in nt], encode_decode)
        tl = sorted(len(tok(text_target=u["target"], add_special_tokens=False)["input_ids"]) for u in nt)
        el = sorted(len(tok(u["english"], add_special_tokens=False)["input_ids"]) for u in nt)
        chars = Counter(ch for w in words for ch in unicodedata.normalize("NFC", w) if ord(ch) > 127)
        hit = sum(any(ch in lost for ch in w) for w in words)
        letters[lang] = {
            **spec, "verses": len(units), "nt_verses": len(nt), "merged_verse_ranges": sum(u["first"] != u["last"] for u in units),
            "dropped": dict(dropped), "words": len(words), "word_types": len(set(words)),
            "words_with_lost_letter": hit, "words_with_lost_letter_share": round(hit / len(words), 4),
            "lost_letters": lost,
            "non_ascii_characters": {f"{c} U+{ord(c):04X} {unicodedata.name(c, '?')}": n for c, n in chars.most_common()},
            "char_map": cmap.to_dict() if cmap else None,
            "nt_best_possible": rt,
            "nt_tokens_per_verse": {
                "target": {"median": statistics.median(tl), "p95": tl[int(0.95 * len(tl))], "max": tl[-1]},
                "english": {"median": statistics.median(el), "p95": el[int(0.95 * len(el))], "max": el[-1]},
            },
            "nt_target_tokens_per_word": round(sum(tl) / sum(len(u["target"].split()) for u in nt), 2),
        }

        # Splits
        by = {}
        straddle = 0
        for u in units:
            s = split_of(u["first"])
            if split_of(u["last"]) != s:
                straddle += 1
                continue
            by.setdefault(s, []).append(u)
        removed = {}
        for s in ("validation", "test"):
            by[s], removed[s] = drop_overlap(by["train"], by.get(s, []))
        splits["languages"][lang] = {
            "file": spec["file"],
            "counts": {s: len(by.get(s, [])) for s in ("train", "validation", "test", "held_out", "reserve", "old_testament")},
            "removed_as_overlap": {s: dict(v) for s, v in removed.items()},
            "merged_ranges_across_splits": straddle,
            **{s: [ref_label(u) for u in by.get(s, [])] for s in ("train", "validation", "test")},
        }
        c = splits["languages"][lang]["counts"]
        best = rt.get("with_map", rt["without_map"])["best_chrfpp"]
        print(f"{lang:15} letters lost in {hit / len(words):6.2%} of words; best chrF++ {rt['without_map']['best_chrfpp']:5.1f}"
              f" -> {best:5.1f} with map | train {c['train']}, validation {c['validation']}, test {c['test']}"
              f" (overlap removed {removed})")

    (out / "letters.json").write_text(json.dumps(letters, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "splits.json").write_text(json.dumps(splits, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
