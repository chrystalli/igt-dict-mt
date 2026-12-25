"""Add a published dictionary's example sentences to the training split as extra parallel pairs.

Reads Dictionaria
CLDF v1.2 ``examples.csv`` (the releases listed in data/dictionaries/README.md, unzipped) and writes Example-schema
splits whose validation and test are copies of ``data/splits/<language>`` and whose training split is the original
training pairs plus every example that survives deduplication.

    python scripts/build_dict_examples.py <dictionaria dir> [--out data/dictex] [--glossed] [--drop-shared-texts]
        [--languages kalamang palula sanzhi]

* Examples become training rows ``<language>:dictionaria:<ID>``, ``gloss_source: dictionary_example``, each in its
  own duplicate group. Without ``--glossed`` they carry no glosses (``aligned: false``) but ``igt_words`` are the
  text's words, so word-by-word dictionary inputs (c10, c11) can be built on them; no training-gloss dictionary
  reads them. With ``--glossed`` (the Palula ``c7x`` arm) an example whose interlinear gloss lines up word for word
  with its text is ``aligned: true`` and its glosses enter the training-gloss dictionary; the others are dropped.
* Translations are cleaned as the language's splits are (``reference_cleaning`` in configs/languages.yaml).
* Deduplication (fixed beforehand): drop an example whose normalised text equals, or has a character-4-gram
  Jaccard of at least 0.4 with, any validation or test sentence, or whose English translation (over 20 characters)
  equals theirs; drop examples matching a training sentence at Jaccard 0.6 or more as repeats.
* ``--drop-shared-texts`` (Palula): also drop examples whose corpus text (``Corpus_Reference``) is the text of any
  validation or test sentence (from the ``(A:KAT020)`` / ``(PHL-Katamosh:009)`` references in translation_raw).
* A language whose splits come from DoReCo by whole texts (Teop, ``corpus: doreco``): every example whose
  ``Corpus_Reference`` names a validation or test text (``Iar 02RG`` and ``Iar 02E(Eno)`` for ``Iar_02``) is dropped
  first, always.
* In a language with a letter map (``char_map`` in configs/languages.yaml), drop an example whose text, mapped
  and round-tripped through the NLLB-200 tokenizer, loses a letter the map does not list as a known loss: training
  refuses such references (charmap.roundtrip_report). 4 Sanzhi Dargwa and 1 Palula examples.
* Writes ``report.json`` beside each language's splits: counts, every dropped example and what it matched.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import unicodedata
from pathlib import Path

from igt_dict_mt.charmap import load_char_map, lost_letters, tokenizer_roundtrip
from igt_dict_mt.config import load_languages
from igt_dict_mt.text import clean_translation

csv.field_size_limit(10**8)

EN = set("the a an is are was were i you he she it we they of to and in on not my your his her their this that what "
         "will".split())
LETTERS = {"palula": {"g": "ɡ"}}  # the dictionary writes ASCII g where the corpus (and its splits) write U+0261
EVAL_JACCARD, TRAIN_JACCARD = 0.4, 0.6


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "").lower()
    return re.sub(r"[^\w]+", " ", s).strip()


def grams(s: str, n: int = 4) -> set[str]:
    s = f" {norm(s)} "
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def is_english(s: str) -> bool:
    w = norm(s).split()
    return bool(w) and sum(x in EN for x in w) / len(w) >= 0.15


def words(text: str) -> list[str]:
    """The text's words, edge punctuation removed, punctuation-only tokens dropped."""
    out = []
    for tok in text.split():
        tok = re.sub(r"^[^\w]+|[^\w]+$", "", tok)
        if tok:
            out.append(tok)
    return out


def interlinear(analyzed: str, gloss: str) -> tuple[list[str], list[str]] | None:
    """Merge the CLDF morpheme columns into words: a token starting with '-' or '=' joins the previous one."""
    a, g = re.split(r"\\t|\t", analyzed), re.split(r"\\t|\t", gloss)  # the CSV writes a literal backslash-t
    if not analyzed.strip() or len(a) != len(g):
        return None
    ws, gs = [], []
    for m, gl in zip(a, g):
        m, gl = m.strip(), gl.strip()
        if not m:
            continue
        if m[0] in "-=" and ws:
            ws[-1] += m
            gs[-1] += gl if gl[:1] in "-=" else "-" + gl
        else:
            ws.append(m)
            gs.append(gl)
    return ws, gs


def apply_letters(lang: str, s: str) -> str:
    for a, b in LETTERS.get(lang, {}).items():
        s = s.replace(a, b)
    return s


TEXT_REF = re.compile(r"\((?:([A-Z]):([A-Z]{3})\d|PHL-([A-Za-z]+):)")
DICT_REF = re.compile(r"\b([A-Z]):([A-Z]{3})\d")


def eval_texts(rows: list[dict]) -> set[str]:
    """Three-letter text codes of the given rows (``A:KAT020`` -> KAT; ``PHL-Katamosh:009`` -> KAT)."""
    out = set()
    for e in rows:
        for m in TEXT_REF.finditer(e.get("translation_raw", "")):
            out.add(m.group(2) if m.group(2) else m.group(3)[:3].upper())
    return out


DOC_REF = re.compile(r"^\s*([A-Za-z]+)\s+(\d+)")


def held_out_texts(splits: Path, lang: str) -> set[tuple[str, str]]:
    """(speaker, text number) of the validation and test texts of a DoReCo-built language (Teop), from its
    split_report.json: ``doreco_teop1238_Iar_02`` -> (Iar, 02). Empty for other corpora."""
    rep = json.loads((splits / lang / "split_report.json").read_text(encoding="utf-8"))
    out = set()
    for f, v in (rep.get("texts") or {}).items():
        if v["split"] != "train":
            speaker, number = f.split("_")[-2:]
            out.add((speaker, number))
    return out


def read_split(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_split(path: Path, rows: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def letter_loss_check(lang: str):
    """A function giving the letters a text would lose through the letter map and tokenizer, or None (no map)."""
    cmap = load_char_map(lang)
    if cmap is None:
        return None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M",
                                        revision="f8d333a098d19b4fd9a8b18f94170487ad3f821d")
    tok.src_lang = tok.tgt_lang = "eng_Latn"
    ed = tokenizer_roundtrip(tok)
    return lambda t: {k: v for k, v in lost_letters([t], [cmap.reverse(ed(cmap.apply(t)))]).items()
                      if k not in cmap.known_losses}


def build(lang: str, dictionaria: Path, splits: Path, out: Path, glossed: bool, drop_shared: bool) -> dict:
    src = next(dictionaria.glob(f"{lang}/*/cldf/examples.csv"))
    data = {s: read_split(splits / lang / f"{s}.jsonl.gz") for s in ("train", "validation", "test")}
    index = {s: [(norm(e["surface"]), grams(e["surface"]), norm(e["translation"]), e["uid"]) for e in rows]
             for s, rows in data.items()}
    shared = eval_texts(data["validation"] + data["test"]) if drop_shared else set()
    # DoReCo-built splits (Teop) hold out whole texts: every example from one of them is dropped, always
    held = held_out_texts(splits, lang) if load_languages().get(lang, {}).get("corpus") == "doreco" else set()
    glottocode = data["train"][0]["glottocode"]
    cleaning = load_languages().get(lang, {}).get("reference_cleaning", "standard")  # as the splits' translations
    next_group = max(e["group"] for rows in data.values() for e in rows if e.get("group") is not None) + 1
    report = {"language": lang, "source": str(src.relative_to(dictionaria)).replace("\\", "/"), "glossed": glossed,
              "drop_shared_texts": drop_shared, "shared_texts": sorted(shared),
              "held_out_texts": sorted(" ".join(t) for t in held), "rows": 0, "dropped": [],
              "counts": {}}
    added = []
    counts = report["counts"]
    loses = letter_loss_check(lang)

    def drop(row, reason, match=None):
        counts[reason] = counts.get(reason, 0) + 1
        report["dropped"].append({"id": row["ID"], "reason": reason, "match": match})

    for row in csv.DictReader(open(src, encoding="utf-8")):
        report["rows"] += 1
        text = apply_letters(lang, unicodedata.normalize("NFC", row["Primary_Text"].strip()))
        tr = row.get("Translated_Text", "").strip()
        alt = row.get("alt_translation1", "").strip()
        raw = tr if is_english(tr) else (alt if is_english(alt) else None)
        english = None if raw is None else clean_translation(raw, strict=cleaning in ("strict", "strict_codes"),
                                                             codes=cleaning == "strict_codes")
        if not text or not english:
            drop(row, "no_english" if text else "no_text")
            continue
        if held:
            m = DOC_REF.match(row.get("Corpus_Reference", "") or "")
            if m and (m.group(1), m.group(2)) in held:
                drop(row, "held_out_text", f"{m.group(1)} {m.group(2)}")
                continue
        p, g, t = norm(text), grams(text), norm(english)
        hit = None
        for s in ("test", "validation"):
            for sp, sg, st, uid in index[s]:
                if p == sp or jaccard(g, sg) >= EVAL_JACCARD or (len(t) > 20 and t == st):
                    hit = (s, uid)
                    break
            if hit:
                break
        if hit:
            drop(row, f"near_{hit[0]}", hit[1])
            continue
        hit = next((uid for sp, sg, st, uid in index["train"] if p == sp or jaccard(g, sg) >= TRAIN_JACCARD), None)
        if hit:
            drop(row, "near_train", hit)
            continue
        if shared:
            m = DICT_REF.search(row.get("Corpus_Reference", "") or "")
            if m and m.group(2) in shared:
                drop(row, "shared_text", m.group(2))
                continue
        if loses and (lost := loses(text)):
            drop(row, "letters_lost_by_tokenizer", "".join(sorted(lost)))
            continue
        ws = words(text)
        if not ws:
            drop(row, "no_words")
            continue
        ex = {"uid": f"{lang}:dictionaria:{row['ID']}", "language": lang, "glottocode": glottocode,
              "source": "dictionaria", "glosslm_ids": [], "surface": text, "segmented": None, "glosses": "",
              "translation": english, "translation_raw": raw, "igt_words": ws, "igt_glosses": [],
              "aligned": False, "split": "train", "group": next_group, "gloss_source": "dictionary_example"}
        next_group += 1
        if glossed:
            il = interlinear(apply_letters(lang, row.get("Analyzed_Word", "")), row.get("Gloss", ""))
            if il and len(il[0]) == len(ws):
                ex["igt_glosses"] = il[1]
                ex["glosses"] = " ".join(il[1])
                ex["aligned"] = True
                counts["glossed_aligned"] = counts.get("glossed_aligned", 0) + 1
            else:  # every added row of a glossed build enters the training-gloss dictionary, so it must line up
                drop(row, "gloss_not_aligned")
                continue
        added.append(ex)
    counts["added"] = len(added)
    report["train_before"] = len(data["train"])
    report["train_after"] = len(data["train"]) + len(added)
    dst = out / lang
    dst.mkdir(parents=True, exist_ok=True)
    write_split(dst / "train.jsonl.gz", data["train"] + added)
    for s in ("validation", "test"):
        write_split(dst / f"{s}.jsonl.gz", data[s])
    (dst / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dictionaria", type=Path, help="folder holding <language>/dictionaria-*/cldf/examples.csv")
    ap.add_argument("--splits", type=Path, default=Path("data/splits"))
    ap.add_argument("--out", type=Path, default=Path("data/dictex"))
    ap.add_argument("--languages", nargs="+", default=["kalamang", "palula", "sanzhi"])
    ap.add_argument("--glossed", action="store_true")
    ap.add_argument("--drop-shared-texts", action="store_true")
    a = ap.parse_args()
    for lang in a.languages:
        r = build(lang, a.dictionaria, a.splits, a.out, a.glossed, a.drop_shared_texts)
        print(lang, f"rows {r['rows']}", f"train {r['train_before']} -> {r['train_after']}", r["counts"],
              f"shared texts {len(r['shared_texts'])}" if a.drop_shared_texts else "")


if __name__ == "__main__":
    main()
