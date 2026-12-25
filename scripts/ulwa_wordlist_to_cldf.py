"""Convert the Ulwa wordlist (Barlow 2023, A grammar of Ulwa, Language Science Press 372, chapter 17, CC BY 4.0;
github.com/langsci/372, chapters/lexicon.tex) into the two Dictionaria CLDF tables that igt_dict_mt.published reads:
entries.csv (ID, Headword, Part_Of_Speech, Variant_Form, Loan_Source) and senses.csv (ID, Description, Entry_ID).
Usage:

    python scripts/ulwa_wordlist_to_cldf.py <lexicon.tex> data/dictionaries/ulwa

Each ``\\item`` of section 17.1 is one entry: ``\\textbf{\\textit{headword}} (\\textsc{class}) English ...``. Variants
named as ``(also \\textbf{\\textit{x}}, ...)`` become Variant_Form; a loan source ``(< Tok Pisin)`` becomes Loan_Source.
A description in brackets is the book's grammatical gloss: an affix or clitic keeps its words (``-ap`` 'perfective
suffix'), and names and places (``[male name]``, ``[place] site of ...``) are left out. Forms are as in the book."""
import sys

if {"-h", "--help"} & set(sys.argv[1:]):
    raise SystemExit(print(__doc__))

import csv
import re
import sys
from pathlib import Path

BOLD = re.compile(r"\\textbf\{\\textit\{([^{}]*)\}\}")


def strip_latex(s: str) -> str:
    s = re.sub(r"\\(?:isi|ili|is|textsc|textit|textbf|mbox|emph)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:is|isi|ili)\{[^{}]*\}", "", s)
    s = re.sub(r"\\(?:linebreak|newline|item|label\{[^{}]*\})", " ", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)
    s = s.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def main() -> int:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    tex = src.read_text(encoding="utf-8")
    body = tex.split("\\section{Ulwa-to-English wordlist}", 1)[1]
    body = body.split("\\begin{enumerate}", 1)[1].split("\\end{enumerate}", 1)[0]
    entries, senses = [], []
    for item in body.split("\\item"):
        item = re.sub(r"%.*", "", item).strip()
        m = BOLD.match(item)
        if not m:
            continue
        head = strip_latex(m.group(1))
        rest = item[m.end():].strip()
        pos = ""
        pm = re.match(r"\(\\textsc\{([^{}]*)\}\)", rest)
        if pm:
            pos, rest = pm.group(1), rest[pm.end():]
        variants = []
        for am in re.finditer(r"\(also ((?:[^()]|\([^()]*\))*)\)", rest):
            variants += [strip_latex(v) for v in BOLD.findall(am.group(1))]
        loan = ""
        lm = re.search(r"\((?:possibly |probably )?<\s*((?:[^()]|\([^()]*\))*)\)", rest)
        if lm:
            loan = strip_latex(lm.group(1))
        english = strip_latex(rest).replace("\\", "").strip()
        # A description wholly in brackets: for an affix or clitic keep its words (the suffix list needs them);
        # names and places get no English and are skipped.
        bm = re.match(r"^\[([^\[\]]*)\]\s*(.*)$", english)
        if bm:
            english = bm.group(1) if re.search(r"^[-=]|[-=]$", head) else bm.group(2)
            if re.fullmatch(r"(?:male|female) name|place|name", bm.group(1).strip()):
                english = ""
        if not head or not english:
            continue
        n = len(entries) + 1
        entries.append({"ID": f"ulwa{n:05d}", "Headword": head, "Part_Of_Speech": pos,
                        "Variant_Form": "; ".join(v for v in variants if v and v != head), "Loan_Source": loan})
        senses.append({"ID": f"ulwa{n:05d}-1", "Description": english, "Entry_ID": f"ulwa{n:05d}"})
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("entries.csv", entries), ("senses.csv", senses)):
        with open(out / name, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    print(f"{len(entries)} entries written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
