"""Convert the Fwe word list (Gunnink 2022, A grammar of Fwe, Language Science Press 351, appendix C, CC BY 4.0;
github.com/langsci/351, chapters/appendixC.tex) into the two Dictionaria CLDF tables that igt_dict_mt.published reads:
entries.csv (ID, Headword, Part_Of_Speech, Variant_Form, Noun_Class, Plural_Form) and senses.csv (ID, Description,
Entry_ID). Forms keep the book's spelling, tones, hyphens and tone notation (``ʹ`` floating tone, ``!`` downstep); only
the LaTeX apostrophe ``\\'`` written before some of them is dropped. Usage:

    python scripts/fwe_wordlist_to_cldf.py <appendixC.tex> data/dictionaries/fwe

Each entry is one LaTeX table row ending in ``\\\\``, possibly over several lines: headword(s) \\relax part of speech
\\relax {English} \\relax noun class \\relax plural(s) \\relax note. Several headwords (dialect forms marked ``(ZF)`` /
``(NF)``, or variants joined by ``~``) become Headword plus Variant_Form; rows without an English translation are
skipped and counted."""
import sys

if {"-h", "--help"} & set(sys.argv[1:]):
    raise SystemExit(print(__doc__))

import csv
import re
import sys
from pathlib import Path

TILDE = "~"


def strip_latex(s: str) -> str:
    s = s.replace("{\\textasciitilde}", TILDE).replace("\\textasciitilde", TILDE).replace("\\'", "")
    s = re.sub(r"\\(?:textit|textup|textbf|emph|textsc|textsubscript|textsuperscript)\s*", "", s)
    s = re.sub(r"\\(?:bfseries|itshape|upshape|noindent|relax)\b", "", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)
    s = s.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def forms(cell: str) -> list[str]:
    """Headword or plural cell -> the written forms, without dialect labels."""
    s = strip_latex(cell)
    s = re.sub(r"\((?:ZF|NF|ZF/NF|NF/ZF)\)", "", s)
    out = []
    for part in re.split(rf"\s*{TILDE}\s*|\s*;\s*|\s*,\s*", s):
        part = part.strip()
        if part and re.search(r"[^\W\d_]", part):
            out.append(part)
    return out


def rows(tex: str):
    body = tex.split("\\begin{multicols}{2}", 1)[-1]
    buf = ""
    for line in body.splitlines():
        if not line.strip() or line.lstrip().startswith("%") or line.strip() == "\\noindent":
            continue
        buf += " " + line.strip()
        if buf.rstrip().endswith("\\\\"):
            yield buf.rstrip()[:-2]
            buf = ""


def main() -> int:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    entries, senses, skipped = [], [], 0
    for row in rows(src.read_text(encoding="utf-8")):
        cells = [c.strip() for c in row.split("\\relax")]
        if len(cells) < 3:
            skipped += 1
            continue
        heads = forms(cells[0])
        english = strip_latex(cells[2])
        if not heads or not english:
            skipped += 1
            continue
        n = len(entries) + 1
        entries.append({"ID": f"fwe{n:05d}", "Headword": heads[0], "Part_Of_Speech": strip_latex(cells[1]),
                        "Variant_Form": "; ".join(heads[1:]),
                        "Noun_Class": strip_latex(cells[3]) if len(cells) > 3 else "",
                        "Plural_Form": "; ".join(forms(cells[4])) if len(cells) > 4 else ""})
        senses.append({"ID": f"fwe{n:05d}-1", "Description": english, "Entry_ID": f"fwe{n:05d}"})
    for name, table in (("entries.csv", entries), ("senses.csv", senses)):
        with open(out / name, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    print(f"{len(entries)} entries written to {out}; {skipped} rows skipped (no headword or no English)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
