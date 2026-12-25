"""Run inside WSL with ~/venvs/eflomal/bin/python: align every <name>.src / <name>.trg pair in a work folder,
writing <name>.fwd and <name>.rev (see scripts/align_eflomal.py). Imports only eflomal and the standard library."""
import sys
from pathlib import Path

from eflomal import Aligner

work = Path(sys.argv[1])
for src_file in sorted(work.glob("*.src")):
    name = src_file.stem
    src = src_file.read_text(encoding="utf-8").splitlines()
    trg = (work / f"{name}.trg").read_text(encoding="utf-8").splitlines()
    assert len(src) == len(trg), name
    Aligner().align(src, trg, links_filename_fwd=str(work / f"{name}.fwd"),
                    links_filename_rev=str(work / f"{name}.rev"), quiet=True)
    print(name, len(src), "pairs aligned", flush=True)
