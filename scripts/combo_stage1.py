"""Combined glossers: gloss accuracy and the rules for going on, fixed beforehand.

For Warlpiri and Japhug at seeds of 100 and 200: builds the mixed splits of K1, K2 and K3 (``build_silver_splits.py
mix``), reads those of ByT5 and Gemma, and applies the rules fixed before any run:
  - choice: the higher validation stem accuracy (glosses made without the translation) of K1 and K2; within 1 point,
    K1 (the shorter prompt);
  - gate for c3: the choice at least 5 points above the better single glosser on that measure;
  - gate for c7: the same on training stem accuracy (glosses made with the translation);
  - K3 goes on without a gate.
Writes experiments/silver_combo/stage1.json. Test accuracy is reported, never used for a choice.

    python scripts/combo_stage1.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("IGT_DICT_MT_ROOT", str(ROOT))

from igt_dict_mt.data.examples import Example  # noqa: E402
from igt_dict_mt.glossing import _stem_match, _stems  # noqa: E402
from igt_dict_mt.io import read_jsonl, write_json  # noqa: E402

GLOSSES = ROOT / "data" / "silver" / "glosses"
SPLITS = ROOT / "data" / "silver" / "splits"
GATE, TIE = 0.05, 0.01


def precision(pred_dir: Path, gold_dir: Path, language: str, split: str) -> dict:
    """Among gold stems whose word the glosser glossed (not ``?``): the share it got right, and the share glossed."""
    gold = {e.uid: e for e in (Example.from_dict(d) for d in read_jsonl(gold_dir / language / f"{split}.jsonl.gz"))}
    pred = {e.uid: e for e in (Example.from_dict(d) for d in read_jsonl(pred_dir / language / f"{split}.jsonl.gz"))}
    stems = glossed = right = 0
    for uid, g in gold.items():
        if not g.aligned:
            continue
        p = pred.get(uid)
        pw = p.igt_glosses if p is not None and p.aligned and len(p.igt_glosses) == len(g.igt_glosses) else None
        for i, x in enumerate(g.igt_glosses):
            for s in _stems(x):
                stems += 1
                if pw is None or pw[i] in ("?", ""):
                    continue
                glossed += 1
                right += any(_stem_match(s, t) for t in _stems(pw[i]))
    return {"stems": stems, "glossed_share": round(glossed / stems, 4) if stems else None,
            "precision": round(right / glossed, 4) if glossed else None}


def main() -> int:
    import build_silver_splits as bss

    sys.stdout.reconfigure(encoding="utf-8")
    out = {"rules": {"choice": "higher validation stem accuracy (without translation) of k1, k2; within 1 point k1",
                     "gate_c3": "choice >= best single glosser + 5 points, validation stems without translation",
                     "gate_c7": "choice >= best single glosser + 5 points, training stems with translation",
                     "k3": "no gate"}, "languages": {}}
    gold_dir = ROOT / "data" / "splits"
    for lang in ("warlpiri", "japhug"):
        for n in (100, 200):
            acc = {}
            for g in ("byt5", "gemma", "k1", "k2", "k3"):
                setting = f"{g}_n{n}"
                path = GLOSSES / setting / f"{lang}.jsonl"
                if not path.exists() or not (GLOSSES / setting / f"{lang}.manifest.json").exists():   # still being written
                    acc[g] = None
                    continue
                if g.startswith("k"):
                    bss.build_mix(lang, path, gold_dir, SPLITS)
                rep = json.loads((SPLITS / f"{setting}_test_notrans" / lang / "silver_report.json").read_text(encoding="utf-8"))
                ga = rep["gloss_accuracy"]
                pick = lambda k: {m: ga[k][m] for m in ("stem_accuracy", "word_accuracy", "segmentation_f1", "rows_unaligned")}  # noqa: E731
                acc[g] = {"validation": pick("validation_without_translation"), "test": pick("test_without_translation"),
                          "train": pick("train_machine_rows"),
                          "validation_precision": precision(SPLITS / f"{setting}_test_notrans", gold_dir, lang, "validation"),
                          "test_precision": precision(SPLITS / f"{setting}_test_notrans", gold_dir, lang, "test")}
                man = GLOSSES / setting / f"{lang}.manifest.json"
                if man.exists():
                    m = json.loads(man.read_text(encoding="utf-8"))
                    acc[g]["outcomes"] = m.get("outcomes")
            res = {"accuracy": acc}
            if acc.get("k1") and acc.get("k2"):
                v1, v2 = acc["k1"]["validation"]["stem_accuracy"], acc["k2"]["validation"]["stem_accuracy"]
                choice = "k2" if v2 - v1 > TIE else "k1"
                best_val = max(acc["byt5"]["validation"]["stem_accuracy"], acc["gemma"]["validation"]["stem_accuracy"])
                best_tr = max(acc["byt5"]["train"]["stem_accuracy"], acc["gemma"]["train"]["stem_accuracy"])
                cv, ct = acc[choice]["validation"]["stem_accuracy"], acc[choice]["train"]["stem_accuracy"]
                single = max(("byt5", "gemma"), key=lambda g: acc[g]["validation"]["stem_accuracy"])
                res["decision"] = {
                    "choice": choice, "best_single_by_validation": single,
                    "c3": {"choice": cv, "best_single": best_val, "margin": round(cv - best_val, 4), "passes": cv - best_val >= GATE},
                    "c7": {"choice": ct, "best_single": best_tr, "margin": round(ct - best_tr, 4), "passes": ct - best_tr >= GATE},
                }
            out["languages"].setdefault(lang, {})[f"n{n}"] = res
            d = res.get("decision")
            print(lang, n, {g: (a["validation"]["stem_accuracy"], a["train"]["stem_accuracy"], a["test"]["stem_accuracy"]) if a else None
                            for g, a in acc.items()}, d and (d["choice"], d["c3"]["passes"], d["c7"]["passes"]))
    write_json(ROOT / "experiments" / "silver_combo" / "stage1.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
