"""scripts/build_silver_splits.py focus2: variants, identical references, placeholder rows, out-dir guard."""

import importlib.util
import json
from pathlib import Path

import pytest

from igt_dict_mt.data.examples import Example
from igt_dict_mt.io import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_silver_splits", ROOT / "scripts" / "build_silver_splits.py")
bss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bss)

REFS = {"train": ["MRK 6:42", "MRK 14:59"], "validation": ["PHP 1:1"], "test": ["ACT 1:1"]}
VERSES = {"MRK 6:42": ("Ana maka'mo'za nazageno zamu hu'ne.", "They all ate and were filled."),
          "MRK 14:59": ("Hianagi kezamimo'a fatgo osu'ne.", "Even so, their testimony didn’t agree."),
          "PHP 1:1": ("Pol'ma ke'.", "Paul writes."),
          "ACT 1:1": ("Tiofilasie, kagri.", "Theophilus, you.")}


def write_glosses(d: Path, kind: str):
    d.mkdir(parents=True)
    with (d / "kamano.jsonl").open("w", encoding="utf-8") as fh:
        for split, refs in REFS.items():
            for r in refs:
                verse, english = VERSES[r]
                words = verse.split()
                if r == "ACT 1:1" and kind == "without":
                    seg, gl = words[0], "name"                       # lost a word: placeholder row
                else:
                    seg, gl = " ".join(words), " ".join(f"{kind}{i}" for i in range(len(words)))
                fh.write(json.dumps({"split": split, "ref": r, "verse": verse, "english": english,
                                     "segmentation": seg, "glosses": gl, "hit_max_new_tokens": False,
                                     "segmentation_spells_verse": True}, ensure_ascii=False) + "\n")


def test_focus2_variants(tmp_path):
    write_glosses(tmp_path / "with", "with")
    write_glosses(tmp_path / "without", "without")
    sj = tmp_path / "splits.json"
    sj.write_text(json.dumps({"languages": {"kamano": REFS}}), encoding="utf-8")
    out = tmp_path / "splits"
    rep = bss.build_focus2(tmp_path / "with", tmp_path / "without", sj, out, ["kamano"], list(bss.VARIANTS))

    def load(variant, split):
        return [Example.from_dict(d) for d in read_jsonl(out / variant / "kamano" / f"{split}.jsonl.gz")]

    # same verses, translations and references in every variant
    for split in bss.SPLITS:
        keys = {v: [(e.uid, e.surface, e.translation) for e in load(v, split)] for v in bss.VARIANTS}
        assert len({tuple(k) for k in keys.values()}) == 1
    assert load("polygloss", "train")[0].igt_glosses[0] == "with0"
    assert load("polygloss_test_notrans", "train")[0].igt_glosses[0] == "with0"
    assert load("polygloss_test_notrans", "test")[0].igt_glosses == ["?", "?"]
    assert load("polygloss_notrans", "train")[0].igt_glosses[0] == "without0"
    assert all(e.gloss_source == "polygloss" and e.aligned for e in load("polygloss_notrans", "test"))
    assert rep["variants"]["polygloss_test_notrans"]["languages"]["kamano"]["test"]["placeholder_rows"] == 1
    assert (out / "polygloss" / "silver_report.json").exists()


def test_focus2_refuses_out_dir_in_repo(tmp_path):
    with pytest.raises(SystemExit):
        bss.build_focus2(tmp_path, None, tmp_path / "x.json", ROOT / "data" / "tmp_silver", ["kamano"], ["polygloss"])


def test_focus2_refuses_missing_verses(tmp_path):
    write_glosses(tmp_path / "with", "with")
    sj = tmp_path / "splits.json"
    sj.write_text(json.dumps({"languages": {"kamano": {**REFS, "test": ["ACT 9:9"]}}}), encoding="utf-8")
    with pytest.raises(SystemExit):
        bss.build_focus2(tmp_path / "with", None, sj, tmp_path / "o", ["kamano"], ["polygloss"])


def _gold_dir(tmp_path):
    from igt_dict_mt.data.examples import align_words_and_glosses
    from igt_dict_mt.io import write_jsonl

    def mk(uid, split):
        seg, gl = "Ngaju-rlu nya-nyi", "I-ERG see-NPST"
        w, g, ok = align_words_and_glosses(seg, gl)
        return Example(uid=uid, language="warlpiri", glottocode="warl1254", source="t", glosslm_ids=[],
                       surface="Ngajurlu nyanyi", segmented=seg, glosses=gl, translation="I see.",
                       translation_raw="I see.", igt_words=w, igt_glosses=g, aligned=ok, split=split)

    gold = {"train": [mk(f"w:{i}", "train") for i in range(210)], "validation": [mk("w:v", "validation")],
            "test": [mk("w:t", "test")]}
    for s, rows in gold.items():
        write_jsonl(tmp_path / "gold" / "warlpiri" / f"{s}.jsonl.gz", (e.to_dict() for e in rows))
    return gold


def _write_pred(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_mix_variants_and_accuracy(tmp_path):
    from igt_dict_mt.glossing import human_seeds

    gold = _gold_dir(tmp_path)
    seed = set(human_seeds(gold["train"], [50, 100, 200], seed=12345)[50])
    good = {"segmentation": "Ngaju-rlu nya-nyi", "glosses": "I-ERG see-NPST"}
    wrong = {"segmentation": "Ngajurlu nyanyi", "glosses": "me look"}
    preds = [{"uid": e.uid, "split": "train", "translation_in_prompt": True, **wrong}
             for e in gold["train"] if e.uid not in seed]
    for s in ("validation", "test"):
        preds += [{"uid": f"w:{s[0]}", "split": s, "translation_in_prompt": True, **good},
                  {"uid": f"w:{s[0]}", "split": s, "translation_in_prompt": False, **wrong}]
    _write_pred(tmp_path / "glosses" / "byt5_n50" / "warlpiri.jsonl", preds)
    rep = bss.build_mix("warlpiri", tmp_path / "glosses" / "byt5_n50" / "warlpiri.jsonl", tmp_path / "gold",
                        tmp_path / "out")
    train = [Example.from_dict(d) for d in read_jsonl(tmp_path / "out" / "byt5_n50" / "warlpiri" / "train.jsonl.gz")]
    assert sum(e.gloss_source == "human" for e in train) == 50 and sum(e.gloss_source == "byt5" for e in train) == 160
    assert all(e.igt_glosses == ["I-ERG", "see-NPST"] for e in train if e.gloss_source == "human")
    test_with = read_jsonl(tmp_path / "out" / "byt5_n50" / "warlpiri" / "test.jsonl.gz")
    test_without = read_jsonl(tmp_path / "out" / "byt5_n50_test_notrans" / "warlpiri" / "test.jsonl.gz")
    assert test_with[0]["igt_glosses"] == ["I-ERG", "see-NPST"] and test_without[0]["igt_glosses"] == ["me", "look"]
    assert rep["gloss_accuracy"]["test_with_translation"]["word_accuracy"] == 1.0
    assert rep["gloss_accuracy"]["test_without_translation"]["word_accuracy"] == 0.0
    assert rep["gloss_accuracy"]["train_machine_rows"]["rows"] == 160

    _write_pred(tmp_path / "glosses" / "gemma_nfull" / "warlpiri.jsonl",
                [{"uid": f"w:{s[0]}", "split": s, "translation_in_prompt": False, **wrong} for s in ("validation", "test")])
    bss.build_mix("warlpiri", tmp_path / "glosses" / "gemma_nfull" / "warlpiri.jsonl", tmp_path / "gold", tmp_path / "out")
    assert not (tmp_path / "out" / "gemma_nfull").exists()
    full_train = read_jsonl(tmp_path / "out" / "gemma_nfull_test_notrans" / "warlpiri" / "train.jsonl.gz")
    assert all(d["gloss_source"] == "gold" for d in full_train)
