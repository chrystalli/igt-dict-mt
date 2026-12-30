"""Silver glosses (igt_dict_mt.glossing): format, seeds, mixing, fallback rows, accuracy; apostrophe letters."""

import pytest

from igt_dict_mt.conditions import build_input, minority_stem_items, word_letters
from igt_dict_mt.data.examples import Example
from igt_dict_mt.glosses import minority_stem_gloss
from igt_dict_mt.glossing import (
    PLACEHOLDER,
    gloss_accuracy,
    human_seeds,
    join_interleaved,
    mix,
    silver_example,
    split_interleaved,
)


def ex(uid="k:1", surface="Ana maka'mo'za nazageno.", segmented="Ana maka'-mo'za nazageno .",
       glosses="3PL eat-COMPL and", translation="They all ate and.", language="kamano"):
    from igt_dict_mt.data.examples import align_words_and_glosses

    words, gls, ok = align_words_and_glosses(segmented, glosses)
    return Example(uid=uid, language=language, glottocode="x", source="test", glosslm_ids=[], surface=surface,
                   segmented=segmented, glosses=glosses, translation=translation, translation_raw=translation,
                   igt_words=words, igt_glosses=gls, aligned=ok, split="train")


def test_split_and_join_interleaved_round_trip():
    raw = "3PL(Ana) eat(maka')-COMPL(mo'za) and(nazageno)"
    seg, gl = split_interleaved(raw)
    assert (seg, gl) == ("Ana maka'-mo'za nazageno", "3PL eat-COMPL and")
    assert join_interleaved(seg, gl) == raw
    assert join_interleaved("Ana maka'-mo'za .", "3PL eat-COMPL") == "3PL(Ana) eat(maka')-COMPL(mo'za)"
    assert join_interleaved("a-b c", "X d") is None          # morphemes do not line up
    assert join_interleaved("a b", "X") is None               # words do not line up


def test_human_seeds_are_nested_and_inside_train():
    train = [ex(uid=f"k:{i}") for i in range(300)]
    seeds = human_seeds(train, [50, 100, 200], seed=1)
    assert [len(seeds[n]) for n in (50, 100, 200)] == [50, 100, 200]
    assert set(seeds[50]) < set(seeds[100]) < set(seeds[200]) <= {e.uid for e in train}
    assert human_seeds(train, [50], seed=1)[50] == seeds[50]          # deterministic
    with pytest.raises(ValueError):
        human_seeds(train, [301])


def test_silver_example_keeps_sentence_and_reference():
    base = ex()
    s, ok = silver_example(base, "Ana maka'-mo'za naza-geno.", "they eat-PFV and-CONJ", "polygloss")
    assert ok and s.gloss_source == "polygloss"
    assert s.surface == base.surface and s.translation == base.translation
    assert s.igt_words == ["Ana", "maka'mo'za", "nazageno."]          # the sentence's own words
    assert s.igt_glosses == ["they", "eat-PFV", "and-CONJ"]
    assert build_input(s, "c3_full_igt") == "Ana / they / maka'mo'za / eat-PFV / nazageno. / and-CONJ"


def test_silver_example_falls_back_to_placeholders():
    base = ex()
    s, ok = silver_example(base, "Ana maka'", "they eat", "byt5")      # lost a word
    assert not ok and s.aligned
    assert s.igt_glosses == [PLACEHOLDER] * 3 and len(s.igt_words) == 3
    items, as_written = minority_stem_items(s)
    assert len(items) == 3                                            # placeholder glosses keep the words
    with pytest.raises(ValueError):
        silver_example(base, "a", "b", "unknown_glosser")


def test_silver_example_keeps_placeholder_glosses_for_unknown_words():
    base = ex()
    # Gemma's lookup fallback writes ?(word) for a word the seed never glossed: "?" is a gloss here, not punctuation
    s, ok = silver_example(base, "Ana maka'-mo'za naza-geno.", "? eat-PFV ?", "gemma")
    assert ok and s.igt_glosses == [PLACEHOLDER, "eat-PFV", PLACEHOLDER]
    # punctuation the glosser glossed as itself still drops out with its segment
    s, ok = silver_example(base, "Ana , maka'-mo'za naza-geno.", "they , eat-PFV ?", "gemma")
    assert ok and s.igt_glosses == ["they", "eat-PFV", PLACEHOLDER]
    # counts that differ only by a punctuation segment
    s, ok = silver_example(base, "Ana , maka'-mo'za naza-geno.", "? eat-PFV and-CONJ", "gemma")
    assert ok and s.igt_glosses == [PLACEHOLDER, "eat-PFV", "and-CONJ"]


def test_mix_uses_gold_for_the_seed_only():
    gold = [ex(uid=f"k:{i}") for i in range(4)]
    silver = {e.uid: silver_example(e, e.segmented, "X Y-Z W", "gemma")[0] for e in gold}
    rows = mix(gold, silver, ["k:1", "k:3"])
    assert [r.gloss_source for r in rows] == ["gemma", "human", "gemma", "human"]
    assert rows[1].igt_glosses == gold[1].igt_glosses and rows[0].igt_glosses == ["X", "Y-Z", "W"]
    with pytest.raises(KeyError):
        mix(gold, {}, [])


def test_gloss_accuracy():
    gold = [ex(uid="k:1"), ex(uid="k:2")]
    right = silver_example(gold[0], "Ana maka'-mo'za nazageno", "3pl eat-COMPL and", "byt5")[0]   # label case differs
    half = silver_example(gold[1], "Ana maka'mo'za nazageno", "3PL eating and", "byt5")[0]          # one word wrong
    acc = gloss_accuracy([right, half], gold)
    assert acc["rows"] == 2 and acc["rows_unaligned"] == 0
    assert acc["word_accuracy"] == pytest.approx(5 / 6, abs=1e-4)
    assert acc["morpheme_accuracy"] == pytest.approx(6 / 8, abs=1e-4)   # "eating" vs eat-COMPL: counts differ
    assert acc["stem_accuracy"] == pytest.approx(3 / 4, abs=1e-4)       # "eat" has < 4 letters: no prefix match
    # segmentation: row 1 finds the one boundary, row 2 misses it
    assert acc["segmentation_recall"] == pytest.approx(0.5) and acc["segmentation_precision"] == pytest.approx(1.0)
    fallback = silver_example(gold[1], "x", "y", "byt5")[0]
    assert gloss_accuracy([right, fallback], gold)["rows_unaligned"] == 1


def test_apostrophe_letters_kept_at_word_edges():
    assert word_letters("kamano") == "'" and word_letters("western_apache") == "’" and word_letters("japhug") == ""
    assert minority_stem_gloss("ke'", "word") == "ke"                 # default: stripped as a quote
    assert minority_stem_gloss("ke'", "word", "'") == "ke'"
    assert minority_stem_gloss("'ke'", "word", "") == "ke"
    e = ex(surface="Ana ke'", segmented="Ana ke'", glosses="3PL word")
    assert minority_stem_items(e)[0] == ["3PL", "ke'"]


def test_seed_target_word_by_word():
    from igt_dict_mt.glossing import seed_target

    e = ex(segmented="Ana maka'-mo'za nazageno .", glosses="3PL eat-COMPL-PL and")   # word 2: 2 segments, 3 glosses
    assert seed_target(e) == "3PL(Ana) eat.COMPL.PL(maka'mo'za) and(nazageno)"
    assert seed_target(ex()) == "3PL(Ana) eat(maka')-COMPL(mo'za) and(nazageno)"
    bad = ex()
    bad.aligned = False
    assert seed_target(bad) is None
    seg, gl = split_interleaved(seed_target(e))
    assert gl.split() == ["3PL", "eat.COMPL.PL", "and"]


def test_glossing_jobs_and_prompt():
    from igt_dict_mt.glossing import glossing_jobs, polygloss_prompt, spells

    splits = {"train": [ex(uid="k:1"), ex(uid="k:2")], "validation": [ex(uid="k:3")], "test": [ex(uid="k:4")]}
    jobs = glossing_jobs(splits, ["k:1"])
    assert [(j["uid"], j["split"], j["with_translation"]) for j in jobs] == [
        ("k:2", "train", True), ("k:3", "validation", True), ("k:3", "validation", False),
        ("k:4", "test", True), ("k:4", "test", False)]
    full = glossing_jobs(splits, ["k:1", "k:2"], eval_kinds=("without",), gloss_train=False)
    assert [(j["uid"], j["with_translation"]) for j in full] == [("k:3", False), ("k:4", False)]
    p = polygloss_prompt("kamano", "Ana  maka'mo'za", None)
    assert "Text in Kamano: Ana maka'mo'za\nTranslation in English: None\n\nOutput: " in p
    assert "Translation in English: They ate." in polygloss_prompt("kamano", "Ana", "They  ate.")
    assert spells("Ana maka'mo'za.", "Ana maka'-mo'za") and not spells("Ana maka'mo'za", "Ana")


def test_byt5_early_stopping_holds_out_whole_groups():
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    path = Path(__file__).resolve().parents[1] / "scripts" / "gloss_byt5.py"
    spec = importlib.util.spec_from_file_location("gloss_byt5", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    alone = [(SimpleNamespace(uid=f"u{i}", group=i), "t") for i in range(20)]
    assert mod.hold_out(alone) == (alone[:2], alone[2:])
    pairs = [(SimpleNamespace(uid=f"u{i}", group=i % 5), "t") for i in range(20)]
    dev, fit = mod.hold_out(pairs)
    assert dev and fit and len(dev) + len(fit) == 20
    assert not {e.group for e, _ in dev} & {e.group for e, _ in fit}
