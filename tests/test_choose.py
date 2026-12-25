"""The counting chooser, choice items and the language model's answer format."""
import importlib.util
from pathlib import Path

from igt_dict_mt.choose import ContextCounts, choice_items
from igt_dict_mt.data.examples import Example


def ex(uid, surface, glosses, translation):
    words, gl = surface.split(), glosses.split()
    return Example(uid=uid, language="x", glottocode="", source="t", glosslm_ids=[uid], surface=surface, segmented=None,
                   glosses=glosses, translation=translation, translation_raw=translation, igt_words=words,
                   igt_glosses=gl, aligned=True)


TRAIN = [ex("a", "um bol", "house dog", "the house of the dog"),
         ex("b", "um kewe", "family big", "a big family"),
         ex("c", "kewe um", "big family", "the family is big"),
         ex("d", "bol tan", "dog run", "the dog runs")]


def test_counting_chooser_into_english():
    c = ContextCounts.from_examples(TRAIN, "to_english")
    # 'um' next to 'kewe': training sentences with 'kewe' have 'family' in their translation, never 'house'
    assert c.choose(["house", "family"], ["kewe"]) == 1
    assert c.choose(["house", "family"], ["bol"]) == 0
    assert c.choose(["house", "family"], ["zzz"]) == 0            # nothing known: the ranking's first


def test_counting_chooser_from_english():
    c = ContextCounts.from_examples(TRAIN, "from_english")
    # English 'family' next to 'big': sentences whose translation has 'big' contain 'kewe' and 'um'
    assert c.choose(["tan", "kewe"], ["big"]) == 1
    assert c.choose(["kewe", "um"], ["dog"]) == 1


def test_choice_items_need_candidates():
    class Src:
        def lookup(self, w):
            return []
    src = {"to_english": {"train": Src()}, "from_english": {"train": Src()}}
    assert choice_items(TRAIN[0], src, "to_english") == []
    assert choice_items(TRAIN[0], src, "from_english") == []


def test_language_model_answer_parsing():
    p = Path(__file__).resolve().parents[1] / "scripts" / "choose_gemma.py"
    spec = importlib.util.spec_from_file_location("choose_gemma", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    row = {"items": [{"candidates": ["a", "b"]}, {"candidates": ["c"]}]}
    assert m.parse("1: 2\n2: 0", row) == {0: 2, 1: 0}
    assert m.parse("1. (1)\n2) 1", row) == {0: 1, 1: 1}
    assert m.parse("1: 3\n2: 1", row) is None        # candidate 3 does not exist
    assert m.parse("1: 1", row) is None              # word 2 missing
    assert m.parse("1: b\n2: (1)", row) == {0: 2, 1: 1}   # a candidate written out
    assert m.parse("1: zz\n2: 1", row) is None


def test_attach_choices_checks_and_sets_one_stem(tmp_path):
    import json

    import pytest

    from igt_dict_mt.candidates import candidate_sources
    from igt_dict_mt.choose import attach_choices
    val = ex("v", "um kewe", "family big", "a big family")
    splits = {"train": list(TRAIN), "validation": [val], "test": []}
    sources_for = candidate_sources(splits["train"], None, None, 10)
    rows = []
    for name, exs in splits.items():
        for e in exs:
            items = choice_items(e, sources_for(name, e), "to_english")
            if items:
                ch = {str(it["index"]): 1 for it in items}
                if e.uid == "v":
                    ch = {str(it["index"]): (0 if it["word"] == "kewe" else len(it["candidates"])) for it in items}
                rows.append({"model": "m", "language": "x", "direction": "to_english", "uid": e.uid,
                             **({} if name == "validation" else {"split": name}), "choices": ch})
    f = tmp_path / "c.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    stats = attach_choices(splits, None, [f])
    v_items = {it["word"]: it for it in choice_items(val, sources_for("validation", val), "to_english")}
    assert val.dict_glosses[0] == v_items["um"]["candidates"][-1]   # the last candidate, as chosen
    assert val.dict_glosses[1] == ""                                  # answered none
    assert stats["splits"]["validation"]["answered_none"] == 1
    # a missing row is an error
    f2 = tmp_path / "missing.jsonl"
    f2.write_text("".join(json.dumps(r) + "\n" for r in rows if r["uid"] != "v"), encoding="utf-8")
    with pytest.raises(ValueError):
        attach_choices({"train": list(TRAIN), "validation": [ex("v", "um kewe", "family big", "a big family")], "test": []},
                       None, [f2])
