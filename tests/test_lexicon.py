import pytest

from igt_dict_mt.conditions import NEEDS_DICTIONARY, build_input
from igt_dict_mt.data.examples import Example
from igt_dict_mt.lexicon import GlossLexicon, attach_dictionary_glosses, fold_of, normalize


def ex(uid, words, glosses, segmented=None, group=None, translation="t"):
    return Example(uid=uid, language="x", glottocode="x", source="odin", glosslm_ids=[uid],
                   surface=" ".join(words), segmented=segmented, glosses=" ".join(glosses),
                   translation=translation, translation_raw=translation,
                   igt_words=list(words), igt_glosses=list(glosses), aligned=True, split="train", group=group)


def test_normalize_strips_tone_and_length_but_keeps_letters():
    assert normalize("rāzànā") == "rāzànā"
    assert normalize("rāzànā", strip_marks=True) == "razana"
    assert normalize("ɔ̀máà,", strip_marks=True) == "ɔmaa"
    assert normalize("[Kofi") == "kofi"
    assert normalize("ɓarāwò", strip_marks=True) == "ɓarawo"


def test_lookup_word_then_stripped_then_stem():
    train = [
        ex("a", ["Kofi", "hùù", "abofra"], ["Kofi", "see.PST", "child"]),
        ex("b", ["Ngarrkangku", "ka"], ["man-ERG", "PRES"], segmented="Ngarrka-ngku ka ."),
    ]
    lex = GlossLexicon.from_examples(train)
    assert lex.lookup("hùù") == "see"            # exact word
    assert lex.lookup("huu") == "see"            # tone marks stripped
    assert lex.lookup("ka") == ""                # known word glossed only by labels
    assert lex.lookup("Ngarrkarlu") == "man"     # unknown word, known stem inside it
    assert lex.lookup("zzz") == ""               # unknown


def test_stems_need_three_letters_and_a_lexical_gloss():
    lex = GlossLexicon.from_examples([ex("a", ["ma-ta"], ["ERG-go"], segmented="ma-ta")])
    assert lex.stems == {}                       # 'ma' is a label, 'ta' is too short


def test_training_words_are_looked_up_without_their_own_group():
    # Each training word appears in one example only, so a leak-free lookup finds nothing for it.
    train = [ex(f"u{i}", [f"word{i}"], [f"meaning{i}"], group=i) for i in range(40)]
    test = [ex("t0", ["word3", "word7", "new"], ["x", "y", "z"])]
    stats = attach_dictionary_glosses({"train": train, "validation": [], "test": test}, folds=10)
    assert all(e.dict_glosses == [""] for e in train)
    assert test[0].dict_glosses == ["meaning3", "meaning7", ""]
    assert stats["splits"]["train"]["words_given_a_stem"] == 0
    assert stats["splits"]["test"]["words_given_a_stem"] == 2


def test_same_group_shares_a_fold_and_folds_are_stable():
    a, b = ex("a", ["w"], ["g"], group=5), ex("b", ["w"], ["g"], group=5)
    assert fold_of(a, 10) == fold_of(b, 10) == fold_of(ex("c", ["w"], ["g"], group=5), 10)


def test_c7_input_uses_dictionary_stems_in_c2_layout():
    e = ex("a", ["Kofi", "hùù", "abofra"], ["Kofi", "see.PST", "child"])
    assert "c7_dict_stems" in NEEDS_DICTIONARY
    with pytest.raises(ValueError):
        build_input(e, "c7_dict_stems")
    e.dict_glosses = ["Kofi", "see", ""]
    assert build_input(e, "c7_dict_stems") == "Kofi / Kofi / hùù / see / abofra"


def test_dictionary_glosses_are_not_written_to_splits():
    e = ex("a", ["w"], ["g"])
    e.dict_glosses = ["g"]
    assert "dict_glosses" not in e.to_dict()
    assert Example.from_dict(e.to_dict()).dict_glosses is None


def test_seen_flags_follow_the_dictionary_the_lookup_used():
    # Training words appear once each, so against the other folds none is seen; test words are seen
    # when the whole training split has their exact form.
    train = [ex(f"u{i}", [f"word{i}"], [f"meaning{i}"], group=i) for i in range(40)]
    test = [ex("t0", ["word3", "Word7,", "word3s", "new"], ["x", "y", "z", "w"])]
    stats = attach_dictionary_glosses({"train": train, "validation": [], "test": test}, folds=10)
    assert all(e.dict_seen == [False] for e in train)
    assert test[0].dict_seen == [True, True, False, False]    # case and edge punctuation normalised
    assert stats["splits"]["test"]["words_seen"] == 2
    assert stats["splits"]["train"]["words_seen"] == 0


def test_c8_and_c9_mix_gold_and_dictionary_stems_by_seen():
    e = ex("a", ["Kofi", "hùù", "abofra", "nò"], ["Kofi", "see.PST", "child", "DEF"])
    assert {"c8_gold_seen", "c9_gold_unseen"} <= NEEDS_DICTIONARY
    e.dict_glosses = ["Kofi", "look", "kid", "the"]
    with pytest.raises(ValueError):
        build_input(e, "c8_gold_seen")                         # seen flags missing
    e.dict_seen = [True, True, False, False]
    # c8: gold stem where seen (Kofi, see), dictionary stem where unseen (kid, the)
    assert build_input(e, "c8_gold_seen") == "Kofi / Kofi / hùù / see / abofra / kid / nò / the"
    # c9: dictionary stem where seen (Kofi, look), gold stem where unseen (child; DEF has no stem)
    assert build_input(e, "c9_gold_unseen") == "Kofi / Kofi / hùù / look / abofra / child / nò"
    # all seen: c8 = c2 and c9 = c7; none seen: the reverse
    e.dict_seen = [True] * 4
    assert build_input(e, "c8_gold_seen") == build_input(e, "c2_lexical")
    assert build_input(e, "c9_gold_unseen") == build_input(e, "c7_dict_stems")
    e.dict_seen = [False] * 4
    assert build_input(e, "c8_gold_seen") == build_input(e, "c7_dict_stems")
    assert build_input(e, "c9_gold_unseen") == build_input(e, "c2_lexical")


def test_seen_flags_are_not_written_to_splits():
    e = ex("a", ["w"], ["g"])
    e.dict_seen = [True]
    assert "dict_seen" not in e.to_dict()
    assert Example.from_dict(e.to_dict()).dict_seen is None
