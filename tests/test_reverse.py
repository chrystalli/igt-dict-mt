"""English -> target direction: conditions, reverse dictionary, target-language token."""

import pytest

from igt_dict_mt.conditions import (
    FROM_ENGLISH, NEEDS_ALIGNED, NEEDS_CANDIDATES, NEEDS_LINKS, NEEDS_PUBLISHED, NEEDS_REVERSE_DICTIONARY, build_input, check_direction,
)
from igt_dict_mt.config import TrainConfig
from igt_dict_mt.data.examples import Example
from igt_dict_mt.lexicon import ReverseLexicon, attach_reverse_dictionary, english_key
from igt_dict_mt.training import _Data, init_new_lang_embedding, resolve_tgt_lang


def ex(uid, words, glosses, translation, group=None):
    return Example(uid=uid, language="x", glottocode="x", source="odin", glosslm_ids=[uid],
                   surface=" ".join(words), segmented=None, glosses=" ".join(glosses),
                   translation=translation, translation_raw=translation,
                   igt_words=list(words), igt_glosses=list(glosses), aligned=True, split="train", group=group)


TRAIN = [
    ex("a", ["Kofi", "hùù", "abofra"], ["Kofi", "see.PST", "child"], "Kofi saw a child."),
    ex("b", ["abofra", "nò", "kɔ̀"], ["child", "DEF", "go.PST"], "The child went."),
    ex("c", ["mmofra", "nò"], ["child.PL", "DEF"], "The children."),
    ex("d", ["ɔ̀máà", "nò", "àhɛ́ń"], ["3SG.SUBJ-give-COMPL", "3SG.OBJ", "PL-boat"], "She gave him boats."),
    ex("e", ["patɕɤt"], ["take.out"], "take it out"),
]


def test_reverse_lexicon_maps_english_stems_to_target_words():
    lex = ReverseLexicon.from_examples(TRAIN)
    assert lex.lookup("child") == "abofra"       # most frequent target word for the stem (2 vs 1)
    assert lex.lookup("Children,") == "abofra"   # prefix fallback: 'children' shares 'child'
    assert lex.lookup("boats.") == "àhɛ́ń"        # regular plural reduced; label parts (PL) ignored
    assert lex.lookup("giving") == "ɔ̀máà"        # -ing reduced (give)
    assert lex.lookup("see") == "hùù"
    assert lex.lookup("out") == "patɕɤt"         # each component of a multi-word stem is indexed
    assert lex.lookup("the") == ""               # function words are not looked up
    assert lex.lookup("gave") == ""              # irregular forms are not reduced
    assert lex.lookup("Kofi") == "kofi"          # names: the gloss repeats the word
    assert lex.lookup("zebra") == ""


def test_english_key_drops_case_punctuation_and_possessive():
    assert english_key("Kofi's") == "kofi"
    assert english_key("(boats),") == "boats"


def test_training_sentences_are_looked_up_without_their_own_group():
    def stem(i):  # alphabetic, and a different first four letters for every i
        return f"zz{chr(97 + i // 26)}{chr(97 + i % 26)}word"

    train = [ex(f"u{i}", [f"w{i}"], [stem(i)], stem(i), group=i) for i in range(40)]
    test = [ex("t0", ["x", "y"], ["a", "b"], f"{stem(3)} unknownword")]
    stats = attach_reverse_dictionary({"train": train, "validation": [], "test": test}, folds=10)
    assert all(e.dict_targets == [""] for e in train)          # own sentence never in its dictionary
    assert test[0].dict_targets == ["w3", ""]
    assert stats["splits"]["train"]["words_given_a_target"] == 0
    assert stats["splits"]["test"] == {"english_words": 2, "words_given_a_target": 1, "share": 0.5}


def test_r7_input_pairs_english_words_with_dictionary_targets():
    e = ex("q", ["abofra", "kɔ̀"], ["child", "go.PST"], "The child went.")
    assert "r7_english_dict" in NEEDS_REVERSE_DICTIONARY
    with pytest.raises(ValueError):
        build_input(e, "r7_english_dict")
    e.dict_targets = ["", "abofra", ""]
    assert build_input(e, "r7_english_dict") == "The / child / abofra / went."


def test_reverse_inputs_use_only_english_and_gloss():
    e = ex("q", ["abofra", "kɔ̀"], ["child", "go.PST"], "The child went.")
    assert build_input(e, "r0_english") == "The child went."
    assert build_input(e, "r3_english_gloss") == "The child went. // child / go.PST"
    for c in FROM_ENGLISH - NEEDS_REVERSE_DICTIONARY - set(NEEDS_PUBLISHED) - set(NEEDS_CANDIDATES) - set(NEEDS_ALIGNED) - NEEDS_LINKS \
            - {"r4_minority_gloss", "r17_minority_gloss_only"}:
        assert "abofra" not in build_input(e, c)                 # no target word leaks into the input
    # r4 is the oracle ceiling: by design it gives the target's own stems with the English
    assert build_input(e, "r4_minority_gloss") == "The child went. // abofra / kɔ̀.PST"
    assert build_input(e, "r17_minority_gloss_only") == "abofra / kɔ̀.PST"       # the same line, no English


def test_dictionary_targets_are_not_written_to_splits():
    e = ex("a", ["w"], ["g"], "t")
    e.dict_targets = ["w"]
    assert "dict_targets" not in e.to_dict()
    assert Example.from_dict(e.to_dict()).dict_targets is None


def test_conditions_are_refused_in_the_other_direction():
    check_direction("c3_full_igt", "to_english")
    check_direction("r3_english_gloss", "from_english")
    with pytest.raises(ValueError):
        check_direction("c3_full_igt", "from_english")
    with pytest.raises(ValueError):
        check_direction("r0_english", "to_english")
    with pytest.raises(ValueError):
        check_direction("c0_text", "sideways")


def test_target_language_token_resolution():
    assert resolve_tgt_lang(TrainConfig()) == ("eng_Latn", False)
    assert resolve_tgt_lang(TrainConfig(language="warlpiri", condition="r0_english", direction="from_english",
                                        tgt_lang="new")) == ("warlpiri_new", True)
    assert resolve_tgt_lang(TrainConfig(language="akan", condition="r0_english", direction="from_english",
                                        tgt_lang="aka_Latn")) == ("aka_Latn", False)
    with pytest.raises(ValueError):
        resolve_tgt_lang(TrainConfig(tgt_lang="aka_Latn"))                      # to_english must target English
    with pytest.raises(ValueError):
        resolve_tgt_lang(TrainConfig(condition="r0_english", direction="from_english"))  # still eng_Latn
    with pytest.raises(ValueError):
        resolve_tgt_lang(TrainConfig(language="akan", condition="r0_english", direction="from_english",
                                     src_lang="aka_Latn", tgt_lang="new"))      # source must be English


def test_references_follow_the_direction(tmp_path):
    e = ex("q", ["abofra", "kɔ̀"], ["child", "go.PST"], "The child went.")
    fwd = _Data("test", [e], TrainConfig(condition="c0_text"), tmp_path, write=False)
    rev = _Data("test", [e], TrainConfig(condition="r0_english", direction="from_english", tgt_lang="new"),
                tmp_path, write=False)
    assert (fwd.src, fwd.ref) == (["abofra kɔ̀"], ["The child went."])
    assert (rev.src, rev.ref) == (["The child went."], ["abofra kɔ̀"])


class _FakeTokenizer:
    lang_code_to_id = {"aaa_Latn": 3, "bbb_Latn": 4, "ccc_Latn": 5}

    def convert_tokens_to_ids(self, token):
        return {**self.lang_code_to_id, "xx_new": 7}[token]


def test_new_token_embedding_is_the_mean_of_language_codes():
    torch = pytest.importorskip("torch")
    from transformers import M2M100Config, M2M100ForConditionalGeneration

    cfg = M2M100Config(vocab_size=9, d_model=8, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                       decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16, max_position_embeddings=32)
    model = M2M100ForConditionalGeneration(cfg)
    info = init_new_lang_embedding(model, _FakeTokenizer(), "xx_new")
    w = model.get_input_embeddings().weight
    assert torch.allclose(w[7], w[[3, 4, 5]].mean(dim=0))
    assert info["id"] == 7 and info["output_embeddings_tied"] and not info["resized"]
    assert torch.allclose(model.get_output_embeddings().weight[7], w[7])


def test_r3_shuffled_keeps_the_items_but_not_their_order():
    from igt_dict_mt.conditions import GLOSS_SEPARATOR, shuffled_gloss_items

    words = [f"w{i}" for i in range(12)]
    glosses = [f"g{i}" for i in range(12)]
    e = ex("akan:odin:x1", words, glosses, "Twelve words.")
    out = build_input(e, "r3_shuffled_gloss")
    english, line = out.split(GLOSS_SEPARATOR)
    assert english == "Twelve words."
    items = line.split(" / ")
    assert sorted(items) == sorted(glosses) and items != glosses
    # the order depends only on the uid: the same in every run, and the same object is not changed
    assert build_input(e, "r3_shuffled_gloss") == out
    assert e.igt_glosses == glosses
    assert shuffled_gloss_items(ex("akan:odin:x1", words, glosses, "other")) == items
    assert "r3_shuffled_gloss" in FROM_ENGLISH
    with pytest.raises(ValueError):
        check_direction("r3_shuffled_gloss", "to_english")
