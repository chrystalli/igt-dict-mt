"""Reversible letter maps for target letters NLLB's tokenizer cannot write (igt_dict_mt.charmap)."""

import unicodedata

import pytest

from igt_dict_mt.charmap import CharMap, check_absent, letters_lost_in_words, load_char_map, lost_letters, roundtrip_report
from igt_dict_mt.config import TrainConfig
from igt_dict_mt.data.examples import Example
from igt_dict_mt.training import _Data, resolve_char_map

JAPHUG = "kʰa ʑo ɬɤndʐi sɯɴqʰi ɕirɴɢo [“aʑɯɣ” l̥amu tɕe …"


def fake_tokenizer_roundtrip(text: str) -> str:
    """Behaves like NLLB's tokenizer on these letters: NFKC (ʰ -> h, … -> ...), and drops letters it lacks."""
    unknown = set("ʑʐɴɢ“”̥")
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if ch not in unknown).strip()


def test_japhug_map_loads_and_swaps_back_exactly():
    cmap = load_char_map("japhug")
    assert cmap.forward["ʰ"] == "ʻ" and cmap.forward["ʑ"] == "ź" and cmap.forward["̥"] == "̊"
    mapped = cmap.apply(JAPHUG)
    assert not set(mapped) & set(cmap.forward)                 # no unwritable letter left
    assert cmap.reverse(mapped) == JAPHUG
    assert load_char_map("warlpiri") is None


def test_text_without_mapped_letters_is_unchanged():
    cmap = load_char_map("japhug")
    english = "The child went to Café Noël."
    assert cmap.apply(english) == english and cmap.reverse(english) == english


def test_map_must_be_one_to_one_single_letters_and_disjoint():
    with pytest.raises(ValueError):
        CharMap({"a": "x", "b": "x"})
    with pytest.raises(ValueError):
        CharMap({"a": "xy"})
    with pytest.raises(ValueError):
        CharMap({"a": "b", "b": "c"})


def test_replacement_letters_must_not_occur_in_the_data():
    cmap = load_char_map("japhug")
    check_absent(cmap, [JAPHUG, "The child went."])
    with pytest.raises(ValueError):
        check_absent(cmap, ["źle"])                              # Polish ź would be swapped to ʑ on the way back


def test_roundtrip_report_finds_lost_letters_and_the_map_restores_them():
    cmap = load_char_map("japhug")
    refs = [JAPHUG, "tɕe nɯ ʑo kɤ-ndza"]
    r = roundtrip_report(cmap, refs, fake_tokenizer_roundtrip)
    assert set(r["without_map"]["lost_letters"]) == {"ʰ", "ʑ", "ʐ", "ɴ", "ɢ", "“", "”", "̥", "…"}
    assert r["without_map"]["best_chrfpp"] < 90
    assert r["with_map"]["lost_letters"] == {"…": 1}             # the listed known loss only
    assert r["with_map"]["references_with_every_letter"] == 1
    with pytest.raises(ValueError):                              # a map that misses a letter is refused
        roundtrip_report(CharMap({"ʰ": "ʻ"}), refs, fake_tokenizer_roundtrip)


def test_lost_letters_ignore_spacing():
    assert lost_letters(["nɯ ra ."], ["nɯ ra."]) == {}
    assert lost_letters(["ʑo"], ["o"]) == {"ʑ": 1}


def test_letters_lost_in_words_counts_word_tokens():
    lost = letters_lost_in_words("ʑo ʑo kʰa tɕe".split(), fake_tokenizer_roundtrip)
    assert lost["ʑ"]["word_tokens"] == 2 and lost["ʰ"]["word_tokens"] == 1 and "t" not in lost


def ex(words, glosses, translation):
    return Example(uid="u", language="japhug", glottocode="japh1234", source="x", glosslm_ids=["u"],
                   surface=" ".join(words), segmented=None, glosses=" ".join(glosses), translation=translation,
                   translation_raw=translation, igt_words=list(words), igt_glosses=list(glosses), aligned=True)


def rev(condition, **kw):
    return TrainConfig(language="japhug", condition=condition, direction="from_english", tgt_lang="new", **kw)


def test_data_maps_only_target_language_text(tmp_path):
    cmap = load_char_map("japhug")
    e = ex(["ʑo", "kʰa"], ["self", "go"], "He went “home” (kʰa).")
    plain = _Data("test", [e], rev("r0_english"), tmp_path, write=False)
    mapped = _Data("test", [e], rev("r0_english"), tmp_path, write=False, cmap=cmap)
    assert mapped.model_src == plain.src == ["He went “home” (kʰa)."]  # English input is never mapped
    assert mapped.sha256 == plain.sha256                                # so r0/r3 inputs match the r1 runs
    assert mapped.ref == ["ʑo kʰa"] and mapped.model_ref == ["źo kʻa"]  # scored in the language's own spelling

    e.dict_targets = ["", "", "ʑo", ""]
    mapped7 = _Data("test", [e], rev("r7_english_dict"), tmp_path, write=False, cmap=cmap)
    assert mapped7.src == ["He / went / “home” / ʑo / (kʰa)."]          # written to src.txt as spelled
    assert mapped7.model_src == ["He / went / “home” / źo / (kʰa)."]    # the dictionary word reaches the model whole
    assert e.dict_targets == ["", "", "ʑo", ""]                         # the example itself is not changed


def test_char_map_setting_is_checked():
    assert resolve_char_map(rev("r0_english")) is None
    assert resolve_char_map(rev("r0_english", char_map=True)).forward["ʑ"] == "ź"
    with pytest.raises(ValueError):
        resolve_char_map(TrainConfig(language="warlpiri", condition="r0_english", direction="from_english",
                                     tgt_lang="new", char_map=True))       # Warlpiri has no map
    # into English the map applies to the source (Western Apache: 43% of words lose a letter)
    assert resolve_char_map(TrainConfig(language="japhug", condition="c0_text", char_map=True)).forward["ʑ"] == "ź"


def test_char_map_into_english_maps_the_source_only(tmp_path):
    from igt_dict_mt.data.examples import Example

    cmap = resolve_char_map(TrainConfig(language="western_apache", condition="c3_full_igt", char_map=True))
    e = Example(uid="u", language="western_apache", glottocode="west2615", source="t", glosslm_ids=[],
                surface="Bigaa’ yáłti’.", segmented="Bi-gaa’ yáłti’.", glosses="3SG-wife speak",
                translation="His wife’s word.", translation_raw="His wife’s word.",
                igt_words=["Bigaa’", "yáłti’."], igt_glosses=["3SG-wife", "speak"], aligned=True)
    cfg = TrainConfig(language="western_apache", condition="c3_full_igt", char_map=True)
    d = _Data("test", [e], cfg, tmp_path, write=False, cmap=cmap)
    assert d.src == ["Bigaa’ / 3SG-wife / yáłti’. / speak"]               # written as spelled
    assert d.model_src == ["Bigaaʼ / 3SG-wife / yáłtiʼ. / speak"]         # the glottal stop reaches the model
    assert d.model_ref == d.ref == ["His wife’s word."]                   # English target unchanged
    d0 = _Data("test", [e], TrainConfig(language="western_apache", condition="c0_text", char_map=True), tmp_path,
               write=False, cmap=cmap)
    assert d0.model_src == ["Bigaaʼ yáłtiʼ."]


def test_real_tokenizer_writes_every_mapped_letter():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang="eng_Latn",
                                                         tgt_lang="eng_Latn", local_files_only=True)
    except Exception:
        pytest.skip("NLLB tokenizer not in the local cache")
    from igt_dict_mt.charmap import tokenizer_roundtrip

    cmap = load_char_map("japhug")
    rt = tokenizer_roundtrip(tok)
    sentence = JAPHUG.replace(" …", "")
    assert rt(sentence) != sentence                                     # without the map letters are lost
    assert cmap.reverse(rt(cmap.apply(sentence))) == sentence
    assert tok.unk_token_id not in tok(text_target=cmap.apply(sentence))["input_ids"]
