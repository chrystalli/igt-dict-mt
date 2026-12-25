"""Minority-stem gloss lines for English -> target (r4_minority_gloss, r8_two_step)."""

import pytest

from igt_dict_mt.charmap import load_char_map
from igt_dict_mt.conditions import (
    build_input,
    check_direction,
    minority_stem_items,
    two_step_sentence,
    two_step_target,
)
from igt_dict_mt.config import TrainConfig
from igt_dict_mt.data.examples import Example
from igt_dict_mt.glosses import minority_stem_gloss, standard_label
from igt_dict_mt.training import _Data


@pytest.mark.parametrize("label, expected", [
    ("ERG", "ERG"), ("Erg", "ERG"), ("erg", "ERG"), ("poss", "POSS"),
    ("PAST", "PST"), ("Past", "PST"), ("Npast", "NPST"), ("NPast", "NPST"), ("NPAST", "NPST"), ("NPST", "NPST"),
    ("PresImpf", "PRS.IPFV"), ("Infin", "INF"), ("1sgObj", "1SG.OBJ"), ("1plIncl", "1PL.INCL"),
    ("3dS", "3DU.S"), ("2sERG", "2SG.ERG"), ("3Dat", "3.DAT"), ("1sg", "1SG"), ("3pl", "3PL"), ("Gr1", "GR1"),
    ("ERGk", "ERGk"), ("3→3", "3→3"), ("PERF", "PERF"),
    ("house", "house"), ("Kofi", "Kofi"),          # not labels: unchanged
])
def test_standard_label(label, expected):
    assert standard_label(label) == expected


@pytest.mark.parametrize("seg, gloss, expected", [
    ("cʰɤ-fkaβ-ndʑi", "IFR-cover-DU", "IFR-fkaβ-DU"),
    ("kʰa", "house", "kʰa"),
    ("ra", "PL", "PL"),                                 # a word glossed by labels only stays labels
    ("ʁzi", "be.necessary:FACT", "ʁzi:FACT"),           # one stem per morpheme, labels kept
    ("a-kɤ-ntɕʰoz", "1SG.POSS-OBJ:PCP-use", "1SG.POSS-OBJ:PCP-ntɕʰoz"),
    ("wiri-ngki=tyu", "big-Erg=1sgObj", "wiri-ERG=1SG.OBJ"),
    ("marlu-Ø", "kangaroo-NOM", "marlu-NOM"),
    ("[kɯ-si]", "SBJ:PCP-die", "SBJ:PCP-si"),           # brackets and edge punctuation dropped
    ("díūū.", "eat.FOC", "díūū.FOC"),
    ("panti-mi", "spear", None),                        # morphemes do not line up
])
def test_minority_stem_gloss(seg, gloss, expected):
    assert minority_stem_gloss(seg, gloss) == expected


def japhug_example(**kw):
    d = dict(uid="u", language="japhug", glottocode="japh1234", source="x", glosslm_ids=["u"],
             surface="kʰa ra cʰɤfkaβndʑi", segmented="kʰa ra cʰɤ-fkaβ-ndʑi", glosses="house PL IFR-cover-DU",
             translation="They built a house.", translation_raw="They built a house.",
             igt_words=["kʰa", "ra", "cʰɤfkaβndʑi"], igt_glosses=["house", "PL", "IFR-cover-DU"], aligned=True)
    d.update(kw)
    return Example(**d)


def test_r4_input_and_r8_target():
    e = japhug_example()
    assert build_input(e, "r4_minority_gloss") == "They built a house. // kʰa / PL / IFR-fkaβ-DU"
    assert build_input(e, "r8_two_step") == "They built a house."
    assert two_step_target(e, "slash") == "kʰa / PL / IFR-fkaβ-DU // kʰa ra cʰɤfkaβndʑi"


def test_words_that_do_not_line_up_are_given_as_written():
    e = japhug_example(glosses="house PL IFR-cover", igt_glosses=["house", "PL", "IFR-cover"])
    assert minority_stem_items(e) == (["kʰa", "PL", "cʰɤfkaβndʑi"], 1)
    e = japhug_example(segmented=None)                   # no segmentation: one morpheme per word
    assert minority_stem_items(e) == (["kʰa", "PL", "cʰɤfkaβndʑi"], 1)


def test_two_step_sentence():
    assert two_step_sentence("kʰa / PL / IFR-fkaβ-DU // kʰa ra cʰɤfkaβndʑi") == ("kʰa ra cʰɤfkaβndʑi", True)
    assert two_step_sentence("kʰa / PL //kʰa ra") == ("kʰa ra", True)
    assert two_step_sentence("kʰa ra cʰɤfkaβndʑi") == ("kʰa ra cʰɤfkaβndʑi", False)


def test_new_conditions_are_english_to_target_only():
    for c in ("r4_minority_gloss", "r8_two_step", "r17_minority_gloss_only"):
        check_direction(c, "from_english")
        with pytest.raises(ValueError):
            check_direction(c, "to_english")


def rev(condition):
    return TrainConfig(language="japhug", condition=condition, direction="from_english", tgt_lang="new", char_map=True)


def test_letter_map_reaches_minority_stems_but_not_english(tmp_path):
    cmap = load_char_map("japhug")
    e = japhug_example()
    d4 = _Data("test", [e], rev("r4_minority_gloss"), tmp_path, write=False, cmap=cmap)
    assert d4.src == ["They built a house. // kʰa / PL / IFR-fkaβ-DU"]          # written as spelled
    assert d4.model_src == ["They built a house. // kʻa / PL / IFR-fkaβ-DU"]    # the model reads mapped stems
    assert d4.ref == ["kʰa ra cʰɤfkaβndʑi"] and d4.model_ref == ["kʻa ra cʻɤfkaβndźi"]

    d8 = _Data("test", [e], rev("r8_two_step"), tmp_path, write=True, cmap=cmap)
    assert d8.model_src == ["They built a house."]
    assert d8.ref == ["kʰa ra cʰɤfkaβndʑi"]                                    # only the sentence is scored
    assert d8.model_ref == ["kʻa / PL / IFR-fkaβ-DU // kʻa ra cʻɤfkaβndźi"]
    assert (tmp_path / "test" / "target.txt").read_text(encoding="utf-8").strip() == two_step_target(e, "slash")
    assert e.segmented == "kʰa ra cʰɤ-fkaβ-ndʑi"                               # the example itself is not changed
