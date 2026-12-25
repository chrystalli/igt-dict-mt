import re

import pytest

from igt_dict_mt.glosses import classify_component, grammar_gloss, lexical_gloss, placeholder_gloss, stems


@pytest.mark.parametrize("comp,cls", [
    ("PROG", "gram"), ("3SG", "gram"), ("ERGk", "gram"), ("1p", "gram"), ("A", "gram"),
    ("throw", "lex"), ("Kofi", "lex"), ("be", "lex"), ("-", "empty"), ("", "empty"),
])
def test_classify_component(comp, cls):
    assert classify_component(comp) == cls


@pytest.mark.parametrize("comp", [
    "Erg", "Past", "Npast", "PresImpf", "1sgObj", "3Dat", "FactC", "1DualExcl", "NPast", "Erg,",  # Warlpiri
    "Gr1", "3PRel", "Irr",                                                                         # Hausa
    "Neg", "PostP",                                                                                # Akan
])
def test_title_and_camel_case_labels_are_grammatical(comp):
    assert classify_component(comp) == "gram"


@pytest.mark.parametrize("comp", [
    "Kofi", "Ama", "Abdu", "Indo", "Jakamarra", "Yuendumu", "Tibet", "Who",  # names and words
    "all", "past", "top", "dual",                                            # lower-case English stays lexical
    "AUTOgoII", "FACTbe", "PCPbe",                                           # fused tag+stem stays lexical
])
def test_names_words_and_fused_stems_stay_lexical(comp):
    assert classify_component(comp) == "lex"


@pytest.mark.parametrize("comp", [
    "3ms", "3fs", "2sm", "3m", "2fs/", "3msREL",          # Hausa person-gender
    "1sS", "3dS", "2sERG", "3dlSUBJ", "3i",                # Warlpiri person-role
    "3→3", "2→1", "3'→3", "S/O", "S/A",                    # Japhug direction and roles
    "3SG/ANIM", "IMPFV/", "VN/", "/3PL", "1/2PL",          # slash-joined labels
    "DU^+3", "IRR^", "2^",                                 # Japhug caret marks
    "erg", "nonpast", "pres", "aux", "cop",                # lower-case labels
])
def test_person_direction_slash_and_lowercase_labels_are_grammatical(comp):
    assert classify_component(comp) == "gram"


@pytest.mark.parametrize("comp", [
    "hard1", "innocent1III", "keep2",                      # sense-numbered stems
    "ABS/*food", "DAT/woman", "hear/", "3msthat",          # mixed or lexical
    "pass", "cause", "pot", "sɛ",                          # ambiguous or unglossed words
])
def test_sense_numbers_and_mixed_components_stay_lexical(comp):
    assert classify_component(comp) == "lex"


def test_warlpiri_cased_glosses_split_correctly():
    assert lexical_gloss("dog-Erg-1sgObj") == "dog"
    assert grammar_gloss("dog-Erg-1sgObj") == "STEM-Erg-1sgObj"
    assert grammar_gloss("bite-Past") == "STEM-Past"
    assert stems(["Jakamarra-Erg", "bite-PresImpf"]) == ["Jakamarra", "bite"]


@pytest.mark.parametrize("word,lex,gram", [
    ("PROG-throw", "throw", "PROG-STEM"),
    ("3SG.POSS-on", "on", "3SG.POSS-STEM"),
    ("look.HAB", "look", "STEM.HAB"),
    ("DEF", "", "DEF"),
    ("child", "child", "STEM"),
    ("go.out-III", "go.out", "STEM-III"),
    ("[Jakamarra-GENi", "Jakamarra", "STEM-GENi"),
    ("NMLZ:DEG-be.big", "be.big", "NMLZ:DEG-STEM"),
    ("1SG=see~RED", "see", "1SG=STEM~RED"),
])
def test_lexical_and_grammar_gloss(word, lex, gram):
    assert lexical_gloss(word) == lex
    assert grammar_gloss(word) == gram


@pytest.mark.parametrize("word,expected", [
    ("PROG-throw", "STEM-STEM"),
    ("3SG.POSS-on", "STEM.STEM-STEM"),
    ("DEF", "STEM"),
    ("child", "STEM"),
    ("go.out-III", "STEM-STEM"),
    ("NMLZ:DEG-be.big", "STEM:STEM-STEM"),
    ("1SG=see~RED", "STEM=STEM~STEM"),
    ("dog-Erg-1sgObj", "STEM-STEM-STEM"),
    ("AOR:3→3-take.out", "STEM:STEM-STEM"),
])
def test_placeholder_gloss_keeps_grammar_gloss_shape(word, expected):
    assert placeholder_gloss(word) == expected
    # One placeholder per component of grammar_gloss, same separators.
    assert re.sub(r"[^-=~.:]+", "X", grammar_gloss(word)) == re.sub(r"[^-=~.:]+", "X", expected)


def test_stems_flattens_multiword_glosses():
    assert stems(["child", "DEF", "PROG-uproot", "go.out-III"]) == ["child", "uproot", "go", "out"]
