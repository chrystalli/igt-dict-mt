"""Published dictionaries (igt_dict_mt.published), the four inputs built from them, and strict reference cleaning."""
from igt_dict_mt.conditions import CONDITIONS, FROM_ENGLISH, NEEDS_PUBLISHED, build_input
from igt_dict_mt.data.examples import Example
from igt_dict_mt.published import (
    PublishedDictionary, attach_published_glosses, attach_published_targets, english_stem,
)
from igt_dict_mt.text import clean_translation

KAL_ENTRIES = [
    {"ID": "e1", "Headword": "um", "Variant_Form": "", "Part_Of_Speech": "n"},
    {"ID": "e2", "Headword": "*kahaman", "Variant_Form": "", "Part_Of_Speech": "n"},
    {"ID": "e3", "Headword": "=ko", "Variant_Form": "", "Part_Of_Speech": "clit"},
    {"ID": "e4", "Headword": "bal", "Variant_Form": "bal'", "Part_Of_Speech": "n"},
    {"ID": "e5", "Headword": "esa", "Variant_Form": "", "Part_Of_Speech": "n"},
    {"ID": "e6", "Headword": "esaun", "Variant_Form": "", "Part_Of_Speech": "n"},
]
KAL_SENSES = [
    {"Entry_ID": "e1", "Description": "house; home"},
    {"Entry_ID": "e2", "Description": "big house (for meetings)"},
    {"Entry_ID": "e3", "Description": "locative"},
    {"Entry_ID": "e4", "Description": "a dog"},
    {"Entry_ID": "e5", "Description": "father, dad"},
    {"Entry_ID": "e6", "Description": "father's sister"},
]
SAN_ENTRIES = [{"ID": "s1", "Headword": "abalij", "Variant_Form": "", "Part_Of_Speech": "v", "Morphology": "a-b-al-ij",
                "Past_Tense": "aballi", "Present_Tense": "", "Imperative_Form": "", "Plural_Form": "",
                "Oblique_Form": "", "Genitive_Form": ""}]
SAN_SENSES = [{"Entry_ID": "s1", "Description": "to open (a door)"}]


def kal():
    return PublishedDictionary(KAL_ENTRIES, KAL_SENSES, "kalamang")


def ex(uid, words, glosses, translation, split="train", group=0):
    return Example(uid=uid, language="kalamang", glottocode="kara1499", source="imtvault", glosslm_ids=[uid],
                   surface=" ".join(words), segmented=None, aligned=True,
                   glosses=" ".join(glosses), igt_words=words, igt_glosses=glosses, translation=translation,
                   translation_raw=translation, group=group, split=split)


def test_english_stem_takes_first_gloss_in_gloss_style():
    assert english_stem("to open (a door); to unlock") == "open"
    assert english_stem("only one, single") == "only.one"
    assert english_stem("") == ""


def test_kalamang_lookup_tiers():
    d = kal()
    assert d.lookup("Um") == "house"                  # exact, case and edge punctuation normalised
    assert d.lookup("bal’") == "dog"                   # apostrophe variants unified with the variant form
    assert d.lookup("umko") == "house"                 # clitic from the dictionary's own =ko entry stripped
    assert d.lookup("kahamanta") == "big.house"        # longest headword of 3+ letters beginning the word
    assert d.lookup("xyz") == ""


def test_sanzhi_gender_slot_and_listed_forms():
    d = PublishedDictionary(SAN_ENTRIES, SAN_SENSES, "sanzhi")
    assert d.lookup("abalij") == "open"
    assert d.lookup("uballi") == ""                    # no listed form, and no stem begins it
    assert d.lookup("awalli") == "open"                # listed past form with gender slot b -> w
    assert d.lookup("adalqun") == "open"               # verb stem a-d-al (gender varied) begins the word


def test_reverse_prefers_single_word_glosses():
    rev = kal().reverse()
    assert rev.lookup("house") == "um"                 # "house" alone beats "big house"
    assert rev.lookup("fathers") == "esa"              # regular suffix removed; "father" before "father's sister"
    assert rev.lookup("the") == ""                     # function words are not looked up


def test_attach_alone_and_combined():
    train = [ex("k1", ["um", "esa"], ["house", "father"], "the house of father", group=1),
             ex("k2", ["bal", "um"], ["dog", "house"], "dog house", group=2)]
    test = [ex("k3", ["umko", "tumun"], ["house=LOC", "child"], "in the house child", split="test", group=3)]
    splits = {"train": train, "test": test}
    stats = attach_published_glosses(splits, kal(), combine=False)
    assert test[0].dict_glosses == ["house", ""] and stats["splits"]["test"]["given"] == 1
    attach_published_glosses(splits, kal(), combine=True)
    assert test[0].dict_glosses == ["house", ""]
    attach_published_targets(splits, kal(), combine=False)
    assert test[0].dict_targets == ["", "", "um", ""]
    assert build_input(test[0], "r10_english_pub", "bracket") == "in the house [um] child"
    attach_published_glosses(splits, kal(), combine=False)
    assert build_input(test[0], "c10_pub_stems", "bracket") == "umko [house] tumun"


def test_registry():
    for name in NEEDS_PUBLISHED:
        assert name in CONDITIONS
    assert {"r10_english_pub", "r11_english_pub_r7"} <= FROM_ENGLISH
    assert not {"c10_pub_stems", "c11_pub_c7_stems"} & FROM_ENGLISH


def test_strict_reference_cleaning():
    s = "We walk [while we] wait for Nyong's father.' *[[conv1_3:44]](http://hdl.handle.net/10050/00-0000)"
    assert clean_translation(s, strict=True) == "We walk while we wait for Nyong's father."
    assert clean_translation("‎I (fem.) was not able to move (lit. shake) (my legs).", strict=True) == \
        "I was not able to move my legs."
    assert clean_translation("Rasul is praising himself. (E)", strict=True) == "Rasul is praising himself."
    assert clean_translation("our rich (people).", strict=True) == "our rich people."
    assert clean_translation("Murad_i wants Madina to see him_i.", strict=True) == "Murad wants Madina to see him."
    assert clean_translation("Fakfak's market' *", strict=True) == "Fakfak's market"
    # standard cleaning is unchanged
    assert clean_translation("our rich (people).") == "our rich (people)."


FWE_ENTRIES = [
    {"ID": "f1", "Headword": "mw-âncè", "Part_Of_Speech": "n", "Variant_Form": "", "Plural_Form": "b-âncè"},
    {"ID": "f2", "Headword": "bútùkà", "Part_Of_Speech": "v", "Variant_Form": "", "Plural_Form": ""},
    {"ID": "f3", "Headword": "ʹ!n-kórì", "Part_Of_Speech": "n", "Variant_Form": "", "Plural_Form": ""},
    {"ID": "f4", "Headword": "gîː", "Part_Of_Speech": "n", "Variant_Form": "yîː", "Plural_Form": "mà-gîː; mà-yîː"},
]
FWE_SENSES = [
    {"Entry_ID": "f1", "Description": "child"},
    {"Entry_ID": "f2", "Description": "run"},
    {"Entry_ID": "f3", "Description": "hare"},
    {"Entry_ID": "f4", "Description": "egg"},
]


def test_fwe_lookup_tiers_and_target_spelling():
    from igt_dict_mt.published import fwe_key, fwe_target_spelling
    d = PublishedDictionary(FWE_ENTRIES, FWE_SENSES, "fwe")
    assert fwe_key("ʹ!n-kórì") == "nkori" and fwe_key("ndí̲ayamó̲,") == "ndiayamo"
    assert d.entry("bâncè") == ("f1", "exact")          # a plural, tones ignored
    assert d.entry("kubútùkà") == ("f2", "exact")       # ku + verb
    assert d.entry("yíː") == ("f4", "exact")            # a dialect variant
    assert d.entry("babuHtuká̲".replace("H", "")) == ("f2", "affix")  # verb stem without its final vowel
    assert d.lookup("omwancewe") == "child"             # root anywhere in the word
    assert d.lookup("xyz") == ""
    assert fwe_target_spelling("mw-âncè") == "mwánce" and fwe_target_spelling("ʹ!n-kórì") == "nkóri"
    assert d.reverse().lookup("child") == "mwánce"


def test_palula_uses_the_suffix_rules():
    d = PublishedDictionary(KAL_ENTRIES, KAL_SENSES, "palula")
    assert d.lookup("umko") == d.lookup("um") == "house"


def test_ulwa_strips_one_object_clitic_first():
    entries = [{"ID": "u1", "Headword": "ama-", "Part_Of_Speech": "v", "Variant_Form": ""},
               {"ID": "u2", "Headword": "ma=", "Part_Of_Speech": "pro", "Variant_Form": ""},
               {"ID": "u3", "Headword": "-ap", "Part_Of_Speech": "", "Variant_Form": ""}]
    senses = [{"Entry_ID": "u1", "Description": "eat, drink"}, {"Entry_ID": "u2", "Description": "him, her, it"},
              {"Entry_ID": "u3", "Description": "perfective suffix"}]
    d = PublishedDictionary(entries, senses, "ulwa")
    assert d.proclitics == ["ma"]
    assert d.entry("maamap") == ("u1", "affix")      # ma= + ama- + -ap
    assert d.lookup("ama") == "eat"
    k = PublishedDictionary(entries, senses, "kalamang")
    assert k.proclitics == [] and k.lookup("maamap") != "eat"


def test_notes_first_stem_rule_only_for_the_later_languages():
    from igt_dict_mt.candidates import gloss_items
    from igt_dict_mt.published import english_stem, strip_notes
    d = "they (3pl subject pronoun, ‘3pl’; 3pl object marker)"
    assert english_stem(d) == "they.(3pl.subject.pronoun"          # the first rule, kept for Kalamang and Sanzhi
    assert english_stem(d, notes_first=True) == "they"
    assert strip_notes("frog species (small green (tree) frog, ‘x’)") == "frog species "
    assert strip_notes("child (possibly < Ap Ma") == "child "
    assert gloss_items("eat, drink (also: chew, bite)", notes_first=True) == ["eat", "drink"]
    entries = [{"ID": "u1", "Headword": "ndï", "Part_Of_Speech": "pro", "Variant_Form": ""}]
    senses = [{"Entry_ID": "u1", "Description": d}]
    assert PublishedDictionary(entries, senses, "ulwa").lookup("ndï") == "they"
    assert PublishedDictionary(entries, senses, "kalamang").lookup("ndï") == "they.(3pl.subject.pronoun"


def test_gender_slot_is_found_by_its_neighbours():
    from igt_dict_mt.published import _gender_slot
    cases = {("ač--b-arqʼ-ij", "ač barqʼij"): 3,      # the word boundary is a space
             ("ač--b-arqʼ-ij", "Ačbarqʼa"): 2,        # or nothing
             ("a-b-alt-ij", "abaltij"): 1,
             ("cːe-la--b-arqʼ-ij", "cːella barqʼa"): 7,
             ("b-iχː-ij", "mabiχːit"): 2,             # a prefix the headword does not have
             ("b-akʼ-ib-il", "dačʼibte"): 0,          # the plural marker, and a changed stem consonant
             ("ca-b", "cab"): 2}                      # nothing after the marker
    assert {c: _gender_slot(c[1], c[0]) for c in cases} == cases
    assert _gender_slot("baltul", "a-b-alt-ij") is None  # the preverb is missing: another verb's form
    assert _gender_slot("itul", "b-it-ij") is None     # the form has no marker
    assert _gender_slot("umul", "um-ul") is None       # Morphology has none


def test_sanzhi_negated_verb_does_not_take_the_plain_verbs_genders():
    entries = [{"ID": "s1", "Headword": "abaltij", "Part_Of_Speech": "v", "Variant_Form": "",
                "Morphology": "a-b-alt-ij", "Present_Tense": "baltul"},
               {"ID": "s2", "Headword": "baltij", "Part_Of_Speech": "v", "Variant_Form": "",
                "Morphology": "b-alt-ij", "Present_Tense": "baltul"}]
    senses = [{"Entry_ID": "s1", "Description": "forbid"}, {"Entry_ID": "s2", "Description": "leave"}]
    d = PublishedDictionary(entries, senses, "sanzhi")
    assert d.lookup("awaltij") == "forbid" and d.lookup("waltul") == "leave"
