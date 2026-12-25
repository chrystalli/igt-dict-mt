from igt_dict_mt.text import (
    clean_surface,
    clean_translation,
    has_judgement_marker,
    is_punct_token,
    surface_key,
    translation_key,
)


def test_clean_surface_removes_boundaries_and_markers():
    assert clean_surface("Kofi re-to boɔ à-kɔ") == "Kofi reto boɔ àkɔ"
    assert clean_surface("Kodwo na *(ɔ-) dii") == "Kodwo na ɔ dii"
    assert clean_surface("*Ama dii") == "Ama dii"


def test_segmented_and_unsegmented_share_surface_key():
    assert surface_key("ndʑi-tɯ-wxti ɲɯ-naχtɕɯɣ") == surface_key("ndʑitɯwxti ɲɯnaχtɕɯɣ")
    # Tone marks and punctuation do not create a new key.
    assert surface_key("àkɔ .") == surface_key("akɔ")


def test_clean_translation_strips_citations_html_and_quotes():
    raw = "They have the same size.' (`Their size is the same.') (24-ZmbrWpGa) <a href=\"https://doi.org/x\">doi</a>"
    assert clean_translation(raw) == "They have the same size.' (`Their size is the same.')"
    assert clean_translation("It was harming people.' (150827 taisui)") == "It was harming people."
    assert clean_translation("Ama must marry some professor.' (SU)") == "Ama must marry some professor."
    assert clean_translation("The first year' (elicitation based on ex:stu.kWmAku)") == "The first year"


def test_clean_translation_keeps_content_parentheses():
    assert clean_translation("The civilian(s) fled") == "The civilian(s) fled"
    assert clean_translation("He hit (him)") == "He hit (him)"


def test_translation_key_ignores_case_and_punctuation():
    assert translation_key("The child is removing the weeds.") == translation_key("the child is removing the weeds")


def test_judgement_and_punct_helpers():
    assert has_judgement_marker("*Ama dii") and has_judgement_marker("?? Ama") and has_judgement_marker("#Kodwo")
    assert not has_judgement_marker("Ama dii")
    assert is_punct_token(".") and is_punct_token("...") and not is_punct_token("a.")


def test_strict_codes_drops_source_material_after_the_closing_quote():
    from igt_dict_mt.text import drop_trailing_codes
    cases = {
        "He ploughed his own field.' (A:CHE070925)": "He ploughed his own field.",
        "He got down [from the tree] and escaped [downhill].' (B:CLE377)": "He got down from the tree and escaped downhill.",
        "Tortoise and crow, they were friends.’ (lit.: ‘They were people and [his] friend.’) (NF_Narr17)":
            "Tortoise and crow, they were friends.",
        "Blow on the fire for me.’ (NF_Elic17": "Blow on the fire for me.",
        "They keep searching.’ (NF_Song17))": "They keep searching.",
        "The carver has carved many things.’ *The carver is carving many things. (NF_Elic17)": "The carver has carved many things.",
        "When Nagarjuti came, he asked her what happened.' (MAB029)": "When Nagarjuti came, he asked her what happened.",
        "to give birth (of animals)": "to give birth of animals",
    }
    for raw, want in cases.items():
        assert clean_translation(raw, strict=True, codes=True) == want, raw
    # without codes, strict cleaning keeps the code (the reason for the option); an inner quote with words stays
    assert "CHE070925" in clean_translation("He ploughed his own field.' (A:CHE070925)", strict=True)
    assert drop_trailing_codes("He said ‘go’ (to them) and left.") == "He said ‘go’ (to them) and left."


def test_surface_rules():
    import pytest
    from igt_dict_mt.text import apply_surface_rules
    assert apply_surface_rules("[tíi]SBJ [teeṇíi c̣híitra wée]IO [bhootíi]DO thíili", ["bracket_labels"]) == \
        "tíi teeṇíi c̣híitra wée bhootíi thíili"
    assert apply_surface_rules("aulaád [mirmaadikoór phaṭakeé]", ["bracket_labels"]) == "aulaád mirmaadikoór phaṭakeé"
    assert apply_surface_rules("o-∅-mbwá ba-hiHk-á̲", ["zero_marks", "floating_tones"]) == "o--mbwá ba-hik-á̲"
    assert clean_surface(apply_surface_rules("o-∅-mbwá ba-hiHk-á̲", ["zero_marks", "floating_tones"])) == "ombwá bahiká̲"
    assert apply_surface_rules("aha ndí̲iHbuHkumá̲", []) == "aha ndí̲iHbuHkumá̲"
    with pytest.raises(ValueError):
        apply_surface_rules("x", ["no_such_rule"])


def test_strict_codes_drops_notes_and_clarifications():
    cases = {
        "Either you or I will go to the jungle.’ (o < TP o ‘or’)": "Either you or I will go to the jungle.",
        "Who killed the pigs?’ [elicited]": "Who killed the pigs?",
        "They put them in your dish.’ [ulwa014_39:19]": "They put them in your dish.",
        "But the daughter later told him [= the father]: no": "But the daughter later told him: no",
        "Who [= which (two) people] killed the pigs?": "Who killed the pigs?",
        "They are busy cooking.’ (stresses that they have already started)": "They are busy cooking.",
    }
    for raw, want in cases.items():
        assert clean_translation(raw, strict=True, codes=True) == want, raw
