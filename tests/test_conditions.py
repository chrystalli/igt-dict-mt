import re

import pytest

from igt_dict_mt.conditions import (
    CONDITIONS, NEEDS_CANDIDATES, NEEDS_ALIGNED, NEEDS_CHOICES, NEEDS_DICTIONARY, NEEDS_LINKS, NEEDS_PUBLISHED, NEEDS_REVERSE_DICTIONARY, build_input, supports,
)
from igt_dict_mt.glosses import grammar_gloss


def _ex(akan_examples, uid="akan:odin:a2"):
    return next(e for e in akan_examples if e.uid == uid)


def test_all_conditions_build_for_a_full_example(akan_examples):
    ex = _ex(akan_examples)
    # c7/r7: test_lexicon, test_reverse; c10/c11/r10/r11: test_published; c12/r12: test_candidates; c14: test_choose
    skip = (NEEDS_DICTIONARY | NEEDS_REVERSE_DICTIONARY | set(NEEDS_PUBLISHED) | set(NEEDS_CANDIDATES) | NEEDS_LINKS
            | set(NEEDS_CHOICES) | set(NEEDS_ALIGNED))  # c15/r15: test_candidates
    out = {c: build_input(ex, c) for c in CONDITIONS if c not in skip}
    assert out["c0_text"] == "Abɔfra nɔ rùtùtú nwúra nɔ ."
    assert out["r0_english"] == "The child is removing the weeds."
    assert out["r3_english_gloss"] == "The child is removing the weeds. // child / DEF / PROG-uproot / weed / DEF"
    assert out["c3_full_igt"] == ("Abɔfra / child / nɔ / DEF / rùtùtú / PROG-uproot / "
                                  "nwúra / weed / nɔ / DEF")
    assert out["c4_gloss_only"] == "child / DEF / PROG-uproot / weed / DEF"
    assert out["c2_lexical"] == "Abɔfra / child / nɔ / rùtùtú / uproot / nwúra / weed / nɔ"
    assert out["c5_grammar_only"] == ("Abɔfra / STEM / nɔ / DEF / rùtùtú / PROG-STEM / "
                                      "nwúra / STEM / nɔ / DEF")
    assert out["c6_placeholders"] == ("Abɔfra / STEM / nɔ / STEM / rùtùtú / STEM-STEM / "
                                      "nwúra / STEM / nɔ / STEM")


def test_c6_has_the_c5_layout_without_labels(akan_examples):
    def shape(gloss):
        return re.sub(r"[^-=~.:]+", "STEM", gloss)

    checked = 0
    for ex in akan_examples:
        if not ex.aligned:
            continue
        grams = [grammar_gloss(g) for g in ex.igt_glosses]
        expected = " / ".join(f"{w} / {shape(g)}" if g else w for w, g in zip(ex.igt_words, grams))
        c6 = build_input(ex, "c6_placeholders")
        assert c6 == expected
        assert c6.count(" / ") == build_input(ex, "c5_grammar_only").count(" / ")
        assert not re.search(r"PROG|DEF|CONS|PostP", c6)
        checked += 1
    assert checked >= 2


def test_no_condition_except_c2_c3_c4_leaks_stems(akan_examples):
    ex = _ex(akan_examples)
    for c in ("c0_text", "c1_segmented", "c5_grammar_only", "c6_placeholders"):
        text = build_input(ex, c).lower()
        assert "child" not in text and "weed" not in text and "uproot" not in text


def test_gloss_only_contains_no_source_words(akan_examples):
    ex = _ex(akan_examples)
    text = build_input(ex, "c4_gloss_only")
    assert not any(w in text for w in ex.igt_words)


def test_bracket_format(akan_examples):
    ex = _ex(akan_examples)
    assert build_input(ex, "c3_full_igt", "bracket").startswith("Abɔfra [child] nɔ [DEF]")


def test_c1_requires_segmentation(akan_examples):
    reprint = _ex(akan_examples, "akan:imtvault:b7")
    assert not supports(reprint, "c1_segmented")
    with pytest.raises(ValueError):
        build_input(reprint, "c1_segmented")


def test_unknown_condition_raises(akan_examples):
    with pytest.raises(ValueError):
        build_input(_ex(akan_examples), "c9_magic")
