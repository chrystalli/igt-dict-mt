"""r13_interleaved_gloss: r4's minority-stem items, each after the English word it belongs with."""

import gzip
import json
from dataclasses import replace

import pytest

from igt_dict_mt.conditions import FROM_ENGLISH, NEEDS_LINKS, build_input
from igt_dict_mt.data.examples import Example
from igt_dict_mt.interleave import attach_interleaved, place_items, token_words


def japhug(links_note=""):
    # "They built a house." kʰa / PL / IFR-fkaβ-DU (the Input formats page's sentence)
    return Example(uid="j1", language="x", glottocode="x", source="imtvault", glosslm_ids=["j1"],
                   surface="kʰa ra cʰɤfkaβndʑi", segmented="kʰa ra cʰɤ-fkaβ-ndʑi", glosses="house PL IFR-cover-DU",
                   translation="They built a house.", translation_raw="They built a house.",
                   igt_words=["kʰa", "ra", "cʰɤfkaβndʑi"], igt_glosses=["house", "PL", "IFR-cover-DU"],
                   aligned=True, split="test")


def test_token_words_maps_english_tokens_to_whitespace_words():
    assert token_words("Laka's house, on the right.") == [0, 1, 2, 3, 4]
    assert token_words("well -- 3 dogs") == [0, 3]


def test_items_follow_stem_matches_then_links_and_the_rest_keep_target_order():
    e = japhug()
    # cʰɤfkaβndʑi is aligned to "built" (content word) and "They" (function word); ra to nothing
    after, rules = place_items(e, [[2, 1], [2, 0]])
    assert after == [3, -1, 1] and rules == ["stem", "unplaced", "link_content"]
    e.item_after = after
    assert build_input(e, "r13_interleaved_gloss") == "They / built / IFR-fkaβ-DU / a / house. / kʰa // PL"
    # same items as r4, in another order
    assert build_input(e, "r4_minority_gloss") == "They built a house. // kʰa / PL / IFR-fkaβ-DU"


def test_link_to_a_function_word_is_the_last_resort_and_items_on_one_word_keep_target_order():
    e = japhug()
    after, rules = place_items(e, [[2, 1], [1, 0]])
    assert rules == ["stem", "link_any", "link_content"]
    e.item_after = after
    assert build_input(e, "r13_interleaved_gloss") == "They / PL / built / IFR-fkaβ-DU / a / house. / kʰa"
    e.item_after = [3, 3, 3]
    assert build_input(e, "r13_interleaved_gloss") == "They / built / a / house. / kʰa PL IFR-fkaβ-DU"


def test_r13_needs_positions_and_they_are_never_written_to_splits():
    e = japhug()
    assert "r13_interleaved_gloss" in NEEDS_LINKS and "r13_interleaved_gloss" in FROM_ENGLISH
    with pytest.raises(ValueError):
        build_input(e, "r13_interleaved_gloss")
    e.item_after = [3, -1, 1]
    assert "item_after" not in e.to_dict()
    # a letter map copies the example with replace(); positions survive and items come from the mapped segmentation
    mapped = replace(e, segmented="kʻa ra cʻɤ-fkaβ-ndźi", igt_words=["kʻa", "ra", "cʻɤfkaβndźi"])
    assert build_input(mapped, "r13_interleaved_gloss") == "They / built / IFR-fkaβ-DU / a / house. / kʻa // PL"


def test_attach_interleaved_reads_links_by_uid_and_counts_rules(tmp_path):
    path = tmp_path / "x.links.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump({"links": {"j1": [[2, 1]]}}, fh)
    a, b = japhug(), replace(japhug(), uid="j2")
    stats = attach_interleaved({"test": [a, b]}, str(path))
    assert a.item_after == [3, -1, 1] and b.item_after == [3, -1, -1]   # j2 has no links: only the stem match
    assert stats["test"] == {"items": 6, "stem": 2, "link_content": 1, "link_any": 0, "unplaced": 3,
                             "placed_share": 0.5}
