"""Dictionary example sentences as extra training pairs (scripts/build_dict_examples.py)."""
import importlib.util
from pathlib import Path

from igt_dict_mt.conditions import build_input, supports
from igt_dict_mt.data.examples import Example

spec = importlib.util.spec_from_file_location("bde", Path(__file__).parents[1] / "scripts" / "build_dict_examples.py")
bde = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bde)


def test_interlinear_joins_affixes_to_words():
    ws, gs = bde.interlinear(r"tíi\tkakaríi\tkhoṇḍ\t-á\t-íl\t-i", r"3SG.OBL\tskull\ttalk\t-CAUS\t-PFV\t-F")
    assert ws == ["tíi", "kakaríi", "khoṇḍ-á-íl-i"]
    assert gs == ["3SG.OBL", "skull", "talk-CAUS-PFV-F"]
    assert bde.interlinear("", "") is None
    assert bde.interlinear(r"a\tb", "x") is None


def test_words_strip_edge_punctuation():
    assert bde.words("aníi wée, «hínu» .") == ["aníi", "wée", "hínu"]


def test_near_duplicates_are_caught():
    a = bde.grams("tíi kakaríi khoṇḍéeli.")
    assert bde.jaccard(a, bde.grams("Tíi kakaríi khoṇḍéeli")) == 1.0
    assert bde.jaccard(a, bde.grams("tíi kakaríi khoṇḍéeli ba")) >= bde.EVAL_JACCARD
    assert bde.jaccard(a, bde.grams("aninaám wíi keéna pilaáanu")) < bde.EVAL_JACCARD


def test_palula_letters_and_text_codes():
    assert bde.apply_letters("palula", "ɡiɡeen gak") == "ɡiɡeen ɡak"
    assert bde.apply_letters("sanzhi", "gak") == "gak"
    rows = [{"translation_raw": "x.’ (A:KAT020)"}, {"translation_raw": "y.’ (PHL-Katamosh:009-010)"},
            {"translation_raw": "z.’ (B:FOY065)"}, {"translation_raw": "no reference"}]
    assert bde.eval_texts(rows) == {"KAT", "FOY"}


def test_dictionary_inputs_build_on_unglossed_example_rows():
    e = Example(uid="kalamang:dictionaria:XV1", language="kalamang", glottocode="kara1499", source="dictionaria",
                glosslm_ids=[], surface="Kara gonggungnin.", segmented=None, glosses="", translation="They called.",
                translation_raw="They called.", igt_words=["Kara", "gonggungnin"], aligned=False,
                gloss_source="dictionary_example")
    e.dict_glosses = ["2SG", ""]
    assert build_input(e, "c11_pub_c7_stems") == "Kara / 2SG / gonggungnin"
    assert build_input(e, "c0_text") == "Kara gonggungnin."
    assert all(supports(e, c) for c in ("c0_text", "r0_english", "c11_pub_c7_stems", "r11_english_pub_r7"))
    assert not supports(e, "c3_full_igt") and not supports(e, "c7_dict_stems")


def test_doreco_rows_take_published_lookups_only():
    """Teop's DoReCo rows have no glosses: published inputs read their words; gloss inputs and embeddings do not."""
    from igt_dict_mt.conditions import supports
    from igt_dict_mt.data.examples import Example
    ex = Example(uid="teop:doreco:1", language="teop", glottocode="teop1238", source="doreco", glosslm_ids=["1"],
                 surface="a naono", segmented=None, glosses="", translation="the child", translation_raw="the child",
                 igt_words=["a", "naono"], aligned=False)
    assert supports(ex, "c10_pub_stems") and supports(ex, "r10_english_pub")
    assert not supports(ex, "c3_full_igt") and not supports(ex, "e10_pub_stems") and not supports(ex, "c7_dict_stems")
