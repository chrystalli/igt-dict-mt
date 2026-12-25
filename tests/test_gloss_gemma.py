"""scripts/gloss_gemma.py helpers: reply parsing, validation, prompts, retrieval, lookup fallback (no model)."""

import importlib.util
from pathlib import Path

from igt_dict_mt.data.examples import Example, align_words_and_glosses

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gloss_gemma", ROOT / "scripts" / "gloss_gemma.py")
gg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gg)


def ex(uid, surface, segmented, glosses, translation="t"):
    w, g, ok = align_words_and_glosses(segmented, glosses)
    return Example(uid=uid, language="warlpiri", glottocode="x", source="s", glosslm_ids=[], surface=surface,
                   segmented=segmented, glosses=glosses, translation=translation, translation_raw=translation,
                   igt_words=w, igt_glosses=g, aligned=ok, split="train")


def test_first_line_and_valid():
    reply = "```\nOutput: I(Ngaju)-ERG(rlu) see(nya)-NPST(nyi)\n```\nNote: done"
    line = gg.first_line(reply)
    assert line == "I(Ngaju)-ERG(rlu) see(nya)-NPST(nyi)"
    assert gg.valid("Ngajurlu nyanyi.", line)
    assert not gg.valid("Ngajurlu nyanyi kurdu.", line)            # a word missing
    assert not gg.valid("Ngajurlu nyangu.", line)                   # segments do not spell the sentence


def test_user_message():
    seed = [ex("w:1", "Ngajurlu nyanyi", "Ngaju-rlu nya-nyi", "I-ERG see-NPST", "I see.")]
    targets = {"w:1": "I(Ngaju)-ERG(rlu) see(nya)-NPST(nyi)"}
    m = gg.user_message("Warlpiri", seed, targets, "Nyuntu  nyanyi", "You see.")
    assert "Example 1\nText: Ngajurlu nyanyi\nTranslation: I see.\nOutput: I(Ngaju)" in m
    assert m.endswith("Text: Nyuntu nyanyi\nTranslation: You see.\nOutput:")
    zero = gg.user_message("Warlpiri", [], {}, "Nyuntu nyanyi", None)
    assert "Format example" in zero and "Translation:" not in zero.split("Now gloss")[1]


def test_nearest_and_lookup():
    seed = [ex("w:1", "Ngajurlu nyanyi", "Ngaju-rlu nya-nyi", "I-ERG see-NPST"),
            ex("w:2", "Kurdu ka parnka", "Kurdu ka parnka", "child PRS run"),
            ex("w:3", "Kurdu ka wangka", "Kurdu ka wangka", "child PRS speak")]
    assert [e.uid for e in gg.nearest("Kurdu ka parnkami", seed, 2)] == ["w:2", "w:3"]
    lk = gg.Lookup(seed)
    line = lk.line("Kurdu ka nyanyi yapa.")
    assert line == "child(Kurdu) PRS(ka) see(nya)-NPST(nyi) ?(yapa.)"
    assert gg.valid("Kurdu ka nyanyi yapa.", line)


def test_split_on_oom_halves_until_it_fits():
    class FakeOOM(Exception):
        pass

    calls, freed = [], []

    def gen(batch):
        calls.append(len(batch))
        if len(batch) > 2:
            raise FakeOOM
        return [x * 10 for x in batch]

    splits = []
    out = gg.split_on_oom(gen, [1, 2, 3, 4, 5, 6, 7, 8], FakeOOM, lambda: freed.append(1), splits)
    assert out == [10, 20, 30, 40, 50, 60, 70, 80]          # order kept
    assert calls == [8, 4, 2, 2, 4, 2, 2] and splits == [8, 4, 4] and len(freed) == 3
    assert gg.split_on_oom(gen, [1, 2], FakeOOM) == [10, 20]  # fits: one call, nothing split


def test_split_on_oom_reraises_for_one_item():
    class FakeOOM(Exception):
        pass

    def gen(batch):
        raise FakeOOM

    import pytest
    with pytest.raises(FakeOOM):
        gg.split_on_oom(gen, [1, 2], FakeOOM)


def test_given_segmentation_keeps_words_that_spell():
    assert gg.given_segmentation("Tyarntu wiringkityu yarlkirnu .", "Tyarntu wiringki-tyu yarlki-rnu") == \
        "Tyarntu wiringki-tyu yarlki-rnu"
    # a segmented word that does not spell its word gives way to the word itself
    assert gg.given_segmentation("Tyarntu wiringkityu yarlkirnu", "Tyarntu wiri-tyu yarlki-rnu") == \
        "Tyarntu wiringkityu yarlki-rnu"
    # word counts differ: every word unsegmented
    assert gg.given_segmentation("Tyarntu wiringkityu yarlkirnu", "Tyarntu wiringki-tyu") == "Tyarntu wiringkityu yarlkirnu"


def test_valid_slots():
    given = "Tyarntu wiringki-tyu yarlki-rnu"
    assert gg.valid_slots(given, "dog(Tyarntu) big(wiringki)-1SG.OBJ(tyu) bite(yarlki)-PST(rnu)")
    assert gg.valid_slots(given, "dog(tyarntu) big(wiringki)-1SG.OBJ(tyu) bite(yarlki)-PST(rnu)")   # case aside
    assert not gg.valid_slots(given, "dog(Tyarntu) big(wiringkityu) bite(yarlki)-PST(rnu)")          # segments changed
    assert not gg.valid_slots(given, "dog(Tyarntu) big(wiringki)-1SG.OBJ(tyu)")                     # a word missing


def test_slot_message_and_hints():
    seed = [ex("w:1", "Ngajurlu nyanyi", "Ngaju-rlu nya-nyi", "I-ERG see-NPST", "I see.")]
    targets = {"w:1": "I(Ngaju)-ERG(rlu) see(nya)-NPST(nyi)"}
    lookup = gg.Lookup(seed)
    given = gg.given_segmentation("Ngajurlu nyanyi", "Ngaju-rlu nya-nyi")
    hints = gg.hint_text("Ngajurlu nyanyi", given, "me-ERG look-NPST", lookup)
    assert hints == "Ngaju-rlu: glosser me-ERG; word list I-ERG; nya-nyi: glosser look-NPST; word list see-NPST"
    m = gg.user_message_slots("Warlpiri", seed, targets, "Ngajurlu nyanyi", None, given, hints)
    assert "Segments: Ngaju-rlu nya-nyi\nOutput: I(Ngaju)" in m              # the example shows its segments
    assert m.endswith("Segments: Ngaju-rlu nya-nyi\nHints (may be wrong): " + hints + "\nOutput:")
    assert "Translation:" not in m.split("Now gloss")[1]
    # no hint for an unknown word whose glosser output is "?"
    assert gg.hint_text("Kurdu", "Kurdu", "?", lookup) == ""


def test_valid_slots_ignores_edge_punctuation():
    assert gg.valid_slots("Purra-nja-rla nga-rnu", "cook(Purra)-NP(nja)-INF(rla) eat(nga)-PST(rnu.)")
    assert not gg.valid_slots("Purra-nja-rla nga-rnu", "cook(Purra)-NP(nja)-INF(rla) eat(ngarnu.)")
