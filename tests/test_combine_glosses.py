"""scripts/combine_glosses.py: the K3 agreement rule (no model)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("combine_glosses", ROOT / "scripts" / "combine_glosses.py")
cg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cg)


def test_agree():
    assert cg.agree("dog", "dog")
    assert cg.agree("spear-ERG", "spearing-Poss")     # 4-letter rule on the stems
    assert not cg.agree("big-ERG", "bigger-Poss")    # the rule needs 4 letters
    assert cg.agree("1SG-ERG", "ERG")                 # neither has a stem
    assert not cg.agree("dog", "spear")
    assert not cg.agree("dog", "ERG")


def test_combine_row_keeps_agreeing_words_only():
    gemma = {"segmentation": "Tyarntu wiringki-tyu yarlki-rnu .", "glosses": "dog big-1SG.OBJ bite-PST"}
    byt5 = {"segmentation": "Tyarntu wiringki-tyu yarlki-rnu", "glosses": "what big-Poss bite-Past"}
    seg, gl, kept, n = cg.combine_row(gemma, byt5)
    assert (seg, gl, kept, n) == ("Tyarntu wiringki-tyu yarlki-rnu", "? big-1SG.OBJ bite-PST", 2, 3)


def test_combine_row_word_counts_differ():
    gemma = {"segmentation": "Tyarntu wiringki-tyu", "glosses": "dog big-1SG.OBJ"}
    byt5 = {"segmentation": "Tyarntu wiringki-tyu yarlki-rnu", "glosses": "dog big-Poss bite-Past"}
    assert cg.combine_row(gemma, byt5) == ("Tyarntu wiringkityu", "? ?", 0, 2)
