"""scripts/silver_compare.py: arm parsing (drive letters, several grids) and finding runs across grids."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("silver_compare", ROOT / "scripts" / "silver_compare.py")
sc = importlib.util.module_from_spec(_spec)
sys.modules["silver_compare"] = sc
_spec.loader.exec_module(sc)


def test_parse_arm_relative_and_suffix():
    assert sc.parse_arm("r0=experiments/runs/r1_from_english:r0_english") == (
        "r0", None, [Path("experiments/runs/r1_from_english")], "r0_english", "")
    label, lang, grids, cond, suffix = sc.parse_arm("r0@japhug=runs/sweep:r0_english:_learning_rate0.0003")
    assert (label, lang, grids, cond, suffix) == ("r0", "japhug", [Path("runs/sweep")], "r0_english",
                                                  "_learning_rate0.0003")


def test_parse_arm_drive_letters_and_several_grids():
    label, lang, grids, cond, suffix = sc.parse_arm(
        "c3=D:/a/runs/p3_lr_sweep+D:/a/runs/p3_seeds:c3_full_igt:_learning_rate0.0003")
    assert grids == [Path("D:/a/runs/p3_lr_sweep"), Path("D:/a/runs/p3_seeds")]
    assert (cond, suffix) == ("c3_full_igt", "_learning_rate0.0003")
    assert sc.parse_arm("x=D:/a/b:r7_english_dict")[2:] == ([Path("D:/a/b")], "r7_english_dict", "")


def _run(grid: Path, name: str, status: str = "complete"):
    d = grid / name
    d.mkdir(parents=True)
    (d / "manifest.yaml").write_text(f"status: {status}\n", encoding="utf-8")


def test_find_runs_across_grids(tmp_path):
    a, b = tmp_path / "sweep", tmp_path / "seeds"
    _run(a, "japhug_c3_full_igt_s1_lr")
    _run(b, "japhug_c3_full_igt_s2_lr")
    _run(b, "japhug_c3_full_igt_s3_lr", status="running")
    found = sc.find_runs([a, b], "japhug", "c3_full_igt", "_lr", [1, 2, 3])
    assert found == {1: a / "japhug_c3_full_igt_s1_lr", 2: b / "japhug_c3_full_igt_s2_lr"}
    assert sc.find_runs(a, "japhug", "c3_full_igt", "_lr", [1, 2]) == {1: a / "japhug_c3_full_igt_s1_lr"}


def test_find_runs_refuses_a_seed_in_two_grids(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, "warlpiri_r0_english_s1")
    _run(b, "warlpiri_r0_english_s1")
    with pytest.raises(ValueError, match="more than one grid"):
        sc.find_runs([a, b], "warlpiri", "r0_english", "", [1])
