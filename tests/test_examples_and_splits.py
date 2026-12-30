from collections import Counter

from igt_dict_mt.data.build import select_language
from igt_dict_mt.data.examples import build_examples
from igt_dict_mt.data.splits import (
    assign_folds, assign_splits, audit_overlap, fold_splits, group_examples, overlap_is_clean,
)


def test_segmented_twins_merge_into_one_example(akan_rows):
    examples, stats = build_examples(akan_rows, "akan")
    a1 = next(e for e in examples if e.uid == "akan:odin:a1")
    assert a1.surface == "Kofi reto boɔ àkɔ dan mu ."
    assert a1.segmented == "Kofi re-to boɔ à-kɔ dan mu ."
    assert a1.aligned and a1.igt_words[1] == "reto" and a1.igt_glosses[1] == "PROG-throw"
    assert stats["segmented_pairs_merged"] == 2
    assert stats["dropped_judgement_marker"] == 1
    assert stats["dropped_empty_translation"] == 1
    assert not any(e.uid.endswith(":a3") or e.uid.endswith(":a4") for e in examples)


def test_reprint_from_other_source_is_grouped_with_original(akan_examples):
    groups, links = group_examples(akan_examples, fuzzy_threshold=0.9)
    by_uid = dict(zip((e.uid for e in akan_examples), groups))
    assert by_uid["akan:odin:a1"] == by_uid["akan:imtvault:b7"]
    assert by_uid["akan:odin:a1"] != by_uid["akan:odin:a2"]
    assert links["exact_surface"] >= 1
    assert len(set(groups)) == len(akan_examples) - 1  # only the reprint pair is linked


def test_exact_duplicate_keeps_segmented_copy(make_row):
    rows = [
        make_row("z1", "Ama dii aduan", "Ama ate food", "Ama ate food.", source="imtvault"),
        make_row("z2", "Ama di-i aduan", "Ama eat-PST food", "Ama ate food.", seg="yes", source="odin"),
        make_row("z2", "Ama dii aduan", "Ama eat-PST food", "Ama ate food.", seg="no", source="odin"),
        make_row("z3", "Ama dii aduan", "Ama eat-PST food", "Ama ate food", source="other"),
    ]
    examples, stats = build_examples(rows, "akan")
    merged = [e for e in examples if "z2" in e.glosslm_ids]
    assert len(merged) == 1 and merged[0].segmented == "Ama di-i aduan"
    assert set(merged[0].glosslm_ids) == {"z2", "z3"}
    assert stats["exact_duplicates_merged"] == 1


def test_group_split_has_no_cross_split_overlap(akan_examples):
    groups, _ = group_examples(akan_examples, fuzzy_threshold=0.9)
    splits = assign_splits(groups, seed=3, ratios=(0.6, 0.2, 0.2), max_eval_group_frac=0.5)
    split_of_group = {}
    for g, s in zip(groups, splits):
        assert split_of_group.setdefault(g, s) == s  # a group never straddles splits
    parts = {s: [e for e, sp in zip(akan_examples, splits) if sp == s] for s in ("train", "validation", "test")}
    assert parts["test"] and parts["validation"]
    for probe in ("test", "validation"):
        assert overlap_is_clean(audit_overlap(parts["train"], parts[probe]))


def test_split_is_deterministic(akan_examples):
    groups, _ = group_examples(akan_examples)
    assert assign_splits(groups, seed=7) == assign_splits(groups, seed=7)
    assert assign_splits(groups, seed=7) != assign_splits(groups, seed=8)


def test_large_groups_stay_in_train():
    groups = [0] * 30 + list(range(1, 71))
    splits = assign_splits(groups, seed=0, max_eval_group_frac=0.05)
    assert Counter(s for g, s in zip(groups, splits) if g == 0) == Counter({"train": 30})


def test_audit_detects_leak(akan_examples):
    leaked = audit_overlap(akan_examples, akan_examples[:3])
    assert not overlap_is_clean(leaked)


def test_select_language_uses_glottocode(make_row):
    rows = [
        make_row("1", "a", "b", "c", glottocode="haus1257", language="Hausa"),
        make_row("2", "a", "b", "c", glottocode="nige1253", language="Hausa States Fulfulde"),
    ]
    assert [r["id"] for r in select_language(rows, ["haus1257"])] == ["1"]


def test_folds_keep_groups_together_and_balance_sizes():
    groups = [0, 0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 7, 7, 7, 8, 9, 10, 11, 11, 12]
    folds = assign_folds(groups, k=3, seed=1)
    assert folds == assign_folds(groups, k=3, seed=1)
    fold_of = {}
    for g, f in zip(groups, folds):
        assert fold_of.setdefault(g, f) == f
    sizes = Counter(folds)
    assert set(sizes) == {0, 1, 2} and max(sizes.values()) - min(sizes.values()) <= 3


def test_fold_splits_test_each_example_once_and_fill_validation_by_group():
    groups = [0, 0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8]
    folds = assign_folds(groups, k=3, seed=1)
    seen = Counter()
    for k in range(3):
        sp = fold_splits(groups, folds, k, n_validation=2, seed=7 + k)
        assert [s == "test" for s in sp] == [f == k for f in folds]
        assert sum(s == "validation" for s in sp) >= 2
        for g in set(groups):
            assert len({s for s, gg in zip(sp, groups) if gg == g}) == 1
        seen.update(i for i, s in enumerate(sp) if s == "test")
    assert all(seen[i] == 1 for i in range(len(groups)))


def test_audit_ignores_empty_gloss_lines():
    """A corpus without glosses (Teop from DoReCo): empty gloss lines are not an overlap."""
    from igt_dict_mt.data.examples import Example
    from igt_dict_mt.data.splits import audit_overlap as _audit

    def ex(uid, surface, translation, glosses=""):
        return Example(uid=uid, language="x", glottocode="x", source="doreco", glosslm_ids=[uid], surface=surface,
                       segmented=None, glosses=glosses, translation=translation, translation_raw=translation)

    ref = [ex("a", "eori bere", "they were together")]
    probe = [ex("b", "a naono", "the child ran")]
    assert _audit(ref, probe)["exact_gloss"] == 0
    assert _audit([ex("c", "x y", "one two", "1SG-go")], [ex("d", "z w", "three four", "1SG-go")])["exact_gloss"] == 1


def test_doreco_text_assignment_rule():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_doreco_splits import assign_texts
    sizes = {"A": 470, "B": 300, "C": 210, "D": 180, "E": 150, "F": 140, "G": 130, "H": 130, "I": 125, "J": 120, "K": 30}
    out = assign_texts(sizes, 42)
    total = sum(sizes.values())
    for s in ("test", "validation"):
        n = sum(v for t, v in sizes.items() if out[t] == s)
        assert 0.10 * total <= n <= 0.20 * total, (s, n)
    assert out == assign_texts(sizes, 42)


def test_empty_gloss_lines_are_not_related(akan_examples):
    from igt_dict_mt.data.splits import cross_split_pairs
    apart = [e for e in akan_examples if ":x" in e.uid][:6]
    splits = ["train", "train", "validation", "validation", "test", "test"]
    for e in apart:
        e.glosses = ""
    assert cross_split_pairs(apart, splits, 0.9) == set()
    assert audit_overlap(apart[:2], apart[4:])["exact_gloss"] == 0
    apart[0].glosses, apart[4].glosses = "child  DEF", "Child DEF"      # the same line: case and spacing ignored
    assert cross_split_pairs(apart, splits, 0.9) == {(4, 0)}
    assert audit_overlap(apart[:2], apart[4:])["exact_gloss"] == 1
