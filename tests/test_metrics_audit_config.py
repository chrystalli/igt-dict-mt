import math

import pytest

from igt_dict_mt.audit import copy_ceiling, stem_overlap
from igt_dict_mt.config import TrainConfig, load_config
from igt_dict_mt.metrics import corpus_scores, paired_bootstrap, spearman


def test_corpus_scores_perfect_match():
    s = corpus_scores(["a cat sat on the mat"], ["a cat sat on the mat"])
    assert s["bleu"] == pytest.approx(100.0) and s["chrfpp"] == pytest.approx(100.0)


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3]))


def test_paired_bootstrap_sign():
    refs = ["the dog runs fast", "a cat sleeps", "birds can fly"] * 5
    worse = ["dog", "cat", "fly"] * 5
    res = paired_bootstrap(worse, refs, refs, metric="chrfpp", n_samples=50)
    assert res["delta"] > 0 and res["ci95_low"] > 0


def test_stem_overlap_and_copy_ceiling(akan_examples):
    ex = next(e for e in akan_examples if e.uid == "akan:odin:a2")
    # content words of "The child is removing the weeds." -> child, removing, weeds; stems hit child, weeds
    assert stem_overlap(ex) == pytest.approx(2 / 3)
    cc = copy_ceiling([ex])
    assert cc["n"] == 1 and 0 < cc["stems_as_translation_chrfpp"] < 100


def test_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("language: hausa\nnum_train_epochs: 3\n", encoding="utf-8")
    cfg = load_config(TrainConfig, [p], ["condition=c3_full_igt", "test_eval_epochs=[1, 3]", "max_train_samples=null"])
    assert cfg.language == "hausa" and cfg.num_train_epochs == 3
    assert cfg.condition == "c3_full_igt" and cfg.test_eval_epochs == [1, 3]
    assert cfg.resolved_run_id() == "hausa_c3_full_igt_s1"
    with pytest.raises(ValueError):
        load_config(TrainConfig, [p], ["not_a_field=1"])


def test_validation_due():
    from igt_dict_mt.training import validation_due

    every = TrainConfig(num_train_epochs=20)
    assert all(validation_due(every, e) for e in range(21))
    off = TrainConfig(num_train_epochs=20, eval_validation_every_epoch=False)
    assert [e for e in range(21) if validation_due(off, e)] == [20]
    sparse = TrainConfig(num_train_epochs=20, validation_eval_epochs=[5, 10, 15, -1])
    # epoch 0 is decoded only if called, which happens only with eval_at_start
    assert [e for e in range(1, 21) if validation_due(sparse, e)] == [5, 10, 15, 20]
    short = TrainConfig(num_train_epochs=5, validation_eval_epochs=[2])
    assert [e for e in range(1, 6) if validation_due(short, e)] == [2, 5]


def test_validation_eval_epochs_override(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("language: japhug\n", encoding="utf-8")
    cfg = load_config(TrainConfig, [p], ["validation_eval_epochs=[5, 10, -1]"])
    assert cfg.validation_eval_epochs == [5, 10, -1]
    assert load_config(TrainConfig, [p], []).validation_eval_epochs is None


def test_optimizer_steps_cover_whole_epochs():
    from igt_dict_mt.training import optimizer_steps

    # Warlpiri Phase 1: 361 examples, batch 4 -> 91 batches; accumulation 8.
    # transformers 4.31 alone would plan 20 * (91 // 8) = 220 steps = 19.3 epochs.
    assert optimizer_steps(361, 4, 8, 20) == 227          # 1816 of 1820 micro-batches
    assert optimizer_steps(223, 4, 8, 20) == 140          # Akan: 56 batches, divisible, unchanged
    assert optimizer_steps(2739, 4, 8, 20) == (20 * 685) // 8
    assert optimizer_steps(64, 4, 8, 1) == 2
