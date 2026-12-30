"""Embedding conditions (igt_dict_mt.features): features, alignment, the encoder wrapper, the optimizer."""

import pytest

from igt_dict_mt.conditions import CONDITIONS, DESCRIPTIONS, FROM_ENGLISH, build_input, check_direction, supports
from igt_dict_mt.data.examples import Example
from igt_dict_mt.features import EMBEDDING, FeatureVocab, label_atoms, plain_stem, word_stems


def ex(uid="x:1", words=("Abɔfra", "nɔ", "rùtùtú"), glosses=("child", "3SG.POSS-DEF", "PROG-uproot"),
       translation="The child is removing", split="train", **kw):
    return Example(uid=uid, language="akan", glottocode="akan1250", source="odin", glosslm_ids=[uid],
                   surface=" ".join(words), segmented=None, glosses=" ".join(glosses), translation=translation,
                   translation_raw=translation, igt_words=list(words), igt_glosses=list(glosses), aligned=True,
                   split=split, **kw)


def test_every_embedding_condition_is_registered():
    for c in EMBEDDING:
        assert c in CONDITIONS and c in DESCRIPTIONS
        check_direction(c, "from_english" if c.startswith("er") else "to_english")
        assert (c in FROM_ENGLISH) == c.startswith("er")


def test_text_is_the_plain_words():
    e = ex(dict_targets=["", "", "", ""])
    assert build_input(e, "e25_gloss") == "Abɔfra nɔ rùtùtú"
    assert build_input(e, "e0_words") == build_input(e, "e2_gold_stems")
    assert build_input(e, "er7_english_dict") == "The child is removing"
    assert supports(e, "er7_english_dict")


def test_atoms_and_stems():
    assert label_atoms("3SG.POSS-on") == ["3SG", "POSS"]
    assert label_atoms("house") == []
    assert label_atoms("PROG-uproot") == ["PROG"]
    assert plain_stem("go.out") == "go out"
    assert plain_stem("") == ""
    assert word_stems(ex(), "e2_gold_stems") == ["child", "", "uproot"]
    assert word_stems(ex(dict_glosses=["kid", "", "go.out"]), "e7_dict_stems") == ["kid", "", "go out"]
    assert word_stems(ex(dict_targets=["", "abɔfra", "", ""]), "er7_english_dict") == ["", "abɔfra", "", ""]
    with pytest.raises(ValueError):
        word_stems(ex(dict_glosses=["kid"]), "e7_dict_stems")


def test_label_vocabulary_reads_training_only():
    train = [ex(glosses=("child", "3SG-DEF", "PROG-uproot")), ex(uid="x:2", glosses=("child", "3SG", "PROG-go"))]
    test = [ex(uid="x:3", glosses=("child", "FUT", "PROG-go"), split="test")]
    v = FeatureVocab.build("e5_labels", {"train": train, "validation": [], "test": test})
    assert set(v.atoms) == {"3SG", "PROG"}          # DEF seen once: unknown; FUT only in test: never in the table
    _, atoms = v.word_ids(test[0])
    assert atoms[1][0] == 1                          # FUT -> unknown row
    assert atoms[0] == [0] * v.max_atoms             # no label -> padding only (adds exactly zero)


def test_token_features_follow_word_ids():
    v = FeatureVocab.build("e2_gold_stems", {"train": [ex()], "validation": [], "test": []})
    feat, atoms = v.token_features(ex(), [None, 0, 0, 1, 2, 2, None])
    child, uproot = v.words["child"], v.words["uproot"]
    assert feat == [0, child, child, 0, uproot, uproot, 0]
    assert len(atoms) == 7
    with pytest.raises(ValueError):
        v.token_features(ex(), [None, 0, 2, None])   # a word missing from the tokenization


# --- the wrapper, on a tiny random model ------------------------------------------------------------------------
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


class StubTokenizer:
    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[5 + (ord(c) % 50) for c in t.replace(" ", "")][:6] for t in texts]}


def tiny_model():
    torch.manual_seed(0)
    cfg = transformers.M2M100Config(vocab_size=64, d_model=16, encoder_layers=1, decoder_layers=1,
                                    encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
                                    decoder_ffn_dim=32, max_position_embeddings=64, pad_token_id=1,
                                    bos_token_id=0, eos_token_id=2, decoder_start_token_id=2, dropout=0.0,
                                    scale_embedding=True)
    return transformers.M2M100ForConditionalGeneration(cfg).eval()


def installed(condition):
    from igt_dict_mt.features import install

    model = tiny_model()
    v = FeatureVocab.build(condition, {"train": [ex(), ex(uid="x:2")], "validation": [], "test": []})
    wrapper, record = install(model, v, StubTokenizer(), label_dim=4)
    return model, wrapper, v, record


def batch():
    ids = torch.tensor([[3, 10, 11, 12, 13, 2], [3, 20, 21, 2, 1, 1]])
    mask = (ids != 1).long()
    feat = torch.tensor([[0, 1, 1, 0, 2, 0], [0, 2, 0, 0, 0, 0]])
    atoms = torch.zeros(2, 6, 8, dtype=torch.long)
    atoms[0, 3, 0] = 2
    atoms[1, 1, 0] = 1
    return ids, mask, feat, atoms


@pytest.mark.parametrize("condition", ["e2_gold_stems", "e5_labels", "e25_gloss"])
def test_zero_projection_equals_the_plain_model(condition):
    plain = tiny_model()
    model, wrapper, _, record = installed(condition)
    assert record["new_parameters"] > 0
    ids, mask, feat, atoms = batch()
    with torch.no_grad():
        want = plain.get_encoder()(input_ids=ids, attention_mask=mask).last_hidden_state
        with wrapper.using(feat, atoms):
            got = model.get_encoder()(input_ids=ids, attention_mask=mask)
        assert torch.equal(got.last_hidden_state, want)
        g_plain = plain.generate(input_ids=ids, attention_mask=mask, max_new_tokens=5, num_beams=1, do_sample=False)
        g_feat = model.generate(input_ids=ids, attention_mask=mask, encoder_outputs=got, max_new_tokens=5,
                                num_beams=1, do_sample=False)
    assert torch.equal(g_plain, g_feat)


def test_words_without_a_feature_add_exactly_zero():
    model, wrapper, _, _ = installed("e25_gloss")
    with torch.no_grad():
        torch.nn.init.normal_(wrapper.stem_proj.weight)
        torch.nn.init.normal_(wrapper.label_proj.weight)
    ids, mask, feat, atoms = batch()
    with torch.no_grad(), wrapper.using(feat, atoms):
        diff = wrapper(ids) - wrapper.base(ids)
    none = (feat == 0) & (atoms.sum(-1) == 0)
    assert torch.all(diff[none] == 0)
    assert torch.all(diff[~none].abs().sum(-1) > 0)


def test_the_wrapper_refuses_a_call_without_features_and_leaves_the_decoder_alone():
    model, wrapper, _, _ = installed("e2_gold_stems")
    ids, mask, feat, atoms = batch()
    with pytest.raises(RuntimeError):
        model.get_encoder()(input_ids=ids, attention_mask=mask)
    # transformers 4.31: encoder and decoder hold their own Embedding modules on the shared weight
    assert not hasattr(model.get_decoder().embed_tokens, "feature_parameters")
    assert model.get_decoder().embed_tokens.weight is model.model.shared.weight
    assert wrapper.weight is model.model.shared.weight
    with pytest.raises(ValueError), wrapper.using(feat[:, :4], atoms[:, :4]):
        model.get_encoder()(input_ids=ids, attention_mask=mask)


def test_stem_features_do_not_train_the_shared_table_through_the_feature_path():
    model, wrapper, _, _ = installed("e2_gold_stems")
    with torch.no_grad():
        torch.nn.init.normal_(wrapper.stem_proj.weight)
    ids, mask, feat, atoms = batch()
    with wrapper.using(feat, atoms):
        add = wrapper.features(ids)
    add.sum().backward()
    assert model.model.shared.weight.grad is None
    assert wrapper.stem_proj.weight.grad is not None


def test_feature_trainer_gives_new_layers_their_own_group(tmp_path):
    from igt_dict_mt.training import _feature_trainer

    model, wrapper, _, _ = installed("e25_gloss")
    args = transformers.Seq2SeqTrainingArguments(output_dir=str(tmp_path), learning_rate=3e-4, weight_decay=0.01,
                                                 report_to="none", no_cuda=True)
    trainer = _feature_trainer(wrapper, 1e-2)(model=model, args=args)
    opt = trainer.create_optimizer()
    groups = opt.param_groups
    assert [g["lr"] for g in groups] == [3e-4, 3e-4, 1e-2]
    assert groups[2]["weight_decay"] == 0.0
    new = {id(p) for p in wrapper.feature_parameters()}
    assert {id(p) for p in groups[2]["params"]} == new
    seen = [id(p) for g in groups for p in g["params"]]
    assert len(seen) == len(set(seen)) == len(list(model.parameters()))


def test_real_rows_align_with_the_nllb_tokenizer():
    try:
        tok = transformers.AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang="eng_Latn",
                                                         local_files_only=True)
    except Exception:
        pytest.skip("NLLB tokenizer not in the local cache")
    from pathlib import Path

    from igt_dict_mt.io import read_jsonl

    checked = 0
    for lang in ("warlpiri", "japhug", "kalamang"):
        path = Path("data/splits") / lang / "validation.jsonl.gz"
        if not path.exists():
            continue
        rows = [Example.from_dict(d) for d in read_jsonl(path)][:40]
        v = FeatureVocab.build("e25_gloss", {"train": rows, "validation": [], "test": []})
        texts = [build_input(e, "e25_gloss") for e in rows]
        enc = tok(texts, max_length=256, truncation=True)
        for i, e in enumerate(rows):
            feat, _ = v.token_features(e, enc.word_ids(i))
            assert len(feat) == len(enc["input_ids"][i])
            checked += 1
    if not checked:
        pytest.skip("no data splits here")


def test_rates_written_without_a_decimal_point_are_numbers():
    from igt_dict_mt.config import TrainConfig, load_config

    cfg = load_config(TrainConfig, [], ["feature_learning_rate=1e-2", "learning_rate=3e-4"])
    assert cfg.feature_learning_rate == 0.01 and cfg.learning_rate == 3e-4


def test_save_model_is_refused_with_feature_embeddings():
    from igt_dict_mt.config import TrainConfig
    from igt_dict_mt.training import check_save_model
    with pytest.raises(ValueError, match="save_model"):
        check_save_model(TrainConfig(language="akan", condition="e2_gold_stems", save_model=True))
    check_save_model(TrainConfig(language="akan", condition="e2_gold_stems"))
    check_save_model(TrainConfig(language="akan", condition="e0_words", save_model=True))   # adds no feature layers
    check_save_model(TrainConfig(language="akan", condition="c3_full_igt", save_model=True))
