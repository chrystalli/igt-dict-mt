"""Candidate lists from several lexical sources (igt_dict_mt.candidates)."""
from collections import Counter

from igt_dict_mt.candidates import (
    AlignedCandidates, Candidate, PublishedCandidates, ReversePublishedCandidates, ReverseTrainingCandidates,
    TrainingCandidates, alignment_counts, by_agreement, candidate_sources, consolidate, intersect_links,
    silver_stems, to_english_lists,
)
from igt_dict_mt.data.examples import Example
from igt_dict_mt.lexicon import GlossLexicon, ReverseLexicon, fold_of
from igt_dict_mt.published import PublishedDictionary

ENTRIES = [
    {"ID": "e1", "Headword": "um", "Variant_Form": "", "Part_Of_Speech": "n"},
    {"ID": "e2", "Headword": "um", "Variant_Form": "", "Part_Of_Speech": "v"},
    {"ID": "e3", "Headword": "esa", "Variant_Form": "", "Part_Of_Speech": "n"},
    {"ID": "e4", "Headword": "kewe", "Variant_Form": "", "Part_Of_Speech": "n"},
]
SENSES = [
    {"Entry_ID": "e1", "Description": "house; home"},
    {"Entry_ID": "e1", "Description": "family (people of a house)"},
    {"Entry_ID": "e2", "Description": "to build"},
    {"Entry_ID": "e3", "Description": "father, dad"},
    {"Entry_ID": "e4", "Description": "big house"},
]


def ex(uid, words, glosses, translation="x", group=None, segmented=None):
    return Example(uid=uid, language="kalamang", glottocode="kara1499", source="t", glosslm_ids=[uid],
                   surface=" ".join(words), segmented=segmented, glosses=" ".join(glosses), translation=translation,
                   translation_raw=translation, igt_words=words, igt_glosses=glosses, aligned=True, group=group)


def published():
    return PublishedCandidates(PublishedDictionary(ENTRIES, SENSES, "kalamang"), SENSES)


def test_training_candidates_keep_every_stem_most_frequent_first_and_match_c7():
    train = [ex("a", ["um"], ["house"]), ex("b", ["um"], ["home"]), ex("c", ["um"], ["home"]),
             ex("d", ["ma"], ["3SG"])]
    tc, c7 = TrainingCandidates.from_examples(train), GlossLexicon.from_examples(train)
    assert [c.stem for c in tc.lookup("Um")] == ["home", "house"]
    assert tc.lookup("um")[0].stem == c7.lookup("um") and tc.lookup("um")[0].count == 2
    assert [c.stem for c in tc.lookup("ma")] == [""]  # labels only: kept, it decides c7's choice
    assert tc.lookup("zzz") == []


def test_published_candidates_give_all_senses_and_homonyms_first_as_c10():
    pc = published()
    stems = [c.stem for c in pc.lookup("um")]
    assert stems == ["house", "home", "family", "build"]
    assert stems[0] == pc.published.lookup("um")
    assert [c.stem for c in pc.lookup("esa")] == ["father", "dad"]


def test_consolidate_merges_identical_stems_and_agreement_reranks():
    lists = {"train_word": [Candidate("home", "train_word", 0, 2), Candidate("house", "train_word", 1, 1)],
             "published": [Candidate("House", "published", 0), Candidate("family", "published", 1)]}
    merged = consolidate(lists)
    assert [m.stem for m in merged] == ["home", "house", "family"]
    assert merged[1].sources == ["train_word", "published"]
    assert [m.stem for m in by_agreement(merged)] == ["house", "home", "family"]


def test_alignment_counts_use_links_found_in_both_directions():
    assert intersect_links("0-0 1-1 1-2", "0-0 1-2") == [(0, 0), (1, 2)]
    to_en, from_en = alignment_counts(["um kewe"], ["the house"], ["0-1 1-0"], ["0-1"])
    assert to_en == {"um": Counter({"house": 1})} and from_en == {"house": Counter({"um": 1})}
    al = AlignedCandidates({"um": Counter({"house": 3, "the": 5})})
    assert [c.stem for c in al.lookup("um")] == ["house"]  # function words are not candidates


def test_reverse_published_puts_single_word_first_glosses_first():
    rp = ReversePublishedCandidates(published())
    assert [c.stem for c in rp.lookup("house")] == ["um", "kewe"]  # um: first gloss; kewe: one word of "big house"
    assert [c.stem for c in rp.lookup("homes")] == ["um"]


def test_reverse_training_first_candidate_is_r7():
    train = [ex("a", ["um"], ["house"]), ex("b", ["kewe"], ["house"]), ex("c", ["kewe"], ["house"])]
    rt, r7 = ReverseTrainingCandidates.from_examples(train), ReverseLexicon.from_examples(train)
    assert [c.stem for c in rt.lookup("houses")] == ["kewe", "um"]
    assert rt.lookup("houses")[0].stem == r7.lookup("houses")


def test_training_sentences_never_get_candidates_from_their_own_fold():
    train = [ex(f"u{i}", [f"w{i}", "um"], [f"g{i}", "house"], group=i) for i in range(40)]
    sources_for = candidate_sources(train, folds=10)
    for e in train:
        own = to_english_lists(sources_for("train", e)["to_english"], e.igt_words[0])
        assert own["train_word"] == []  # its unique word occurs only in its own fold
        others = [o for o in train if fold_of(o, 10) != fold_of(e, 10)]
        if others:
            assert to_english_lists(sources_for("train", e)["to_english"], others[0].igt_words[0])["train_word"]
    full = to_english_lists(sources_for("validation", train[0])["to_english"], train[0].igt_words[0])
    assert [c.stem for c in full["train_word"]] == ["g0"]


def test_silver_stems_skip_sentences_whose_word_count_differs():
    exs = [ex("a", ["um", "kewe"], ["house", "big"]), ex("b", ["um"], ["house"])]
    recs = [{"uid": "a", "translation_in_prompt": False, "glosses": "3SG-house big"},
            {"uid": "a", "translation_in_prompt": True, "glosses": "x y"},
            {"uid": "b", "translation_in_prompt": False, "glosses": "a b"}]
    assert silver_stems(exs, recs) == {"a": ["house", "big"]}


def test_c12_and_r12_inputs_list_up_to_three_candidates_ranked_by_agreement():
    from igt_dict_mt.candidates import attach_candidates
    from igt_dict_mt.conditions import FROM_ENGLISH, NEEDS_CANDIDATES, build_input

    train = [ex(f"t{i}", ["um", "ma"], ["home", "3SG"], "the home", group=i) for i in range(20)]
    train += [ex(f"s{i}", ["um"], ["house"], "a house", group=100 + i) for i in range(5)]
    val = [ex("v", ["um", "ma", "esa", "zzz"], ["house", "3SG", "father", "x"], "my house")]
    splits = {"train": train, "validation": val}
    stats = attach_candidates(splits, published(), "to_english")
    # um: home and house are offered by both sources (training more often home), family by the dictionary only;
    # ma: labels only, stays alone; esa: dictionary only
    assert val[0].dict_glosses == ["home | house | family", "", "father | dad", ""]
    assert build_input(val[0], "c12_candidates") == "um / home | house | family / ma / esa / father | dad / zzz"
    assert stats["splits"]["validation"]["words_given_a_candidate"] == 2
    attach_candidates(splits, published(), "from_english")
    assert val[0].dict_targets == ["", "um | kewe"]  # "my" is a function word; house: training + dictionary agree on um
    assert build_input(val[0], "r12_candidates") == "my / house / um | kewe"
    assert "r12_candidates" in FROM_ENGLISH and "c12_candidates" not in FROM_ENGLISH
    assert NEEDS_CANDIDATES == {"c12_candidates": "to_english", "r12_candidates": "from_english"}


def _table(pairs):
    to_en, from_en = {}, {}
    for s, e, n in pairs:
        to_en.setdefault(s, {})[e] = n
        from_en.setdefault(e, {})[s] = n
    return {"to_english": to_en, "from_english": from_en}


def test_attach_aligned_gives_one_word_and_reads_the_fold_left_out_for_training():
    from igt_dict_mt.candidates import attach_aligned
    from igt_dict_mt.conditions import build_input

    train = [ex(f"t{i}", ["um", "esa"], ["house", "father"], translation="the house of father") for i in range(20)]
    test = [ex("v0", ["um", "kewe"], ["house", "big"], translation="a house")]
    full = _table([("um", "house", 9), ("um", "home", 3), ("esa", "father", 5)])
    folds = {str(f): _table([("um", f"fold{f}", 1)]) for f in range(10)}
    al = {"aligner": "eflomal", "full": {"pairs": 20, **full}, "folds": {k: {"pairs": 18, **v} for k, v in folds.items()}}
    splits = {"train": train, "test": test}
    stats = attach_aligned(splits, al, "to_english", folds=10)
    assert test[0].dict_glosses == ["house", ""]                     # most aligned word; none for an unseen word
    t0 = train[0]
    assert t0.dict_glosses == [f"fold{fold_of(t0, 10)}", ""]         # training input from the run without its fold
    assert stats["splits"]["test"]["words_given_a_word"] == 1
    assert build_input(test[0], "c15_aligned") == "um / house / kewe"


def test_attach_aligned_refuses_tables_of_another_training_split():
    import pytest
    from igt_dict_mt.candidates import attach_aligned

    train = [ex("t0", ["um"], ["house"], translation="house")]
    al = {"full": {"pairs": 5, "to_english": {}, "from_english": {}}, "folds": {}}
    with pytest.raises(ValueError, match="training pairs"):
        attach_aligned({"train": train}, al, "to_english")


def test_attach_aligned_from_english_gives_target_words():
    from igt_dict_mt.candidates import attach_aligned
    from igt_dict_mt.conditions import build_input

    train = [ex(f"t{i}", ["um"], ["house"], translation="house") for i in range(10)]
    test = [ex("v0", ["um"], ["house"], translation="big house")]
    full = _table([("um", "house", 4)])
    al = {"full": {"pairs": 10, **full}, "folds": {str(f): {"pairs": 9, **full} for f in range(10)}}
    attach_aligned({"train": train, "test": test}, al, "from_english")
    assert test[0].dict_targets == ["", "um"]
    assert build_input(test[0], "r15_aligned").startswith("big")


def test_step_lines_follow_target_order_and_refuse_other_splits():
    import pytest
    from igt_dict_mt.candidates import attach_step_lines
    from igt_dict_mt.conditions import two_step_target
    from igt_dict_mt.data.examples import Example

    def ex(uid, words, en):
        return Example(uid=uid, language="x", glottocode="x", source="t", glosslm_ids=[uid], segmented=None,
                       glosses="", translation_raw=en, surface=" ".join(words), translation=en, igt_words=words,
                       igt_glosses=["g"] * len(words), aligned=True)
    train = [ex("a", ["mi", "ko", "ta"], "the dog runs")]
    test = [ex("b", ["ko", "zu"], "a dog")]
    links = {"links": {"a": [[0, 2], [1, 1]]}, "fallback": {"ko": "dog", "ta": "the"}}
    attach_step_lines({"train": train, "test": test}, links)
    assert train[0].step_line == ["runs", "dog", "the"]  # own links first, then the training table
    assert test[0].step_line == ["dog", "_"]
    assert two_step_target(train[0], "slash") == "runs dog the // mi ko ta"
    with pytest.raises(ValueError, match="lack"):
        attach_step_lines({"train": train + [ex("c", ["ko"], "dog")]}, links)
