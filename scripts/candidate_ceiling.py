"""How good are the candidate lists of igt_dict_mt.candidates? No GPU.

    python scripts/candidate_ceiling.py [out.json]      # default experiments/ctx1/candidates.json

For each language, on validation (selection split; test is not read):

* **Into English**, over content words (words whose gold gloss has an English stem): per source, how often it
  offers a candidate and how often its first / any candidate matches the linguist's stem; for the consolidated list
  (source order, and re-ranked by agreement), the share matched at rank 1, within the first 2 and 3, and anywhere;
  candidates per word; and why the rest are missed (no candidate; the word's root, from the gold segmentation, is
  known to a training morpheme or a dictionary headword with the right stem, so better morphology would find it;
  otherwise wrong sense or a synonym the four-letter rule does not count). ``c7``, ``c10`` and ``c11`` are
  reproduced as checks.
* **From English**, over English content words of the translation that the gloss assigns to a target word (a gloss
  stem matches the English word): the same table, a candidate counting as the target word when it is the same word
  (``exact``) or the same lemma (``lemma``: the candidate is inside the word, or contains the word's root from the
  gold segmentation).
* **Training sentences** (fold sources, no silver), to check that training inputs carry the same gaps and noise.

"The linguist's stem matches" means: some component of one equals, or shares its first four
letters with, some component of the other (components split on . space _ - =).
"""
import sys

if {"-h", "--help"} & set(sys.argv[1:]):
    raise SystemExit(print(__doc__))

import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from igt_dict_mt.candidates import (
    EN_STOP, PublishedCandidates, by_agreement, candidate_sources, consolidate, english_tokens, from_english_lists,
    load_alignments, silver_stems, to_english_lists,
)
from igt_dict_mt.data.examples import Example
from igt_dict_mt.glosses import classify_component, lexical_gloss
from igt_dict_mt.io import read_jsonl
from igt_dict_mt.lexicon import _EDGE_PUNCT, _MORPHEME_SEP, GlossLexicon, ReverseLexicon, _english_variants, normalize
from igt_dict_mt.published import combined_lookup, combined_reverse

LANGS = ("kalamang", "sanzhi", "japhug", "warlpiri", "hausa", "akan")
PUBLISHED = {"kalamang", "sanzhi"}
SILVER = {"japhug": "data/silver/glosses/byt5_nfull/japhug.jsonl",
          "warlpiri": "data/silver/glosses/byt5_nfull/warlpiri.jsonl"}
KS = (1, 2, 3)


def load(lang, split):
    return [e for e in (Example.from_dict(d) for d in read_jsonl(f"data/splits/{lang}/{split}.jsonl.gz")) if e.aligned]


def comp(s):
    return [t.lower() for t in re.split(r"[.\s_\-=]+", s) if t]


def m4(a, b):
    return a == b or (len(a) >= 4 and len(b) >= 4 and a[:4] == b[:4])


def right(stem, gold):
    return bool(stem) and any(m4(x, y) for x in comp(stem) for y in comp(gold))


def roots(ex):
    """Per word of igt_words: the lexical morphemes of its gold segmentation (normalised, no marks), or []."""
    out = [[] for _ in ex.igt_words]
    if not ex.segmented:
        return out
    seg = [w for w in ex.segmented.split() if _EDGE_PUNCT.sub("", w)]
    if len(seg) != len(ex.igt_glosses):
        return out
    for i, (sw, g) in enumerate(zip(seg, ex.igt_glosses)):
        ms, gs = _MORPHEME_SEP.split(sw), _MORPHEME_SEP.split(g)
        if len(ms) == len(gs):
            out[i] = [normalize(m, True) for m, gm in zip(ms, gs)
                      if lexical_gloss(gm) and classify_component(gm.split(".")[0]) == "lex" and normalize(m, True)]
    return out


def pct(n, d):
    return round(100 * n / d, 1) if d else None


# ------------------------------------------------------------------------------------------- into English

def to_english(lang, split_name, examples, sources_for, silver, sample_rng):
    words = 0
    per_src = Counter()
    ranks = {"order": Counter(), "agreement": Counter()}
    n_cands, misses, sample = [], Counter(), []
    checks = Counter()
    for ex in examples:
        src = sources_for(split_name, ex)["to_english"]
        sil = silver.get(ex.uid) if silver else None
        rts = roots(ex)
        c7 = _c7(src["train"])
        for i, (w, g) in enumerate(zip(ex.igt_words, ex.igt_glosses)):
            gold = lexical_gloss(g)
            if not gold:
                continue
            words += 1
            lists = to_english_lists(src, w, sil[i] if sil else None)
            for s, cl in lists.items():
                stems_ = [c.stem for c in cl if c.stem]
                if stems_:
                    per_src[s, "offered"] += 1
                    per_src[s, "first"] += right(cl[0].stem, gold)
                    per_src[s, "any"] += any(right(x, gold) for x in stems_)
                    per_src[s, "n"] += len(stems_)
            # checks: c7, c10, c11 reproduced from the lists
            t_only = consolidate({k: v for k, v in lists.items() if k in ("train_word", "train_stem")})
            checks["c7_lists"] += bool(t_only) and right(t_only[0].stem, gold)
            checks["c7_lexicon"] += right(c7.lookup(w), gold)
            if "published" in src:
                pub = src["published"].published
                checks["c10_lists"] += bool(lists["published"]) and right(lists["published"][0].stem, gold)
                checks["c10_dictionary"] += right(pub.lookup(w), gold)
                c11 = consolidate({k: v for k, v in lists.items() if k in ("train_word", "published", "train_stem")})
                checks["c11_lists"] += bool(c11) and right(c11[0].stem, gold)
                checks["c11_dictionary"] += right(combined_lookup(c7, pub, w), gold)
            for variant, drop in (("", ()), ("_nosilver", ("silver",)), ("_noaligned", ("aligned", "silver"))):
                merged = consolidate({k: v for k, v in lists.items() if k not in drop})
                for rname, ranked in (("order", merged), ("agreement", by_agreement(merged))):
                    hits = [right(m.stem, gold) for m in ranked]
                    for k in KS:
                        # rank 1 keeps an empty first stem (c7's "labels only" verdict); k >= 2 counts real stems
                        top = hits[:1] if k == 1 else [h for m, h in zip(ranked, hits) if m.stem][:k]
                        ranks[rname][f"at{k}{variant}"] += any(top)
                    ranks[rname][f"all{variant}"] += any(hits)
                if variant == "":
                    real = [m for m in merged if m.stem]
                    n_cands.append(len(real))
                    if not any(right(m.stem, gold) for m in real):
                        if not real:
                            why = "no_candidate"
                        elif _root_known(src, rts[i], gold):
                            why = "root_known_elsewhere"
                        else:
                            why = "candidates_but_no_match"
                        misses[why] += 1
                        if why == "candidates_but_no_match" and len(sample) < 400:
                            sample.append({"word": w, "gold": gold, "candidates": [m.stem for m in real[:5]]})
    sample_rng.shuffle(sample)
    out = {"content_words": words,
           "sources": {s: {"offered": pct(per_src[s, "offered"], words),
                           "first_right_when_offered": pct(per_src[s, "first"], per_src[s, "offered"]),
                           "any_right_when_offered": pct(per_src[s, "any"], per_src[s, "offered"]),
                           "first_right_of_all_words": pct(per_src[s, "first"], words),
                           "any_right_of_all_words": pct(per_src[s, "any"], words),
                           "candidates_when_offered": round(per_src[s, "n"] / per_src[s, "offered"], 2)
                           if per_src[s, "offered"] else None}
                       for s in ("train_word", "train_stem", "published", "aligned", "silver")
                       if per_src[s, "offered"]},
           "ranked": {r: {k: pct(v, words) for k, v in sorted(c.items())} for r, c in ranks.items()},
           "candidates_per_word": {"mean": round(statistics.mean(n_cands), 2), "median": statistics.median(n_cands),
                                   "share_with_2_or_more": pct(sum(n >= 2 for n in n_cands), words)},
           "misses": {k: pct(v, words) for k, v in misses.items()},
           "checks": {k: pct(v, words) for k, v in checks.items() if not k.startswith("_")},
           "sample_candidates_but_no_match": sample[:40]}
    return out


_C7 = {}


def _c7(t):
    """The c7 dictionary is the most frequent entry of the same counts (built once per source object)."""
    if id(t) not in _C7:
        top = lambda d: {k: v.most_common(1)[0][0] for k, v in d.items()}
        _C7[id(t)] = (t, GlossLexicon(top(t.words), top(t.words_stripped), top(t.stems)))
    return _C7[id(t)][1]


def _root_known(src, rts, gold):
    """Would a better morphological lookup have found the right stem? The word's root is a training morpheme or a
    published headword that carries the linguist's stem."""
    for r in rts:
        if len(r) >= 2 and r in src["train"].stems and any(right(s, gold) for s in src["train"].stems[r]):
            return True
        if len(r) >= 2 and r in src["train"].words_stripped and \
                any(right(s, gold) for s in src["train"].words_stripped[r]):
            return True
        if "published" in src:
            pc = src["published"]
            eid = pc.published.bare.get(normalize(r, True)) or pc.published.exact.get(normalize(r))
            if eid and any(right(c.stem, gold) for c in pc.lookup(pc.published.headword[eid])):
                return True
    return False


# ------------------------------------------------------------------------------------------- from English

def from_english(lang, split_name, examples, sources_for, pub_rev=None):
    words = 0
    per_src = Counter()
    ranks = Counter()
    checks = Counter()
    n_cands = []
    misses = Counter()
    for ex in examples:
        src = sources_for(split_name, ex)["from_english"]
        rts = roots(ex)
        targets = [(normalize(w, True), rts[i], comp(lexical_gloss(g))) for i, (w, g) in
                   enumerate(zip(ex.igt_words, ex.igt_glosses))]
        for e in english_tokens(ex.translation):
            if e in EN_STOP or not e.isalpha():
                continue
            variants = _english_variants(e)
            gold = [(w, r) for w, r, cs in targets if w and any(m4(v, c) for v in variants for c in cs)]
            if not gold:
                continue
            words += 1

            def hit(c, mode):
                c = normalize(c, True)
                if not c:
                    return False
                for w, r in gold:
                    if c == w:
                        return True
                    if mode == "lemma" and ((len(c) >= 3 and c in w) or any(len(x) >= 3 and x in c for x in r)):
                        return True
                return False

            lists = from_english_lists(src, e)
            r7 = _r7(src["train"])
            first = lists["train_word"][0].stem if lists["train_word"] else ""
            checks["r7_equals_first_train_word"] += r7.lookup(e) == first
            for mode in ("exact", "lemma"):
                checks[f"r7_{mode}"] += hit(r7.lookup(e), mode)
                if pub_rev is not None:
                    checks[f"r10_{mode}"] += hit(pub_rev.lookup(e), mode)
                    checks[f"r11_{mode}"] += hit(combined_reverse(r7, pub_rev, e), mode)
            for s, cl in lists.items():
                if cl:
                    per_src[s, "offered"] += 1
                    per_src[s, "n"] += len(cl)
                    for mode in ("exact", "lemma"):
                        per_src[s, f"first_{mode}"] += hit(cl[0].stem, mode)
                        per_src[s, f"any_{mode}"] += any(hit(c.stem, mode) for c in cl)
            for variant, drop in (("", ()), ("_noaligned", ("aligned",))):
                merged = consolidate({k: v for k, v in lists.items() if k not in drop},
                                     order=("train_word", "published", "aligned"))
                for rname, ranked in (("order", merged), ("agreement", by_agreement(merged))):
                    for mode in ("exact", "lemma"):
                        hits = [hit(m.stem, mode) for m in ranked]
                        for k in KS:
                            ranks[f"{rname}_{mode}_at{k}{variant}"] += any(hits[:k])
                        ranks[f"{rname}_{mode}_all{variant}"] += any(hits)
                if variant == "":
                    n_cands.append(len(merged))
                    if not merged:
                        misses["no_candidate"] += 1
                    elif not any(hit(m.stem, "lemma") for m in merged):
                        misses["candidates_but_no_lemma_match"] += 1
    return {"english_content_words_with_a_gold_target": words,
            "sources": {s: {"offered": pct(per_src[s, "offered"], words),
                            **{f"{p}_{m}_when_offered": pct(per_src[s, f"{p}_{m}"], per_src[s, "offered"])
                               for p in ("first", "any") for m in ("exact", "lemma")},
                            **{f"{p}_{m}_of_all_words": pct(per_src[s, f"{p}_{m}"], words)
                               for p in ("first", "any") for m in ("exact", "lemma")},
                            "candidates_when_offered": round(per_src[s, "n"] / per_src[s, "offered"], 2)}
                        for s in ("train_word", "published", "aligned") if per_src[s, "offered"]},
            "ranked": {k: pct(v, words) for k, v in sorted(ranks.items())},
            "candidates_per_word": {"mean": round(statistics.mean(n_cands), 2) if n_cands else None,
                                    "median": statistics.median(n_cands) if n_cands else None},
            "misses": {k: pct(v, words) for k, v in misses.items()},
            "checks": {k: pct(v, words) for k, v in checks.items()}}


_R7 = {}


def _r7(t):
    """The r7 reverse dictionary is the most frequent target of the same counts."""
    if id(t) not in _R7:
        _R7[id(t)] = (t, ReverseLexicon({k: v.most_common(1)[0][0] for k, v in t.targets.items()}))
    return _R7[id(t)][1]


def main(out_path):
    res = {}
    for lang in LANGS:
        train, val = load(lang, "train"), load(lang, "validation")
        pub = PublishedCandidates.from_cldf(f"data/dictionaries/{lang}", lang) if lang in PUBLISHED else None
        al = load_alignments(f"data/aligned/{lang}.json.gz")
        sources_for = candidate_sources(train, pub, al)
        silver = silver_stems(val, list(read_jsonl(SILVER[lang]))) if lang in SILVER else None
        rng = random.Random(7)
        pub_rev = pub.published.reverse() if pub else None
        res[lang] = {
            "validation": {"to_english": to_english(lang, "validation", val, sources_for, silver, rng),
                           "from_english": from_english(lang, "validation", val, sources_for, pub_rev),
                           "silver_sentences": (len(silver) if silver is not None else None),
                           "sentences": len(val)},
            "train_folds": {"to_english": to_english(lang, "train", train, sources_for, None, rng),
                            "from_english": from_english(lang, "train", train, sources_for, pub_rev)},
        }
        v = res[lang]["validation"]["to_english"]
        print(lang, "into English: order", v["ranked"]["order"], "| checks", v["checks"], flush=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "experiments/ctx1/candidates.json")
