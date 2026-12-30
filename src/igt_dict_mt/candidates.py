"""Several ranked candidates per word from several lexical sources.

Every dictionary input so far gives a word one stem (``c7``, ``c10``, ``c11``; ``r7``, ``r10``, ``r11``). This module
keeps all of them, with their source and rank, so that a later step (NLLB itself, a reranker or an LLM) can choose
by context.

**Into English** (a source word -> English stems), four sources:

* ``train_word``: every lexical stem the word (exact, then without combining marks) carries in training glosses,
  most frequent first; an empty stem means the word was glossed with grammatical labels only. Its first candidate
  is the ``c7`` stem whenever the word was seen.
* ``train_stem``: for an unseen word, the stems of the longest training morpheme (at least three letters) inside it,
  most frequent first (the ``c7`` stem tier).
* ``published``: every ``;``/``,``-separated gloss of every sense of the matched Dictionaria entry and of its
  homonyms (entries with the same headword), in file order; the first is the ``c10`` stem.
* ``aligned``: English words that eflomal aligns to the word in the training sentence pairs (intersection of both
  directions; no glosses used), most frequent first; function words are skipped.
* ``silver``: the stem a glosser (``data/silver``, translation not in the prompt) gives this word in this sentence.

:func:`consolidate` merges the lists into one, by a fixed source order (``ORDER``: the ``c11`` order, then the
aligned words, then the silver stem), merging identical stems and recording every source that offers them.

**From English** (an English word -> target-language words): the same sources turned round. ``train_word`` maps each
component of a training gloss stem to the words it glosses; ``published`` maps every single-word gloss of an entry
to its headword; ``aligned`` uses the reverse alignments. Lookup tries the word, its regular-suffix variants
(:func:`lexicon._english_variants`), then the stem with the longest shared prefix of at least four letters.

Leak-free use (:func:`candidate_sources`): validation and test sentences use sources built from the whole training
split; a training sentence uses sources built from the training sentences outside its fold (by duplicate group,
:func:`lexicon.fold_of`), including an alignment run without its fold, so training inputs carry the same gaps and
noise as test inputs. The published dictionary needs no folds.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .audit import _STOP
from .data.examples import Example
from .glosses import classify_component, lexical_gloss
from .lexicon import _EDGE_PUNCT, _MORPHEME_SEP, MIN_STEM_LETTERS, _english_variants, english_key, fold_of, normalize
from .published import NOTES_FIRST, PublishedDictionary, key as published_key, strip_notes

SOURCES = ("train_word", "published", "train_stem", "aligned", "silver")
ORDER = SOURCES  # consolidation order: c11 (training words, published, training stems), then aligned, then silver
EN_TOKEN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
# English words not worth a candidate: the audit's function words plus auxiliaries, pronouns and particles.
EN_STOP = _STOP | set("""am have has had will would shall should can could may might must which who whom what when
while into out up down over than s t 's him mine""".split())


@dataclass(frozen=True)
class Candidate:
    stem: str      # English stem in gloss style (into English) or target-language word (from English)
    source: str    # one of SOURCES
    rank: int      # position in its source's own list, 0 = that source's first choice
    count: int = 0  # training or alignment count, where the source has one


@dataclass
class Merged:
    stem: str
    sources: list[str]
    first: tuple[int, int]  # (source position in the order, rank in that source) where it was first offered


def stem_key(stem: str) -> str:
    """Stems that differ only in case or separators are the same candidate."""
    return re.sub(r"[\s_]+", ".", stem.strip().lower())


def source_word(word: str) -> str:
    """A source word as an alignment token (lower case, no edge punctuation or combining marks)."""
    return normalize(word, True) or "∅"


def english_tokens(text: str) -> list[str]:
    """English words of a translation as alignment tokens (lower case, letters and inner apostrophes)."""
    return EN_TOKEN.findall(text.lower())


def _ranked(counter: Counter, source: str) -> list[Candidate]:
    # most frequent first; ties keep first-seen order (Counter.most_common is stable)
    return [Candidate(s, source, i, n) for i, (s, n) in enumerate(counter.most_common())]


def gloss_items(description: str, notes_first: bool = False) -> list[str]:
    """Every gloss of a sense description in gloss style (the first is ``published.english_stem``); ``notes_first`` as
    there (``published.NOTES_FIRST``)."""
    if notes_first:
        description = strip_notes(description)
    out = []
    for part in re.split(r"[;,]", description or ""):
        p = re.sub(r"\([^)]*\)|\[[^\]]*\]", "", part).strip().lower()
        p = re.sub(r"^(to|a|an|the)\s+", "", p).strip(" .!?")
        if p:
            out.append(re.sub(r"\s+", ".", p))
    return out


# ----------------------------------------------------------------------------------------------- into English

@dataclass
class TrainingCandidates:
    words: dict[str, Counter] = field(default_factory=dict)
    words_stripped: dict[str, Counter] = field(default_factory=dict)
    stems: dict[str, Counter] = field(default_factory=dict)

    @classmethod
    def from_examples(cls, examples: list[Example]) -> "TrainingCandidates":
        """Same counts as :meth:`lexicon.GlossLexicon.from_examples`, all kept instead of the most frequent."""
        words: dict[str, Counter] = defaultdict(Counter)
        stripped: dict[str, Counter] = defaultdict(Counter)
        stems: dict[str, Counter] = defaultdict(Counter)
        for ex in examples:
            if not ex.aligned:
                continue
            for w, g in zip(ex.igt_words, ex.igt_glosses):
                lex = lexical_gloss(g)
                words[normalize(w)][lex] += 1
                stripped[normalize(w, True)][lex] += 1
            if ex.segmented:
                seg_words = [w for w in ex.segmented.split() if _EDGE_PUNCT.sub("", w)]
                if len(seg_words) != len(ex.igt_glosses):
                    continue
                for sw, g in zip(seg_words, ex.igt_glosses):
                    morphs, glosses = _MORPHEME_SEP.split(sw), _MORPHEME_SEP.split(g)
                    if len(morphs) != len(glosses):
                        continue
                    for m, gm in zip(morphs, glosses):
                        lex, k = lexical_gloss(gm), normalize(m, True)
                        if lex and len(k) >= MIN_STEM_LETTERS and classify_component(gm.split(".")[0]) == "lex":
                            stems[k][lex] += 1
        return cls(dict(words), dict(stripped), dict(stems))

    def lookup(self, word: str) -> list[Candidate]:
        exact = normalize(word)
        if exact in self.words:
            return _ranked(self.words[exact], "train_word")
        bare = normalize(word, True)
        if bare in self.words_stripped:
            return _ranked(self.words_stripped[bare], "train_word")
        inside = [k for k in self.stems if k in bare]
        if not inside:
            return []
        return _ranked(self.stems[max(inside, key=lambda k: (len(k), k))], "train_stem")


class PublishedCandidates:
    """All senses of the entry :class:`published.PublishedDictionary` matches, and of its homonyms."""

    def __init__(self, published: PublishedDictionary, senses: list[dict]):
        self.published = published
        self.senses: dict[str, list[str]] = defaultdict(list)
        for s in senses:
            self.senses[s["Entry_ID"]].append(s["Description"])
        self.homonyms: dict[str, list[str]] = defaultdict(list)
        for eid in published.order:
            self.homonyms[published_key(published.headword[eid])].append(eid)

    @classmethod
    def from_cldf(cls, directory: str | Path, rules: str) -> "PublishedCandidates":
        with open(Path(directory) / "senses.csv", encoding="utf-8", newline="") as fh:
            senses = list(csv.DictReader(fh))
        return cls(PublishedDictionary.from_cldf(directory, rules), senses)

    def entries(self, word: str) -> list[str]:
        eid, _ = self.published.entry(word)
        if not eid:
            return []
        rest = [e for e in self.homonyms[published_key(self.published.headword[eid])] if e != eid]
        return [eid] + rest

    def lookup(self, word: str) -> list[Candidate]:
        out, seen = [], set()
        for eid in self.entries(word):
            for d in self.senses[eid]:
                for item in gloss_items(d, self.published.rules in NOTES_FIRST):
                    if stem_key(item) not in seen:
                        seen.add(stem_key(item))
                        out.append(Candidate(item, "published", len(out)))
        return out


@dataclass
class AlignedCandidates:
    """Source word -> English words eflomal aligns to it (counts from intersected links)."""

    counts: dict[str, Counter] = field(default_factory=dict)

    def lookup(self, word: str) -> list[Candidate]:
        c = self.counts.get(source_word(word))
        if not c:
            return []
        return _ranked(Counter({w: n for w, n in c.items() if w not in EN_STOP}), "aligned")


def intersect_links(fwd: str, rev: str) -> list[tuple[int, int]]:
    """eflomal writes one line per sentence pair of ``i-j`` links (source i, target j) in both files."""
    a = {tuple(map(int, p.split("-"))) for p in fwd.split()}
    b = {tuple(map(int, p.split("-"))) for p in rev.split()}
    return sorted(a & b)


def alignment_counts(src_lines: list[str], trg_lines: list[str], fwd_lines: list[str], rev_lines: list[str]):
    """(source token -> English token counts, English token -> source token counts) from intersected links."""
    to_en: dict[str, Counter] = defaultdict(Counter)
    from_en: dict[str, Counter] = defaultdict(Counter)
    for s, t, f, r in zip(src_lines, trg_lines, fwd_lines, rev_lines, strict=True):
        st, tt = s.split(), t.split()
        for i, j in intersect_links(f, r):
            if i < len(st) and j < len(tt):
                to_en[st[i]][tt[j]] += 1
                from_en[tt[j]][st[i]] += 1
    return dict(to_en), dict(from_en)


def silver_stems(examples: list[Example], records: list[dict]) -> dict[str, list[str]]:
    """uid -> one lexical stem per word of ``igt_words`` from a glosser's records (translation not in the prompt).

    A sentence whose glosser output has a different number of words is left out (no silver candidates)."""
    by_uid = {(r["uid"]): r for r in records if not r.get("translation_in_prompt")}
    out = {}
    for ex in examples:
        r = by_uid.get(ex.uid)
        if not r:
            continue
        gl = (r.get("glosses") or "").split()
        if len(gl) == len(ex.igt_words):
            out[ex.uid] = [lexical_gloss(g) for g in gl]
    return out


def consolidate(lists: dict[str, list[Candidate]], order: tuple[str, ...] = ORDER) -> list[Merged]:
    """One list: sources in ``order``, each in its own rank order; an identical stem keeps its first place and gains
    the later source's name. Empty stems (grammatical labels only) stay in place: they decide ``c7``'s choice."""
    merged: dict[str, Merged] = {}
    for si, src in enumerate(order):
        for c in lists.get(src, []):
            k = stem_key(c.stem)
            if k in merged:
                if src not in merged[k].sources:
                    merged[k].sources.append(src)
            else:
                merged[k] = Merged(c.stem, [src], (si, c.rank))
    return sorted(merged.values(), key=lambda m: m.first)


def by_agreement(merged: list[Merged]) -> list[Merged]:
    """Re-rank: stems offered by more sources first, then the consolidation order."""
    return sorted(merged, key=lambda m: (-len(m.sources), m.first))


# ---------------------------------------------------------------------------------------------- from English

def _english_lookup(table: dict[str, Counter], english_word: str, source: str, prefix: bool = True,
                    stop: set[str] = EN_STOP) -> list[Candidate]:
    w = english_key(english_word)
    if not w or w in stop or not w.isalpha():
        return []
    for v in _english_variants(w):
        if v in table:
            return _ranked(table[v], source)
    if not prefix or len(w) < 4:
        return []
    best, best_len = "", 3
    for stem in table:
        if len(stem) >= 4 and stem[:4] == w[:4]:
            n = 4
            while n < min(len(stem), len(w)) and stem[n] == w[n]:
                n += 1
            if n > best_len or (n == best_len and best and stem < best):
                best, best_len = stem, n
    return _ranked(table[best], source) if best else []


@dataclass
class ReverseTrainingCandidates:
    """English stem component -> target-language words it glosses in training, most frequent first."""

    targets: dict[str, Counter] = field(default_factory=dict)

    @classmethod
    def from_examples(cls, examples: list[Example]) -> "ReverseTrainingCandidates":
        counts: dict[str, Counter] = defaultdict(Counter)
        for ex in examples:
            if not ex.aligned:
                continue
            for w, g in zip(ex.igt_words, ex.igt_glosses):
                target = normalize(w)
                if not target:
                    continue
                for part in re.split(r"[.\s_]+", lexical_gloss(g).lower()):
                    if part and part.isalpha():
                        counts[part][target] += 1
        return cls(dict(counts))

    def lookup(self, english_word: str) -> list[Candidate]:
        return _english_lookup(self.targets, english_word, "train_word")


class ReversePublishedCandidates:
    """English word -> headwords: entries whose first gloss is that one word, then entries with any single-word gloss
    equal to it, then entries where it is one word of a longer gloss; file order within each."""

    def __init__(self, pc: PublishedCandidates):
        p = pc.published
        tiers: list[dict[str, list[str]]] = [defaultdict(list), defaultdict(list), defaultdict(list)]
        for eid in p.order:
            hw = p.headword[eid]
            if re.match(r"^[=\-]", hw) or " " in hw.strip():
                continue
            items = [it for d in pc.senses[eid] for it in gloss_items(d, pc.published.rules in NOTES_FIRST)]
            if not items:
                continue
            head = normalize(hw)
            first = [x for x in re.split(r"[.\s_]+", items[0]) if x.isalpha()]
            if len(first) == 1:
                tiers[0][first[0]].append(head)
            for it in items:
                parts = [x for x in re.split(r"[.\s_]+", it) if x.isalpha()]
                if len(parts) == 1:
                    tiers[1][parts[0]].append(head)
                else:
                    for x in parts:
                        tiers[2][x].append(head)
        ordered: dict[str, list[str]] = defaultdict(list)
        for tier in tiers:
            for w, heads in tier.items():
                for h in heads:
                    if h not in ordered[w]:
                        ordered[w].append(h)
        # decreasing pseudo-counts, so that ranking by count keeps the tier and file order
        self.targets: dict[str, Counter] = {w: Counter({h: len(hs) - i for i, h in enumerate(hs)})
                                            for w, hs in ordered.items()}

    def lookup(self, english_word: str) -> list[Candidate]:
        return [Candidate(c.stem, "published", c.rank) for c in _english_lookup(self.targets, english_word,
                                                                                    "published")]


@dataclass
class ReverseAlignedCandidates:
    counts: dict[str, Counter] = field(default_factory=dict)

    def lookup(self, english_word: str) -> list[Candidate]:
        return _english_lookup(self.counts, english_word, "aligned")


# ------------------------------------------------------------------------------------------- leak-free sources

def load_alignments(path: str | Path) -> dict:
    """``data/aligned/<language>.json.gz``: {"full": {...}, "folds": {"0": {...}, ...}}, each with ``to_english``
    and ``from_english`` count tables (written by ``scripts/align_eflomal.py collect``)."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _tables(block: dict) -> tuple[AlignedCandidates, ReverseAlignedCandidates]:
    return (AlignedCandidates({k: Counter(v) for k, v in block["to_english"].items()}),
            ReverseAlignedCandidates({k: Counter(v) for k, v in block["from_english"].items()}))


def candidate_sources(train: list[Example], published: PublishedCandidates | None = None,
                      alignments: dict | None = None, folds: int = 10):
    """Returns ``sources_for(split_name, ex)`` -> dict with ``to_english`` and ``from_english`` source objects.

    Validation and test use sources built from the whole training split; a training sentence uses sources built
    from the other folds (training glosses, and the alignment run that left its fold out)."""
    def build(examples, block):
        out = {"to_english": {"train": TrainingCandidates.from_examples(examples)},
               "from_english": {"train": ReverseTrainingCandidates.from_examples(examples)}}
        if published is not None:
            out["to_english"]["published"] = published
            out["from_english"]["published"] = ReversePublishedCandidates(published)
        if block is not None:
            out["to_english"]["aligned"], out["from_english"]["aligned"] = _tables(block)
        return out

    full = build(train, alignments["full"] if alignments else None)
    by_fold = {}
    for f in sorted({fold_of(ex, folds) for ex in train}):
        block = alignments["folds"][str(f)] if alignments else None
        by_fold[f] = build([e for e in train if fold_of(e, folds) != f], block)

    def sources_for(split_name: str, ex: Example):
        return by_fold[fold_of(ex, folds)] if split_name == "train" else full

    return sources_for


def to_english_lists(src: dict, word: str, silver: str | None = None) -> dict[str, list[Candidate]]:
    """Every source's candidates for one source word (``silver``: this word's stem from a glosser, if any)."""
    t = src["train"].lookup(word)
    lists = {"train_word": [c for c in t if c.source == "train_word"],
             "train_stem": [c for c in t if c.source == "train_stem"]}
    if "published" in src:
        lists["published"] = src["published"].lookup(word)
    if "aligned" in src:
        lists["aligned"] = src["aligned"].lookup(word)
    if silver:
        lists["silver"] = [Candidate(silver, "silver", 0)]
    return lists


def from_english_lists(src: dict, english_word: str) -> dict[str, list[Candidate]]:
    lists = {"train_word": src["train"].lookup(english_word)}
    if "published" in src:
        lists["published"] = src["published"].lookup(english_word)
    if "aligned" in src:
        lists["aligned"] = src["aligned"].lookup(english_word)
    return lists


# ------------------------------------------------------------------------------- model inputs (c12, r12)

CANDIDATE_SEP = " | "
MAX_CANDIDATES = 3
# c12/r12 read the sources of c11/r11 (training glosses and the published dictionary; aligned word pairs add at most
# 1 point to the ceiling where training glosses exist). c12 - c11 and r12 - r11 do not isolate the number of
# candidates, because the first candidate can change too:
# * ranking: c11/r11 take the first source that has the word, c12/r12 put stems that more sources offer first. In
#   r11 the training dictionary's shared-prefix matches come after the published dictionary, in r12 before it;
# * function words, from English only: r12 also skips EN_STOP's auxiliaries, pronouns and particles, which r11 (and r7,
#   the baseline of r12 where a language has no published dictionary) look up.
INPUT_ORDER_TO_ENGLISH = ("train_word", "published", "train_stem")
INPUT_ORDER_FROM_ENGLISH = ("train_word", "published")


def ranked_stems(lists: dict[str, list[Candidate]], order: tuple[str, ...], k: int = MAX_CANDIDATES) -> list[str]:
    """Up to ``k`` stems ranked by agreement between sources, then the source order. If the first is the empty stem
    (the training glosses mostly give the word grammatical labels only), none: the word stays alone, as in ``c7``."""
    ranked = by_agreement(consolidate({s: lists.get(s, []) for s in order}, order))
    if not ranked or not ranked[0].stem:
        return []
    return [m.stem for m in ranked if m.stem][:k]


ALIGNED_ORDER = ("aligned",)


def attach_aligned(splits: dict[str, list[Example]], alignments: dict, direction: str, folds: int = 10) -> dict:
    """``c15_aligned`` / ``r15_aligned``: one word per word from the eflomal tables alone (no glosses, no published
    dictionary): the most often aligned English word (into English) or target word (from English), '' where none.
    Leak-free as :func:`candidate_sources`: a training sentence reads the alignment run that left its fold out."""
    pairs = sum(1 for e in splits["train"] if e.aligned and english_tokens(e.translation))
    if alignments["full"]["pairs"] != pairs:
        raise ValueError(f"alignment tables hold {alignments['full']['pairs']} training pairs, this split {pairs}: "
                         "align the same training split the run uses")
    sources_for = candidate_sources(splits["train"], None, alignments, folds)
    stats = {"sources": list(ALIGNED_ORDER), "aligner": alignments.get("aligner"), "pairs": pairs, "folds": folds,
             "splits": {}}
    for name, examples in splits.items():
        n_words = n_given = 0
        for ex in examples:
            src = sources_for(name, ex)
            if direction == "to_english":
                vals = [ranked_stems({"aligned": src["to_english"]["aligned"].lookup(w)}, ALIGNED_ORDER, 1)
                        for w in ex.igt_words]
                ex.dict_glosses = [v[0] if v else "" for v in vals]
            else:
                vals = [ranked_stems({"aligned": src["from_english"]["aligned"].lookup(w)}, ALIGNED_ORDER, 1)
                        for w in ex.translation.split()]
                ex.dict_targets = [v[0] if v else "" for v in vals]
            n_words += len(vals)
            n_given += sum(bool(v) for v in vals)
        stats["splits"][name] = {"words": n_words, "words_given_a_word": n_given,
                                 "share": round(n_given / max(n_words, 1), 4)}
    return stats


def attach_candidates(splits: dict[str, list[Example]], published: "PublishedCandidates | None", direction: str,
                      k: int = MAX_CANDIDATES, folds: int = 10) -> dict:
    """Set ``dict_glosses`` (into English: one ``" | "``-joined string per word of ``igt_words``) or ``dict_targets``
    (from English: one per word of ``translation.split()``), '' where there is no candidate. Leak-free as
    :func:`candidate_sources`. Returns statistics for the manifest."""
    sources_for = candidate_sources(splits["train"], published, None, folds)
    stats = {"sources": list(INPUT_ORDER_TO_ENGLISH if direction == "to_english" else INPUT_ORDER_FROM_ENGLISH),
             "ranking": "agreement between sources, then source order", "max_candidates": k, "folds": folds,
             "published": published is not None, "splits": {}}
    for name, examples in splits.items():
        n_words = n_given = n_cands = 0
        for ex in examples:
            src = sources_for(name, ex)
            if direction == "to_english":
                vals = [ranked_stems(to_english_lists(src["to_english"], w), INPUT_ORDER_TO_ENGLISH, k)
                        for w in ex.igt_words]
                ex.dict_glosses = [CANDIDATE_SEP.join(v) for v in vals]
            else:
                vals = [ranked_stems(from_english_lists(src["from_english"], w), INPUT_ORDER_FROM_ENGLISH, k)
                        for w in ex.translation.split()]
                ex.dict_targets = [CANDIDATE_SEP.join(v) for v in vals]
            n_words += len(vals)
            n_given += sum(bool(v) for v in vals)
            n_cands += sum(len(v) for v in vals)
        stats["splits"][name] = {"words": n_words, "words_given_a_candidate": n_given,
                                 "share": round(n_given / max(n_words, 1), 4),
                                 "candidates_per_word_given": round(n_cands / max(n_given, 1), 3)}
    return stats


def attach_step_lines(splits: dict[str, list[Example]], step_links: dict) -> dict:
    """``r16_aligned_two_step``'s training target: for each word of ``igt_words``, the English token(s) eflomal
    links it to in its own sentence pair (``scripts/align_eflomal.py train_links``: the full training run), joined
    with '-'; a word with no link in its pair takes its most often aligned English token over the training pairs,
    '_' where it has none. Validation and test sentences were not aligned: their lines (used only for validation
    loss, never as input or for scoring) take the most often aligned token for every word. Refuses links of another training split."""
    links, table = step_links["links"], step_links["fallback"]
    train_uids = {e.uid for e in splits["train"] if e.aligned and english_tokens(e.translation)}
    missing = train_uids - set(links)
    if missing:
        raise ValueError(f"step links lack {len(missing)} of this split's {len(train_uids)} training pairs: "
                         "align the same training split the run uses")
    stats = {"aligner": step_links.get("aligner"), "pairs": len(links), "splits": {}}
    for name, examples in splits.items():
        n_words = n_linked = 0
        for ex in examples:
            if ex.uid in links:
                en = english_tokens(ex.translation)
                by_word: dict[int, list[str]] = {}
                for i, j in links[ex.uid]:
                    by_word.setdefault(i, []).append(en[j])
                line = ["-".join(by_word[i]) if i in by_word else table.get(source_word(w), "_")
                        for i, w in enumerate(ex.igt_words)]
            else:
                line = [table.get(source_word(w), "_") for w in ex.igt_words]
            ex.step_line = line
            n_words += len(line)
            n_linked += sum(t != "_" for t in line)
        stats["splits"][name] = {"words": n_words, "words_given_english": n_linked,
                                 "share": round(n_linked / max(n_words, 1), 4)}
    return stats
