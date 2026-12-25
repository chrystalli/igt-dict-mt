"""A bilingual dictionary built only from training glosses, and leak-free lookups with it.

The ``c7_dict_stems`` condition replaces each word's gold gloss by the English stem
a dictionary gives for it. The dictionary is built from training examples only:

* **word entries:** surface word -> its most frequent English stem in training
  (an empty stem means the word was only ever glossed with grammatical labels);
* **stem entries:** source morphemes of at least three letters, taken from the gold
  segmentation of training sentences whose morphemes line up with their gloss,
  -> their English stem.

Lookup tries the exact word, then the word with tone and length marks removed, then
the longest known stem contained in the word. Validation and test words are looked
up in the dictionary of the whole training split. Training words are looked up in a
dictionary built from the other folds of the training split, folded by duplicate
group, so the model trains with the same gaps and errors it meets at test time.

For the English -> target direction, :class:`ReverseLexicon` turns the same glosses
round (English stem -> target-language word) and :func:`attach_reverse_dictionary`
applies it with the same fold scheme (``r7_english_dict``).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .data.examples import Example
from .glosses import classify_component, lexical_gloss

_EDGE_PUNCT = re.compile(r"^[\W_]+|[\W_]+$")
_MORPHEME_SEP = re.compile(r"[-=~]")
MIN_STEM_LETTERS = 3


def normalize(word: str, strip_marks: bool = False) -> str:
    """Lower-case, drop brackets and edge punctuation; optionally drop tone/length marks.

    Only combining marks are removed, so letters such as ɛ, ɔ, ɓ, ɗ and ƙ are kept.
    """
    w = unicodedata.normalize("NFC", word).lower().replace("[", "").replace("]", "")
    w = _EDGE_PUNCT.sub("", w)
    if strip_marks:
        w = unicodedata.normalize("NFC", "".join(
            ch for ch in unicodedata.normalize("NFD", w) if not unicodedata.combining(ch)))
    return w


def _most_common(counter: Counter) -> str:
    return counter.most_common(1)[0][0]  # ties: first seen, so deterministic for a fixed order


@dataclass
class GlossLexicon:
    words: dict[str, str] = field(default_factory=dict)
    words_stripped: dict[str, str] = field(default_factory=dict)
    stems: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_examples(cls, examples: list[Example]) -> "GlossLexicon":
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
                        lex, key = lexical_gloss(gm), normalize(m, True)
                        if lex and len(key) >= MIN_STEM_LETTERS and classify_component(gm.split(".")[0]) == "lex":
                            stems[key][lex] += 1
        return cls({k: _most_common(v) for k, v in words.items()},
                   {k: _most_common(v) for k, v in stripped.items()},
                   {k: _most_common(v) for k, v in stems.items()})

    def lookup(self, word: str) -> str:
        """English stem for a source word, or '' if the dictionary has none."""
        exact = normalize(word)
        if exact in self.words:
            return self.words[exact]
        bare = normalize(word, True)
        if bare in self.words_stripped:
            return self.words_stripped[bare]
        inside = [k for k in self.stems if k in bare]
        return self.stems[max(inside, key=lambda k: (len(k), k))] if inside else ""


def english_key(word: str) -> str:
    """An English word as a reverse-dictionary key: lower case, edge punctuation and possessive 's removed."""
    w = normalize(word)
    for suffix in ("'s", "’s"):
        if w.endswith(suffix):
            w = w[: -len(suffix)]
    return w


def _english_variants(w: str) -> list[str]:
    """``w`` and its forms with a regular English suffix removed, most specific first.

    Irregular forms (gave, went, men) are not reduced; they only match a stem spelled the same way.
    """
    out = [w]
    if w.endswith("ies") and len(w) > 4:
        out.append(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        out.append(w[:-2])
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        out.append(w[:-1])
    if w.endswith("ied") and len(w) > 4:
        out.append(w[:-3] + "y")
    if w.endswith("ed") and len(w) > 4:
        out += [w[:-2], w[:-1]]
    if w.endswith("ing") and len(w) > 5:
        out += [w[:-3], w[:-3] + "e"]
    return list(dict.fromkeys(out))


@dataclass
class ReverseLexicon:
    """English stem -> target-language word, built from training glosses only (for English -> target).

    Each component of a gloss's English stem (``take.out`` -> ``take``, ``out``) points to the
    surface words it glosses in training; the most frequent word wins. Lookup tries the English word,
    then the word with a regular suffix removed (``boats`` -> ``boat``, ``talking`` -> ``talk``), then,
    for words of at least four letters, the stem sharing the longest prefix of at least four letters
    (the audit's stem-match rule). English function words (``igt_dict_mt.audit._STOP``) are not looked up:
    the gloss usually renders them as grammatical labels.
    """

    targets: dict[str, str] = field(default_factory=dict)
    _by_prefix: dict[str, list[str]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        for stem in sorted(self.targets):
            if len(stem) >= 4:
                self._by_prefix.setdefault(stem[:4], []).append(stem)

    @classmethod
    def from_examples(cls, examples: list[Example]) -> "ReverseLexicon":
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
        return cls({k: _most_common(v) for k, v in counts.items()})

    def lookup(self, english_word: str, prefix: bool = True) -> str:
        """Target-language word for an English word, or '' if the dictionary has none.

        ``prefix=False`` stops before the shared-prefix step (exact word and regular suffixes only)."""
        from .audit import _STOP

        w = english_key(english_word)
        if not w or w in _STOP or not w.isalpha():
            return ""
        for v in _english_variants(w):
            if v in self.targets:
                return self.targets[v]
        if not prefix or len(w) < 4:
            return ""
        best, best_len = "", 3
        for stem in self._by_prefix.get(w[:4], []):
            n = 4
            while n < min(len(stem), len(w)) and stem[n] == w[n]:
                n += 1
            if n > best_len:
                best, best_len = stem, n
        return self.targets[best] if best else ""


def fold_of(ex: Example, folds: int) -> int:
    """Stable fold by duplicate group (or uid), independent of the training seed."""
    key = f"g{ex.group}" if ex.group is not None else ex.uid
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % folds


def leak_free_lexicons(train: list[Example], build, folds: int = 10):
    """The fold scheme every training-gloss dictionary uses, in one place.

    Returns ``(full, for_example)``: ``full`` is ``build(train)``, the dictionary for validation and test;
    ``for_example(split_name, ex)`` gives the dictionary to look ``ex`` up in, which for a training sentence is
    ``build`` of the training sentences outside its fold (folded by duplicate group), so training inputs have the
    same gaps as test inputs and a sentence never looks itself up.
    """
    full = build(train)
    by_fold = defaultdict(list)
    for ex in train:
        by_fold[fold_of(ex, folds)].append(ex)
    fold_lex = {f: build([e for e in train if fold_of(e, folds) != f]) for f in by_fold}

    def for_example(split_name: str, ex: Example):
        return fold_lex[fold_of(ex, folds)] if split_name == "train" else full

    return full, for_example


def attach_dictionary_glosses(splits: dict[str, list[Example]], folds: int = 10) -> dict:
    """Set ``dict_glosses`` on every example; returns coverage statistics for the manifest."""
    full, lexicon_for = leak_free_lexicons(splits["train"], GlossLexicon.from_examples, folds)
    stats = {"folds": folds, "train_words": len(full.words), "train_stems": len(full.stems), "splits": {}}
    for name, examples in splits.items():
        n_words = n_given = n_seen = 0
        for ex in examples:
            lex = lexicon_for(name, ex)
            ex.dict_glosses = [lex.lookup(w) for w in ex.igt_words]
            # seen = this exact word form (normalised) is in the dictionary the lookup used (c8, c9)
            ex.dict_seen = [normalize(w) in lex.words for w in ex.igt_words]
            n_words += len(ex.dict_glosses)
            n_given += sum(bool(s) for s in ex.dict_glosses)
            n_seen += sum(ex.dict_seen)
        stats["splits"][name] = {"words": n_words, "words_given_a_stem": n_given,
                                 "share": round(n_given / max(n_words, 1), 4),
                                 "words_seen": n_seen, "share_seen": round(n_seen / max(n_words, 1), 4)}
    return stats


def attach_reverse_dictionary(splits: dict[str, list[Example]], folds: int = 10) -> dict:
    """Set ``dict_targets`` (one target word or '' per word of ``translation.split()``); returns statistics.

    Same leak-free scheme as :func:`attach_dictionary_glosses`: validation and test sentences use the
    dictionary of the whole training split, training sentences the dictionary of the other folds.
    """
    full, lexicon_for = leak_free_lexicons(splits["train"], ReverseLexicon.from_examples, folds)
    stats = {"folds": folds, "train_english_stems": len(full.targets), "splits": {}}
    for name, examples in splits.items():
        n_words = n_given = 0
        for ex in examples:
            ex.dict_targets = [lexicon_for(name, ex).lookup(w) for w in ex.translation.split()]
            n_words += len(ex.dict_targets)
            n_given += sum(bool(t) for t in ex.dict_targets)
        stats["splits"][name] = {"english_words": n_words, "words_given_a_target": n_given,
                                 "share": round(n_given / max(n_words, 1), 4)}
    return stats
