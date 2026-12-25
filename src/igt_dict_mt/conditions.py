"""Input conditions: what string NLLB's encoder receives for one example.

Every condition is built from the same :class:`Example`, so all conditions
of one language see exactly the same sentences and references. Unlike the
There is no per-row fallback to plain text: an example either
supports a condition or the run fails loudly.

=================  ==========================================================
c0_text            unsegmented source text
c1_segmented       source text with gold morpheme boundaries, no glosses
c2_lexical         source words + lexical part of each gloss (tags removed)
c3_full_igt        source words + full gloss
c4_gloss_only      full gloss line, no source words
c5_grammar_only    source words + gloss with stems replaced by STEM
c6_placeholders    control for c5: same layout, labels replaced by STEM too
c7_dict_stems      source words + English stems from a training-gloss dictionary
c8_gold_seen       c7 layout: the gold stem for word forms the dictionary has seen, its stem otherwise
c9_gold_unseen     c7 layout: the dictionary stem for seen word forms, the gold stem for unseen ones
c10_pub_stems      source words + English stems from a published dictionary alone
c11_pub_c7_stems   source words + stems: training dictionary's whole words, then the
                   published dictionary, then the training dictionary's stems
c12_candidates     source words + up to 3 ranked candidate stems from c11's sources, " | "-separated
                   (igt_dict_mt.candidates)
c14_chosen         c7 layout: one stem per word, chosen in context by a language model from c12's candidates
c15_aligned        c7 layout: one English word per source word from word alignments of the training pairs (no glosses)
                   (igt_dict_mt.choose.attach_choices)
=================  ==========================================================

c8 and c9 ask where the gap between gold stems (c2) and dictionary stems (c7) comes from:
the dictionary matches the linguist's stem for 87% of seen word forms but 40-53% of unseen ones.

``c7_dict_stems`` needs ``Example.dict_glosses``, which training sets from the
training split only (see :mod:`igt_dict_mt.lexicon`); conditions listed in
``NEEDS_DICTIONARY`` get it before inputs are built.

English -> target direction (``direction: from_english``; the reference is the
target-language ``surface`` text). These conditions are listed in
``FROM_ENGLISH`` and are refused in the other direction, and vice versa:

=================  ==========================================================
r0_english         English translation only
r3_english_gloss   English + " // " + the gold gloss line of the target sentence
                   (oracle: the linguist's analysis of the answer, without its words)
r3_shuffled_gloss  r3 with the gloss items in a fixed random order per sentence (seeded by uid), so the
                   line keeps its content but not the target's word order
r4_minority_gloss  English + " // " + the gold gloss line with the target language's own
                   stems and standard labels (oracle ceiling: the answer with its affixes
                   replaced by labels)
r7_english_dict    English words, each content word followed by the target word a
                   reverse training-gloss dictionary gives for it
r8_two_step        English only; the model is trained to write the minority-stem gloss
                   line, " // ", then the sentence, and only the sentence is scored (IGT
                   used at training time only)
r10_english_pub    as r7, with target words from a published dictionary turned round
r11_english_pub_r7 as r7, target words from the training reverse dictionary's exact
                   matches, then the published dictionary, then its prefix matches
r12_candidates     as r7, each English word followed by up to 3 ranked target words from r11's
                   sources, " | "-separated (igt_dict_mt.candidates)
r13_interleaved_gloss  r4's minority-stem items, each after the English word it matches by stem or is
                   aligned to, the rest after " // " in target order (oracle ceiling; igt_dict_mt.interleave;
                   )
r17_minority_gloss_only  r4's gold minority-stem gloss line alone, without the English (oracle ceiling;
                   asks whether the English adds anything once the line is given)
=================  ==========================================================

Embedding conditions (:mod:`igt_dict_mt.features`): the plain words as text, each word's
feature added to its subword embeddings in the encoder. Into English ``e0_words`` (IGT words, no feature: the
control), ``e2_gold_stems``, ``e5_labels``, ``e25_gloss``, ``e7_dict_stems``, ``e10_pub_stems``,
``e11_pub_c7_stems``; into the language ``er7_english_dict``, ``er10_english_pub``, ``er11_english_pub_r7`` (the
English words, as ``r0``). Each carries the same information as the inline condition named in
``features.EMBEDDING`` and needs the same dictionary lookups.

``r7_english_dict`` needs ``Example.dict_targets`` (``NEEDS_REVERSE_DICTIONARY``); ``c10``, ``c11``, ``r10`` and
``r11`` get theirs from :mod:`igt_dict_mt.published` (``NEEDS_PUBLISHED``; the language's ``dictionary`` in
configs/languages.yaml); ``c12`` and ``r12`` from :func:`igt_dict_mt.candidates.attach_candidates`
(``NEEDS_CANDIDATES``; the published dictionary when the language has one). ``r13`` needs ``Example.item_after``
(``NEEDS_LINKS``; :func:`igt_dict_mt.interleave.attach_interleaved`).

Into the low-resource language a gloss line always keeps the language's own stems
: ``kʰa PL IFR-fkaβ-DU``, not ``house PL IFR-cover-DU``. English
stems (``r3_english_gloss``) belong to back-translation; r3 is kept for the finished runs.
"""

from __future__ import annotations

import hashlib
import random
import re
from functools import lru_cache
from typing import Callable

from .data.examples import Example
from .features import EMBEDDING, FROM_ENGLISH_EMBEDDING, embedding_text
from .glosses import grammar_gloss, lexical_gloss, minority_stem_gloss, placeholder_gloss
from .text import is_punct_token

FORMATS = ("slash", "bracket")


@lru_cache(maxsize=None)
def word_letters(language: str) -> str:
    """Characters the language writes as letters though they look like punctuation
    (``letters_not_punctuation`` in configs/languages.yaml; Kamano ``'``)."""
    from .config import load_languages

    try:
        spec = load_languages().get(language) or {}
    except OSError:
        return ""
    return "".join(spec.get("letters_not_punctuation") or ())


def _pairs(words: list[str], glosses: list[str], fmt: str) -> str:
    if fmt == "slash":
        # Slash format: "w1 / g1 / w2 / g2" (word/gloss and pair separators coincide).
        parts = [f"{w} / {g}" if g else w for w, g in zip(words, glosses)]
        return " / ".join(parts)
    if fmt == "bracket":
        return " ".join(f"{w} [{g}]" if g else w for w, g in zip(words, glosses))
    raise ValueError(f"Unknown igt_format {fmt!r}; expected one of {FORMATS}")


def _gloss_line(glosses: list[str], fmt: str) -> str:
    return " / ".join(glosses) if fmt == "slash" else " ".join(glosses)


def _words_only(ex: Example) -> bool:
    """Rows that carry words but no glosses by design: dictionary examples, and a corpus without glosses."""
    return ex.gloss_source == "dictionary_example" or (ex.source == "doreco" and not ex.glosses.strip())


def _require_aligned(ex: Example, name: str) -> None:
    if not ex.aligned:
        raise ValueError(f"{name} needs word-gloss alignment, but {ex.uid} is not aligned")


def c0_text(ex: Example, fmt: str) -> str:
    return ex.surface


def c1_segmented(ex: Example, fmt: str) -> str:
    if ex.segmented is None:
        raise ValueError(f"c1_segmented needs gold segmentation, missing for {ex.uid}")
    return ex.segmented


def c2_lexical(ex: Example, fmt: str) -> str:
    _require_aligned(ex, "c2_lexical")
    return _pairs(ex.igt_words, [lexical_gloss(g) for g in ex.igt_glosses], fmt)


def c3_full_igt(ex: Example, fmt: str) -> str:
    _require_aligned(ex, "c3_full_igt")
    return _pairs(ex.igt_words, ex.igt_glosses, fmt)


def c4_gloss_only(ex: Example, fmt: str) -> str:
    _require_aligned(ex, "c4_gloss_only")
    return _gloss_line(ex.igt_glosses, fmt)


def c5_grammar_only(ex: Example, fmt: str) -> str:
    _require_aligned(ex, "c5_grammar_only")
    return _pairs(ex.igt_words, [grammar_gloss(g) for g in ex.igt_glosses], fmt)


def c6_placeholders(ex: Example, fmt: str) -> str:
    _require_aligned(ex, "c6_placeholders")
    return _pairs(ex.igt_words, [placeholder_gloss(g) for g in ex.igt_glosses], fmt)


def c7_dict_stems(ex: Example, fmt: str) -> str:
    _require_aligned(ex, "c7_dict_stems")
    if ex.dict_glosses is None or len(ex.dict_glosses) != len(ex.igt_words):
        raise ValueError(f"c7_dict_stems needs dictionary glosses for {ex.uid}; "
                         "set them with lexicon.attach_dictionary_glosses")
    return _pairs(ex.igt_words, ex.dict_glosses, fmt)


def _mixed_stems(ex: Example, name: str, gold_when_seen: bool) -> list[str]:
    _require_aligned(ex, name)
    n = len(ex.igt_words)
    if ex.dict_glosses is None or ex.dict_seen is None or len(ex.dict_glosses) != n or len(ex.dict_seen) != n:
        raise ValueError(f"{name} needs dictionary glosses and seen flags for {ex.uid}; "
                         "set them with lexicon.attach_dictionary_glosses")
    return [lexical_gloss(g) if seen == gold_when_seen else d
            for g, d, seen in zip(ex.igt_glosses, ex.dict_glosses, ex.dict_seen)]


def c8_gold_seen(ex: Example, fmt: str) -> str:
    return _pairs(ex.igt_words, _mixed_stems(ex, "c8_gold_seen", gold_when_seen=True), fmt)


def c9_gold_unseen(ex: Example, fmt: str) -> str:
    return _pairs(ex.igt_words, _mixed_stems(ex, "c9_gold_unseen", gold_when_seen=False), fmt)


NEEDS_DICTIONARY = frozenset({"c7_dict_stems", "c8_gold_seen", "c9_gold_unseen", "e7_dict_stems"})
MIXED_STEMS = frozenset({"c8_gold_seen", "c9_gold_unseen"})


def _dict_stems(name: str):
    def build(ex: Example, fmt: str) -> str:
        # Dictionary-example rows (scripts/build_dict_examples.py) and a corpus without glosses (Teop from DoReCo)
        # carry their words but no glosses; a published lookup needs only the words, so they need no alignment.
        if not _words_only(ex):
            _require_aligned(ex, name)
        if ex.dict_glosses is None or len(ex.dict_glosses) != len(ex.igt_words):
            raise ValueError(f"{name} needs dictionary glosses for {ex.uid}; set them with igt_dict_mt.published")
        return _pairs(ex.igt_words, ex.dict_glosses, fmt)
    build.__name__ = name
    return build


c10_pub_stems = _dict_stems("c10_pub_stems")
c11_pub_c7_stems = _dict_stems("c11_pub_c7_stems")
c12_candidates = _dict_stems("c12_candidates")  # dict_glosses holds "stem | stem | stem" per word
c14_chosen = _dict_stems("c14_chosen")  # dict_glosses holds the one chosen stem per word
c15_aligned = _dict_stems("c15_aligned")  # dict_glosses holds the most often aligned English word


# English -> target conditions
GLOSS_SEPARATOR = " // "


def r0_english(ex: Example, fmt: str) -> str:
    return ex.translation


def r3_english_gloss(ex: Example, fmt: str) -> str:
    _require_aligned(ex, "r3_english_gloss")
    return ex.translation + GLOSS_SEPARATOR + _gloss_line(ex.igt_glosses, fmt)


def shuffled_gloss_items(ex: Example) -> list[str]:
    """The gold gloss items in a random order that depends only on the example's uid (the same in every run)."""
    items = list(ex.igt_glosses)
    random.Random(int(hashlib.sha256(ex.uid.encode("utf-8")).hexdigest(), 16)).shuffle(items)
    return items


def r3_shuffled_gloss(ex: Example, fmt: str) -> str:
    _require_aligned(ex, "r3_shuffled_gloss")
    return ex.translation + GLOSS_SEPARATOR + _gloss_line(shuffled_gloss_items(ex), fmt)


def r7_english_dict(ex: Example, fmt: str) -> str:
    words = ex.translation.split()
    if ex.dict_targets is None or len(ex.dict_targets) != len(words):
        raise ValueError(f"r7_english_dict needs reverse-dictionary targets for {ex.uid}; "
                         "set them with lexicon.attach_reverse_dictionary")
    return _pairs(words, ex.dict_targets, fmt)


NEEDS_REVERSE_DICTIONARY = frozenset({"r7_english_dict", "er7_english_dict"})


def _dict_targets(name: str):
    def build(ex: Example, fmt: str) -> str:
        words = ex.translation.split()
        if ex.dict_targets is None or len(ex.dict_targets) != len(words):
            raise ValueError(f"{name} needs dictionary targets for {ex.uid}; set them with igt_dict_mt.published")
        return _pairs(words, ex.dict_targets, fmt)
    build.__name__ = name
    return build


r10_english_pub = _dict_targets("r10_english_pub")
r11_english_pub_r7 = _dict_targets("r11_english_pub_r7")
r12_candidates = _dict_targets("r12_candidates")  # dict_targets holds "word | word | word" per English word
r15_aligned = _dict_targets("r15_aligned")  # dict_targets holds the most often aligned target word
# condition -> direction of its candidate lists (igt_dict_mt.candidates.attach_candidates)
NEEDS_CANDIDATES = {"c12_candidates": "to_english", "r12_candidates": "from_english"}
# condition -> direction of the chosen candidates (igt_dict_mt.choose.attach_choices; config ``choices``)
NEEDS_CHOICES = {"c14_chosen": "to_english"}
# condition -> direction of the word-alignment dictionary (igt_dict_mt.candidates.attach_aligned; config ``alignments``)
NEEDS_ALIGNED = {"c15_aligned": "to_english", "r15_aligned": "from_english"}
# condition -> (published-dictionary input, combined with the training-gloss dictionary)
NEEDS_PUBLISHED = {"c10_pub_stems": ("glosses", False), "c11_pub_c7_stems": ("glosses", True),
                   "r10_english_pub": ("targets", False), "r11_english_pub_r7": ("targets", True),
                   "e10_pub_stems": ("glosses", False), "e11_pub_c7_stems": ("glosses", True),
                   "er10_english_pub": ("targets", False), "er11_english_pub_r7": ("targets", True)}


def minority_stem_items(ex: Example) -> tuple[list[str], int]:
    """One gloss item per target word, with the word's own stems (:func:`glosses.minority_stem_gloss`).

    Uses the gold segmentation when it has one word per gloss item, else the words as written
    (one morpheme each). A word whose morphemes do not line up with its gloss is given as written
    (it is only part of the line; the second value counts them).
    """
    _require_aligned(ex, "a minority-stem gloss line")
    seg = [w for w in ex.segmented.split() if not is_punct_token(w)] if ex.segmented else []
    if len(seg) != len(ex.igt_glosses):
        seg = ex.igt_words
    items, as_written = [], 0
    letters = word_letters(ex.language)
    for s, word, gloss in zip(seg, ex.igt_words, ex.igt_glosses):
        item = minority_stem_gloss(s, gloss, letters)
        if item is None:
            item, as_written = word, as_written + 1
        items.append(item)
    return items, as_written


def r4_minority_gloss(ex: Example, fmt: str) -> str:
    _require_aligned(ex, "r4_minority_gloss")
    return ex.translation + GLOSS_SEPARATOR + _gloss_line(minority_stem_items(ex)[0], fmt)


def r13_interleaved_gloss(ex: Example, fmt: str) -> str:
    """``r4_minority_gloss``'s items, each after its English word (``Example.item_after``); the rest after " // "."""
    _require_aligned(ex, "r13_interleaved_gloss")
    words = ex.translation.split()
    if ex.item_after is None or len(ex.item_after) != len(ex.igt_words):
        raise ValueError(f"r13_interleaved_gloss needs item positions for {ex.uid}; "
                         "set them with igt_dict_mt.interleave.attach_interleaved")
    after: list[list[str]] = [[] for _ in words]
    rest = []
    for item, k in zip(minority_stem_items(ex)[0], ex.item_after, strict=True):
        (after[k] if k >= 0 else rest).append(item)
    text = _pairs(words, [" ".join(a) for a in after], fmt)
    return text + GLOSS_SEPARATOR + _gloss_line(rest, fmt) if rest else text


NEEDS_LINKS = frozenset({"r13_interleaved_gloss"})


def r17_minority_gloss_only(ex: Example, fmt: str) -> str:
    """``r4_minority_gloss`` without the English: the gold minority-stem line alone (an oracle input)."""
    _require_aligned(ex, "r17_minority_gloss_only")
    return _gloss_line(minority_stem_items(ex)[0], fmt)


def r8_two_step(ex: Example, fmt: str) -> str:
    _require_aligned(ex, "r8_two_step")  # its training target needs the gloss line
    return ex.translation


def r16_aligned_two_step(ex: Example, fmt: str) -> str:
    return ex.translation


TWO_STEP = frozenset({"r8_two_step", "r16_aligned_two_step"})
# r16's training target: an English line in target order from eflomal links (candidates.attach_step_lines; config
# ``step_links``), no glosses
NEEDS_STEP_LINES = frozenset({"r16_aligned_two_step"})


def two_step_target(ex: Example, fmt: str) -> str:
    """What a two-step condition learns to write: its line, " // ", the sentence. ``r8_two_step``'s line is the
    minority-stem gloss line; ``r16_aligned_two_step``'s (``step_line`` set) the English token(s) linked to each
    target word, in target order."""
    if ex.step_line is not None:
        return " ".join(ex.step_line) + GLOSS_SEPARATOR + ex.surface
    return _gloss_line(minority_stem_items(ex)[0], fmt) + GLOSS_SEPARATOR + ex.surface


_SEPARATOR_RE = re.compile(r"\s*" + re.escape(GLOSS_SEPARATOR.strip()) + r"\s*")


def two_step_sentence(output: str) -> tuple[str, bool]:
    """The sentence part of a two-step output (after the last " // ") and whether the separator was there.

    An output without the separator is scored as it is.
    """
    parts = _SEPARATOR_RE.split(output)
    if len(parts) == 1:
        return output.strip(), False
    return parts[-1].strip(), True


FROM_ENGLISH = frozenset({"r0_english", "r3_english_gloss", "r3_shuffled_gloss", "r4_minority_gloss", "r7_english_dict",
                          "r8_two_step", "r10_english_pub", "r11_english_pub_r7", "r12_candidates",
                          "r13_interleaved_gloss", "r15_aligned", "r16_aligned_two_step",
                          "r17_minority_gloss_only"}) | FROM_ENGLISH_EMBEDDING
DIRECTIONS = ("to_english", "from_english")


def check_direction(condition: str, direction: str) -> None:
    """Refuse a condition built for the other translation direction."""
    if direction not in DIRECTIONS:
        raise ValueError(f"Unknown direction {direction!r}; expected one of {DIRECTIONS}")
    if (condition in FROM_ENGLISH) != (direction == "from_english"):
        raise ValueError(f"Condition {condition!r} is not defined for direction {direction!r}")


CONDITIONS: dict[str, Callable[[Example, str], str]] = {
    "c0_text": c0_text,
    "c1_segmented": c1_segmented,
    "c2_lexical": c2_lexical,
    "c3_full_igt": c3_full_igt,
    "c4_gloss_only": c4_gloss_only,
    "c5_grammar_only": c5_grammar_only,
    "c6_placeholders": c6_placeholders,
    "c7_dict_stems": c7_dict_stems,
    "c8_gold_seen": c8_gold_seen,
    "c9_gold_unseen": c9_gold_unseen,
    "c10_pub_stems": c10_pub_stems,
    "c11_pub_c7_stems": c11_pub_c7_stems,
    "c12_candidates": c12_candidates,
    "c14_chosen": c14_chosen,
    "c15_aligned": c15_aligned,
    "r0_english": r0_english,
    "r3_english_gloss": r3_english_gloss,
    "r3_shuffled_gloss": r3_shuffled_gloss,
    "r4_minority_gloss": r4_minority_gloss,
    "r7_english_dict": r7_english_dict,
    "r8_two_step": r8_two_step,
    "r10_english_pub": r10_english_pub,
    "r11_english_pub_r7": r11_english_pub_r7,
    "r12_candidates": r12_candidates,
    "r15_aligned": r15_aligned,
    "r16_aligned_two_step": r16_aligned_two_step,
    "r13_interleaved_gloss": r13_interleaved_gloss,
    "r17_minority_gloss_only": r17_minority_gloss_only,
}


def _embedding_input(name: str):
    def build(ex: Example, fmt: str) -> str:
        if name not in FROM_ENGLISH_EMBEDDING:
            _require_aligned(ex, name)
        return embedding_text(ex, name)
    build.__name__ = name
    return build


CONDITIONS.update({name: _embedding_input(name) for name in EMBEDDING})

DESCRIPTIONS = {
    "c0_text": "Unsegmented source text only",
    "c1_segmented": "Source text with gold morpheme boundaries, no glosses",
    "c2_lexical": "Source words + lexical glosses (grammatical tags removed)",
    "c3_full_igt": "Source words + full gloss (t-w-t)",
    "c4_gloss_only": "Full gloss line, no source words",
    "c5_grammar_only": "Source words + grammatical tags, stems replaced by STEM",
    "c6_placeholders": "Source words + c5 layout with every stem and tag replaced by STEM (control)",
    "c7_dict_stems": "Source words + English stems from a dictionary built on training glosses (10-fold for training inputs)",
    "c8_gold_seen": "Source words + gold stems for word forms the training-gloss dictionary has seen, dictionary stems for the rest (c7 layout)",
    "c9_gold_unseen": "Source words + dictionary stems for word forms it has seen, gold stems for the rest (c7 layout)",
    "c10_pub_stems": "Source words + English stems from a published dictionary alone (no training glosses)",
    "c11_pub_c7_stems": "Source words + stems: training-gloss dictionary's whole words, then a published dictionary, then the training dictionary's stems (10-fold for training inputs)",
    "c12_candidates": "Source words + up to 3 candidate stems from the training-gloss and published dictionaries, ranked by agreement between them, ' | '-separated (10-fold for training inputs)",
    "c14_chosen": "Source words + one stem per word, chosen in context by a language model from c12's candidates (c7 layout; training inputs chosen with the other folds' candidates and examples)",
    "c15_aligned": "Source words + the English word most often aligned to each by eflomal in the training sentence pairs, no glosses (10-fold for training inputs)",
    "r0_english": "English -> target: English translation only",
    "r3_english_gloss": "English -> target: English + gold gloss line of the target sentence (oracle; English stems)",
    "r3_shuffled_gloss": "English -> target: r3 with the gloss items in a fixed random order per sentence (oracle content, no word order)",
    "r4_minority_gloss": "English -> target: English + gold gloss line with the target language's own stems and standard labels (oracle ceiling)",
    "r7_english_dict": "English -> target: English words + target words from a reverse training-gloss dictionary (10-fold for training inputs)",
    "r8_two_step": "English -> target: English only; trained to write the minority-stem gloss line, ' // ', then the sentence (only the sentence is scored)",
    "r10_english_pub": "English -> target: English words + target words from a published dictionary turned round (no training glosses)",
    "r11_english_pub_r7": "English -> target: English words + target words: training reverse dictionary's exact matches, then a published dictionary, then the training prefix matches (10-fold for training inputs)",
    "r12_candidates": "English -> target: English words + up to 3 target words from the training reverse and published dictionaries, ranked by agreement between them, ' | '-separated (10-fold for training inputs)",
    "r15_aligned": "English -> target: English words + the target word most often aligned to each by eflomal in the training sentence pairs, no glosses (10-fold for training inputs)",
    "r16_aligned_two_step": "English -> target: English only; trained to write, for each target word in order, the English word(s) eflomal links it to ('_' where none), ' // ', then the sentence (no glosses; only the sentence is scored)",
    "r17_minority_gloss_only": "English -> target: r4's gold minority-stem gloss line alone, no English (oracle ceiling)",
    "r13_interleaved_gloss": "English -> target: r4's gold minority-stem items, each after the English word it matches by stem or is aligned to, the rest after ' // ' in target order (oracle ceiling)",
    "e0_words": "IGT words as text, no features (control for the embedding conditions; c0's information)",
    "e2_gold_stems": "IGT words; each word's gold English stem added to its subword embeddings (c2's information)",
    "e5_labels": "IGT words; each word's gold label atoms added to its subword embeddings (c5's information)",
    "e25_gloss": "IGT words; gold stem and label atoms added to each word's subword embeddings (c3's information)",
    "e7_dict_stems": "IGT words; training-gloss dictionary stem added to each word's subword embeddings (c7's information; 10-fold for training inputs)",
    "e10_pub_stems": "IGT words; published-dictionary stem added to each word's subword embeddings (c10's information)",
    "e11_pub_c7_stems": "IGT words; combined dictionaries' stem added to each word's subword embeddings (c11's information; 10-fold for training inputs)",
    "er7_english_dict": "English -> target: English words; reverse training-dictionary target word added to each word's subword embeddings (r7's information; 10-fold for training inputs)",
    "er10_english_pub": "English -> target: English words; published dictionary's target word added to each word's subword embeddings (r10's information)",
    "er11_english_pub_r7": "English -> target: English words; combined dictionaries' target word added to each word's subword embeddings (r11's information; 10-fold for training inputs)",
}


def build_input(ex: Example, condition: str, fmt: str = "slash") -> str:
    try:
        fn = CONDITIONS[condition]
    except KeyError as err:
        raise ValueError(f"Unknown condition {condition!r}; choose from {sorted(CONDITIONS)}") from err
    return fn(ex, fmt)


def supports(ex: Example, condition: str) -> bool:
    if condition == "c1_segmented":
        return ex.segmented is not None
    if condition in ("c0_text", "r0_english", "r7_english_dict", "er7_english_dict"):
        return True
    if ex.gloss_source == "dictionary_example" and condition in NEEDS_PUBLISHED:
        return bool(ex.igt_words)  # published lookups need only the words (scripts/build_dict_examples.py)
    if condition in NEEDS_PUBLISHED and not condition.startswith("e") and _words_only(ex):
        return bool(ex.igt_words)  # a corpus without glosses (Teop from DoReCo): the words alone, as above
    return ex.aligned
