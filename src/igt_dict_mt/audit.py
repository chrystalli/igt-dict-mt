"""Audits that do not need a trained model.

* ``copy_ceiling`` - score the gloss stems themselves as if they were a
  translation. If an IGT condition's early BLEU is close to this number, the
  model is mostly copying stems from its input.
* ``stem_overlap`` - per-sentence share of reference words already present in
  the gloss stems (used by the gain-vs-overlap analysis).
* ``gloss_profile`` - how the lexical/grammatical heuristic splits each
  language's gloss components, so the C2/C5 inputs can be sanity-checked.
"""

from __future__ import annotations

import re
from collections import Counter

from .data.examples import Example
from .glosses import component_counts, stems
from .metrics import corpus_scores

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
# Very small English function-word list: these carry little lexical content.
_STOP = set(
    "a an the of to in on at by for from with and or but is are was were be been being "
    "it its he she they them his her their i me my we us our you your this that these those "
    "do does did not no yes so as if then there here".split()
)


def _content_words(text: str) -> list[str]:
    return [w for w in (m.group(0).lower() for m in _WORD_RE.finditer(text)) if w not in _STOP]


def _matches(word: str, stem_set: set[str], prefixes: set[str]) -> bool:
    return word in stem_set or (len(word) >= 4 and word[:4] in prefixes)


def stem_overlap(ex: Example) -> float:
    """Share of the reference's content words found among the gloss stems.

    A reference word counts as found if it equals a stem or shares its first
    four letters with one (so 'weeds' matches 'weed', 'removing' does not
    match 'uproot').
    """
    ref = _content_words(ex.translation)
    if not ref:
        return 0.0
    st = [s.lower() for s in stems(ex.igt_glosses or ex.glosses.split())]
    stem_set = set(st)
    prefixes = {s[:4] for s in st if len(s) >= 4}
    return sum(_matches(w, stem_set, prefixes) for w in ref) / len(ref)


def copy_ceiling(examples: list[Example]) -> dict:
    hyps = [" ".join(stems(e.igt_glosses or e.glosses.split())) for e in examples]
    refs = [e.translation for e in examples]
    scores = corpus_scores(hyps, refs)
    overlaps = [stem_overlap(e) for e in examples]
    return {
        **{f"stems_as_translation_{k}": v for k, v in scores.items() if k != "n"},
        "mean_ref_content_words_in_stems": sum(overlaps) / max(len(overlaps), 1),
        "n": len(examples),
    }


def gloss_profile(examples: list[Example], top: int = 15) -> dict:
    counts: Counter = Counter()
    gram_vocab: Counter = Counter()
    for e in examples:
        counts.update(component_counts(e.igt_glosses))
        for g in e.igt_glosses:
            for comp in re.split(r"[-=~.:]", g.translate(str.maketrans("", "", "[](){}<>"))):
                if comp and comp.upper() == comp and any(c.isalpha() for c in comp):
                    gram_vocab[comp] += 1
    total = sum(counts.values()) or 1
    return {
        "component_share": {k: round(v / total, 4) for k, v in counts.items()},
        "top_grammatical_labels": gram_vocab.most_common(top),
    }
