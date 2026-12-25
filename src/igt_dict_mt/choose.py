"""Choose one
candidate per word, in context, before NLLB.

The candidates are those of ``c12``/``r12`` (:mod:`igt_dict_mt.candidates`: training glosses and the published dictionary,
ranked by agreement between sources), up to :data:`MAX_CHOICES` per word. Two choosers pick one of them:

* :class:`ContextCounts` (no parameters): for each candidate, how strongly the other words of the sentence go with it in
  the training data. Into English: the share of training sentences containing a neighbouring source word whose English
  translation contains the candidate stem, summed over the neighbours. From English: the share of training sentences
  whose translation contains a neighbouring English content word and whose source sentence contains the candidate
  target word. The highest sum wins; ties, and words whose candidates score nothing, keep the ranking's first.
* a language model (``scripts/choose_gemma.py``), which reads :func:`choice_items` and answers with a number.

Training sentences would use candidates and counts from the other folds, as every dictionary input does
(:func:`igt_dict_mt.candidates.candidate_sources`); validation and test use the whole training split.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .candidates import (
    EN_STOP, INPUT_ORDER_FROM_ENGLISH, INPUT_ORDER_TO_ENGLISH, english_tokens, from_english_lists, ranked_stems,
    to_english_lists,
)
from .data.examples import Example
from .lexicon import normalize

MAX_CHOICES = 5


def _stem_parts(stem: str) -> list[str]:
    return [p for p in re.split(r"[.\s_\-=]+", stem.lower()) if len(p) >= 3 and p.isalpha()]


def _english_set(text: str) -> set[str]:
    return set(english_tokens(text))


def _source_set(ex: Example) -> set[str]:
    return {normalize(w, True) for w in (ex.igt_words or ex.surface.split()) if normalize(w, True)}


@dataclass
class ContextCounts:
    """Sentence-level co-occurrence counts from training examples, for the counting chooser."""

    direction: str
    n: Counter = field(default_factory=Counter)                       # context word -> sentences containing it
    pair: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))  # context word -> item -> count

    @classmethod
    def from_examples(cls, examples: list[Example], direction: str) -> "ContextCounts":
        c = cls(direction)
        for ex in examples:
            src, eng = _source_set(ex), _english_set(ex.translation)
            ctx, items = (src, eng) if direction == "to_english" else ({e for e in eng if e not in EN_STOP}, src)
            for w in ctx:
                c.n[w] += 1
                c.pair[w].update(items)
        return c

    def score(self, candidate: str, context: list[str]) -> float:
        keys = _stem_parts(candidate) if self.direction == "to_english" else [normalize(candidate, True)]
        if not keys:
            return 0.0
        total = 0.0
        for w in context:
            if self.n[w]:
                total += max(self.pair[w][k] for k in keys) / self.n[w]
        return total

    def choose(self, candidates: list[str], context: list[str]) -> int:
        """Index of the chosen candidate (0 = the ranking's first)."""
        scores = [self.score(c, context) for c in candidates]
        best = max(range(len(candidates)), key=lambda i: (scores[i], -i))
        return best if scores[best] > 0 else 0


def choice_items(ex: Example, src: dict, direction: str, k: int = MAX_CHOICES) -> list[dict]:
    """The words of one example that have candidates: index, word, ranked candidates and context words.

    Into English: words of ``igt_words``; context = the sentence's other source words. From English: words of
    ``translation.split()`` (as ``r12`` attaches them); context = the sentence's other English content words."""
    out = []
    if direction == "to_english":
        words = ex.igt_words
        keys = [normalize(w, True) for w in words]
        for i, w in enumerate(words):
            c = ranked_stems(to_english_lists(src["to_english"], w), INPUT_ORDER_TO_ENGLISH, k)
            if c:
                out.append({"index": i, "word": w, "candidates": c,
                            "context": [x for j, x in enumerate(keys) if j != i and x]})
    else:
        words = ex.translation.split()
        toks = [english_tokens(w) for w in words]
        for i, w in enumerate(words):
            c = ranked_stems(from_english_lists(src["from_english"], w), INPUT_ORDER_FROM_ENGLISH, k)
            if c:
                ctx = [t for j, ts in enumerate(toks) if j != i for t in ts if t not in EN_STOP]
                out.append({"index": i, "word": w, "candidates": c, "context": ctx})
    return out


def read_choice_files(paths) -> dict[tuple[str, str], dict[int, int]]:
    """{(split, uid): {word index: 1-based candidate or 0}} from scripts/choose_gemma.py output (rows without a split
    are validation rows, as scripts/choose_gemma.py writes them). Each file must hold one model and one direction."""
    import json
    from pathlib import Path

    out, models = {}, set()
    for p in paths:
        for line in Path(p).open(encoding="utf-8"):
            r = json.loads(line)
            models.add((r["model"], r["direction"]))
            key = (r.get("split", "validation"), r["uid"])
            if key in out:
                raise ValueError(f"{p}: two choice rows for {key}")
            out[key] = {int(k): v for k, v in r["choices"].items()}
    if len(models) != 1:
        raise ValueError(f"choice files mix models or directions: {sorted(models)}")
    return out


def attach_choices(splits: dict[str, list[Example]], published, choice_paths, direction: str = "to_english",
                   folds: int = 10) -> dict:
    """``c14_chosen``: set ``dict_glosses`` to the chosen candidate of every word that has candidates ('' for words
    without, or answered 0). Candidates are recomputed exactly as the choices were made (training sentences from the
    other folds); a sentence with candidates but no choice row, or with choices for other words, is an error."""
    from .candidates import candidate_sources

    if direction != "to_english":
        raise ValueError("c14_chosen is into English only")
    picks = read_choice_files(choice_paths)
    sources_for = candidate_sources(splits["train"], published, None, folds)
    stats = {"files": [str(p) for p in choice_paths], "folds": folds, "splits": {}}
    for name, examples in splits.items():
        n_words = n_chosen = n_none = n_not_first = 0
        for ex in examples:
            items = choice_items(ex, sources_for(name, ex), direction)
            vals = [""] * len(ex.igt_words)
            if items:
                p = picks.get((name, ex.uid))
                if p is None or set(p) != {it["index"] for it in items}:
                    raise ValueError(f"{name} {ex.uid}: choices do not match the candidate lists")
                for it in items:
                    k = p[it["index"]]
                    if not 0 <= k <= len(it["candidates"]):
                        raise ValueError(f"{name} {ex.uid}: choice {k} out of range")
                    vals[it["index"]] = it["candidates"][k - 1] if k else ""
                    n_chosen += bool(k)
                    n_none += not k
                    n_not_first += k > 1
            ex.dict_glosses = vals
            n_words += len(vals)
        stats["splits"][name] = {"words": n_words, "chosen": n_chosen, "answered_none": n_none,
                                 "not_the_first_candidate": n_not_first}
    return stats
