"""Machine ("silver") glosses: PolyGloss's ``GLOSS(segment)`` format, human seeds, mixing, accuracy.

A silver row keeps its sentence, translation and reference;
only ``segmented``, ``glosses`` and the aligned ``igt_glosses`` come from a glosser. The words the
model reads (``igt_words``) are always the sentence's own words, since a deployed system has the
sentence and only the analysis is predicted. A row whose predicted analysis cannot be paired one
to one with those words gets the placeholder gloss ``?`` per word (counted, never dropped), so
every condition keeps the same sentences and references.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import replace
from typing import Iterable, Sequence

from .data.examples import Example
from .glosses import _COMPONENT_SPLIT_RE, _MORPHEME_SPLIT_RE, classify_component, standard_label
from .text import is_punct_token, strip_boundaries

BOUNDARY = re.compile(r"-|=")
PLACEHOLDER = "?"
GLOSS_SOURCES = ("gold", "human", "polygloss", "byt5", "gemma", "k1", "k2", "k3")  # k*: combined glossers


# --------------------------------------------------------------------------- format

def split_interleaved(s: str) -> tuple[str, str]:
    """``GLOSS(seg)-GLOSS(seg)`` words -> (segmentation, glosses), as PolyGloss's ``split_interleaved_segments``.

    >>> split_interleaved("3PL(Ana) eat(maka')-COMPL(mo'za)")
    ("Ana maka'-mo'za", '3PL eat-COMPL')
    """
    seg_words, gloss_words = [], []
    for word in s.split():
        parts, dividers = BOUNDARY.split(word), BOUNDARY.findall(word) + [""]
        segs, glosses = [], []
        for p in parts:
            m = re.match(r"(.*)\((.*)\)", p)
            glosses.append(m.group(1) if m else p)
            segs.append(m.group(2) if m else "")
        seg_words.append("".join(a + d for a, d in zip(segs, dividers)))
        gloss_words.append("".join(a + d for a, d in zip(glosses, dividers)))
    return " ".join(seg_words), " ".join(gloss_words)


def join_interleaved(segmented: str, glosses: str) -> str | None:
    """The inverse of :func:`split_interleaved`, for training a glosser on gold rows.

    Punctuation tokens of the segmentation are dropped (as in alignment); returns ``None`` when
    words or morphemes do not line up.
    """
    seg = [w for w in segmented.split() if not is_punct_token(w)]
    gls = [g for g in glosses.split() if not is_punct_token(g)]
    if len(seg) != len(gls) or not seg:
        return None
    out = []
    for s, g in zip(seg, gls):
        sp, gp = BOUNDARY.split(s), BOUNDARY.split(g)
        if len(sp) != len(gp):
            return None
        dividers = BOUNDARY.findall(s) + [""]
        out.append("".join(f"{gg}({ss}){d}" for gg, ss, d in zip(gp, sp, dividers)))
    return " ".join(out)


# --------------------------------------------------------------------------- prompts and jobs

# PolyGloss's training template (src/dataset/polygloss.interleaved.t2sg.prompt at 5eef132). Rows
# without a translation fill "Translation in English: None", as its prepare_dataset.py does.
POLYGLOSS_PROMPT = ("Predict the glosses and morphological segmentation (in parentheses) for the following text in {lang}.\n"
                    "\n"
                    "Text in {lang}: {transcription}\n"
                    "Translation in {metalang}: {translation}\n"
                    "\n"
                    "Output: ")
NO_TRANSLATION = "None"
GLOTTOLOG_NAMES = {"japhug": "Japhug", "warlpiri": "Warlpiri", "beami": "Beami", "kamano": "Kamano",
                   "achi": "Achi", "western_apache": "Western Apache"}


def polygloss_prompt(language: str, transcription: str, translation: str | None) -> str:
    name = GLOTTOLOG_NAMES[language]
    return POLYGLOSS_PROMPT.format(lang=name, transcription=" ".join(transcription.split()), metalang="English",
                                   translation=" ".join(translation.split()) if translation else NO_TRANSLATION)


def seed_target(e: Example) -> str | None:
    """The ``GLOSS(segment)`` training target of a gold row, word by word.

    A word whose segmentation and gloss have the same number of morphemes is interleaved morpheme by
    morpheme; any other word becomes one morpheme, its gloss joined with ``.`` (``big.ERG(wiringki)``),
    so every aligned row gives a target. ``None`` only for rows whose words and glosses do not align.
    """
    if not e.aligned:
        return None
    seg = [w for w in (e.segmented or "").split() if not is_punct_token(w)]
    if len(seg) != len(e.igt_glosses):
        seg = list(e.igt_words)
    out = []
    for s, g in zip(seg, e.igt_glosses):
        t = join_interleaved(s, g)
        if t is None:
            t = f"{BOUNDARY.sub('.', g)}({strip_boundaries(s)})"
        out.append(t)
    return " ".join(out)


def glossing_jobs(splits: dict[str, Sequence[Example]], seed: Iterable[str],
                  eval_kinds: Sequence[str] = ("with", "without"), gloss_train: bool = True) -> list[dict]:
    """What a glosser that saw ``seed`` must gloss: the other training rows (with their translation, as a
    project glosses its translated sentences) and validation/test rows with and/or without it."""
    seed = set(seed)
    jobs = []
    if gloss_train:
        jobs += [{"uid": e.uid, "split": "train", "with_translation": True, "surface": e.surface,
                  "translation": e.translation} for e in splits["train"] if e.uid not in seed]
    for split in ("validation", "test"):
        for kind in eval_kinds:
            jobs += [{"uid": e.uid, "split": split, "with_translation": kind == "with", "surface": e.surface,
                      "translation": e.translation} for e in splits[split]]
    return jobs


def spells(surface: str, segmentation: str) -> bool:
    """The segmentation writes the sentence's letters (boundaries, spacing, punctuation and case ignored)."""
    def letters(s: str) -> str:
        return "".join(ch for ch in s.lower() if ch.isalnum())
    return letters(surface) == letters(segmentation)


# --------------------------------------------------------------------------- seeds and mixing

def human_seeds(train: Sequence[Example], sizes: Sequence[int], seed: int = 12345) -> dict[int, list[str]]:
    """Nested human-glossed seeds (each size contains the smaller ones), chosen from aligned training rows.

    One shuffle of the training uids; seed ``n`` is its first ``n`` aligned rows. Sizes larger than
    the number of aligned rows are refused.
    """
    pool = sorted(e.uid for e in train if e.aligned)
    rng = random.Random(seed)
    rng.shuffle(pool)
    out = {}
    for n in sorted(sizes):
        if n > len(pool):
            raise ValueError(f"seed of {n} asked for, but only {len(pool)} aligned training rows")
        out[n] = pool[:n]
    return out


def silver_example(base: Example, segmentation: str, glosses: str, gloss_source: str) -> tuple[Example, bool]:
    """``base`` with a predicted analysis; the second value is False when it fell back to ``?`` glosses."""
    if gloss_source not in GLOSS_SOURCES:
        raise ValueError(f"unknown gloss source {gloss_source!r}")
    words = [w for w in base.surface.split() if not is_punct_token(w)]
    seg_all, gls_all = segmentation.split(), glosses.split()
    if len(seg_all) == len(gls_all):
        # pair first and drop punctuation by its segment, so the placeholder gloss "?" (an unknown word, e.g. from
        # Gemma's lookup fallback) stays with its word instead of being taken for punctuation
        pairs = [(w, g) for w, g in zip(seg_all, gls_all) if not is_punct_token(w)]
        seg, gls = [w for w, _ in pairs], [g for _, g in pairs]
    else:
        seg = [w for w in seg_all if not is_punct_token(w)]
        gls = [g for g in gls_all if g == PLACEHOLDER or not is_punct_token(g)]
    ok = bool(words) and len(seg) == len(words) and len(gls) == len(words)
    if not ok:
        seg, gls = list(words), [PLACEHOLDER] * len(words)
    ex = replace(
        base,
        segmented=" ".join(seg),
        glosses=" ".join(gls),
        igt_words=[strip_boundaries(w) for w in words],
        igt_glosses=gls,
        aligned=bool(words),
        gloss_source=gloss_source,
    )
    return ex, ok


def mix(gold: Sequence[Example], silver: dict[str, Example], human: Iterable[str]) -> list[Example]:
    """Training rows: gold analysis for the human seed (``gloss_source='human'``), silver for the rest."""
    keep = set(human)
    out = []
    for e in gold:
        if e.uid in keep:
            out.append(replace(e, gloss_source="human"))
        elif e.uid in silver:
            out.append(silver[e.uid])
        else:
            raise KeyError(f"no silver analysis for {e.uid}")
    return out


# --------------------------------------------------------------------------- accuracy

def _norm_component(c: str) -> str:
    return standard_label(c) if classify_component(c) == "gram" else c.lower()


def _morphemes(gloss_word: str) -> list[str]:
    """Normalised morpheme glosses of one gloss word (labels in standard spelling, stems lower-case)."""
    out = []
    for m in _MORPHEME_SPLIT_RE.split(gloss_word)[0::2]:
        parts = _COMPONENT_SPLIT_RE.split(m)
        out.append("".join(p if i % 2 else _norm_component(p) for i, p in enumerate(parts)))
    return out


def _stems(gloss_word: str) -> list[str]:
    out = []
    for m in _MORPHEME_SPLIT_RE.split(gloss_word)[0::2]:
        for c in _COMPONENT_SPLIT_RE.split(m)[0::2]:
            if classify_component(c) == "lex":
                out.append(c.lower())
    return out


def _stem_match(a: str, b: str) -> bool:
    """Equal, or the same first four letters (the rule used for dictionary stems)."""
    return a == b or (len(a) >= 4 and len(b) >= 4 and a[:4] == b[:4])


def _boundaries(word: str) -> set[int]:
    """Character offsets of morpheme boundaries in a segmented word."""
    pos, out = 0, set()
    for piece in _MORPHEME_SPLIT_RE.split(word):
        if piece in ("-", "=", "~"):
            out.add(pos)
        else:
            pos += len(piece)
    return out


def gloss_accuracy(pred: Sequence[Example], gold: Sequence[Example]) -> dict:
    """Word, morpheme and stem accuracy of predicted glosses, and segmentation F1, against gold.

    Rows are paired by uid. Denominators are gold units: a gold word whose row does not line up
    word for word with the prediction counts as wrong, and so do its morphemes and stems. Two rules to know when
    comparing with other work: morphemes are compared by position, so a word predicted with another number of
    morphemes gets no morpheme credit; and a stem counts as right if its first four letters are (``_stem_match``, the
    rule used for dictionary stems), so inflected forms match, but so do pairs such as ``star`` and ``start``.
    """
    by_uid = {e.uid: e for e in pred}
    c = Counter()
    for g in gold:
        if not g.aligned:
            continue
        p = by_uid.get(g.uid)
        gw = g.igt_glosses
        gseg = [w for w in (g.segmented or "").split() if not is_punct_token(w)]
        c["rows"] += 1
        c["words"] += len(gw)
        g_morph = [_morphemes(x) for x in gw]
        g_stem = [_stems(x) for x in gw]
        c["morphemes"] += sum(map(len, g_morph))
        c["stems"] += sum(map(len, g_stem))
        if p is None or not p.aligned or len(p.igt_glosses) != len(gw) or all(x == PLACEHOLDER for x in p.igt_glosses):
            c["rows_unaligned"] += 1
            continue
        for x, y, gm, gs in zip(p.igt_glosses, gw, g_morph, g_stem):
            pm = _morphemes(x)
            c["words_right"] += pm == gm
            if len(pm) == len(gm):
                c["morphemes_right"] += sum(a == b for a, b in zip(pm, gm))
            ps = _stems(x)
            c["stems_right"] += sum(any(_stem_match(s, t) for t in ps) for s in gs)
        pseg = [w for w in (p.segmented or "").split() if not is_punct_token(w)]
        if len(gseg) == len(gw) and len(pseg) == len(gseg):
            for a, b in zip(pseg, gseg):
                pa, gb = _boundaries(a), _boundaries(b)
                c["seg_true_pos"] += len(pa & gb)
                c["seg_pred"] += len(pa)
                c["seg_gold"] += len(gb)

    def ratio(a: str, b: str) -> float | None:
        return round(c[a] / c[b], 4) if c[b] else None

    prec, rec = ratio("seg_true_pos", "seg_pred"), ratio("seg_true_pos", "seg_gold")
    f1 = round(2 * prec * rec / (prec + rec), 4) if prec and rec else (0.0 if prec == 0 or rec == 0 else None)
    return {
        "rows": c["rows"], "rows_unaligned": c["rows_unaligned"],
        "word_accuracy": ratio("words_right", "words"),
        "morpheme_accuracy": ratio("morphemes_right", "morphemes"),
        "stem_accuracy": ratio("stems_right", "stems"),
        "segmentation_precision": prec, "segmentation_recall": rec, "segmentation_f1": f1,
        "counts": dict(c),
    }
