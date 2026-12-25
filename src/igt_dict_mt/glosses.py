"""Leipzig-style gloss parsing: separating lexical stems from grammatical tags.

A gloss word such as ``3SG.POSS-on`` or ``PROG-throw`` is split into morphemes
at ``-``, ``=`` and ``~``; each morpheme is split into components at ``.`` and
``:``. A component is *grammatical* if it looks like a category label
(``3SG``, ``PROG``, ``ERGk``, ``1p``) and *lexical* otherwise (``throw``,
``be``, ``Kofi``).

This classification is a heuristic. ``audit`` reports how often each class
occurs per language so it can be checked against the data.
"""

from __future__ import annotations

import re

from .text import is_punct_token

STEM_TOKEN = "STEM"

_MORPHEME_SPLIT_RE = re.compile(r"([-=~])")
_COMPONENT_SPLIT_RE = re.compile(r"([.:])")
_BRACKETS = str.maketrans("", "", "[](){}<>")
# Upper-case label with an optional single lower-case index letter: PROG, 3SG, ERGk, A.
_GRAM_LABEL_RE = re.compile(r"^[0-9]*[A-Z][A-Z0-9]*[a-z]?$")
# Person codes with optional gender, number, clusivity and role: 1, 3sg, 1p, 2du,
# Hausa 3ms/3fs/2sm, Warlpiri 1sS/3dS/2sERG/3dlSUBJ.
_PERSON_RE = re.compile(
    r"^[123](?:m|f|s|sg|p|pl|d|du|dl|pa|i|in|incl|e|ex|excl|S|A|O|P|SUBJ|OBJ|ERG|NOM|ABS|DAT|REL)*$",
    re.IGNORECASE,
)
# Japhug direction markers (agent -> patient person): 3→3, 2→1, 3'→3.
_DIRECTION_RE = re.compile(r"^[123]'?→[123]?'?$")
# Labels some sources write in lower case. Only forms that are not English words;
# ambiguous ones (all, top, past, pass, cause, pot, fact, dual) stay lexical.
_LOWERCASE_LABELS = frozenset("""
    abs acc aux caus compl cop dat dem du erg fut gen indef inf ipfv loc neg nmlz nom nonpast
    npast npst obj pauc perf pfv pl poss pres prog pst refl sg
""".split())
_PLACEHOLDERS = {"", "-", "_", "?", "∅", "0", "Ø"}

# Category labels some sources write in title or camel case (Warlpiri ``dog-Erg-1sgObj``,
# ``bite-PresImpf``; Hausa ``Gr1``; Akan ``Neg``). Leipzig standard abbreviations plus
# the labels found in the four study languages. Matched case-insensitively, and only
# for components that contain a capital letter or a digit, so plain English words
# (``all``, ``past``, ``top``) and names (``Kofi``, ``Abdu``) stay lexical.
_GRAM_ABBREVIATIONS = frozenset("""
    ABL ABS ACC ADJ ADV AGR ALL ANTIP APPL ART ASSOC AUX BEN CAUS CAUSE CFACT CLF COM COMP COMPL
    COND COP CVB DAT DECL DEF DEM DET DIST DISTR DU DUAL DUR ERG EXCL FACT FOC FUT GEN GR IMP
    IMPERATIVE IMPF INCH INCHO INCL IND INDF INF INFIN INS INTR IPFV IRR LOC MAL NEG NFACT NMLZ
    NOM NOMIC NONPAST NONPST NPAST NPST OBJ OBL OBV PASS PAST PAUC PERF PERL PFV PL POSS POSTP
    POT PREC PRED PREP PRES PRF PRIOR PROG PROH PROX PRS PST PTCP PURP QUOT RECP REFL REFLEX REL
    RES SBJ SBJV SEQ SG SUBJ TOP TR VOC
""".split())
_CASE_PIECES_RE = re.compile(r"[0-9]+|[A-Z][a-z]*|[a-z]+")


def _is_cased_label(c: str) -> bool:
    """'Erg', 'PresImpf', '1sgObj', '3Dat', 'FactC', 'Gr1' -> True; 'Kofi', 'AUTOgoII' -> False."""
    if not re.fullmatch(r"[A-Za-z0-9]+", c) or not re.search(r"[A-Z0-9]", c):
        return False
    if c.upper() in _GRAM_ABBREVIATIONS:
        return True
    known = 0
    for piece in _CASE_PIECES_RE.findall(c):
        if piece.upper() in _GRAM_ABBREVIATIONS or piece.isdigit() or _PERSON_RE.match(piece):
            known += 1
        elif not (len(piece) == 1 and piece.isupper()):
            return False
    return known > 0


def _is_gram_atom(c: str) -> bool:
    return bool(
        _GRAM_LABEL_RE.match(c) or _PERSON_RE.match(c) or _DIRECTION_RE.match(c) or c.isdigit()
        or c in _LOWERCASE_LABELS or _is_cased_label(c)
    )


def classify_component(component: str) -> str:
    """Return 'gram', 'lex' or 'empty' for one gloss component.

    Trailing ``,;?``, edge slashes and Japhug ``^`` / ``^+N`` marks are ignored when
    classifying. A slash-joined component (``S/O``, ``3SG/ANIM``) is grammatical only
    if every part is; mixed ones (``DAT/woman``) stay lexical.
    """
    c = component.translate(_BRACKETS).strip()
    if c in _PLACEHOLDERS or is_punct_token(c):
        return "empty"
    core = re.sub(r"\^(?:\+\d+)?$", "", c.strip(",;?").strip("/"))
    if not core:
        return "lex"
    parts = core.split("/")
    if all(p and _is_gram_atom(p) for p in parts):
        return "gram"
    return "lex"


def _rebuild(word: str, keep: str, stem_token: str | None) -> str:
    """Rebuild a gloss word keeping only components of class ``keep``.

    ``keep='lex'``  -> lexical components only (grammatical ones dropped).
    ``keep='gram'`` -> grammatical components; each run of lexical components
    inside a morpheme becomes ``stem_token``.
    """
    pieces = _MORPHEME_SPLIT_RE.split(word.translate(_BRACKETS))
    morphemes, morph_seps = pieces[0::2], [""] + pieces[1::2]
    out: list[tuple[str, str]] = []  # (separator before it, morpheme text)
    for msep, piece in zip(morph_seps, morphemes):
        parts = _COMPONENT_SPLIT_RE.split(piece)
        kept: list[tuple[str, str]] = []
        for csep, comp in zip([""] + parts[1::2], parts[0::2]):
            cls = classify_component(comp)
            if cls == "empty":
                continue
            if keep == "lex" and cls == "lex":
                kept.append((csep, comp))
            elif keep == "gram":
                if cls == "gram":
                    kept.append((csep, comp))
                elif not kept or kept[-1][1] != stem_token:
                    kept.append((csep, stem_token))  # type: ignore[arg-type]
        if kept:
            text = "".join((s if i else "") + c for i, (s, c) in enumerate(kept))
            out.append((msep, text))
    if keep == "lex":
        return " ".join(text for _, text in out)
    return "".join((s if i else "") + t for i, (s, t) in enumerate(out))


def lexical_gloss(word: str) -> str:
    """'PROG-throw' -> 'throw'; '3SG.POSS-on' -> 'on'; 'DEF' -> ''."""
    return _rebuild(word, "lex", None)


def grammar_gloss(word: str, stem_token: str = STEM_TOKEN) -> str:
    """'PROG-throw' -> 'PROG-STEM'; 'look.HAB' -> 'STEM.HAB'; 'child' -> 'STEM'."""
    return _rebuild(word, "gram", stem_token)


def placeholder_gloss(word: str, token: str = STEM_TOKEN) -> str:
    """The shape of :func:`grammar_gloss` with no content: every label is replaced too.

    'PROG-throw' -> 'STEM-STEM'; '3SG.POSS-on' -> 'STEM.STEM-STEM'; 'DEF' -> 'STEM'.
    Separators and the number of components match ``grammar_gloss`` exactly, so a
    model reading it sees the c5 layout without any grammatical information.
    """
    return _CONTENT_RE.sub(token, grammar_gloss(word, token))


_CONTENT_RE = re.compile(r"[^-=~.:]+")


def stems(gloss_words: list[str]) -> list[str]:
    """Lexical content of a gloss line as plain words: 'go.out-III' -> ['go', 'out']."""
    out: list[str] = []
    for word in gloss_words:
        lex = lexical_gloss(word)
        out.extend(t for t in re.split(r"[.\s_]+", lex) if t)
    return out


# Spelling variants of one Leipzig category -> the Leipzig abbreviation. Only true variants:
# PERF (perfect or perfective, depending on the source) and similar ambiguous labels are left alone.
LEIPZIG_SYNONYMS = {
    "PAST": "PST", "PRES": "PRS", "NPAST": "NPST", "NONPAST": "NPST", "NONPST": "NPST",
    "INFIN": "INF", "IMPF": "IPFV", "DUAL": "DU", "REFLEX": "REFL", "INCHO": "INCH",
}
_NUMBER_AFTER_PERSON = {"S": "SG", "SG": "SG", "D": "DU", "DU": "DU", "DL": "DU", "P": "PL", "PL": "PL"}
_LABEL_CORE_RE = re.compile(r"^([\[\](){}<>]*)(.*?)([,;?\[\](){}<>]*)$")
# Camel-case pieces that keep upper-case runs whole: '2sERG' -> 2, s, ERG; 'PresImpf' -> Pres, Impf.
_LABEL_PIECES_RE = re.compile(r"[0-9]+|[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+")


def standard_label(component: str) -> str:
    """One spelling per grammatical category, so labels agree across sources and languages.

    Upper case, camel case split at its pieces, person + number joined, Leipzig abbreviations
    for spelling variants: 'Erg' -> 'ERG', 'Npast' -> 'NPST', 'PresImpf' -> 'PRS.IPFV',
    '1sgObj' -> '1SG.OBJ', '1plIncl' -> '1PL.INCL', 'poss' -> 'POSS'. A component that is not
    grammatical (:func:`classify_component`), or that holds anything but letters and digits
    (direction markers ``3→3``, Japhug ``^`` marks), is returned unchanged. Labels already in
    upper case with an index letter (``ERGk``) keep it.
    """
    if classify_component(component) != "gram":
        return component
    lead, core, trail = _LABEL_CORE_RE.match(component).groups()
    if not re.fullmatch(r"[A-Za-z0-9]+", core):
        return component
    if _GRAM_LABEL_RE.match(core):
        pieces = [core]
    elif core.upper() in _GRAM_ABBREVIATIONS or core.upper() in LEIPZIG_SYNONYMS or core in _LOWERCASE_LABELS:
        pieces = [core.upper()]                             # Erg, NPast, Infin, poss
    else:
        pieces = [p.upper() for p in _LABEL_PIECES_RE.findall(core)]
    merged: list[str] = []
    for p in pieces:
        if merged and merged[-1].isdigit() and p in _NUMBER_AFTER_PERSON:
            merged[-1] += _NUMBER_AFTER_PERSON[p]           # 1 + SG -> 1SG
        elif merged and p.isdigit() and not merged[-1].isdigit() and len(pieces) == 2:
            merged[-1] += p                                 # GR + 1 -> GR1
        else:
            merged.append(p)
    out = ".".join(LEIPZIG_SYNONYMS.get(p, p) for p in merged)
    return lead + out + trail


_SEGMENT_EDGE = "[](){}<>.,;:!?\"'“”‘’«»"


def minority_stem_gloss(segmented_word: str, gloss_word: str, letters: str = "") -> str | None:
    """A gloss word with its stems in the language itself and standard labels.

    The word's segmentation and gloss must have the same number of morphemes (split at
    ``-``, ``=``, ``~``); each morpheme's lexical components are replaced by the segment
    (once per morpheme) and its grammatical components keep their labels in
    :func:`standard_label` spelling:
    ``cʰɤ-fkaβ-ndʑi`` + ``IFR-cover-DU`` -> ``IFR-fkaβ-DU``; ``wiri-ngki`` + ``big-Erg`` -> ``wiri-ERG``;
    ``ʁzi`` + ``be.necessary:FACT`` -> ``ʁzi:FACT``. A word glossed by labels only stays labels
    (``nɯ`` + ``DEM`` -> ``DEM``). Returns ``None`` when the morphemes do not line up.

    ``letters`` are characters the language writes as letters (Kamano ``'``, Western Apache
    ``’``): they are kept at word edges instead of being stripped as punctuation.
    """
    edge = "".join(ch for ch in _SEGMENT_EDGE if ch not in letters) if letters else _SEGMENT_EDGE
    seg = _MORPHEME_SPLIT_RE.split(segmented_word.translate(_BRACKETS).strip(edge))
    gls = _MORPHEME_SPLIT_RE.split(gloss_word.translate(_BRACKETS))
    seg_m, gls_m = seg[0::2], gls[0::2]
    if len(seg_m) != len(gls_m):
        return None
    out = []
    for i, (s, g) in enumerate(zip(seg_m, gls_m)):
        parts = _COMPONENT_SPLIT_RE.split(g)
        kept: list[tuple[str, str]] = []
        placed = False
        for csep, comp in zip([""] + parts[1::2], parts[0::2]):
            cls = classify_component(comp)
            if cls == "gram":
                kept.append((csep, standard_label(comp)))
            elif cls == "lex" and not placed:
                kept.append((csep, s))
                placed = True
        if not kept:                      # placeholder gloss (∅, -, ?): keep the segment itself
            kept = [("", s)]
        text = "".join((c if j else "") + t for j, (c, t) in enumerate(kept))
        out.append((gls[2 * i - 1] if i else "") + text)
    return "".join(out)


def component_counts(gloss_words: list[str]) -> dict[str, int]:
    counts = {"gram": 0, "lex": 0, "empty": 0}
    for word in gloss_words:
        for piece in _MORPHEME_SPLIT_RE.split(word.translate(_BRACKETS))[::2]:
            for comp in _COMPONENT_SPLIT_RE.split(piece)[::2]:
                counts[classify_component(comp)] += 1
    return counts
