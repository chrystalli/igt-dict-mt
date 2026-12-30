"""Text normalisation shared by split building, input construction and audits.

Two kinds of functions live here:

* *cleaning* functions change what the model sees or is scored against
  (``clean_surface``, ``clean_translation``). They are applied identically to
  every condition and every split.
* *key* functions (``surface_key``, ``translation_key``, ``gloss_key``) are
  aggressive normalisations used only to detect duplicates and near-duplicates
  across splits. They are never shown to the model.
"""

from __future__ import annotations

import re
import unicodedata

# Leipzig morpheme-boundary symbols: affix, clitic, reduplication.
BOUNDARY_CHARS = "-=~"
_BOUNDARY_RE = re.compile(r"[-=~]")
# Grammaticality / felicity judgement markers at the start of an example.
_JUDGEMENT_RE = re.compile(r"^\s*(\*|#|\?{1,2}|%)")
_HTML_LINK_RE = re.compile(r"<a\b[^>]*>.*?</a>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|doi\.org/\S+")
# Trailing "(150827 taisui)", "(elicited)", "(ex:stu.kWmAku)", "(SU)" style citations.
_TRAILING_CITATION_RE = re.compile(
    r"\s+\((?:[^()]*\d[^()]*|[^()]*[Ee]licit[^()]*|ex:[^()]*|\s*[A-Z]{1,5}\s*)\)\s*$"
)
_QUOTES = "'\"`‘’“”«»"
_WS_RE = re.compile(r"\s+")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def is_punct_token(token: str) -> bool:
    """True for tokens made only of punctuation or symbols (e.g. ".", "?", "...")."""
    return bool(token) and all(
        unicodedata.category(ch)[0] in ("P", "S") for ch in token
    )


def has_judgement_marker(transcription: str) -> bool:
    """True if the example is marked ungrammatical/infelicitous (*, #, ?, ??, %)."""
    return bool(_JUDGEMENT_RE.match(transcription or ""))


def strip_boundaries(text: str) -> str:
    """Remove morpheme-boundary symbols inside words: 're-to' -> 'reto'."""
    return _BOUNDARY_RE.sub("", text)


def clean_surface(transcription: str) -> str:
    """Unsegmented surface form shown to the model in text-only conditions.

    Removes judgement markers, optionality brackets ``*( )`` / ``( )`` and
    morpheme boundaries, keeping all other characters (including tone marks).
    """
    text = nfc(transcription or "")
    text = _JUDGEMENT_RE.sub("", text)
    text = text.replace("*", "").replace("(", "").replace(")", "")
    text = strip_boundaries(text)
    return collapse_ws(text)


def clean_segmented(transcription: str) -> str:
    """Segmented form (boundaries kept) for the segmentation condition."""
    text = nfc(transcription or "")
    text = _JUDGEMENT_RE.sub("", text)
    text = text.replace("*", "").replace("(", "").replace(")", "")
    return collapse_ws(text)


# Strict reference cleaning (languages with ``reference_cleaning: strict`` in configs/languages.yaml; split v2,
# ). Archive citations such as `` *[[conv1_3:44]](http://hdl...)`` and everything after them,
# invisible marks, notes in parentheses or brackets (``(E)``, ``(masc.)``, ``(lit. shake)``, ``[i.e. sings]``:
# a short abbreviation or capitals, or a note starting lit./literally/i.e./cf.), and coindexing (``his_i``,
# ``herself_*i/j``). Other parentheses and brackets keep their words (``[we] wait`` -> ``we wait``, ``our rich
# (people)`` -> ``our rich people``): words a translator supplies.
_ARCHIVE_CITATION_RE = re.compile(r"\s*\*?\s*\[\[[^\]]*\]\].*$", re.DOTALL)
_TRAILING_STAR_RE = re.compile(r"['’]?\s*\*\S*\s*$")  # a citation mark (``' *``, `` *elic``) without its link
_INVISIBLE_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060\ufeff\ufffd]")
_NOTE_RE = re.compile(r"\s*[(\[]\s*(?:(?i:lit|literally|i\.\s?e|cf|or)\b[^()\[\]]*|[A-Z]{1,3}|[a-z]{1,5}\.(?:/[a-z]{1,5}\.)?)\s*[)\]]")
_COINDEX_RE = re.compile(r"_\*?[ijk](?:/[ijk])?\b")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:!?])")


def strict_reference(text: str) -> str:
    """The extra cleaning of ``reference_cleaning: strict`` (applied after :func:`clean_translation`'s own)."""
    text = _INVISIBLE_RE.sub("", text)
    text = _ARCHIVE_CITATION_RE.sub("", text)
    text = _COINDEX_RE.sub("", text)
    text = _TRAILING_STAR_RE.sub("", text)
    text = _NOTE_RE.sub("", text)
    for ch in "[]()":
        text = text.replace(ch, "")
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", collapse_ws(text))
    return text


# Trailing source material (``reference_cleaning: strict_codes``), removed before strict cleaning, which would otherwise
# drop only the parentheses and keep the code. In these grammars the translation ends with a closing quote; what
# follows it is the source's, not the translator's: bracketed notes, ``Lit.``/``Context:`` notes, a starred
# alternative and the source code (Fwe ``…’ [lit. ‘…’] (NF_Elic15)``, Palula ``…’ (A:CHE070925)``). So from the first
# closing quote followed by a bracket or ``*`` to the end, when the end is a source code (brackets in the sources are
# not always balanced: ``(NF_Elic17``, ``(NF_Song17))``), everything goes; then any trailing parenthesised code: one
# token that starts with a letter and holds a digit, possibly a range (``(PHL-Hunter:067-068)``, ``(ZF_Narr13)``).
# Checked on every Palula and Fwe row: no cut starts inside the translation (the quotes it removes sit in notes).
# A word-final apostrophe before a bracket would look the same (``the boys’ (older) house B2`` -> ``the boys``), so compare
# ``translation`` with ``translation_raw`` before using ``strict_codes`` on another language.
# Without a code, a closing quote followed only by bracketed groups (one level of nesting) is cut the same way: notes
# such as Fwe ``…’ (Lit. ‘We woke up well.’)``, Ulwa ``…’ (o < TP o ‘or’)`` or ``…’ [elicited]``. Clarifications
# ``[= the father]`` are the source's too, wherever they stand (strict cleaning would keep their words).
_AFTER_QUOTE_RE = re.compile(r"['’]\s*[\[(*].*?\(?[A-Za-z][^()\s]*\d[^()\s]*\)*\s*$")
_GROUP = r"[\[(](?:[^()\[\]]|[\[(][^()\[\]]*[\])])*[\])]"
_AFTER_QUOTE_NOTE_RE = re.compile(rf"['’]\s*(?:{_GROUP}\s*)+$")
_CLARIFY_RE = re.compile(r"\s*[\[(]\s*=(?:[^()\[\]]|[\[(][^()\[\]]*[\])])*[\])]")
_TRAILING_CODE_RE = re.compile(r"\s*\((?=[^()]*\d)[A-Za-z][^()\s]*(?:\s*[-–,]\s*[^()\s]+)*\)\s*$")


def drop_trailing_codes(text: str) -> str:
    """Remove source material after the closing quote and clarifications, then trailing parenthesised codes."""
    text = _AFTER_QUOTE_RE.sub("", text).rstrip()
    text = _AFTER_QUOTE_NOTE_RE.sub("", text).rstrip()
    text = _CLARIFY_RE.sub("", text)
    previous = None
    while previous != text:
        previous = text
        text = _TRAILING_CODE_RE.sub("", text).rstrip()
    return text


# Per-language cleaning of the source line (``surface_cleaning`` in configs/languages.yaml), applied to the
# transcription and the segmented line before anything else; only the languages that list a rule are affected.
# - bracket_labels: a linguist's constituent brackets and role labels (Palula ``[tíi]SBJ [bhootíi]DO``) -> ``tíi bhootíi``;
# - zero_marks: the empty-slot symbol ``∅`` of an analysed line (Fwe ``o-∅-mbwá``);
# - floating_tones: the floating high tone ``H``, a subscript in the source grammar (Fwe ``ba-hiHk-á̲``). It removes every
#   capital H. In Fwe all 772 stand inside a word and are tones; a language that also writes H as a letter needs
#   another rule.
SURFACE_RULES = ("bracket_labels", "zero_marks", "floating_tones")
_BRACKET_LABEL_RE = re.compile(r"\][A-Z][A-Z0-9.]*|[\[\]]")


def apply_surface_rules(text: str, rules) -> str:
    for rule in rules:
        if rule == "bracket_labels":
            text = _BRACKET_LABEL_RE.sub("", text)
        elif rule == "zero_marks":
            text = text.replace("∅", "")
        elif rule == "floating_tones":
            text = text.replace("H", "")
        else:
            raise ValueError(f"unknown surface cleaning rule {rule!r}; expected one of {SURFACE_RULES}")
    return text


def clean_translation(translation: str, strict: bool = False, codes: bool = False) -> str:
    """Reference translation used as the training target and for scoring.

    Removes HTML tags, URLs, trailing source citations such as
    ``(150827 taisui)`` or ``(elicited)``, and stray wrapping quotes.
    Content words are never altered. ``strict`` adds :func:`strict_reference`;
    ``codes`` first drops trailing parenthesised source codes (:func:`drop_trailing_codes`).
    """
    text = nfc(translation or "")
    text = _HTML_LINK_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = collapse_ws(text)
    if codes:
        text = drop_trailing_codes(text)
    if strict:
        text = strict_reference(text)
    previous = None
    while previous != text:
        previous = text
        text = _TRAILING_CITATION_RE.sub("", text).strip()
        text = text.strip(_QUOTES + " ")
    return collapse_ws(text)


def strip_marks(text: str) -> str:
    """Drop combining diacritics (tone, length) for duplicate detection only."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _drop_punct(text: str) -> str:
    return "".join(
        " " if unicodedata.category(ch)[0] in ("P", "S") else ch for ch in text
    )


def surface_key(transcription: str) -> str:
    """Aggressive key: no boundaries, no diacritics, no punctuation, lowercase."""
    text = clean_surface(transcription).lower()
    return collapse_ws(_drop_punct(strip_marks(text)))


def translation_key(translation: str) -> str:
    text = clean_translation(translation).lower()
    return collapse_ws(_drop_punct(strip_marks(text)))


def gloss_key(glosses: str) -> str:
    return collapse_ws(nfc(glosses or "").lower())
