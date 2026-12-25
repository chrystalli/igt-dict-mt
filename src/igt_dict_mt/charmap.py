"""Reversible letter maps for target languages whose letters NLLB's tokenizer cannot write.

NLLB's tokenizer normalises text with NFKC and turns characters outside its
vocabulary into ``<unk>``, which decoding drops. In Japhug it loses ʑ ʐ ɴ ɢ,
curly quotes and a combining ring below, and writes ʰ as h: 18% of words, so
an English -> Japhug model could never write them.

A :class:`CharMap` swaps each such letter for one the tokenizer keeps before
tokenizing, and swaps it back after decoding. Maps are per language
(``char_map`` in ``configs/languages.yaml``) and are used only when a run sets
``char_map: true``. They apply to target-language text only: training targets,
the dictionary words of ``r7_english_dict`` and decoded outputs. English text
and the references used for scoring are never changed.

Swapping back is exact when no replacement letter occurs in the language's
data (:func:`check_absent`). :func:`roundtrip_report` checks, with the real
tokenizer, that every reference comes back unchanged through
map -> encode -> decode -> swap back, apart from listed ``known_losses``.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from .config import load_languages


@dataclass(frozen=True)
class CharMap:
    forward: dict[str, str]
    known_losses: tuple[str, ...] = ()   # letters left unmapped because no exact swap exists (e.g. … written also as ...)
    _backward: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        for k, v in self.forward.items():
            if len(k) != 1 or len(v) != 1:
                raise ValueError(f"char_map entries must be single characters, got {k!r} -> {v!r}")
        if len(set(self.forward.values())) != len(self.forward):
            raise ValueError("char_map is not one-to-one: two letters share a replacement")
        both = set(self.forward) & set(self.forward.values())
        if both:
            raise ValueError(f"char_map uses {sorted(both)} both as a letter and as a replacement")
        object.__setattr__(self, "_backward", {v: k for k, v in self.forward.items()})

    def apply(self, text: str) -> str:
        """Target-language text as the model reads and writes it."""
        return text.translate(str.maketrans(self.forward))

    def reverse(self, text: str) -> str:
        """Model output back in the language's own spelling."""
        return text.translate(str.maketrans(self._backward))

    def to_dict(self) -> dict:
        return {
            "map": {f"{k} (U+{ord(k):04X})": f"{v} (U+{ord(v):04X})" for k, v in self.forward.items()},
            "known_losses": list(self.known_losses),
        }


def load_char_map(language: str, languages: dict | None = None) -> CharMap | None:
    spec = (languages or load_languages())[language]
    m = spec.get("char_map")
    if not m:
        return None
    return CharMap(dict(m), tuple(spec.get("char_map_known_losses") or ()))


def check_absent(cmap: CharMap, texts: Iterable[str]) -> None:
    """Refuse a map whose replacement letters already occur in the data (swapping back would not be exact)."""
    found = Counter()
    repl = set(cmap.forward.values())
    for t in texts:
        for ch in t:
            if ch in repl:
                found[ch] += 1
    if found:
        raise ValueError(f"char_map replacements already occur in the data: {dict(found)}; choose other letters")


def _nospace(s: str) -> str:
    return "".join(unicodedata.normalize("NFC", s).split())


def lost_letters(refs: Sequence[str], outs: Sequence[str]) -> Counter:
    """Characters of each reference missing from its output (spacing ignored)."""
    lost = Counter()
    for r, o in zip(refs, outs):
        lost.update(Counter(_nospace(r)) - Counter(_nospace(o)))
    return lost


def roundtrip_report(cmap: CharMap | None, refs: Sequence[str], encode_decode: Callable[[str], str]) -> dict:
    """Best possible scores for these references, without and with the map.

    ``encode_decode`` is the tokenizer round trip (tokenize, then decode as the model's
    output is decoded). Raises if the map leaves any letter lost besides ``known_losses``.
    """
    from .metrics import corpus_scores

    plain = [encode_decode(r) for r in refs]
    out = {"n": len(refs)}
    s = corpus_scores(plain, refs)
    lost = lost_letters(refs, plain)
    out["without_map"] = {
        "references_with_every_letter": sum(_nospace(p) == _nospace(r) for p, r in zip(plain, refs)),
        "lost_letters": {k: lost[k] for k in sorted(lost, key=lambda c: -lost[c])},
        "best_chrfpp": round(s["chrfpp"], 2), "best_bleu": round(s["bleu"], 2),
    }
    if cmap is not None:
        mapped = [cmap.reverse(encode_decode(cmap.apply(r))) for r in refs]
        s = corpus_scores(mapped, refs)
        lost = lost_letters(refs, mapped)
        out["with_map"] = {
            "references_with_every_letter": sum(_nospace(m) == _nospace(r) for m, r in zip(mapped, refs)),
            "lost_letters": dict(lost),
            "best_chrfpp": round(s["chrfpp"], 2), "best_bleu": round(s["bleu"], 2),
        }
        unexpected = {k: v for k, v in lost.items() if k not in cmap.known_losses}
        if unexpected:
            raise ValueError(f"char_map still loses letters through the tokenizer: {unexpected}")
    return out


def letters_lost_in_words(words: Iterable[str], encode_decode: Callable[[str], str]) -> dict[str, dict]:
    """For each character the tokenizer loses or changes: how many word tokens contain it, and an example."""
    counts = Counter(words)
    report: dict[str, dict] = {}
    for w, n in counts.items():
        d = encode_decode(w)
        if unicodedata.normalize("NFC", d) == unicodedata.normalize("NFC", w):
            continue
        for ch in sorted(set(w) - set(d)) or ["(other change)"]:
            r = report.setdefault(ch, {"name": unicodedata.name(ch, "") if len(ch) == 1 else "",
                                       "word_tokens": 0, "example": f"{w} -> {d}"})
            r["word_tokens"] += n
    return dict(sorted(report.items(), key=lambda kv: -kv[1]["word_tokens"]))


def tokenizer_roundtrip(tokenizer) -> Callable[[str], str]:
    """Encode as a training target and decode as ``evaluation.generate`` decodes outputs."""
    def encode_decode(text: str) -> str:
        ids = tokenizer(text_target=text, add_special_tokens=False)["input_ids"]
        return tokenizer.decode(ids, skip_special_tokens=True).strip()
    return encode_decode
