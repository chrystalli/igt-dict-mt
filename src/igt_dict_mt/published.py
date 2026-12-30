"""Published bilingual dictionaries (Dictionaria CLDF) as model inputs. The lookup
rules were chosen on validation.

A published dictionary exists before and apart from the corpus, so it needs no folds: every split is looked up in
the same dictionary. Only ``entries.csv`` (headwords, variants, listed forms) and ``senses.csv`` (first sense) are
read; the dictionaries' example sentences are never used.

* **English stem of an entry:** the first sense's first ``;``- or ``,``-separated gloss, without parentheses or a
  leading *to/a/an/the*, spaces joined with ``.`` like gloss stems (``only.one``).
* **Lookup of a source word, in tiers:** the exact word (after :func:`lexicon.normalize` and two encoding
  unifications: apostrophe variants -> ``ʼ``, ``ˤ`` -> ``ˁ``); the same without combining marks; then affixes:
  - Sanzhi: a listed paradigm form (past, present, imperative, plural, oblique, genitive) with the gender slot of
    ``Morphology`` varied over b/w/r/d; otherwise the longest such form or verb stem (headword without ``-ij``) of at
    least 3 letters that begins the word;
  - Kalamang and Palula: up to two clitics or suffixes from the dictionary's own ``=x``/``-x`` entries stripped from
    the end; otherwise the longest headword of at least 3 letters that begins the word;
  - Fwe (a grammar word list in citation forms; Bantu prefixes): keys without tone marks, hyphens or tone notation
    (``ʹ``, ``!``); the exact form (headword, variants, plurals, ``ku`` + verb); otherwise the longest root of at least
    3 letters found anywhere in the word, roots being each form's part after its last hyphen and, for verbs, also that
    part without its final vowel (earliest position, then the larger key, breaks ties). Chosen on validation
   : 48.3% of content words get the linguist's stem, against 39.9% without verb stems and 25-46% when
    the root must start near the beginning;
  - Ulwa (a grammar word list; object clitics before the word, suffixes after it): as Kalamang, but when the word is
    not found whole, one clitic from the dictionary's own ``x=`` entries is first taken off its start. Chosen on
    validation: 57.8% of content words get the linguist's stem, against 47.4% with Kalamang's rules alone
    and 45.3% with Fwe's.
  - Teop (DoReCo splits): Kalamang's rules. On validation every rule set gives 45.0-45.1% of content
    words the linguist's stem (DoReCo glosses; 87-90% found), so the simplest was kept.
  Keys shared by several entries take the first entry in file order.
* **Combined lookup** (``c11``): the training-gloss dictionary's whole-word entries first (including its verdict that
  a word only carries grammatical labels), then the published dictionary, then the training dictionary's stems
  inside the word. Best on validation in both languages (survey §5).
* **Reverse** (English -> target, ``r10``/``r11``): each component of an entry's English stem points to the entry's
  headword (entries whose stem is that single word first, then the first entry in file order); lookup as :class:`lexicon.ReverseLexicon` (regular English suffixes, then the
  longest shared prefix of at least four letters). Combined: the training reverse dictionary's exact matches first,
  then the published one, then the training dictionary's prefix matches.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from .data.examples import Example
from .lexicon import GlossLexicon, ReverseLexicon, leak_free_lexicons, normalize

GENDER = ("b", "w", "r", "d")
MIN_STEM = 3
_UNIFY = str.maketrans({"’": "ʼ", "'": "ʼ", "‘": "ʼ", "`": "ʼ", "ˤ": "ˁ"})
AFFIX_RULES = ("sanzhi", "kalamang", "palula", "fwe", "ulwa", "teop")
SUFFIX_RULES = ("kalamang", "palula", "ulwa", "teop")
_FWE_NOTATION = re.compile(r"[ʹ!\-]")


def unify(s: str) -> str:
    """Encoding-level unification: apostrophe variants -> ʼ, ˤ -> ˁ (GlossLM spells both ways)."""
    return unicodedata.normalize("NFC", s).translate(_UNIFY)


def key(s: str, strip: bool = False) -> str:
    return normalize(unify(s), strip)


def fwe_key(s: str) -> str:
    """Fwe lookup key: no hyphens or tone notation, no combining marks (tones, the underline), lower case."""
    return normalize(_FWE_NOTATION.sub("", unify(s)), True)


def fwe_target_spelling(headword: str) -> str:
    """A Fwe headword as the texts write it, for English -> Fwe: no hyphens or tone notation, low tones unmarked,
    falling tones written as high, rising tones unmarked. (Chosen on validation: looked-up words found in
    the reference 5.0%, against 0.0% for the book's spelling and 2.5% with every mark removed.)"""
    s = _FWE_NOTATION.sub("", unicodedata.normalize("NFD", headword))
    s = s.replace("\u0300", "").replace("\u0302", "\u0301").replace("\u030c", "")
    return unicodedata.normalize("NFC", s)


# Dictionaries whose sense descriptions lose their notes before glosses are split (after published-dictionary
# pilot 2): a comma inside a note such as ``they (3pl subject pronoun, '3pl')`` cut the note in two, and the first
# gloss kept half of it (``they.(3pl.subject.pronoun``). Kalamang and Sanzhi keep the first rule, so their recorded
# inputs are unchanged.
NOTES_FIRST = ("palula", "fwe", "ulwa")
_NOTE_GROUP = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")


def strip_notes(description: str) -> str:
    """Remove bracketed notes, nested ones from the inside out; an unclosed ``(`` or ``[`` drops the rest."""
    s, prev = description or "", None
    while prev != s:
        prev, s = s, _NOTE_GROUP.sub("", s)
    return re.sub(r"[(\[].*$", "", s)


def english_stem(description: str, notes_first: bool = False) -> str:
    """One English stem per sense description, in gloss style (spaces -> '.'): the first gloss. ``notes_first``
    removes bracketed notes from the whole description before it is split into glosses (:data:`NOTES_FIRST`)."""
    if notes_first:
        description = strip_notes(description)
    for part in re.split(r"[;,]", description or ""):
        p = re.sub(r"\([^)]*\)|\[[^\]]*\]", "", part).strip().lower()
        p = re.sub(r"^(to|a|an|the)\s+", "", p).strip(" .!?")
        if p:
            return re.sub(r"\s+", ".", p)
    return ""


class PublishedDictionary:
    """Source word -> English stem from a Dictionaria CLDF dictionary."""

    def __init__(self, entries: list[dict], senses: list[dict], rules: str):
        if rules not in AFFIX_RULES:
            raise ValueError(f"no affix rules for {rules!r}; expected one of {AFFIX_RULES}")
        first: dict[str, str] = {}
        for s in senses:
            first.setdefault(s["Entry_ID"], s["Description"])
        self.rules = rules
        self.stem = {e["ID"]: english_stem(first.get(e["ID"], ""), rules in NOTES_FIRST) for e in entries}
        self.headword = {e["ID"]: e["Headword"].replace("*", "").strip() for e in entries}
        self.order = [e["ID"] for e in entries]
        self.exact: dict[str, str] = {}
        self.bare: dict[str, str] = {}
        self.prefix: dict[str, str] = {}
        self.forms: dict[str, str] = {}
        suffixes = []
        if rules == "fwe":
            self._fwe_init(entries)
        for e in entries if rules != "fwe" else []:
            if not self.stem[e["ID"]]:
                continue
            hw = self.headword[e["ID"]]
            if re.match(r"^[=\-]", hw):
                if rules in SUFFIX_RULES:
                    suffixes.append(key(hw.strip("=-")))
                continue
            for h in [hw] + [v for v in re.split(r"[;,]", e.get("Variant_Form", "") or "") if v.strip()]:
                if " " in h.strip():
                    continue
                self.exact.setdefault(key(h), e["ID"])
                self.bare.setdefault(key(h, True), e["ID"])
            if rules == "sanzhi":
                self._sanzhi_forms(e, hw)
            elif len(key(hw)) >= MIN_STEM:
                self.prefix.setdefault(key(hw), e["ID"])
        self.suffixes = sorted({s for s in suffixes if s}, key=len, reverse=True)
        self.proclitics = sorted({key(self.headword[e["ID"]].rstrip("=")) for e in entries
                                  if rules == "ulwa" and self.stem[e["ID"]] and self.headword[e["ID"]].endswith("=")},
                                 key=len, reverse=True)
        self._prefix_keys = sorted(self.prefix)

    @classmethod
    def from_cldf(cls, directory: str | Path, rules: str) -> "PublishedDictionary":
        d = Path(directory)
        with open(d / "entries.csv", encoding="utf-8", newline="") as fh:
            entries = list(csv.DictReader(fh))
        with open(d / "senses.csv", encoding="utf-8", newline="") as fh:
            senses = list(csv.DictReader(fh))
        return cls(entries, senses, rules)

    def _fwe_init(self, entries: list[dict]) -> None:
        self.fwe_exact: dict[str, str] = {}
        roots: dict[str, str] = {}
        for e in entries:
            eid = e["ID"]
            if not self.stem[eid]:
                continue
            verb = (e.get("Part_Of_Speech") or "").startswith("v")
            forms = [self.headword[eid]] + [f.strip() for col in ("Variant_Form", "Plural_Form")
                                            for f in (e.get(col) or "").split(";") if f.strip()]
            for f in forms:
                k = fwe_key(f)
                self.fwe_exact.setdefault(k, eid)
                if verb:
                    self.fwe_exact.setdefault("ku" + k, eid)
                r = fwe_key(f.split("-")[-1])
                if len(r) >= MIN_STEM:
                    roots.setdefault(r, eid)
                if verb and len(r) > MIN_STEM and r[-1] in "aeiou":
                    roots.setdefault(r[:-1], eid)
        self.fwe_roots = roots

    def _fwe_entry(self, word: str) -> tuple[str, str]:
        k = fwe_key(word)
        if k in self.fwe_exact:
            return self.fwe_exact[k], "exact"
        best = None
        for r, eid in self.fwe_roots.items():
            i = k.find(r)
            if i >= 0 and (best is None or (len(r), -i, r) > best[0]):
                best = ((len(r), -i, r), eid)
        return (best[1], "affix") if best else ("", "")

    def _sanzhi_forms(self, e: dict, hw: str) -> None:
        """Listed paradigm forms and stems, with the gender slot (from ``Morphology``) varied over b/w/r/d."""
        morphology = e.get("Morphology", "") or ""
        listed = [hw] + [f.strip(" !") for col in ("Past_Tense", "Present_Tense", "Imperative_Form", "Plural_Form",
                                                   "Oblique_Form", "Genitive_Form")
                         for f in re.split(r"[;,]", e.get(col, "") or "") if f.strip()]
        for f in listed:
            for v in _gender_variants(f, _gender_slot(f, morphology)):
                k = key(v)
                self.forms.setdefault(k, e["ID"])
                stem = k[:-2] if (k.endswith("ij") and (e.get("Part_Of_Speech") or "").startswith("v")) else k
                if len(stem) >= MIN_STEM:
                    self.prefix.setdefault(stem, e["ID"])

    def entry(self, word: str, clitics: bool = True) -> tuple[str, str]:
        """(entry id, tier) for a source word; tier in exact / marks / affix, or ('', '')."""
        if self.rules == "fwe":
            return self._fwe_entry(word)
        k, b = key(word), key(word, True)
        if k in self.exact:
            return self.exact[k], "exact"
        if b in self.bare:
            return self.bare[b], "marks"
        if clitics and self.proclitics:  # Ulwa: one object clitic off the start, then the usual tiers
            for c in self.proclitics:
                if k.startswith(c) and len(k) - len(c) >= 2:
                    eid, _ = self.entry(k[len(c):], clitics=False)
                    if eid:
                        return eid, "affix"
        if k in self.forms:
            return self.forms[k], "affix"
        cand = [k]
        for _ in range(2):  # Kalamang: up to two clitics or suffixes from the end
            nxt = []
            for c in cand:
                for s in self.suffixes:
                    if c.endswith(s) and len(c) - len(s) >= 2:
                        r = c[: -len(s)]
                        if r in self.exact:
                            return self.exact[r], "affix"
                        nxt.append(r)
            cand = nxt[:50]
        for w in (k, b):
            if len(w) >= MIN_STEM:
                hits = [p for p in self._prefix_keys if w.startswith(p)]
                if hits:
                    return self.prefix[max(hits, key=lambda x: (len(x), x))], "affix"
        return "", ""

    def lookup(self, word: str) -> str:
        """English stem for a source word, or '' if the dictionary has none."""
        eid, _ = self.entry(word)
        return self.stem[eid] if eid else ""

    def reverse(self) -> ReverseLexicon:
        """English word -> headword, for English -> target. Entries whose English stem is that one word come first,
        then entries where it is one component of a longer stem; within each, the first entry in file order.
        (Chosen on validation: looked-up words found in the reference, 12.9% vs 11.5% in Sanzhi and 14.3% vs 10.2%
        in Kalamang for components in file order alone.)"""
        targets: dict[str, str] = {}
        for single_word_pass in (True, False):
            for eid in self.order:
                hw, stem = self.headword[eid], self.stem[eid]
                if not stem or re.match(r"^[=\-]", hw) or " " in hw:
                    continue
                parts = [p for p in re.split(r"[.\s_]+", stem) if p and p.isalpha()]
                if single_word_pass and len(parts) != 1:
                    continue
                out = fwe_target_spelling(hw) if self.rules == "fwe" else hw
                for part in parts:
                    targets.setdefault(part, normalize(unicodedata.normalize("NFC", out)))
        return ReverseLexicon(targets)


def _gender_slot(form: str, morphology: str) -> int | None:
    """Where the gender marker of ``morphology`` (its first b/w/r/d segment) stands in ``form``, or None.

    A listed form need not keep the letter offsets of ``Morphology``: a ``--`` word boundary may be a space
    (``ač--b-arqʼ-ij``: ``ač barqʼij``) or nothing (``ačbarqʼib``), and sounds change where parts meet
    (``cːe-la--b-arqʼ-ij``: ``cːella barqʼa``). So the marker is found by its neighbours: a gender letter counts if the
    letters before it are those of ``Morphology``, or if the next two letters (or all there are) are. Spaces and hyphens
    are ignored. The best match wins: same letters before, then most letters shared after, then nearest to the expected
    place. A form without the preverb is left as listed: ``baltul``, given under ``a-b-alt-ij`` 'forbid', is the form of
    ``b-alt-ij`` 'leave', so its other genders must not lead to 'forbid'.
    """
    segs = unify(morphology).lower().split("-")
    i = next((i for i, s in enumerate(segs) if s in GENDER), None)
    if i is None:
        return None
    before, after = "".join(segs[:i]), "".join(segs[i + 1:])
    f, best = unify(form).lower(), None
    for p, ch in enumerate(f):
        if ch not in GENDER:
            continue
        pre, post = re.sub(r"[\s\-]", "", f[:p]), re.sub(r"[\s\-]", "", f[p + 1:])
        shared = 0
        while shared < min(len(after), len(post)) and post[shared] == after[shared]:
            shared += 1
        same_before = pre == before
        if before and not pre:
            continue  # the preverb is missing
        if not same_before and (not after or shared < min(2, len(after))):
            continue
        score = (same_before, shared, -abs(len(pre) - len(before)))
        if best is None or score > best[0]:
            best = (score, p)
    return best[1] if best else None


def _gender_variants(form: str, slot: int | None) -> list[str]:
    f = form.lower()
    if slot is None or slot >= len(f) or f[slot] not in GENDER:
        return [form]
    return [f[:slot] + g + f[slot + 1:] for g in GENDER]


def combined_lookup(training: GlossLexicon, published: PublishedDictionary, word: str) -> str:
    """The training dictionary's whole-word entries, then the published dictionary, then the training stems."""
    k, b = normalize(word), normalize(word, True)
    if k in training.words:
        return training.words[k]
    if b in training.words_stripped:
        return training.words_stripped[b]
    return published.lookup(word) or training.lookup(word)


def combined_reverse(training: ReverseLexicon, published: ReverseLexicon, english_word: str) -> str:
    """The training reverse dictionary's exact matches, then the published one, then the training prefix matches."""
    return training.lookup(english_word, prefix=False) or published.lookup(english_word) or training.lookup(english_word)


def _stats(splits: dict[str, list[Example]], attr: str) -> dict:
    out = {}
    for name, examples in splits.items():
        vals = [v for ex in examples for v in getattr(ex, attr)]
        out[name] = {"words": len(vals), "given": sum(bool(v) for v in vals),
                     "share": round(sum(bool(v) for v in vals) / max(len(vals), 1), 4)}
    return out


def attach_published_glosses(splits: dict[str, list[Example]], published: PublishedDictionary,
                             combine: bool, folds: int = 10) -> dict:
    """Set ``dict_glosses``: the published dictionary alone, or combined with the training-gloss dictionary
    (leak-free as :func:`lexicon.attach_dictionary_glosses`: training inputs use the other folds' dictionary)."""
    if combine:
        _, lexicon_for = leak_free_lexicons(splits["train"], GlossLexicon.from_examples, folds)
    for name, examples in splits.items():
        for ex in examples:
            if combine:
                lex = lexicon_for(name, ex)
                ex.dict_glosses = [combined_lookup(lex, published, w) for w in ex.igt_words]
            else:
                ex.dict_glosses = [published.lookup(w) for w in ex.igt_words]
    return {"published_entries": len(published.stem), "combined_with_training_glosses": combine,
            "folds": folds if combine else None, "splits": _stats(splits, "dict_glosses")}


def attach_published_targets(splits: dict[str, list[Example]], published: PublishedDictionary,
                             combine: bool, folds: int = 10) -> dict:
    """Set ``dict_targets`` (one target word or '' per word of ``translation.split()``) from the reversed published
    dictionary, alone or combined with the training reverse dictionary (same fold scheme)."""
    pub = published.reverse()
    if combine:
        _, lexicon_for = leak_free_lexicons(splits["train"], ReverseLexicon.from_examples, folds)
    for name, examples in splits.items():
        for ex in examples:
            if combine:
                lex = lexicon_for(name, ex)
                ex.dict_targets = [combined_reverse(lex, pub, w) for w in ex.translation.split()]
            else:
                ex.dict_targets = [pub.lookup(w) for w in ex.translation.split()]
    return {"published_english_stems": len(pub.targets), "combined_with_training_glosses": combine,
            "folds": folds if combine else None, "splits": _stats(splits, "dict_targets")}
