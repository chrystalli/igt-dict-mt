"""Where each gold minority-stem gloss item goes among the English words (``r13_interleaved_gloss``, an oracle input).

``r4_minority_gloss`` gives the English sentence, then " // ", then one minority-stem item per target word in target
order (``kʰa / PL / IFR-fkaβ-DU``). ``r13_interleaved_gloss`` gives the same items, each after the English word it
belongs with, like ``c3`` gives each gloss item after its word. Nobody recorded which English word an item belongs
with, so it is chosen here, in this order:

1. stem match: a lexical component of the target word's gold gloss equals, or shares its first 4 letters with, an
   English content word (a token not in ``candidates.EN_STOP``); the first such word;
2. an alignment link (``data/aligned/<language>.links.json.gz``) to an English content word; the first such word;
3. an alignment link to any English word; the first such word.

An item with none of these follows " // " in target order, so the input holds exactly ``r4_minority_gloss``'s items.
Only positions are stored (``Example.item_after``); the items themselves are built when the input is built
(:func:`igt_dict_mt.conditions.minority_stem_items`), so a letter map changes them exactly as it changes ``r4``'s.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict

from .candidates import EN_STOP, EN_TOKEN, english_tokens
from .data.examples import Example
from .glosses import lexical_gloss
from .paths import resolve

RULES = ("stem", "link_content", "link_any", "unplaced")
_COMPONENT_SEP = re.compile(r"[.\s_\-=]+")


def links_path(language: str) -> str:
    return f"data/aligned/{language}.links.json.gz"


def load_links(path: str) -> dict[str, list[list[int]]]:
    with gzip.open(resolve(path), "rt", encoding="utf-8") as fh:
        return json.load(fh)["links"]


def _components(stem: str) -> list[str]:
    return [t.lower() for t in _COMPONENT_SEP.split(stem) if t]


def _match4(a: str, b: str) -> bool:
    return a == b or (len(a) >= 4 and len(b) >= 4 and a[:4] == b[:4])


def token_words(translation: str) -> list[int]:
    """For each token of ``candidates.english_tokens(translation)``, the index of its word in ``translation.split()``."""
    out = []
    for k, word in enumerate(translation.split()):
        out += [k] * len(EN_TOKEN.findall(word.lower()))
    return out


def place_items(ex: Example, links: list[list[int]]) -> tuple[list[int], list[str]]:
    """Per word of ``igt_words``: the index in ``translation.split()`` its item follows (-1: after " // "), and the
    rule that placed it (:data:`RULES`). ``links`` are (target word, English token) pairs."""
    tokens = english_tokens(ex.translation)
    owner = token_words(ex.translation)
    if len(owner) != len(tokens):
        raise ValueError(f"English tokens do not split by word in {ex.uid}")
    content = [t not in EN_STOP for t in tokens]
    linked: dict[int, list[int]] = defaultdict(list)
    for i, j in links:
        if j < len(tokens):
            linked[i].append(j)
    after, rules = [], []
    for i, gloss in enumerate(ex.igt_glosses):
        comps = _components(lexical_gloss(gloss))
        j = next((j for j, t in enumerate(tokens) if content[j] and any(_match4(c, t) for c in comps)), None)
        rule = "stem"
        if j is None:
            js = sorted(linked.get(i, ()))
            j, rule = next((x for x in js if content[x]), None), "link_content"
            if j is None and js:
                j, rule = js[0], "link_any"
        if j is None:
            after.append(-1)
            rules.append("unplaced")
        else:
            after.append(owner[j])
            rules.append(rule)
    return after, rules


def attach_interleaved(splits: dict[str, list[Example]], path: str) -> dict:
    """Set ``Example.item_after`` on every example; return per-split counts of the rules that placed the items."""
    links = load_links(path)
    stats = {}
    for name, examples in splits.items():
        how = Counter({r: 0 for r in RULES})
        for ex in examples:
            ex.item_after, rules = place_items(ex, links.get(ex.uid, []))
            how.update(rules)
        items = sum(how.values())
        stats[name] = {"items": items, **{r: how[r] for r in RULES},
                       "placed_share": round((items - how["unplaced"]) / items, 4) if items else None}
    return stats
