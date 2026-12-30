"""Group-aware splitting: related examples always land in the same split.

Two examples are *related* if they share a normalised surface form, a
normalised translation or an identical gloss line, or if their translations or
surface forms are near-identical (``SequenceMatcher`` ratio above a
threshold). Related examples are merged into groups with union-find, and whole
groups are assigned to train/validation/test. By construction no exact key is
shared across splits; ``audit_overlap`` verifies this and also measures the
remaining near-duplicates.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Callable, Iterable, Sequence

from ..text import gloss_key, surface_key, translation_key
from .examples import Example

SPLITS = ("train", "validation", "test")


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> bool:
        ri, rj = self.find(i), self.find(j)
        if ri == rj:
            return False
        self.parent[max(ri, rj)] = min(ri, rj)
        return True


def similar_pairs(
    strings: Sequence[str],
    threshold: float,
    *,
    max_df: int = 50,
    rare_tokens: int = 3,
) -> Iterable[tuple[int, int, float]]:
    """Yield (i, j, ratio) for pairs whose strings are near-identical.

    A pair is a candidate when one string contains any of the other's
    ``rare_tokens`` least frequent tokens. Near-duplicates share almost all
    tokens, so this keeps the search fast without missing them.
    """
    tokens = [set(s.split()) for s in strings]
    df: Counter = Counter()
    for toks in tokens:
        df.update(toks)
    index: dict[str, list[int]] = defaultdict(list)
    for i, toks in enumerate(tokens):
        for t in toks:
            index[t].append(i)
    seen: set[tuple[int, int]] = set()
    for i, toks in enumerate(tokens):
        a = strings[i]
        if not a:
            continue
        sig = sorted(toks, key=lambda t: (df[t], t))[:rare_tokens]
        sig = [t for t in sig if df[t] <= max_df] or sig[:1]
        for t in sig:
            for j in index[t]:
                pair = (min(i, j), max(i, j))
                if i == j or pair in seen:
                    continue
                seen.add(pair)
                b = strings[j]
                if not b:
                    continue
                m = SequenceMatcher(None, strings[pair[0]], strings[pair[1]], autojunk=False)
                if m.real_quick_ratio() < threshold or m.quick_ratio() < threshold:
                    continue
                r = m.ratio()
                if r >= threshold:
                    yield pair[0], pair[1], r


def group_examples(
    examples: list[Example],
    *,
    fuzzy_threshold: float | None = 0.9,
) -> tuple[list[int], Counter]:
    """Return a group id per example, plus counts of which links fired."""
    uf = UnionFind(len(examples))
    links: Counter = Counter()
    first_with_key: dict[tuple[str, str], int] = {}
    for i, ex in enumerate(examples):
        for key in ex.keys():
            j = first_with_key.setdefault(key, i)
            if j != i and uf.union(i, j):
                links[f"exact_{key[0]}"] += 1
    if fuzzy_threshold:
        for name, keyfn, text_of in (
            ("translation", translation_key, lambda e: e.translation),
            ("surface", surface_key, lambda e: e.surface),
        ):
            keys = [keyfn(text_of(e)) for e in examples]
            for i, j, _ in similar_pairs(keys, fuzzy_threshold):
                if uf.union(i, j):
                    links[f"fuzzy_{name}"] += 1
    roots = [uf.find(i) for i in range(len(examples))]
    # Renumber groups 0..G-1 in order of first appearance (deterministic).
    renum: dict[int, int] = {}
    groups = [renum.setdefault(r, len(renum)) for r in roots]
    return groups, links


def assign_splits(
    groups: list[int],
    *,
    seed: int,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    max_eval_group_frac: float = 0.05,
) -> list[str]:
    """Assign whole groups to splits so eval sets reach their target sizes.

    Groups larger than ``max_eval_group_frac`` of the data always go to train,
    so one big cluster of related sentences cannot dominate a test set.
    """
    n = len(groups)
    sizes = Counter(groups)
    order = sorted(sizes)
    random.Random(seed).shuffle(order)
    target_test = round(n * ratios[2])
    target_val = round(n * ratios[1])
    cap = max(1, int(n * max_eval_group_frac))
    split_of_group: dict[int, str] = {}
    n_test = n_val = 0
    for g in order:
        size = sizes[g]
        if size > cap:
            split_of_group[g] = "train"
        elif n_test < target_test:
            split_of_group[g] = "test"
            n_test += size
        elif n_val < target_val:
            split_of_group[g] = "validation"
            n_val += size
        else:
            split_of_group[g] = "train"
    return [split_of_group[g] for g in groups]


def assign_folds(groups: list[int], *, k: int, seed: int) -> list[int]:
    """Cross-validation: a test fold (0..k-1) per example, whole groups together.

    Groups are taken in a seeded random order, then largest first (stable), and each goes to the
    fold with the fewest examples so far (lowest index on ties), so fold sizes differ by at most
    the largest group.
    """
    sizes = Counter(groups)
    order = sorted(sizes)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -sizes[g])
    fill = [0] * k
    fold_of_group: dict[int, int] = {}
    for g in order:
        f = min(range(k), key=lambda i: (fill[i], i))
        fold_of_group[g] = f
        fill[f] += sizes[g]
    return [fold_of_group[g] for g in groups]


def fold_splits(groups: list[int], folds: list[int], fold: int, *, n_validation: int, seed: int) -> list[str]:
    """Train/validation/test for one fold: the fold's examples are test; whole groups from the rest,
    in a seeded random order, fill validation until it holds at least ``n_validation``; the rest train."""
    rest = sorted({g for g, f in zip(groups, folds) if f != fold})
    random.Random(seed).shuffle(rest)
    sizes = Counter(g for g, f in zip(groups, folds) if f != fold)
    val: set[int] = set()
    n = 0
    for g in rest:
        if n >= n_validation:
            break
        val.add(g)
        n += sizes[g]
    return ["test" if f == fold else "validation" if g in val else "train" for g, f in zip(groups, folds)]


def audit_overlap(
    reference: list[Example],
    probe: list[Example],
    *,
    fuzzy_threshold: float = 0.9,
) -> dict:
    """How many ``probe`` examples have an exact or near duplicate in ``reference``."""
    out: dict = {"n_probe": len(probe), "n_reference": len(reference)}
    for name, keyfn, text_of in (
        ("surface", surface_key, lambda e: e.surface),
        ("translation", translation_key, lambda e: e.translation),
    ):
        ref_keys = [keyfn(text_of(e)) for e in reference]
        probe_keys = [keyfn(text_of(e)) for e in probe]
        ref_set = set(ref_keys)
        out[f"exact_{name}"] = sum(k in ref_set for k in probe_keys if k)
        out[f"near_{name}"] = _near_hits(ref_keys, probe_keys, fuzzy_threshold)
    # an empty gloss line (a corpus without glosses) matches nothing
    ref_gloss = {gloss_key(e.glosses) for e in reference} - {""}
    out["exact_gloss"] = sum(gloss_key(e.glosses) in ref_gloss for e in probe)
    ref_pairs = {(surface_key(e.surface), translation_key(e.translation)) for e in reference}
    out["exact_pair"] = sum((surface_key(e.surface), translation_key(e.translation)) in ref_pairs for e in probe)
    return out


def _near_pairs(ref_keys: list[str], probe_keys: list[str], threshold: float) -> list[tuple[int, int]]:
    """(probe index, reference index) for near-identical keys across the two lists."""
    combined = list(probe_keys) + list(ref_keys)
    n_probe = len(probe_keys)
    return [
        (i, j - n_probe)
        for i, j, _ in similar_pairs(combined, threshold, max_df=10**9, rare_tokens=5)
        if i < n_probe <= j
    ]


def _near_hits(ref_keys: list[str], probe_keys: list[str], threshold: float) -> int:
    return len({p for p, _ in _near_pairs(ref_keys, probe_keys, threshold)})


def cross_split_pairs(examples: list[Example], splits: list[str], threshold: float) -> set[tuple[int, int]]:
    """Index pairs of related examples that ended up in different splits.

    Uses every split pairing with the same search as :func:`audit_overlap`, so
    a split that passes this check also passes the audit.
    """
    leaks: set[tuple[int, int]] = set()
    idx_by_split = {s: [i for i, sp in enumerate(splits) if sp == s] for s in SPLITS}
    for ref_name, probe_name in (("train", "test"), ("train", "validation"), ("validation", "test")):
        ref_idx, probe_idx = idx_by_split[ref_name], idx_by_split[probe_name]
        for name, keyfn, text_of in (
            ("surface", surface_key, lambda e: e.surface),
            ("translation", translation_key, lambda e: e.translation),
        ):
            probe_keys = [keyfn(text_of(examples[i])) for i in probe_idx]
            ref_keys = [keyfn(text_of(examples[i])) for i in ref_idx]
            for p, r in _near_pairs(ref_keys, probe_keys, threshold):
                leaks.add((probe_idx[p], ref_idx[r]))
        ref_gloss = {gloss_key(examples[i].glosses): i for i in ref_idx}
        ref_gloss.pop("", None)  # an empty gloss line matches nothing, as in audit_overlap
        for i in probe_idx:
            j = ref_gloss.get(gloss_key(examples[i].glosses))
            if j is not None:
                leaks.add((i, j))
    return leaks


def overlap_is_clean(report: dict) -> bool:
    keys = ("exact_surface", "exact_translation", "exact_gloss", "exact_pair", "near_surface", "near_translation")
    return all(report.get(k, 0) == 0 for k in keys)
