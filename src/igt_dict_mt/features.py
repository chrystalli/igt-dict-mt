"""Word features that enter NLLB-200's encoder through embeddings instead of as text.

The embedding conditions (``e…`` into English, ``er…`` into the language) give the model the plain words (the
IGT words into English, the English words into the language) and add to every subword embedding of a word a
vector built from that word's feature:

* **stem features** (``e2``, ``e7``, ``e10``, ``e11``, ``er7``, ``er10``, ``er11``; ``e25`` with labels): the
  feature word (an English stem, or a dictionary's target word) is cut into NLLB-200 subwords, their rows of the
  live shared embedding table are mean-pooled with gradients stopped, scaled like a token embedding
  (``embed_scale``), and passed through a 1024x1024 projection initialised to zero;
* **label features** (``e5``; ``e25`` with stems): the word's grammatical labels are split into atoms
  (``3SG.POSS-STEM`` -> ``3SG``, ``POSS``); atoms seen at least twice in the training split have a row in a learned
  64-dim table (the others share one unknown row), summed per word and projected by a zero-initialised layer.

Both projections start at zero, so at step 0 an embedding run computes exactly what its text-only model computes
(``e0_words`` into English, ``r0_english`` into the language), and a word without a feature always adds exactly
zero. The vector is added after ``embed_scale``, inside a wrapper around the *encoder's* ``embed_tokens`` only: the
decoder and the output layer keep the plain shared table, and ``input_ids`` still reach the encoder, so its
padding-aware positions are unchanged.

Features are aligned to subwords by the fast tokenizer's ``word_ids`` (one id per space-separated word); every
sentence is checked to have exactly one id per word.
"""

from __future__ import annotations

import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field

from .data.examples import Example
from .glosses import STEM_TOKEN, grammar_gloss, lexical_gloss

# condition -> (the inline condition with the same information, stems?, labels?)
EMBEDDING = {
    "e0_words": ("c0_text", False, False),
    "e2_gold_stems": ("c2_lexical", True, False),
    "e5_labels": ("c5_grammar_only", False, True),
    "e25_gloss": ("c3_full_igt", True, True),
    "e7_dict_stems": ("c7_dict_stems", True, False),
    "e10_pub_stems": ("c10_pub_stems", True, False),
    "e11_pub_c7_stems": ("c11_pub_c7_stems", True, False),
    "er7_english_dict": ("r7_english_dict", True, False),
    "er10_english_pub": ("r10_english_pub", True, False),
    "er11_english_pub_r7": ("r11_english_pub_r7", True, False),
}
FROM_ENGLISH_EMBEDDING = frozenset(c for c in EMBEDDING if c.startswith("er"))
GOLD_STEMS = frozenset({"e2_gold_stems", "e25_gloss"})
LABELS = frozenset(c for c, (_, _, lab) in EMBEDDING.items() if lab)

_ATOM_SPLIT = re.compile(r"[-=~.:<>\[\]()\s]+")
_STEM_SPLIT = re.compile(r"[.\s_]+")


def uses_stems(condition: str) -> bool:
    return EMBEDDING[condition][1]


def uses_labels(condition: str) -> bool:
    return EMBEDDING[condition][2]


def embedding_words(ex: Example, condition: str) -> list[str]:
    """The words the model reads as text: the IGT words into English, the English words into the language."""
    if condition in FROM_ENGLISH_EMBEDDING:
        return ex.translation.split()
    return list(ex.igt_words)


def embedding_text(ex: Example, condition: str) -> str:
    return " ".join(embedding_words(ex, condition))


def plain_stem(stem: str) -> str:
    """An English stem as plain words for the tokenizer: 'go.out' -> 'go out'; '' stays ''."""
    return " ".join(t for t in _STEM_SPLIT.split(stem or "") if t)


def label_atoms(gloss: str) -> list[str]:
    """Grammatical label atoms of one word's gloss: '3SG.POSS-on' -> ['3SG', 'POSS']; 'house' -> []."""
    return [a for a in _ATOM_SPLIT.split(grammar_gloss(gloss)) if a and a != STEM_TOKEN]


def word_stems(ex: Example, condition: str) -> list[str]:
    """One feature word per text word ('' = no feature)."""
    n = len(embedding_words(ex, condition))
    if not uses_stems(condition):
        return [""] * n
    if condition in GOLD_STEMS:
        out = [plain_stem(lexical_gloss(g)) for g in ex.igt_glosses]
    elif condition in FROM_ENGLISH_EMBEDDING:
        if ex.dict_targets is None:
            raise ValueError(f"{condition} needs dictionary targets for {ex.uid}")
        out = [(t or "").strip() for t in ex.dict_targets]
    else:
        if ex.dict_glosses is None:
            raise ValueError(f"{condition} needs dictionary glosses for {ex.uid}")
        out = [plain_stem(g) for g in ex.dict_glosses]
    if len(out) != n:
        raise ValueError(f"{condition}: {len(out)} features for {n} words in {ex.uid}")
    return out


def word_atoms(ex: Example, condition: str) -> list[list[str]]:
    n = len(embedding_words(ex, condition))
    if not uses_labels(condition):
        return [[] for _ in range(n)]
    if len(ex.igt_glosses) != n:
        raise ValueError(f"{condition}: {len(ex.igt_glosses)} glosses for {n} words in {ex.uid}")
    return [label_atoms(g) for g in ex.igt_glosses]


@dataclass
class FeatureVocab:
    """Feature words and label atoms of one run, as ids.

    ``words``: feature word -> id (1..; 0 = none), over every split (a feature is an input, available at test time).
    ``atoms``: label atom -> id (2..; 0 = padding, 1 = unknown), from the **training split only**.
    """
    condition: str
    words: dict[str, int] = field(default_factory=dict)
    atoms: dict[str, int] = field(default_factory=dict)
    max_atoms: int = 8
    min_atom_count: int = 2

    @classmethod
    def build(cls, condition: str, splits: dict[str, list[Example]], min_atom_count: int = 2,
              max_atoms: int = 8) -> "FeatureVocab":
        vocab = cls(condition, max_atoms=max_atoms, min_atom_count=min_atom_count)
        if uses_stems(condition):
            seen = sorted({w for v in splits.values() for e in v for w in word_stems(e, condition) if w})
            vocab.words = {w: i + 1 for i, w in enumerate(seen)}
        if uses_labels(condition):
            counts = Counter(a for e in splits["train"] for atoms in word_atoms(e, condition) for a in atoms)
            kept = sorted(a for a, c in counts.items() if c >= min_atom_count)
            vocab.atoms = {a: i + 2 for i, a in enumerate(kept)}
        return vocab

    @property
    def n_atom_rows(self) -> int:
        return len(self.atoms) + 2

    def word_ids(self, ex: Example) -> tuple[list[int], list[list[int]]]:
        """Per text word: its feature word's id, and its atom ids padded to ``max_atoms`` with 0."""
        stems = [self.words.get(w, 0) if w else 0 for w in word_stems(ex, self.condition)]
        atoms = []
        for word_atoms_ in word_atoms(ex, self.condition):
            ids = [self.atoms.get(a, 1) for a in word_atoms_][: self.max_atoms]
            atoms.append(ids + [0] * (self.max_atoms - len(ids)))
        return stems, atoms

    def token_features(self, ex: Example, word_ids_of_tokens: list[int | None]) -> tuple[list[int], list[list[int]]]:
        """Spread word features over the sentence's tokens (special tokens get none).

        ``word_ids_of_tokens`` is the fast tokenizer's ``word_ids()`` of the (possibly truncated) encoding.
        """
        stems, atoms = self.word_ids(ex)
        n_words = len(stems)
        seen = sorted({w for w in word_ids_of_tokens if w is not None})
        if seen and (seen[-1] >= n_words or seen != list(range(seen[-1] + 1))):
            raise ValueError(f"{ex.uid}: tokenizer words {seen[:5]}..{seen[-1:]} do not match {n_words} words")
        empty = [0] * self.max_atoms
        feat = [0 if w is None else stems[w] for w in word_ids_of_tokens]
        atom = [empty if w is None else atoms[w] for w in word_ids_of_tokens]
        return feat, atom

    def coverage(self, examples: list[Example]) -> dict:
        """How many words carry a feature (a stem, or at least one known atom)."""
        words = with_stem = with_atom = 0
        for e in examples:
            stems, atoms = self.word_ids(e)
            words += len(stems)
            with_stem += sum(s > 0 for s in stems)
            with_atom += sum(any(a > 1 for a in row) for row in atoms)
        out = {"words": words}
        if uses_stems(self.condition):
            out["with_stem_feature"] = with_stem
            out["share_with_stem_feature"] = round(with_stem / words, 4) if words else 0.0
        if uses_labels(self.condition):
            out["with_known_atom"] = with_atom
            out["share_with_known_atom"] = round(with_atom / words, 4) if words else 0.0
        return out

    def piece_table(self, tokenizer, max_pieces: int = 16):
        """Subword ids of every feature word (row 0 = no feature), right-padded, and their mask."""
        import torch

        rows = [[]] + [None] * len(self.words)
        if self.words:
            enc = tokenizer(list(self.words), add_special_tokens=False)["input_ids"]
            for w, ids in zip(self.words, enc):
                rows[self.words[w]] = ids[:max_pieces]
        width = max(1, max(len(r) for r in rows))
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width)
        for i, r in enumerate(rows):
            if r:
                ids[i, : len(r)] = torch.tensor(r)
                mask[i, : len(r)] = 1.0
        truncated = sum(len(x) > max_pieces for x in enc) if self.words else 0
        return ids, mask, truncated


def _torch_modules():
    import torch
    from torch import nn

    class FeatureEmbedding(nn.Module):
        """Wraps the encoder's ``embed_tokens``; adds word features set with :meth:`using` before a forward.

        A forward without features set fails, so no encoder call can silently run without them.
        """

        def __init__(self, base: nn.Embedding, embed_scale: float, piece_ids=None, piece_mask=None,
                     n_atom_rows: int = 0, label_dim: int = 64):
            super().__init__()
            self.base = base
            self.embed_scale = float(embed_scale)
            d = base.weight.shape[1]
            self.stem_proj = None
            self.atom_table = self.label_proj = None
            if piece_ids is not None:
                self.register_buffer("piece_ids", piece_ids, persistent=False)
                self.register_buffer("piece_mask", piece_mask, persistent=False)
                self.stem_proj = nn.Linear(d, d, bias=False)
                nn.init.zeros_(self.stem_proj.weight)
            if n_atom_rows:
                self.atom_table = nn.Embedding(n_atom_rows, label_dim, padding_idx=0)
                self.label_proj = nn.Linear(label_dim, d, bias=False)
                nn.init.zeros_(self.label_proj.weight)
            self._feats = None

        @property
        def weight(self):
            return self.base.weight

        def feature_parameters(self) -> list:
            mods = [m for m in (self.stem_proj, self.atom_table, self.label_proj) if m is not None]
            return [p for m in mods for p in m.parameters()]

        @contextmanager
        def using(self, feat_ids, atom_ids):
            self._feats = (feat_ids, atom_ids)
            try:
                yield self
            finally:
                self._feats = None

        def features(self, input_ids):
            """The vector added to each token's scaled embedding (zero where a word has no feature)."""
            if self._feats is None:
                raise RuntimeError("FeatureEmbedding called without features; wrap the call in .using(...)")
            feat_ids, atom_ids = self._feats
            if feat_ids.shape != input_ids.shape:
                raise ValueError(f"features {tuple(feat_ids.shape)} do not match input_ids {tuple(input_ids.shape)}")
            add = None
            if self.stem_proj is not None:
                uniq, inv = torch.unique(feat_ids, return_inverse=True)
                pieces = self.piece_ids[uniq]
                mask = self.piece_mask[uniq].unsqueeze(-1)
                rows = self.base.weight.detach()[pieces].float()
                pooled = (rows * mask).sum(1) / mask.sum(1).clamp(min=1.0) * self.embed_scale
                pooled = pooled.to(self.stem_proj.weight.dtype)
                add = self.stem_proj(pooled)[inv]
            if self.label_proj is not None:
                lab = self.label_proj(self.atom_table(atom_ids).sum(2))
                add = lab if add is None else add + lab
            return add

        def forward(self, input_ids):
            out = self.base(input_ids)
            add = self.features(input_ids)
            if add is None:
                return out
            # the encoder multiplies by embed_scale afterwards, so the feature lands after the scaling
            return out + (add / self.embed_scale).to(out.dtype)

    return FeatureEmbedding


def install(model, vocab: FeatureVocab, tokenizer, label_dim: int = 64, max_pieces: int = 16, seed: int = 0):
    """Put a :class:`FeatureEmbedding` around ``model``'s encoder ``embed_tokens``; returns it and a manifest record.

    New layers are created under a forked RNG, so the run's other random draws (dropout, data order) are those of
    the text-only run with the same seed.
    """
    import torch

    FeatureEmbedding = _torch_modules()
    encoder = model.get_encoder()
    base = encoder.embed_tokens
    piece_ids = piece_mask = None
    truncated = 0
    if uses_stems(vocab.condition):
        piece_ids, piece_mask, truncated = vocab.piece_table(tokenizer, max_pieces)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        wrapper = FeatureEmbedding(base, encoder.embed_scale, piece_ids, piece_mask,
                                   vocab.n_atom_rows if uses_labels(vocab.condition) else 0, label_dim)
    wrapper.to(base.weight.device)
    encoder.embed_tokens = wrapper
    record = {
        "condition_inline_counterpart": EMBEDDING[vocab.condition][0],
        "stems": uses_stems(vocab.condition),
        "labels": uses_labels(vocab.condition),
        "feature_words": len(vocab.words),
        "feature_words_cut_to_max_pieces": truncated,
        "label_atoms_kept": len(vocab.atoms),
        "label_atom_min_count": vocab.min_atom_count,
        "label_dim": label_dim if uses_labels(vocab.condition) else None,
        "new_parameters": sum(p.numel() for p in wrapper.feature_parameters()),
        "projection_init": "zeros",
        "added": "after embed_scale, encoder only (igt_dict_mt.features)",
    }
    return wrapper, record


def find_wrapper(model):
    emb = model.get_encoder().embed_tokens
    return emb if hasattr(emb, "feature_parameters") else None


def projection_norms(wrapper) -> dict:
    out = {}
    if wrapper.stem_proj is not None:
        out["stem_proj_frobenius"] = round(float(wrapper.stem_proj.weight.detach().float().norm()), 5)
    if wrapper.label_proj is not None:
        out["label_proj_frobenius"] = round(float(wrapper.label_proj.weight.detach().float().norm()), 5)
        out["atom_table_frobenius"] = round(float(wrapper.atom_table.weight.detach().float().norm()), 5)
    return out


class FeatureCollator:
    """Pads the feature columns to the batch's ``input_ids`` (right padding, as NLLB's tokenizer pads)."""

    def __init__(self, base, max_atoms: int):
        self.base = base
        self.max_atoms = max_atoms

    def __call__(self, rows):
        import torch

        feats = [r.pop("feat_ids") for r in rows]
        atoms = [r.pop("atom_ids") for r in rows]
        batch = self.base(rows)
        return {**batch, **pad_features(feats, atoms, batch["input_ids"].shape[1], self.max_atoms)}


def pad_features(feats: list[list[int]], atoms: list[list[list[int]]], length: int, max_atoms: int) -> dict:
    import torch

    f = torch.zeros(len(feats), length, dtype=torch.long)
    a = torch.zeros(len(feats), length, max_atoms, dtype=torch.long)
    for i, (fi, ai) in enumerate(zip(feats, atoms)):
        if len(fi) > length:
            raise ValueError(f"row {i}: {len(fi)} feature positions for {length} tokens")
        if fi:
            f[i, : len(fi)] = torch.tensor(fi, dtype=torch.long)
            a[i, : len(ai)] = torch.tensor(ai, dtype=torch.long).view(len(ai), max_atoms)
    return {"feat_ids": f, "atom_ids": a}
