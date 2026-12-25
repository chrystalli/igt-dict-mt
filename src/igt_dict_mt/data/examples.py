"""Turn raw GlossLM rows into one clean example per underlying sentence.

GlossLM stores many sentences twice under the same ``(source, id)``: once
segmented (``is_segmented == "yes"``, e.g. ``re-to``) and once unsegmented
(``"no"``, e.g. ``reto``). Treated as independent
rows, so a random split put one copy in train and the other in test. Here the
two variants are merged into a single example that carries both forms.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

from ..text import (
    apply_surface_rules,
    clean_segmented,
    clean_surface,
    clean_translation,
    collapse_ws,
    gloss_key,
    has_judgement_marker,
    is_punct_token,
    strip_boundaries,
    surface_key,
    translation_key,
)


@dataclass
class Example:
    uid: str                      # stable id: <language>:<source>:<id>[#n]
    language: str
    glottocode: str
    source: str                   # GlossLM source collection (odin, imtvault, ...)
    glosslm_ids: list[str]        # all GlossLM row ids merged into this example
    surface: str                  # unsegmented source text (C0 input)
    segmented: str | None         # gold morpheme-segmented text, if the corpus has it
    glosses: str                  # gloss line as in the corpus
    translation: str              # cleaned reference translation (target)
    translation_raw: str          # translation exactly as in the corpus
    igt_words: list[str] = field(default_factory=list)   # source words aligned to glosses
    igt_glosses: list[str] = field(default_factory=list)  # one gloss per word in igt_words
    aligned: bool = False
    split: str | None = None
    group: int | None = None
    # Who made this row's analysis (segmented, glosses): "gold" for the corpus, else
    # igt_dict_mt.glossing.GLOSS_SOURCES ("human" = gold kept as a human seed in a silver mix).
    gloss_source: str = "gold"
    # English stems from a training-gloss dictionary, set at training time by
    # lexicon.attach_dictionary_glosses (c7). Derived data: never written to splits.
    dict_glosses: list[str] | None = None
    # Whether each word of ``igt_words`` is a word form the same dictionary has seen (exact, after
    # normalisation), set with ``dict_glosses``; used by c8/c9. Derived data: never written to splits.
    dict_seen: list[bool] | None = None
    # Target-language words for the words of ``translation.split()``, from a reverse
    # training-gloss dictionary, set at training time by lexicon.attach_reverse_dictionary
    # (r7, English -> target). Derived data: never written to splits.
    dict_targets: list[str] | None = None
    # For each word of ``igt_words``: the index in ``translation.split()`` of the English word its minority-stem
    # item follows, or -1 (after " // "); set at training time by interleave.attach_interleaved
    # (r13_interleaved_gloss). Derived data: never written to splits.
    item_after: list[int] | None = None
    # For each word of ``igt_words``: the English token(s) eflomal links it to in this sentence pair, '_' where none;
    # set at training time by candidates.attach_step_lines (r16_aligned_two_step's training target, never an input).
    # Derived data: never written to splits.
    step_line: list[str] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("dict_glosses")
        d.pop("dict_seen")
        d.pop("dict_targets")
        d.pop("item_after")
        d.pop("step_line")
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Example":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    # Keys used for duplicate detection.
    def keys(self) -> list[tuple[str, str]]:
        out = []
        sk = surface_key(self.surface)
        if sk:
            out.append(("surface", sk))
        tk = translation_key(self.translation)
        if tk:
            out.append(("translation", tk))
        gk = gloss_key(self.glosses)
        if gk:
            out.append(("gloss", gk))
        return out


def align_words_and_glosses(text: str, glosses: str) -> tuple[list[str], list[str], bool]:
    """Pair each non-punctuation word with its gloss.

    ``text`` should be the segmented transcription when available, since the
    gloss line was written for it; boundaries are stripped from the returned
    words so they match the surface form the model sees.
    """
    words = [w for w in text.split() if not is_punct_token(w)]
    gls = [g for g in glosses.split() if not is_punct_token(g)]
    aligned = len(words) == len(gls) and len(words) > 0
    if not aligned:
        return [], [], False
    return [strip_boundaries(w) for w in words], gls, True


def build_examples(rows: list[dict], language: str, *, drop_ungrammatical: bool = True,
                   strict_references: bool = False, reference_codes: bool = False,
                   surface_rules: tuple[str, ...] = ()) -> tuple[list[Example], Counter]:
    """Merge segmented/unsegmented variants and drop unusable rows.

    Returns the examples and a Counter of what was dropped or merged, which
    goes into the split report.
    """
    stats: Counter = Counter()
    by_id: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_id[(r.get("source") or "", r.get("id") or "")].append(r)
    stats["rows_in"] = len(rows)

    examples: list[Example] = []
    for (source, rid), group in sorted(by_id.items()):
        seg = [r for r in group if r.get("is_segmented") == "yes"]
        uns = [r for r in group if r.get("is_segmented") == "no"]
        unk = [r for r in group if r.get("is_segmented") not in ("yes", "no")]
        # Normal case: one segmented + one unsegmented row (or a single row).
        if len(seg) <= 1 and len(uns) <= 1 and (len(unk) == 0 or (not seg and not uns and len(unk) == 1)):
            variants = [group]
        else:
            # Unexpected id collisions: keep every row as its own example; the
            # grouping step will still keep duplicates on one side of the split.
            variants = [[r] for r in group]
            stats["id_collisions"] += 1
        for n, variant in enumerate(variants):
            ex = _merge_variant(variant, language, source, rid, n if len(variants) > 1 else None, stats, drop_ungrammatical,
                                    strict_references, reference_codes, surface_rules)
            if ex is not None:
                examples.append(ex)

    # Collapse exact duplicates (same surface, glosses and translation), keeping
    # the copy that has gold segmentation and word-gloss alignment.
    seen: dict[tuple[str, str, str], int] = {}
    unique: list[Example] = []
    for ex in examples:
        k = (surface_key(ex.surface), gloss_key(ex.glosses), translation_key(ex.translation))
        if k not in seen:
            seen[k] = len(unique)
            unique.append(ex)
            continue
        stats["exact_duplicates_merged"] += 1
        kept = unique[seen[k]]
        ids = sorted(set(kept.glosslm_ids) | set(ex.glosslm_ids))
        if (ex.segmented is not None, ex.aligned) > (kept.segmented is not None, kept.aligned):
            unique[seen[k]] = kept = ex
        kept.glosslm_ids = ids
    stats["examples_out"] = len(unique)
    stats["aligned"] = sum(e.aligned for e in unique)
    stats["with_segmentation"] = sum(e.segmented is not None for e in unique)
    stats["translation_cleaned"] = sum(e.translation != collapse_ws(e.translation_raw) for e in unique)
    return unique, stats


def _merge_variant(variant, language, source, rid, n, stats, drop_ungrammatical, strict_references=False,
                   reference_codes=False, surface_rules=()):
    seg = next((r for r in variant if r.get("is_segmented") == "yes"), None)
    uns = next((r for r in variant if r.get("is_segmented") == "no"), None)
    any_row = seg or uns or variant[0]
    if seg and uns:
        stats["segmented_pairs_merged"] += 1

    raw_text = apply_surface_rules((uns or any_row).get("transcription") or "", surface_rules)
    glosses = collapse_ws((seg or any_row).get("glosses") or "")
    translation_raw = (seg or any_row).get("translation") or ""
    if not raw_text.strip():
        stats["dropped_empty_transcription"] += 1
        return None
    if not glosses:
        stats["dropped_empty_glosses"] += 1
        return None
    translation = clean_translation(translation_raw, strict=strict_references, codes=reference_codes)
    if not translation:
        stats["dropped_empty_translation"] += 1
        return None
    if drop_ungrammatical and any(has_judgement_marker(r.get("transcription") or "") for r in variant):
        stats["dropped_judgement_marker"] += 1
        return None

    surface = clean_surface(raw_text)
    segmented = clean_segmented(apply_surface_rules(seg["transcription"], surface_rules)) if seg else None
    align_source = segmented if segmented else clean_segmented(raw_text)
    words, gls, aligned = align_words_and_glosses(align_source, glosses)
    if not aligned:
        stats["not_aligned"] += 1

    uid = f"{language}:{source}:{rid}" + (f"#{n}" if n is not None else "")
    return Example(
        uid=uid,
        language=language,
        glottocode=any_row.get("glottocode") or "",
        source=source,
        glosslm_ids=sorted({r.get("id") or "" for r in variant}),
        surface=surface,
        segmented=segmented,
        glosses=glosses,
        translation=translation,
        translation_raw=translation_raw,
        igt_words=words,
        igt_glosses=gls,
        aligned=aligned,
    )
