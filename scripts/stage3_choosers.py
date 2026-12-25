"""On validation: how often does each chooser pick
the right candidate? No GPU here; the language model's picks are read from files written by scripts/choose_gemma.py.

    python scripts/stage3_choosers.py items  <out dir> [<splits> <languages> <directions>]   # items for the language model
                                                   # (default validation, all languages, both directions; comma lists)
    python scripts/stage3_choosers.py score  <out json> [<choices.jsonl> ...]

Over the same words as before (scripts/candidate_ceiling.py), validation only:
* into English, content words (the gold gloss has an English stem); right = the linguist's stem matches (the four-letter
  rule);
* from English, English content words of the translation that the gloss assigns to a target word; right = the same
  target lemma (candidate_ceiling's ``lemma`` hit).
For each language and direction: the single choices so far (``c11``/``r11``; the ranking's first, which ``c12``/``r12``
put first), the counting chooser (:class:`igt_dict_mt.choose.ContextCounts`), each language model, and the ceiling (any of
the up to five candidates). Gate (fixed before any chooser was run): a chooser at least 5 points above the better
single choice so far.
"""
import sys

if {"-h", "--help"} & set(sys.argv[1:]):
    raise SystemExit(print(__doc__))

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_ceiling import _c7, _r7, comp, load, m4, right, roots  # noqa: E402

from igt_dict_mt.candidates import EN_STOP, PublishedCandidates, candidate_sources, english_tokens  # noqa: E402
from igt_dict_mt.choose import ContextCounts, choice_items  # noqa: E402
from igt_dict_mt.glosses import lexical_gloss  # noqa: E402
from igt_dict_mt.lexicon import _english_variants, normalize  # noqa: E402
from igt_dict_mt.published import combined_lookup, combined_reverse  # noqa: E402

LANGS = ("kalamang", "sanzhi", "palula", "fwe", "ulwa")
DIRECTIONS = ("to_english", "from_english")
GATE = 5.0


def setup(lang):
    train, val = load(lang, "train"), load(lang, "validation")
    pub = PublishedCandidates.from_cldf(f"data/dictionaries/{lang}", lang)
    return train, val, pub, candidate_sources(train, pub, None)


def gold_from_english(ex, word):
    """(english token, gold targets) for one word of translation.split(), or None (no content token or no gold)."""
    toks = [t for t in english_tokens(word) if t not in EN_STOP and t.isalpha()]
    if not toks:
        return None
    e = toks[0]
    rts = roots(ex)
    targets = [(normalize(w, True), rts[i], comp(lexical_gloss(g))) for i, (w, g) in enumerate(zip(ex.igt_words, ex.igt_glosses))]
    variants = _english_variants(e)
    gold = [(w, r) for w, r, cs in targets if w and any(m4(v, c) for v in variants for c in cs)]
    return (e, gold) if gold else None


def hit(c, gold):
    c = normalize(c or "", True)
    if not c:
        return False
    return any(c == w or (len(c) >= 3 and c in w) or any(len(x) >= 3 and x in c for x in r) for w, r in gold)


def write_items(out_dir, splits=("validation",), langs=LANGS, directions=DIRECTIONS):
    """Validation rows carry no split (as scripts/choose_gemma.py writes them); other splits are named in the rows and the file name.
    Training rows use the other folds' candidates (candidate_sources)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        train, val, pub, sources_for = setup(lang)
        data = {"train": train, "validation": val, "test": load(lang, "test")}
        for d, split in [(d, s) for d in directions for s in splits]:
            rows = []
            for ex in data[split]:
                items = choice_items(ex, sources_for(split, ex), d)
                if items:
                    rows.append({"language": lang, "direction": d, "uid": ex.uid,
                                 **({} if split == "validation" else {"split": split}),
                                 "sentence": ex.surface if d == "to_english" else ex.translation,
                                 "items": [{k: v for k, v in it.items() if k != "context"} for it in items]})
            p = out_dir / (f"{lang}.{d}.jsonl" if split == "validation" else f"{lang}.{d}.{split}.jsonl")
            p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            print(p, len(rows), "sentences", sum(len(r["items"]) for r in rows), "words")


def read_choices(paths):
    """{(model, language, direction, uid): {index: 1-based choice or 0}}"""
    out = {}
    for p in paths:
        for line in Path(p).open(encoding="utf-8"):
            r = json.loads(line)
            out[r["model"], r["language"], r["direction"], r["uid"]] = {int(k): v for k, v in r["choices"].items()}
    return out


def score(out_json, choice_paths):
    picks = read_choices(choice_paths)
    models = sorted({k[0] for k in picks})
    res = {"gate_points": GATE, "models": models, "languages": {}}
    for lang in LANGS:
        train, val, pub, sources_for = setup(lang)
        res["languages"][lang] = {}
        for d in DIRECTIONS:
            counts = ContextCounts.from_examples(train, d)
            n = 0
            tally = {k: 0 for k in ("single", "first", "counting", "ceiling", *models)}
            for ex in val:
                src = sources_for("validation", ex)
                items = {it["index"]: it for it in choice_items(ex, src, d)}
                if d == "to_english":
                    c7 = _c7(src["to_english"]["train"])
                    words = [(i, w, lexical_gloss(g)) for i, (w, g) in enumerate(zip(ex.igt_words, ex.igt_glosses))]
                    words = [(i, w, g) for i, w, g in words if g]
                    ok = lambda c, g: right(c, g)  # noqa: E731
                    single = lambda i, w: combined_lookup(c7, pub.published, w)  # noqa: E731
                else:
                    r7 = _r7(src["from_english"]["train"])
                    pr = pub.published.reverse()
                    words = [(i, w, gold_from_english(ex, w)) for i, w in enumerate(ex.translation.split())]
                    words = [(i, w, g) for i, w, g in words if g]
                    ok = lambda c, g: hit(c, g[1])  # noqa: E731
                    single = lambda i, w: combined_reverse(r7, pr, english_tokens(w)[0] if english_tokens(w) else w)  # noqa: E731
                for i, w, g in words:
                    n += 1
                    tally["single"] += ok(single(i, w), g)
                    it = items.get(i)
                    if not it:
                        continue
                    cands = it["candidates"]
                    tally["first"] += ok(cands[0], g)
                    tally["counting"] += ok(cands[counts.choose(cands, it["context"])], g)
                    tally["ceiling"] += any(ok(c, g) for c in cands)
                    for m in models:
                        k = picks.get((m, lang, d, ex.uid), {}).get(i, 1)
                        tally[m] += bool(k) and ok(cands[k - 1], g)
            pct = {k: round(100 * v / n, 1) for k, v in tally.items()}
            best_single = max(pct["single"], pct["first"])
            res["languages"][lang][d] = {"words": n, "percent": pct, "best_single": best_single,
                                         "gate": {k: pct[k] - best_single >= GATE for k in ("counting", *models)}}
            print(lang, d, n, pct, "gate:", res["languages"][lang][d]["gate"], flush=True)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "items":
        extra = [a.split(",") for a in sys.argv[3:6]]
        write_items(sys.argv[2], *extra)
    else:
        score(sys.argv[2], sys.argv[3:])
