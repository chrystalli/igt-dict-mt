"""Silver glosses from an LLM (Gemma 4 E4B-it) given the human seed as examples.

For each sentence the model sees format instructions and the ``--k`` seed sentences nearest to it by
chrF on the text (their text, translation and gold ``GLOSS(segment)`` analysis), then the sentence,
with its translation or without. With a seed of 0 it sees the instructions only (no example from the
language). Decoding is greedy, with thinking off.

An output must have one glossed word per word of the sentence, and its segments must spell the
sentence. If it does not, the model is told so and tries once more; if it still fails, a lookup
of the seed's analyses (most frequent per word, ``?`` for unknown words) stands in, marked
``fallback: lookup``.

Runs in its own venv (Gemma 4 needs transformers >= 5.5; the training venv has 4.31):

    <python of a venv with transformers 5.5+> scripts/gloss_gemma.py --language warlpiri --seed-size 50 \\
        --weights <gemma snapshot dir> --out-dir data/silver/glosses
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("IGT_DICT_MT_ROOT", str(ROOT))  # configs come from this checkout, not the working folder

from igt_dict_mt.data.examples import Example  # noqa: E402
from igt_dict_mt.glossing import (  # noqa: E402
    GLOTTOLOG_NAMES, glossing_jobs, human_seeds, seed_target, spells, split_interleaved,
)
from igt_dict_mt.io import read_jsonl, write_json  # noqa: E402
from igt_dict_mt.text import is_punct_token, strip_boundaries  # noqa: E402

SEED_SIZES = (50, 100, 200)
SEED_RNG = 12345

INSTRUCTIONS = (
    "You are a field linguist writing interlinear glosses for {lang}. Gloss every word of the text, in order. "
    "Split each word into its morphemes and write each morpheme as GLOSS(segment): its gloss, then the morpheme "
    "itself in parentheses. Join the morphemes of one word with - (use = before a clitic), and separate words "
    "with single spaces. Glosses are English words for meanings (join a several-word meaning with dots, as in "
    "be.necessary) and Leipzig-style labels in capitals for grammatical morphemes (PL, ERG, 3SG, PST). The "
    "segments of each word must spell that word exactly, and there must be one glossed word per word of the "
    "text. Write only the glossed line."
)
FORMAT_EXAMPLE = "Text: The dogs barked.\nOutput: the(The) dog(dog)-PL(s) bark(bark)-PST(ed)"
RETRY = ("That line does not keep the words of the text: it needs exactly {n} glossed words, one per word, and "
         "the segments must spell each word exactly. Write the glossed line again.")
# Combined glossers: ByT5's segmentation is given and kept (K1), with
# ByT5's glosses and the seed lookup's shown as hints (K2).
SLOT_EXTRA = (" The segments of the text are given after Segments: keep them exactly as given, in order, and write "
              "a gloss for each segment.")
HINT_EXTRA = (" Hints may follow, giving for some words a gloss from another glosser and from a word list: they may "
              "be wrong, so use them only where they fit.")
SLOT_RETRY = ("That line does not keep the given segments. Write exactly these segments, in this order, each with its "
              "gloss: {given}")


# --------------------------------------------------------------------------- pure helpers (tested)

def words_of(surface: str) -> list[str]:
    return [w for w in surface.split() if not is_punct_token(w)]


def first_line(text: str) -> str:
    """The glossed line from a reply: drop code fences, an ``Output:`` prefix, and anything after the first line."""
    lines = [l.strip() for l in text.strip().strip("`").splitlines() if l.strip() and not l.strip().startswith("```")]
    line = lines[0] if lines else ""
    return re.sub(r"^(Output|Glossed line)\s*:\s*", "", line, flags=re.I)


def valid(surface: str, line: str) -> bool:
    seg, gl = split_interleaved(line)
    return len(seg.split()) == len(words_of(surface)) == len(gl.split()) and spells(surface, seg)


def user_message(lang: str, examples: list[Example], targets: dict[str, str], surface: str,
                 translation: str | None) -> str:
    parts = []
    if not examples:
        parts.append("Format example (English, for the format only):\n" + FORMAT_EXAMPLE)
    for i, e in enumerate(examples, 1):
        parts.append(f"Example {i}\nText: {e.surface}\nTranslation: {e.translation}\nOutput: {targets[e.uid]}")
    tail = f"Now gloss this {lang} text.\nText: {' '.join(surface.split())}"
    if translation:
        tail += f"\nTranslation: {' '.join(translation.split())}"
    parts.append(tail + "\nOutput:")
    return "\n\n".join(parts)


def given_segmentation(surface: str, segmentation: str) -> str:
    """One segmented word per word of ``surface``, from another glosser's ``segmentation``: its word where that
    spells the text's word, the text's word unsegmented otherwise (or everywhere, when the word counts differ)."""
    words = words_of(surface)
    seg = [w for w in segmentation.split() if not is_punct_token(w)]
    if len(seg) != len(words):
        return " ".join(words)
    return " ".join(s if spells(w, s) else w for w, s in zip(words, seg))


def valid_slots(given: str, line: str) -> bool:
    """The reply writes exactly the given segments (case and punctuation at word edges aside), one glossed word per
    given word."""
    seg, gl = split_interleaved(line)
    g = given.split()
    norm = lambda w: w.strip(".,;:!?\"“”«»()[]").lower()   # noqa: E731
    return [norm(s) for s in seg.split()] == [norm(s) for s in g] and len(gl.split()) == len(g)


def hint_text(surface: str, given: str, other_glosses: str | None, lookup: "Lookup") -> str:
    """``word: glosser X; word list Y`` for each word that has a hint (ByT5's gloss when its words line up; the
    seed's most frequent analysis)."""
    words, segs = words_of(surface), given.split()
    other = other_glosses.split() if other_glosses else []
    other = other if len(other) == len(words) else []
    out = []
    for i, (w, s) in enumerate(zip(words, segs)):
        parts = []
        if other and other[i] not in ("?", ""):
            parts.append(f"glosser {other[i]}")
        item = lookup.table.get(Lookup.key(w))
        if item is not None:
            parts.append(f"word list {split_interleaved(item)[1]}")
        if parts:
            out.append(f"{s}: " + "; ".join(parts))
    return "; ".join(out)


def user_message_slots(lang: str, examples: list[Example], targets: dict[str, str], surface: str,
                       translation: str | None, given: str, hints: str | None = None) -> str:
    """As :func:`user_message`, with each example's segments and the given segments (and hints) of the text."""
    parts = []
    if not examples:
        parts.append("Format example (English, for the format only):\nText: The dogs barked.\nSegments: The dog-s bark-ed"
                     "\nOutput: the(The) dog(dog)-PL(s) bark(bark)-PST(ed)")
    for i, e in enumerate(examples, 1):
        parts.append(f"Example {i}\nText: {e.surface}\nTranslation: {e.translation}\n"
                     f"Segments: {split_interleaved(targets[e.uid])[0]}\nOutput: {targets[e.uid]}")
    tail = f"Now gloss this {lang} text.\nText: {' '.join(surface.split())}"
    if translation:
        tail += f"\nTranslation: {' '.join(translation.split())}"
    tail += f"\nSegments: {given}"
    if hints:
        tail += f"\nHints (may be wrong): {hints}"
    parts.append(tail + "\nOutput:")
    return "\n\n".join(parts)


def nearest(surface: str, pool: list[Example], k: int) -> list[Example]:
    """The ``k`` pool sentences with the highest chrF against ``surface`` (ties by uid)."""
    if not pool or k <= 0:
        return []
    from sacrebleu.metrics import CHRF

    chrf = CHRF()
    scored = sorted(pool, key=lambda e: (-chrf.sentence_score(e.surface, [surface]).score, e.uid))
    return scored[:k]


class Lookup:
    """Most frequent seed analysis per word (lower-cased, edge punctuation stripped); ``?`` when unknown."""

    def __init__(self, seed: list[Example]):
        table: dict[str, Counter] = defaultdict(Counter)
        for e in seed:
            t = seed_target(e)
            if t is None:
                continue
            for w, item in zip(e.igt_words, t.split()):
                table[self.key(w)][item] += 1
        self.table = {w: c.most_common(1)[0][0] for w, c in table.items()}

    @staticmethod
    def key(word: str) -> str:
        return strip_boundaries(word).strip(".,;:!?\"“”«»()[]").lower()

    def line(self, surface: str) -> str:
        out = []
        for w in words_of(surface):
            item = self.table.get(self.key(w))
            if item is None:
                out.append(f"?({w})")
            else:   # the seed's analysis, with its segments respelled from this occurrence when they spell it
                seg, gl = split_interleaved(item)
                out.append(item if spells(w, seg) else f"{gl.replace('-', '.').replace('=', '.')}({w})")
        return " ".join(out)


def split_on_oom(generate, batch: list, oom: type[BaseException], free=lambda: None, splits: list | None = None) -> list:
    """``generate(batch)``; when it raises ``oom``, free memory and run the two halves instead (recursively), so a
    batch of the longest prompts can still finish. A single item that still raises re-raises. ``splits`` collects
    the size of every batch that was split (for the manifest)."""
    try:
        return generate(batch)
    except oom:
        if len(batch) == 1:
            raise
    free()   # outside the except block, so the failed call's tensors are already released
    if splits is not None:
        splits.append(len(batch))
    half = len(batch) // 2
    return (split_on_oom(generate, batch[:half], oom, free, splits)
            + split_on_oom(generate, batch[half:], oom, free, splits))


# --------------------------------------------------------------------------- main

def load_splits(splits_dir: Path, language: str) -> dict[str, list[Example]]:
    return {s: [Example.from_dict(d) for d in read_jsonl(splits_dir / language / f"{s}.jsonl.gz")]
            for s in ("train", "validation", "test")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", required=True, choices=["warlpiri", "japhug"])
    ap.add_argument("--seed-size", required=True, choices=["0"] + [str(n) for n in SEED_SIZES] + ["full"])
    ap.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--weights", required=True, help="local Gemma 4 E4B-it snapshot directory")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-memory-fraction", type=float, default=0.7)
    ap.add_argument("--limit", type=int, help="gloss only the first N jobs (testing)")
    ap.add_argument("--segmentation-from", type=Path,
                    help="combined glosser K1: another glosser's <setting>/<language>.jsonl (ByT5, same seed); its "
                         "segmentation is given and kept")
    ap.add_argument("--hints", action="store_true", help="combined glosser K2: K1 plus that glosser's glosses and the "
                                                         "seed lookup's as hints")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.hints and not args.segmentation_from:
        ap.error("--hints needs --segmentation-from")
    if args.segmentation_from and args.seed_size in ("0", "full"):
        ap.error("combined glossers use the seeds of 50, 100 or 200")
    mode = "k2" if args.hints else "k1" if args.segmentation_from else "gemma"

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device.startswith("cuda") and args.gpu_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, 0)
    lang = GLOTTOLOG_NAMES[args.language]
    splits = load_splits(args.splits_dir, args.language)
    train = splits["train"]
    if args.seed_size == "full":
        seed = sorted(e.uid for e in train if e.aligned)
    elif args.seed_size == "0":
        seed = []
    else:
        seed = human_seeds(train, SEED_SIZES, seed=SEED_RNG)[int(args.seed_size)]
    by_uid = {e.uid: e for e in train}
    pool = [by_uid[u] for u in seed]
    targets = {e.uid: seed_target(e) for e in pool}
    lookup = Lookup(pool)

    jobs = glossing_jobs(splits, seed, gloss_train=args.seed_size != "full",
                         eval_kinds=("without",) if args.seed_size == "full" else ("with", "without"))
    if args.limit:
        jobs = jobs[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.weights)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.weights, dtype=torch.bfloat16).to(args.device).eval()
    other = {}
    if args.segmentation_from:
        for line in args.segmentation_from.open(encoding="utf-8"):
            d = json.loads(line)
            other[(d["split"], d["uid"], d["translation_in_prompt"])] = d
        src_seed = json.loads(args.segmentation_from.with_name(f"{args.language}.manifest.json").read_text(encoding="utf-8"))
        assert str(src_seed.get("seed_size")) == args.seed_size, "the other glosser must use the same seed"
    system = INSTRUCTIONS.format(lang=lang) + (SLOT_EXTRA if mode != "gemma" else "") + (HINT_EXTRA if mode == "k2" else "")
    for j in jobs:
        ex = nearest(j["surface"], pool, args.k)
        tr = j["translation"] if j["with_translation"] else None
        if mode == "gemma":
            msg = user_message(lang, ex, targets, j["surface"], tr)
        else:
            d = other.get((j["split"], j["uid"], j["with_translation"]))
            if d is None:
                raise SystemExit(f"{args.segmentation_from}: no {j['split']} row for {j['uid']} "
                                 f"(translation_in_prompt={j['with_translation']})")
            j["given"] = given_segmentation(j["surface"], d["segmentation"])
            raw = [w for w in d["segmentation"].split() if not is_punct_token(w)]
            g = j["given"].split()
            j["given_replaced"] = sum(x != y for x, y in zip(g, raw)) if len(raw) == len(g) else len(g)
            hints = hint_text(j["surface"], j["given"], d["glosses"], lookup) if mode == "k2" else None
            msg = user_message_slots(lang, ex, targets, j["surface"], tr, j["given"], hints)
        j["messages"] = [{"role": "system", "content": system}, {"role": "user", "content": msg}]

    def ok(j: dict, line: str) -> bool:
        return valid(j["surface"], line) if mode == "gemma" else valid_slots(j["given"], line)

    def generate_batch(batch_msgs: list[list[dict]]) -> list[tuple[str, bool]]:
        enc = tok.apply_chat_template(batch_msgs, add_generation_prompt=True, enable_thinking=False,
                                      padding=True, return_tensors="pt", return_dict=True).to(args.device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=False, max_new_tokens=args.max_new_tokens)
        new = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        hit = [(row != tok.pad_token_id).sum().item() >= args.max_new_tokens for row in new]
        return list(zip(texts, hit))

    oom_splits: list[int] = []

    def generate(batch_msgs: list[list[dict]]) -> list[tuple[str, bool]]:
        return split_on_oom(generate_batch, batch_msgs, torch.OutOfMemoryError, torch.cuda.empty_cache, oom_splits)

    t0 = time.time()
    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i]["messages"][1]["content"]))
    for b in range(0, len(order), args.batch_size):
        chunk = [jobs[i] for i in order[b: b + args.batch_size]]
        for j, (text, hit) in zip(chunk, generate([j["messages"] for j in chunk])):
            j["reply1"], j["hit"], j["attempts"] = text, hit, 1
        retry = [j for j in chunk if not ok(j, first_line(j["reply1"]))]
        if retry:
            msgs = [j["messages"] + [{"role": "assistant", "content": first_line(j["reply1"])},
                                     {"role": "user", "content": (RETRY.format(n=len(words_of(j["surface"])))
                                                                  if mode == "gemma" else SLOT_RETRY.format(given=j["given"]))}]
                    for j in retry]
            for j, (text, hit) in zip(retry, generate(msgs)):
                j["reply2"], j["hit"], j["attempts"] = text, j["hit"] or hit, 2
        print(f"glossed {min(b + args.batch_size, len(order))}/{len(order)} ({time.time() - t0:.0f} s)", flush=True)

    setting = f"{mode}_n{args.seed_size}"
    out_dir = args.out_dir / setting
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, fallbacks = [], Counter()
    for j in jobs:
        line = first_line(j.get("reply2", j["reply1"]))
        fallback = None
        if not ok(j, line):
            line, fallback = lookup.line(j["surface"]), "lookup"
        fallbacks[f"attempts={j['attempts']},fallback={fallback}"] += 1
        seg, gl = split_interleaved(line)
        if mode != "gemma" and fallback is None:
            seg = j["given"]   # the given segments as written (the reply may change their case)
        rows.append({"uid": j["uid"], "split": j["split"], "translation_in_prompt": j["with_translation"],
                     "glosser": setting, "output": line, "segmentation": seg, "glosses": gl,
                     "attempts": j["attempts"], "fallback": fallback, "hit_max_new_tokens": j["hit"],
                     "segmentation_spells_sentence": spells(j["surface"], seg),
                     **({"given": j["given"], "replies": [first_line(j["reply1"])] + ([first_line(j["reply2"])] if "reply2" in j else [])}
                        if mode != "gemma" else {})})
    rows.sort(key=lambda r: (r["split"], r["uid"], not r["translation_in_prompt"]))
    with (out_dir / f"{args.language}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {
        "glosser": setting, "language": args.language, "model": "google/gemma-4-E4B-it",
        "weights": Path(args.weights).name, "transformers": transformers.__version__,
        "seed_size": args.seed_size, "seed_rng": SEED_RNG,
        "seed_uids_sha256": hashlib.sha256("\n".join(sorted(seed)).encode()).hexdigest(),
        "k_examples": args.k, "instructions": system, "retry": RETRY if mode == "gemma" else SLOT_RETRY,
        "combined": ({"mode": mode, "segmentation_from": str(args.segmentation_from.relative_to(ROOT)) if args.segmentation_from.is_relative_to(ROOT) else str(args.segmentation_from),
                      "segmentation_from_sha256": hashlib.sha256(args.segmentation_from.read_bytes()).hexdigest(),
                      "given_words": sum(len(j["given"].split()) for j in jobs),
                      "given_words_left_unsegmented": sum(j["given_replaced"] for j in jobs)}
                     if mode != "gemma" else None),
        "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "enable_thinking": False},
        "batch_size": args.batch_size, "batches_split_after_oom": oom_splits,
        "jobs": len(rows), "outcomes": dict(fallbacks),
        "hit_max_new_tokens": sum(r["hit_max_new_tokens"] for r in rows),
        "seconds": round(time.time() - t0, 1),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if args.device.startswith("cuda") else None,
    }
    write_json(out_dir / f"{args.language}.manifest.json", manifest)
    print(json.dumps(manifest | {"instructions": "...", "retry": "..."}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
