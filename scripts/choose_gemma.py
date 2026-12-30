"""A language model chooses one candidate per word, in context.

Reads the items written by ``scripts/stage3_choosers.py items`` (validation sentences, each with its words and up to
five ranked candidates) and, for each sentence, asks the model to pick one candidate per word, or none, seeing the
sentence and the ``--k`` most similar training sentences (chrF on the side the model reads) with their word meanings.
Into English the English translation of the sentence is never shown (it is what is being translated to); from English
the target sentence is never shown. Greedy decoding; one retry when the answer does not cover every word; then the
ranking's first. Runs in a venv with transformers >= 5.5 (Gemma 4):

    python scripts/choose_gemma.py --items <dir>/<language>.<direction>.jsonl --weights <snapshot> --model gemma4-e4b \\
        --out <dir>/choices.<model>.<language>.<direction>.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gloss_gemma import GLOTTOLOG_NAMES, nearest, split_on_oom  # noqa: E402

from igt_dict_mt.data.examples import Example  # noqa: E402
from igt_dict_mt.glosses import lexical_gloss  # noqa: E402
from igt_dict_mt.io import read_jsonl, sha256_file, write_json  # noqa: E402
from igt_dict_mt.lexicon import fold_of  # noqa: E402

FOLDS = 10

NAMES = {**GLOTTOLOG_NAMES, "kalamang": "Kalamang", "sanzhi": "Sanzhi Dargwa", "palula": "Palula", "fwe": "Fwe",
         "ulwa": "Ulwa"}
SYSTEM = {
    "to_english": ("You help translate {lang} into English. For each numbered {lang} word of a sentence, choose the "
                   "English meaning that fits this sentence from the word's numbered candidates. Answer with one line "
                   "per word, in the form 'word number: candidate number', and nothing else. Answer 0 when no "
                   "candidate fits."),
    "from_english": ("You help translate English into {lang}. For each numbered English word of a sentence, choose the "
                     "{lang} word that fits this sentence from its numbered candidates. Answer with one line per word, in "
                     "the form 'word number: candidate number', and nothing else. Answer 0 when no candidate fits."),
}
RETRY = "Please answer for every word, numbers 1 to {n}, one line each, in the form 'word number: candidate number'."


def meanings(e: Example) -> str:
    pairs = [f"{w} = {lexical_gloss(g)}" for w, g in zip(e.igt_words, e.igt_glosses) if lexical_gloss(g)]
    return "; ".join(pairs)


def user_message(row: dict, examples: list[Example], lang: str) -> str:
    d = row["direction"]
    parts = ["Examples from the same language, with the meaning of each word:"]
    for e in examples:
        if d == "to_english":
            parts.append(f"{lang}: {e.surface}\nEnglish: {e.translation}\nWord meanings: {meanings(e)}")
        else:
            parts.append(f"English: {e.translation}\n{lang}: {e.surface}\nWord meanings: {meanings(e)}")
    head = f"{lang} sentence" if d == "to_english" else "English sentence"
    lines = [f"{j + 1}. {it['word']}: " + " ".join(f"({c + 1}) {x}" for c, x in enumerate(it["candidates"]))
             for j, it in enumerate(row["items"])]
    parts.append(f"{head}: {row['sentence']}\nWords and candidates:\n" + "\n".join(lines) + "\nAnswer:")
    return "\n\n".join(parts)


ANSWER = re.compile(r"^\s*(\d+)\s*[:.)-]\s*(.+?)\s*$")


def parse(text: str, row: dict) -> dict[int, int] | None:
    """{item position: candidate (1-based) or 0} when every word has a valid answer, else None. An answer is the
    candidate's number (``2``, ``(2)``) or the candidate itself written out (``tamatko``), as the model sometimes does."""
    got = {}
    for line in text.splitlines():
        m = ANSWER.match(line)
        if not m:
            continue
        j, ans = int(m.group(1)) - 1, m.group(2).strip().strip("()").strip()
        if not 0 <= j < len(row["items"]):
            continue
        cands = row["items"][j]["candidates"]
        if ans.isdigit() and 0 <= int(ans) <= len(cands):
            got.setdefault(j, int(ans))
        elif ans.lower() in [c.lower() for c in cands]:
            got.setdefault(j, [c.lower() for c in cands].index(ans.lower()) + 1)
    return got if len(got) == len(row["items"]) else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--model", required=True, help="name recorded with the choices")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-memory-fraction", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device.startswith("cuda") and args.gpu_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, 0)

    rows = [json.loads(l) for l in args.items.open(encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    lang_key, direction = rows[0]["language"], rows[0]["direction"]
    assert all(r["language"] == lang_key and r["direction"] == direction for r in rows)
    lang = NAMES[lang_key]
    train = [e for e in (Example.from_dict(d) for d in read_jsonl(Path(args.splits_dir) / lang_key / "train.jsonl.gz")) if e.aligned]
    back = {e.uid: e for e in train}
    # the side the model reads: the source sentence into English, the English translation from English
    pool = train if direction == "to_english" else [Example.from_dict({**e.to_dict(), "surface": e.translation}) for e in train]
    fold = {e.uid: fold_of(e, FOLDS) for e in train}
    for r in rows:
        # a training sentence sees examples from the other folds only, as its candidates were made
        own = fold[r["uid"]] if r.get("split") == "train" else None
        cand = [e for e in pool if own is None or fold[e.uid] != own]
        ex = [back[e.uid] for e in nearest(r["sentence"], cand, args.k)]
        r["example_uids"] = [e.uid for e in ex]
        r["messages"] = [{"role": "system", "content": SYSTEM[direction].format(lang=lang)},
                         {"role": "user", "content": user_message(r, ex, lang)}]

    tok = AutoTokenizer.from_pretrained(args.weights)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.weights, dtype=torch.bfloat16).to(args.device).eval()

    def generate_batch(batch):
        enc = tok.apply_chat_template(batch, add_generation_prompt=True, enable_thinking=False, padding=True,
                                      return_tensors="pt", return_dict=True).to(args.device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=False, max_new_tokens=args.max_new_tokens)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def generate(batch):
        return split_on_oom(generate_batch, batch, torch.OutOfMemoryError, torch.cuda.empty_cache)

    t0 = time.time()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["messages"][1]["content"]))
    for b in range(0, len(order), args.batch_size):
        chunk = [rows[i] for i in order[b: b + args.batch_size]]
        for r, text in zip(chunk, generate([r["messages"] for r in chunk])):
            r["reply1"], r["parsed"] = text, parse(text, r)
        retry = [r for r in chunk if r["parsed"] is None]
        if retry:
            msgs = [r["messages"] + [{"role": "assistant", "content": r["reply1"]},
                                     {"role": "user", "content": RETRY.format(n=len(r["items"]))}] for r in retry]
            for r, text in zip(retry, generate(msgs)):
                r["reply2"], r["parsed"] = text, parse(text, r)
        print(f"{min(b + args.batch_size, len(rows))}/{len(rows)} sentences, {time.time() - t0:.0f} s", flush=True)

    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            p = r["parsed"]
            choices = {str(it["index"]): (p[j] if p is not None else 1) for j, it in enumerate(r["items"])}
            fh.write(json.dumps({"model": args.model, "language": lang_key, "direction": direction, "uid": r["uid"],
                                 **({"split": r["split"]} if "split" in r else {}),
                                 "choices": choices, "fallback": p is None, "example_uids": r["example_uids"],
                                 "reply1": r["reply1"], "reply2": r.get("reply2")}, ensure_ascii=False) + "\n")
    n_fb = sum(r["parsed"] is None for r in rows)
    write_json(args.out.with_suffix(".manifest.json"), {
        "model": args.model, "weights": Path(args.weights).name if Path(args.weights).exists() else args.weights,
        "language": lang_key, "direction": direction, "items": args.items.name, "items_sha256": sha256_file(args.items),
        "examples_per_sentence": args.k, "folds": FOLDS, "system_prompt": SYSTEM[direction].format(lang=lang),
        "retry_prompt": RETRY, "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens,
                                            "batch_size": args.batch_size},
        "sentences": len(rows), "retried": sum("reply2" in r for r in rows), "fell_back_to_first": n_fb,
        "output_sha256": sha256_file(args.out), "seconds": round(time.time() - t0, 1),
        "transformers": transformers.__version__, "torch": torch.__version__,
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if args.device.startswith("cuda") else None,
    })
    print(f"done: {len(rows)} sentences, {n_fb} fell back to the ranking's first, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
