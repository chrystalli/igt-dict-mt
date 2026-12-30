"""Silver glosses from ByT5-base trained on a human seed only.

``google/byt5-base`` (never trained on IGT) is fine-tuned on the gold analyses of the seed's sentences
in PolyGloss's ``GLOSS(segment)`` format and prompt. Every seed sentence is shown twice, with its
translation and with "Translation in English: None", so one model glosses both ways. 10% of the seed
is held out for early stopping on loss, by whole duplicate groups, so no near-copy of a held-out sentence is fitted. The model then glosses the other training sentences (with
their translation) and the validation and test sentences (with and without), and is not saved.

Bytes are encoded and decoded directly: transformers 4.31's ``ByT5Tokenizer`` drops non-ASCII bytes
when decoding.

    python scripts/gloss_byt5.py --language warlpiri --seed-size 50 --out-dir data/silver/glosses
    python scripts/gloss_byt5.py --language japhug --seed-size full --out-dir data/silver/glosses   # test-time glosses only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("IGT_DICT_MT_ROOT", str(ROOT))  # configs come from this checkout, not the working folder

from igt_dict_mt.data.examples import Example  # noqa: E402
from igt_dict_mt.glossing import (  # noqa: E402
    glossing_jobs, human_seeds, polygloss_prompt, seed_target, spells, split_interleaved,
)
from igt_dict_mt.io import read_jsonl, write_json  # noqa: E402

SEED_SIZES = (50, 100, 200)
SEED_RNG = 12345


def encode_bytes(text: str, limit: int) -> list[int]:
    return [b + 3 for b in text.encode("utf-8")][: limit - 1] + [1]


def decode_bytes(ids: list[int]) -> str:
    return bytes(i - 3 for i in ids if 3 <= i < 259).decode("utf-8", errors="replace").strip()


def load_splits(splits_dir: Path, language: str) -> dict[str, list[Example]]:
    return {s: [Example.from_dict(d) for d in read_jsonl(splits_dir / language / f"{s}.jsonl.gz")]
            for s in ("train", "validation", "test")}


def seed_uids(train: list[Example], size: str) -> list[str]:
    if size == "full":
        return sorted(e.uid for e in train if e.aligned)
    return human_seeds(train, SEED_SIZES, seed=SEED_RNG)[int(size)]


def hold_out(pairs: list, share: float = 0.1) -> tuple[list, list]:
    """(dev, fit): whole duplicate groups, in the given order, until dev holds ``share`` of the pairs. Where no two
    pairs share a group this is simply the first ``share`` of them."""
    n_dev = max(1, round(share * len(pairs)))
    held: set = set()
    n = 0
    for e, _ in pairs:
        key = e.uid if e.group is None else e.group
        if n >= n_dev:
            break
        if key not in held:
            held.add(key)
            n += sum((x.uid if x.group is None else x.group) == key for x, _ in pairs)
    dev = [p for p in pairs if (p[0].uid if p[0].group is None else p[0].group) in held]
    fit = [p for p in pairs if (p[0].uid if p[0].group is None else p[0].group) not in held]
    return dev, fit


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", required=True, choices=["warlpiri", "japhug"])
    ap.add_argument("--seed-size", required=True, choices=[str(n) for n in SEED_SIZES] + ["full"])
    ap.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--weights", default="google/byt5-base",
                    help="model id, or its local snapshot directory (offline runs need the directory)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=2, help="micro-batch per forward pass")
    ap.add_argument("--grad-accum", type=int, default=4, help="micro-batches per optimizer step (effective batch = product)")
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--max-input-bytes", type=int, default=1024)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--num-beams", type=int, default=2)
    ap.add_argument("--gpu-memory-fraction", type=float, default=0.7)
    ap.add_argument("--limit", type=int, help="gloss only the first N jobs (testing)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    import torch
    from transformers import T5ForConditionalGeneration

    torch.manual_seed(SEED_RNG)
    rng = random.Random(SEED_RNG)
    if args.device.startswith("cuda") and args.gpu_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, 0)
    splits = load_splits(args.splits_dir, args.language)
    seed = seed_uids(splits["train"], args.seed_size)
    by_uid = {e.uid: e for e in splits["train"]}
    pairs, unusable = [], []
    for uid in seed:
        e = by_uid[uid]
        t = seed_target(e)
        if t is None:
            unusable.append(uid)
            continue
        pairs.append((e, t))
    rng.shuffle(pairs)
    dev, fit = hold_out(pairs)

    def examples(rows):
        out = []
        for e, t in rows:
            for tr in (e.translation, None):
                out.append((encode_bytes(polygloss_prompt(args.language, e.surface, tr), args.max_input_bytes),
                            encode_bytes(t, args.max_new_tokens)))
        return out

    fit_ex, dev_ex = examples(fit), examples(dev)
    model = T5ForConditionalGeneration.from_pretrained(args.weights).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def batches(rows, bs, shuffle):
        idx = list(range(len(rows)))
        if shuffle:
            rng.shuffle(idx)
        for b in range(0, len(idx), bs):
            chunk = [rows[i] for i in idx[b: b + bs]]
            wi, wl = max(len(x) for x, _ in chunk), max(len(y) for _, y in chunk)
            ids = torch.tensor([x + [0] * (wi - len(x)) for x, _ in chunk], device=args.device)
            lab = torch.tensor([y + [-100] * (wl - len(y)) for _, y in chunk], device=args.device)
            yield ids, (ids != 0).long(), lab

    def dev_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
            for ids, mask, lab in batches(dev_ex, args.batch_size, False):
                loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
                tot, n = tot + loss.item() * len(ids), n + len(ids)
        model.train()
        return tot / max(n, 1)

    t0 = time.time()
    best, best_state, bad, history = math.inf, None, 0, []
    model.train()
    for epoch in range(1, args.max_epochs + 1):
        tr = []
        n_batches = math.ceil(len(fit_ex) / args.batch_size)
        for i, (ids, mask, lab) in enumerate(batches(fit_ex, args.batch_size, True), 1):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            (loss / args.grad_accum).backward()
            tr.append(loss.item())
            if i % args.grad_accum == 0 or i == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        dl = dev_loss()
        history.append({"epoch": epoch, "train_loss": round(sum(tr) / len(tr), 4), "dev_loss": round(dl, 4)})
        print(f"epoch {epoch}: train {history[-1]['train_loss']} dev {history[-1]['dev_loss']} "
              f"({time.time() - t0:.0f} s)", flush=True)
        if dl < best - 1e-4:
            best, bad = dl, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    del opt, best_state
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    train_seconds = time.time() - t0

    jobs = glossing_jobs(splits, seed, gloss_train=args.seed_size != "full",
                         eval_kinds=("without",) if args.seed_size == "full" else ("with", "without"))
    if args.limit:
        jobs = jobs[: args.limit]
    for j in jobs:
        j["ids"] = encode_bytes(polygloss_prompt(args.language, j["surface"],
                                                 j["translation"] if j["with_translation"] else None),
                                args.max_input_bytes)
    jobs.sort(key=lambda j: len(j["ids"]))
    setting = f"byt5_n{args.seed_size}"
    out_dir = args.out_dir / setting
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.language}.jsonl"
    t1 = time.time()
    rows = []
    with torch.no_grad():
        for b in range(0, len(jobs), args.eval_batch_size):
            chunk = jobs[b: b + args.eval_batch_size]
            w = max(len(j["ids"]) for j in chunk)
            ids = torch.tensor([j["ids"] + [0] * (w - len(j["ids"])) for j in chunk], device=args.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                gen = model.generate(input_ids=ids, attention_mask=(ids != 0).long(), do_sample=False,
                                     num_beams=args.num_beams, max_new_tokens=args.max_new_tokens)
            for j, g in zip(chunk, gen.tolist()):
                raw = decode_bytes(g)
                seg, gl = split_interleaved(raw)
                rows.append({"uid": j["uid"], "split": j["split"], "translation_in_prompt": j["with_translation"],
                             "glosser": setting, "output": raw, "segmentation": seg, "glosses": gl,
                             "hit_max_new_tokens": len(g) - 1 >= args.max_new_tokens,
                             "segmentation_spells_sentence": spells(j["surface"], seg)})
            print(f"glossed {len(rows)}/{len(jobs)} ({time.time() - t1:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["split"], r["uid"], not r["translation_in_prompt"]))
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {
        "glosser": setting, "language": args.language, "model": "google/byt5-base",
        "weights": Path(args.weights).name if Path(args.weights).exists() else args.weights,
        "seed_size": args.seed_size, "seed_rng": SEED_RNG,
        "seed_uids_sha256": hashlib.sha256("\n".join(sorted(seed)).encode()).hexdigest(),
        "seed_rows_unusable": len(unusable), "fit_rows": len(fit), "dev_rows": len(dev),
        "training": {"lr": args.lr, "batch_size": args.batch_size, "grad_accum": args.grad_accum, "max_epochs": args.max_epochs,
                     "patience": args.patience, "best_dev_loss": round(best, 4), "history": history,
                     "seconds": round(train_seconds, 1)},
        "decoding": {"num_beams": args.num_beams, "max_new_tokens": args.max_new_tokens},
        "jobs": len(rows), "hit_max_new_tokens": sum(r["hit_max_new_tokens"] for r in rows),
        "segmentation_spells_sentence": sum(r["segmentation_spells_sentence"] for r in rows),
        "gloss_seconds": round(time.time() - t1, 1),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if args.device.startswith("cuda") else None,
    }
    write_json(out_dir / f"{args.language}.manifest.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "training"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
