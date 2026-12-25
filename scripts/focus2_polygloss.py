"""Focus 2: silver segmentation and glosses from PolyGloss, zero-shot, for Bible verses.

PolyGloss (lecslab/polygloss-byt5-interleaved-2025-12-28) reads a verse in the low-resource language and its
English translation and writes ``GLOSS(segment)`` for every morpheme. Prompt and decoding follow the
PolyGloss code (github.com/lecs-lab/polygloss at 5eef132): the training template
``src/dataset/polygloss.interleaved.t2sg.prompt`` and ``src/generate.py`` (beam search, 2 beams,
up to 1,024 new bytes). The model loads with transformers' standard T5 class; the repository's
``polygloss_seq2seq.py`` is not run.

Output (one JSON line per verse, plus ``manifest.json``) holds verse text, so write it outside the
repository: two of the Bible texts are CC BY-ND. Finished verses are skipped on a rerun.

``--no-translation`` glosses as a project would gloss new low-resource-language text, without its
translation. PolyGloss's own code (``src/dataset/prepare_dataset.py``, ``_prepare_prompt_fields``)
keeps the template and fills "Translation in English: None" for rows without one; so do we. Write
those glosses to their own ``--out-dir``.

``--redo-truncated`` re-glosses the verses of an existing output that hit ``max_new_tokens`` (use a
larger ``--max-new-tokens``) and rewrites the file with the new rows in place.

    python scripts/focus2_polygloss.py --weights <model dir> --ebible-dir <dir> --out-dir <dir outside the repo>
"""

from __future__ import annotations

import argparse
import json
import re
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("IGT_DICT_MT_ROOT", str(ROOT))  # configs come from this checkout, not the working folder

import focus2_prepare as prep  # noqa: E402
from igt_dict_mt.glossing import split_interleaved  # noqa: E402

MODEL_ID = "lecslab/polygloss-byt5-interleaved-2025-12-28"
CODE_REVISION = "5eef132b5a75e2965074388d47f71c5135ad022a"
PROMPT = ("Predict the glosses and morphological segmentation (in parentheses) for the following text in {lang}.\n"
          "\n"
          "Text in {lang}: {transcription}\n"
          "Translation in {metalang}: {translation}\n"
          "\n"
          "Output: ")
NAMES = {"beami": "Beami", "kamano": "Kamano", "achi": "Achi", "western_apache": "Western Apache"}  # Glottolog names
NO_TRANSLATION = "None"   # PolyGloss's own fill for rows without a translation (metalanguage then "English")


def decode_bytes(ids: list[int]) -> str:
    """ByT5 ids -> text. ``ByT5Tokenizer`` in transformers 4.31 drops non-ASCII bytes when decoding
    ("Jesús" -> "Jess"), so decode directly: ids 3-258 are bytes 0-255; 0-2 are pad, eos, unk."""
    return bytes(i - 3 for i in ids if 3 <= i < 259).decode("utf-8", errors="replace").strip()


def encode_bytes(text: str) -> list[int]:
    return [b + 3 for b in text.encode("utf-8")] + [1]


def _letters(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def check(verse: str, segmentation: str) -> dict:
    return {
        "same_word_count": len(segmentation.split()) == len(verse.split()),
        "segmentation_spells_verse": _letters(segmentation) == _letters(verse),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="local copy of the PolyGloss model")
    ap.add_argument("--ebible-dir", required=True)
    ap.add_argument("--splits", default=str(ROOT / "data" / "focus2" / "splits.json"))
    ap.add_argument("--split", action="append", help="split(s) to gloss (default: train)")
    ap.add_argument("--languages", help="comma-separated (default: all four)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-beams", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, help="first N verses per language (testing)")
    ap.add_argument("--no-translation", action="store_true",
                    help='gloss without the translation ("Translation in English: None"), as for new text')
    ap.add_argument("--redo-truncated", action="store_true",
                    help="re-gloss verses of the existing output that hit max_new_tokens, and replace them")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    import torch
    from transformers import T5ForConditionalGeneration

    out = Path(args.out_dir).resolve()
    if ROOT.resolve() in out.parents or out == ROOT.resolve():
        raise SystemExit("--out-dir must be outside the repository: the output holds verse text")
    out.mkdir(parents=True, exist_ok=True)
    weights = Path(args.weights)
    revision = ((weights / "REVISION").read_text().strip() if (weights / "REVISION").exists()
                else weights.name if re.fullmatch(r"[0-9a-f]{40}", weights.name) else "unknown")  # HF snapshot dir
    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    edir = Path(args.ebible_dir)
    vref, eng = prep.read_lines(edir / "vref.txt"), prep.read_lines(edir / prep.ENGLISH)
    langs = args.languages.split(",") if args.languages else list(prep.LANGUAGES)
    wanted = args.split or ["train"]

    model = T5ForConditionalGeneration.from_pretrained(weights).to(args.device).eval()
    manifest = {"model": MODEL_ID, "model_revision": revision, "code_revision": CODE_REVISION,
                "prompt": PROMPT, "decoding": {"num_beams": args.num_beams, "max_new_tokens": args.max_new_tokens,
                                               "do_sample": False, "dtype": "float32"},
                "splits": wanted, "translation_in_prompt": not args.no_translation, "languages": {}}
    if (out / "manifest.json").exists():
        old = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if old.get("translation_in_prompt", True) != (not args.no_translation):
            raise SystemExit(f"{out} holds glosses made with translation_in_prompt={old.get('translation_in_prompt', True)}")
        manifest["splits"] = sorted(set(old.get("splits", [])) | set(wanted))
    t_all = time.time()
    for lang in langs:
        units, _ = prep.align(vref, eng, prep.read_lines(edir / prep.LANGUAGES[lang]["file"]))
        by_ref = {prep.ref_label(u): u for u in units}
        todo = [(s, r) for s in wanted for r in splits["languages"][lang][s]]
        if args.limit:
            todo = todo[: args.limit]
        path = out / f"{lang}.jsonl"
        done, existing = set(), []
        if path.exists():
            existing = [json.loads(line) for line in path.open(encoding="utf-8")]
            done = {(d["split"], d["ref"]) for d in existing}
        if args.redo_truncated:
            todo = [(d["split"], d["ref"]) for d in existing if d["hit_max_new_tokens"]]
        else:
            todo = [t for t in todo if t not in done]
        items = []
        for s, r in todo:
            u = by_ref[r]
            verse = " ".join(u["target"].split())
            english = " ".join(u["english"].split())
            prompt = PROMPT.format(lang=NAMES[lang], transcription=verse, metalang="English",
                                   translation=NO_TRANSLATION if args.no_translation else english)
            items.append((s, r, verse, " ".join(u["english"].split()), encode_bytes(prompt)))
        items.sort(key=lambda x: len(x[4]))   # similar lengths per batch: less padding
        t0 = time.time()
        new_rows: dict[tuple[str, str], dict] = {}
        target = path.with_suffix(".redo.jsonl") if args.redo_truncated else path
        with target.open("w" if args.redo_truncated else "a", encoding="utf-8") as fh:
            for b in range(0, len(items), args.batch_size):
                batch = items[b: b + args.batch_size]
                width = max(len(x[4]) for x in batch)
                ids = torch.tensor([x[4] + [0] * (width - len(x[4])) for x in batch], device=args.device)
                mask = (ids != 0).long()
                with torch.no_grad():
                    gen = model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                                         num_beams=args.num_beams, max_new_tokens=args.max_new_tokens)
                for (s, r, verse, english, _), g in zip(batch, gen.tolist()):
                    raw = decode_bytes(g)
                    seg, gl = split_interleaved(raw)
                    row = {"language": lang, "split": s, "ref": r, "verse": verse, "english": english,
                           "translation_in_prompt": not args.no_translation, "max_new_tokens": args.max_new_tokens,
                           "output": raw, "segmentation": seg, "glosses": gl,
                           "hit_max_new_tokens": len(g) - 1 >= args.max_new_tokens, **check(verse, seg)}
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    new_rows[(s, r)] = row
                fh.flush()
                print(f"{lang}: {min(b + args.batch_size, len(items))}/{len(items)} verses, "
                      f"{time.time() - t0:.0f} s", flush=True)
        if args.redo_truncated:
            merged = [new_rows.get((d["split"], d["ref"]), d) for d in existing]
            with path.open("w", encoding="utf-8") as fh:
                for d in merged:
                    fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            target.unlink()
            manifest.setdefault("redone_truncated", {})[lang] = {
                "verses": len(new_rows), "max_new_tokens": args.max_new_tokens,
                "still_truncated": sum(r["hit_max_new_tokens"] for r in new_rows.values())}
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        manifest["languages"][lang] = {
            "verses": len(rows),
            "by_split": {sp: sum(r["split"] == sp for r in rows) for sp in sorted({r["split"] for r in rows})},
            "segmentation_spells_verse": sum(r["segmentation_spells_verse"] for r in rows),
            "same_word_count": sum(r["same_word_count"] for r in rows),
            "hit_max_new_tokens": sum(r["hit_max_new_tokens"] for r in rows),
            "seconds_this_run": round(time.time() - t0, 1),
        }
        print(f"{lang}: {manifest['languages'][lang]}", flush=True)
    manifest["seconds_this_run"] = round(time.time() - t_all, 1)
    if args.device.startswith("cuda"):
        manifest["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
