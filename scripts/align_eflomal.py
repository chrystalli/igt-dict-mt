"""Word alignments of the training sentence pairs (no glosses) as a candidate source (igt_dict_mt.candidates, ``aligned``).

    python scripts/align_eflomal.py export <work> [languages...]   # write token files: full training split and
                                                                   # training minus each of the 10 folds
    wsl ~/venvs/eflomal/bin/python scripts/eflomal_wsl.py <work as /mnt/... path>   # align every pair of files
    python scripts/align_eflomal.py collect <work> [languages...]  # intersect links, count, write
                                                                   # data/aligned/<language>.json.gz
    python scripts/align_eflomal.py export_links <work> japhug sanzhi    # every sentence of every split, for the
    python scripts/align_eflomal.py collect_links <work> japhug sanzhi   # placement of gloss items in
                                                                         # r13_interleaved_gloss (an oracle input)
    python scripts/align_eflomal.py --splits data/cap800 --out data/aligned_cap800 train_links <work> [languages...]
        # per-sentence links of the full training run already aligned by ``export``/eflomal (no new alignment):
        # <language>.trainlinks.json.gz, the training target line of r16_aligned_two_step

Source tokens are ``candidates.source_word`` (lower case, no combining marks), English tokens
``candidates.english_tokens``. Only training sentences are aligned; the run for fold k leaves out the training
sentences of fold k (``lexicon.fold_of``, 10 folds), so a training sentence's candidates never come from its own
pair. eflomal has no seed, so the counts are kept as data rather than re-derived.

``export_links`` / ``collect_links`` align every sentence of train, validation and test together and keep the
intersected links per sentence (data/aligned/<language>.links.json.gz: uid -> [[target word, English token], ...]).
They only decide where ``r13_interleaved_gloss`` places the gold gloss items, an oracle input that already holds the
whole gold analysis of the test sentence, so using the test sentences here adds nothing a deployable input could use.
"""
import sys

if {"-h", "--help"} & set(sys.argv[1:]):
    raise SystemExit(print(__doc__))

import gzip
import json
import sys
from pathlib import Path

from igt_dict_mt.candidates import alignment_counts, english_tokens, intersect_links, source_word
from igt_dict_mt.data.examples import Example
from igt_dict_mt.io import read_jsonl
from igt_dict_mt.lexicon import fold_of

LANGS = ("kalamang", "sanzhi", "japhug", "warlpiri", "hausa", "akan")
FOLDS = 10
OUT = Path("data/aligned")
SPLITS_ROOT = "data/splits"  # --splits <root> --out <dir>: align another split folder (e.g. data/cap800)


def train_pairs(lang):
    exs = [Example.from_dict(d) for d in read_jsonl(f"{SPLITS_ROOT}/{lang}/train.jsonl.gz")]
    return [e for e in exs if e.aligned and english_tokens(e.translation)]


def runs(lang):
    train = train_pairs(lang)
    yield "full", train
    for f in range(FOLDS):
        yield f"f{f}", [e for e in train if fold_of(e, FOLDS) != f]


def export(work: Path, langs):
    work.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        for name, exs in runs(lang):
            (work / f"{lang}.{name}.src").write_text(
                "\n".join(" ".join(source_word(w) for w in e.igt_words) for e in exs) + "\n", encoding="utf-8")
            (work / f"{lang}.{name}.trg").write_text(
                "\n".join(" ".join(english_tokens(e.translation)) for e in exs) + "\n", encoding="utf-8")
        print(lang, len(train_pairs(lang)), "training pairs, 11 runs", flush=True)


def collect(work: Path, langs):
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        blocks = {}
        for name, exs in runs(lang):
            read = lambda ext: (work / f"{lang}.{name}.{ext}").read_text(encoding="utf-8").splitlines()
            src, trg, fwd, rev = read("src"), read("trg"), read("fwd"), read("rev")
            assert len(src) == len(trg) == len(fwd) == len(rev) == len(exs), (lang, name)
            to_en, from_en = alignment_counts(src, trg, fwd, rev)
            blocks[name] = {"pairs": len(exs),
                            "to_english": {k: dict(v) for k, v in sorted(to_en.items())},
                            "from_english": {k: dict(v) for k, v in sorted(from_en.items())}}
        data = {"language": lang, "aligner": "eflomal 2.0.0, default settings, intersection of both directions",
                "source_tokens": "candidates.source_word", "english_tokens": "candidates.english_tokens",
                "splits": SPLITS_ROOT, "fold_count": FOLDS, "full": blocks["full"],
                "folds": {str(f): blocks[f"f{f}"] for f in range(FOLDS)}}
        with gzip.open(OUT / f"{lang}.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
        print(lang, "source words", len(data["full"]["to_english"]), "->", OUT / f"{lang}.json.gz", flush=True)


SPLITS = ("train", "validation", "test")


def all_pairs(lang):
    out = []
    for split in SPLITS:
        exs = [Example.from_dict(d) for d in read_jsonl(f"data/splits/{lang}/{split}.jsonl.gz")]
        out += [e for e in exs if e.aligned and english_tokens(e.translation)]
    return out


def export_links(work: Path, langs):
    work.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        exs = all_pairs(lang)
        (work / f"{lang}.links.src").write_text(
            "\n".join(" ".join(source_word(w) for w in e.igt_words) for e in exs) + "\n", encoding="utf-8")
        (work / f"{lang}.links.trg").write_text(
            "\n".join(" ".join(english_tokens(e.translation)) for e in exs) + "\n", encoding="utf-8")
        (work / f"{lang}.links.uids").write_text("\n".join(e.uid for e in exs) + "\n", encoding="utf-8")
        print(lang, len(exs), "sentence pairs (all splits)", flush=True)


def collect_links(work: Path, langs):
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        read = lambda ext: (work / f"{lang}.links.{ext}").read_text(encoding="utf-8").splitlines()
        uids, fwd, rev = read("uids"), read("fwd"), read("rev")
        exs = all_pairs(lang)
        assert uids == [e.uid for e in exs] and len(fwd) == len(rev) == len(exs), lang
        links = {}
        for e, f, r in zip(exs, fwd, rev):
            n_src, n_en = len(e.igt_words), len(english_tokens(e.translation))
            links[e.uid] = [[i, j] for i, j in intersect_links(f, r) if i < n_src and j < n_en]
        data = {"language": lang, "aligner": "eflomal 2.0.0, default settings, intersection of both directions",
                "splits": list(SPLITS), "source_tokens": "candidates.source_word of igt_words",
                "english_tokens": "candidates.english_tokens of translation", "sentences": len(links),
                "links": links}
        with gzip.open(OUT / f"{lang}.links.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
        print(lang, len(links), "sentences,", sum(map(len, links.values())), "links ->",
              OUT / f"{lang}.links.json.gz", flush=True)


def train_links(work: Path, langs):
    """Links of each training pair from the ``full`` run, plus each source token's most often aligned English token
    (for validation and test lines, which only enter the validation loss)."""
    from collections import Counter

    OUT.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        read = lambda ext: (work / f"{lang}.full.{ext}").read_text(encoding="utf-8").splitlines()
        src, trg, fwd, rev = read("src"), read("trg"), read("fwd"), read("rev")
        exs = train_pairs(lang)
        assert len(src) == len(fwd) == len(rev) == len(exs), lang
        assert src == [" ".join(source_word(w) for w in e.igt_words) for e in exs], lang
        links, counts = {}, {}
        for e, s_, t_, f, r in zip(exs, src, trg, fwd, rev):
            st, tt = s_.split(), t_.split()
            links[e.uid] = [[i, j] for i, j in intersect_links(f, r) if i < len(st) and j < len(tt)]
            for i, j in links[e.uid]:
                counts.setdefault(st[i], Counter())[tt[j]] += 1
        data = {"language": lang, "aligner": "eflomal 2.0.0, default settings, intersection of both directions",
                "run": "full training split", "source_tokens": "candidates.source_word of igt_words",
                "english_tokens": "candidates.english_tokens of translation", "sentences": len(links),
                "links": links, "fallback": {k: c.most_common(1)[0][0] for k, c in counts.items()}}
        with gzip.open(OUT / f"{lang}.trainlinks.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
        print(lang, len(links), "training pairs,", sum(map(len, links.values())), "links ->",
              OUT / f"{lang}.trainlinks.json.gz", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    for flag in ("--splits", "--out"):
        if flag in args:
            i = args.index(flag)
            if flag == "--splits":
                SPLITS_ROOT = args[i + 1]
            else:
                OUT = Path(args[i + 1])
            del args[i:i + 2]
    cmd, work, langs = args[0], Path(args[1]), args[2:] or LANGS
    {"export": export, "collect": collect, "export_links": export_links,
     "collect_links": collect_links, "train_links": train_links}[cmd](work, langs)
