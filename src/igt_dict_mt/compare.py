"""Compare two runs of the same language on the same test sentences.

Reports corpus scores, a paired-bootstrap confidence interval for the
difference, and whether per-sentence gains track how much of the reference
is already in the gloss stems (the "copying" check).
"""

from __future__ import annotations

from pathlib import Path

from .audit import stem_overlap
from .data.examples import Example
from .io import read_jsonl, read_lines
from .metrics import corpus_scores, paired_bootstrap, sentence_chrfpp, spearman
from .paths import resolve


def _hyp(run_dir: Path, split: str, epoch: int) -> list[str]:
    return read_lines(run_dir / split / f"hyp.epoch{epoch:02d}.txt")


def compare_runs(base: str | Path, treat: str | Path, *, split: str = "test", epoch: int, splits_dir: str = "data/splits",
                 language: str | None = None, n_bootstrap: int = 1000) -> dict:
    base, treat = resolve(base), resolve(treat)
    ids_a = read_lines(base / split / "ids.txt")
    ids_b = read_lines(treat / split / "ids.txt")
    if ids_a != ids_b:
        raise ValueError("Runs were evaluated on different sentences; compare runs with the same split and subset")
    refs = read_lines(base / split / "ref.txt")
    hyp_a, hyp_b = _hyp(base, split, epoch), _hyp(treat, split, epoch)

    result: dict = {
        "split": split,
        "epoch": epoch,
        "base": {"run": base.name, **corpus_scores(hyp_a, refs)},
        "treat": {"run": treat.name, **corpus_scores(hyp_b, refs)},
        "bootstrap_chrfpp": paired_bootstrap(hyp_a, hyp_b, refs, metric="chrfpp", n_samples=n_bootstrap),
        "bootstrap_bleu": paired_bootstrap(hyp_a, hyp_b, refs, metric="bleu", n_samples=n_bootstrap),
    }

    if language:
        by_uid = {d["uid"]: Example.from_dict(d) for d in read_jsonl(resolve(splits_dir) / language / f"{split}.jsonl.gz")}
        overlaps = [stem_overlap(by_uid[i]) for i in ids_a]
        gains = [b - a for a, b in zip(sentence_chrfpp(hyp_a, refs), sentence_chrfpp(hyp_b, refs))]
        result["gain_vs_stem_overlap"] = {
            "spearman": spearman(overlaps, gains),
            "mean_overlap": sum(overlaps) / len(overlaps),
            "mean_gain_chrfpp": sum(gains) / len(gains),
        }
    return result
