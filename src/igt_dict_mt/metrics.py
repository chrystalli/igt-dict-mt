"""Scoring: corpus BLEU, chrF, chrF++ (sacrebleu) and simple statistics."""

from __future__ import annotations

import math
import random
from typing import Sequence

import numpy as np

# sacrebleu is imported where it is used, so that dictionaries and inputs can be built without it


def corpus_scores(hyps: Sequence[str], refs: Sequence[str]) -> dict[str, float]:
    if len(hyps) != len(refs):
        raise ValueError(f"{len(hyps)} hypotheses vs {len(refs)} references")
    from sacrebleu.metrics import BLEU, CHRF

    bleu = BLEU().corpus_score(list(hyps), [list(refs)])
    chrf = CHRF().corpus_score(list(hyps), [list(refs)])
    chrfpp = CHRF(word_order=2).corpus_score(list(hyps), [list(refs)])
    return {"bleu": bleu.score, "chrf": chrf.score, "chrfpp": chrfpp.score, "n": len(hyps)}


def sentence_chrfpp(hyps: Sequence[str], refs: Sequence[str]) -> list[float]:
    from sacrebleu.metrics import CHRF

    metric = CHRF(word_order=2)
    return [metric.sentence_score(h, [r]).score for h, r in zip(hyps, refs)]


def sentence_bleu(hyps: Sequence[str], refs: Sequence[str]) -> list[float]:
    from sacrebleu.metrics import BLEU

    metric = BLEU(effective_order=True)
    return [metric.sentence_score(h, [r]).score for h, r in zip(hyps, refs)]


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation (average ranks for ties); nan if undefined."""
    if len(x) != len(y) or len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return float("nan")
    return cov / math.sqrt(vx * vy)


def paired_bootstrap(
    hyps_a: Sequence[str],
    hyps_b: Sequence[str],
    refs: Sequence[str],
    *,
    metric: str = "chrfpp",
    n_samples: int = 1000,
    seed: int = 12345,
) -> dict[str, float]:
    """Paired bootstrap resampling (Koehn 2004) of system B minus system A; percentiles as scripts/phase_report.py."""
    from sacrebleu.metrics import BLEU, CHRF

    scorer = {"bleu": BLEU(), "chrf": CHRF(), "chrfpp": CHRF(word_order=2)}[metric]

    def score(hyps, rs):
        return scorer.corpus_score(list(hyps), [list(rs)]).score

    n = len(refs)
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_samples):
        idx = [rng.randrange(n) for _ in range(n)]
        r = [refs[i] for i in idx]
        deltas.append(score([hyps_b[i] for i in idx], r) - score([hyps_a[i] for i in idx], r))
    observed = score(hyps_b, refs) - score(hyps_a, refs)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {
        "metric": metric,
        "delta": observed,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_b_not_better": sum(d <= 0 for d in deltas) / n_samples,
    }
