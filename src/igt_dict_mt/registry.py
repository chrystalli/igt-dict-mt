"""A table of every finished run, from the ``manifest.yaml`` files (``igt-dict-mt results``)."""

from __future__ import annotations

from pathlib import Path

import yaml

from .paths import resolve

HEADER = (
    "# Results\n\nWritten by `igt-dict-mt results`. Compare runs only within one grid, on the same test set. Single scores "
    "are noisy: read differences with the paired bootstrap (`scripts/phase_report.py`).\n\n"
    "**evidence:** `oracle` marks a condition that gives the linguist's analysis of the answer at test time (an upper "
    "bound); `silver` marks machine-made glosses.\n\n"
)

COLUMNS = ["id", "status", "language", "condition", "epochs", "seed", "test n", "headline", "evidence",
           "gloss_source", "known_issues"]

# Conditions that hand the model the gold analysis of the answer at test time (into the language).
ORACLE_CONDITIONS = frozenset({"r3_english_gloss", "r3_shuffled_gloss", "r4_minority_gloss",
                               "r13_interleaved_gloss", "r17_minority_gloss_only"})


def evidence(m: dict) -> str:
    """How a run's headline may be used: an oracle ceiling, or silver-gloss input."""
    tags = []
    if m.get("condition") in ORACLE_CONDITIONS or "oracle" in str(m.get("gloss_source") or ""):
        tags.append("oracle")
    sources = m.get("gloss_sources") or {}
    machine = {split: {k: n for k, n in c.items() if k != "gold"} for split, c in sources.items()}
    if machine.get("test"):
        tags.append("silver at test (" + ", ".join(f"{k}: {n}" for k, n in machine.get("test", {}).items()) + ")")
    elif any(machine.values()):
        tags.append("silver in training")
    return "; ".join(tags)


def _test_n(path: Path) -> str:
    ref = path.parent / "test" / "ref.txt"
    if not ref.exists():
        return ""
    with open(ref, encoding="utf-8") as fh:
        return str(sum(1 for _ in fh))


def _row(m: dict, path: Path) -> list[str]:
    hp = m.get("hyperparams") or {}
    issues = m.get("known_issues") or ""
    if isinstance(issues, list):
        issues = "; ".join(issues)
    def s(value) -> str:
        return "" if value is None else str(value)

    return [
        f"[{m.get('id')}](runs/{path.parent.parent.name}/{path.parent.name}/manifest.yaml)",
        s(m.get("status")),
        s(m.get("language")),
        s(m.get("condition")),
        s(hp.get("num_train_epochs", m.get("epochs"))),
        s(m.get("seed")),
        _test_n(path),
        s(m.get("headline")),
        evidence(m),
        s(m.get("gloss_source")),
        (issues[:160] + "...") if len(issues) > 160 else issues,
    ]


def write_results(root: str | Path = "experiments/runs", out: str | Path = "experiments/RESULTS.md") -> Path:
    root, sections = resolve(root), {}
    for path in sorted(root.rglob("manifest.yaml")):
        with open(path, encoding="utf-8") as fh:
            sections.setdefault(path.relative_to(root).parts[0], []).append(_row(yaml.safe_load(fh) or {}, path))
    lines = [HEADER]
    for section, rows in sections.items():
        lines += [f"## {section} ({len(rows)} runs)\n", "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
        lines += ["| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in r) + " |" for r in rows]
        lines.append("")
    out_path = resolve(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
