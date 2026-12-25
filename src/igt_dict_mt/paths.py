"""Repository-relative paths, so nothing depends on a drive letter."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """The repo root: $IGT_DICT_MT_ROOT, else the nearest parent with pyproject.toml."""
    env = os.environ.get("IGT_DICT_MT_ROOT")
    if env:
        return Path(env).resolve()
    for start in (Path.cwd(), Path(__file__).resolve()):
        for p in (start, *start.parents):
            if (p / "pyproject.toml").exists() and (p / "src" / "igt_dict_mt").exists():
                return p
    return Path.cwd().resolve()


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the repo root (absolute paths kept)."""
    p = Path(path)
    return p if p.is_absolute() else repo_root() / p


def rel(path: str | Path) -> str:
    """Path relative to the repo root in POSIX form, for manifests and reports."""
    p = Path(path).resolve()
    try:
        return p.relative_to(repo_root()).as_posix()
    except ValueError:
        return p.as_posix()
