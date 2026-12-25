"""Run experiments: every (language x condition x seed) of a phase, each as its own process.

An experiment file (``configs/experiments/<phase>_<title>.yaml``) holds one phase: ``defaults`` shared by its grids, and
``grids``, each with a name, languages, conditions, seeds and overrides. One process per run keeps GPU memory from
fragmenting. Finished runs are skipped, so an experiment can be stopped and started again.

Results go to ``experiments/runs/<grid>/<run>/``; the console output of a run to its ``train.log``.
"""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .manifest import read_manifest
from .paths import repo_root, resolve

EXPERIMENTS = "configs/experiments"


def find_experiment(phase: str) -> Path:
    """The file of a phase (``6d``), or the path itself."""
    if phase.endswith((".yaml", ".yml")):
        return resolve(phase)
    for p in sorted(resolve(EXPERIMENTS).glob("*.yaml")):
        if p.stem.split("_")[0].lstrip("0") == phase.lower().lstrip("0"):
            return p
    raise ValueError(f"no experiment file for phase {phase!r} in {EXPERIMENTS}")


def load_grids(phase: str) -> list[dict]:
    """The grids of a phase, with the phase's defaults filled in."""
    with open(find_experiment(phase), encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    grids = []
    for g in doc["grids"]:
        for key in ("name", "languages", "conditions", "seeds"):
            if key not in g:
                raise ValueError(f"a grid of phase {doc.get('phase')} is missing '{key}'")
        grids.append({**g, "overrides": {**(doc.get("defaults") or {}), **(g.get("overrides") or {})}})
    return grids


def expand(spec: dict) -> list[dict]:
    """One override dict per run. ``sweep`` values are added to the run id.

    Precedence: ``overrides`` < ``per_language`` < ``per_condition`` < ``sweep``. ``per_condition``
    lets one grid hold both directions (e.g. ``r7_english_dict: {direction: from_english}``).
    """
    runs = []
    per_lang = spec.get("per_language", {}) or {}
    per_cond = spec.get("per_condition", {}) or {}
    unknown = set(per_cond) - set(spec["conditions"])
    if unknown:
        raise ValueError(f"per_condition names conditions not in the grid: {sorted(unknown)}")
    sweep = spec.get("sweep", {}) or {}
    sweep_keys = list(sweep)
    sweep_combos = list(itertools.product(*(sweep[k] for k in sweep_keys))) or [()]
    for lang, cond, seed, combo in itertools.product(spec["languages"], spec["conditions"], spec["seeds"], sweep_combos):
        overrides = dict(spec.get("overrides", {}) or {})
        overrides.update(per_lang.get(lang, {}) or {})
        overrides.update(per_cond.get(cond, {}) or {})
        swept = dict(zip(sweep_keys, combo))
        overrides.update(swept)
        suffix = "".join(f"_{k}{v}" for k, v in swept.items())
        overrides.update({
            "language": lang,
            "condition": cond,
            "seed": seed,
            "run_id": f"{lang}_{cond}_s{seed}{suffix}",
            "run_dir": f"experiments/runs/{spec['name']}",
        })
        runs.append(overrides)
    return runs


def config_layers(spec: dict, hardware: str) -> list[str]:
    layers = ["configs/train.yaml", f"configs/hardware/{hardware}.yaml"]
    if spec.get("model"):
        layers.append(f"configs/models/nllb-{spec['model']}.yaml")
    return layers


def run_command(spec: dict, overrides: dict, hardware: str) -> list[str]:
    cmd = [sys.executable, "-m", "igt_dict_mt.cli", "train"]
    for c in config_layers(spec, hardware):
        cmd += ["--config", c]
    return cmd + [f"{k}={yaml.safe_dump(v, default_flow_style=True).strip().removesuffix('...').strip()}"
                  for k, v in overrides.items()]


def run_phase(phase: str, *, only: list[str] | None = None, languages: list[str] | None = None,
              seeds: list[int] | None = None, hardware: str = "gpu32", dry_run: bool = False) -> list[tuple[str, str]]:
    """Run a phase; returns (run, status) pairs. Stops at the first failure."""
    grids = load_grids(phase)
    unknown = set(only or ()) - {g["name"] for g in grids}
    if unknown:
        raise ValueError(f"phase {phase} has no grid {sorted(unknown)}; it has {[g['name'] for g in grids]}")
    results = []
    for spec in grids:
        if only and spec["name"] not in only:
            continue
        for ov in expand(spec):
            if (languages and ov["language"] not in languages) or (seeds and ov["seed"] not in seeds):
                continue
            name = f"{spec['name']}/{ov['run_id']}"
            run_dir = resolve(ov["run_dir"]) / ov["run_id"]
            m = read_manifest(run_dir)
            if m and m.get("status") == "complete":
                results.append((name, "already complete"))
                continue
            cmd = run_command(spec, ov, hardware)
            if dry_run:
                results.append((name, " ".join(cmd[1:])))
                continue
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            env["PYTHONPATH"] = os.pathsep.join(x for x in (str(repo_root() / "src"), env.get("PYTHONPATH")) if x)
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"start {name}", flush=True)
            started = time.time()
            with open(run_dir / "train.log", "w", encoding="utf-8") as out:
                code = subprocess.run(cmd, cwd=repo_root(), env=env, stdout=out, stderr=subprocess.STDOUT).returncode
            status = "complete" if code == 0 else f"failed (exit {code}); see {run_dir / 'train.log'}"
            print(f"  {status}, {(time.time() - started) / 60:.1f} min", flush=True)
            results.append((name, status))
            if code:
                return results
    return results
