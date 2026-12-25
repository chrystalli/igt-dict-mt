"""Experiment files, the commands they produce, and stopping and resuming."""
import subprocess

import pytest
import yaml

from igt_dict_mt import grid
from igt_dict_mt.config import TrainConfig, from_dict, load_config
from igt_dict_mt.paths import resolve

FILES = sorted(resolve(grid.EXPERIMENTS).glob("*.yaml"))


def test_precedence_is_overrides_language_condition_sweep():
    spec = {"name": "g", "languages": ["a"], "conditions": ["c"], "seeds": [1], "overrides": {"x": 0, "y": 0, "z": 0, "w": 0},
            "per_language": {"a": {"y": 1, "z": 1, "w": 1}}, "per_condition": {"c": {"z": 2, "w": 2}}, "sweep": {"w": [3, 4]}}
    runs = grid.expand(spec)
    assert [(r["x"], r["y"], r["z"], r["w"]) for r in runs] == [(0, 1, 2, 3), (0, 1, 2, 4)]
    assert [r["run_id"] for r in runs] == ["a_c_s1_w3", "a_c_s1_w4"]


def test_unknown_condition_in_per_condition_is_refused():
    with pytest.raises(ValueError):
        grid.expand({"name": "g", "languages": ["a"], "conditions": ["c"], "seeds": [1], "per_condition": {"d": {}}})


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_every_run_of_every_experiment_is_a_valid_configuration(path):
    names = {}
    for spec in grid.load_grids(str(path)):
        for hardware in ("gpu32", "gpu96"):
            base = load_config(TrainConfig, grid.config_layers(spec, hardware))
            assert base.train_batch_size * base.gradient_accumulation_steps == 32
        for run in grid.expand(spec):
            from_dict(TrainConfig, run)
            key = run["run_dir"], run["run_id"]
            assert names.setdefault(key, run) == run      # a sweep and its later seeds may name the same run
            assert not str(run.get("splits_dir", "")).startswith(("/", "C:", "D:"))


def test_phase_numbers_find_their_file():
    assert len(FILES) == 23      # an ignore rule once hid them from git
    for p in FILES:
        assert grid.find_experiment(str(yaml.safe_load(p.read_text(encoding="utf-8"))["phase"])) == p
    with pytest.raises(ValueError):
        grid.find_experiment("99")


def test_hardware_profiles_change_no_training_setting():
    for p in resolve("configs/hardware").glob("*.yaml"):
        assert set(yaml.safe_load(p.read_text(encoding="utf-8"))) <= {
            "eval_batch_size", "gpu_memory_fraction", "dataloader_num_workers", "progress_bars"}


def test_run_skips_finished_runs_and_stops_at_a_failure(tmp_path, monkeypatch):
    spec = {"name": "g", "languages": ["a"], "conditions": ["c0_text"], "seeds": [1, 2, 3], "overrides": {}}
    monkeypatch.setattr(grid, "load_grids", lambda phase: [spec])
    monkeypatch.setattr(grid, "resolve", lambda p: tmp_path / p)
    done = tmp_path / "experiments/runs/g/a_c0_text_s1"
    done.mkdir(parents=True)
    (done / "manifest.yaml").write_text("status: complete\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append(cmd) or subprocess.CompletedProcess(cmd, 1))
    out = grid.run_phase("x")
    assert out[0][1] == "already complete" and out[1][1].startswith("failed") and len(out) == 2 and len(calls) == 1
    assert "seed=2" in calls[0]
