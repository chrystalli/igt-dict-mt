"""The headline comparisons name runs that the experiment files can make."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_every_listed_run_belongs_to_a_grid():
    grids = {g["name"] for f in (ROOT / "configs" / "experiments").glob("*.yaml")
             for g in yaml.safe_load(f.read_text(encoding="utf-8"))["grids"]}
    listed = json.loads((ROOT / "configs" / "headline_comparisons.json").read_text(encoding="utf-8"))
    assert len(listed) == 34
    for c in listed:
        for arm in ("a", "b"):
            assert set(c[arm]) == {"1", "2", "3"}
            assert {r.split("/")[0] for runs in c[arm].values() for r in runs} <= grids


def test_inputs_can_be_built_without_sacrebleu():
    code = ("import sys; sys.modules['sacrebleu'] = None; sys.path.insert(0, 'src'); "
            "import igt_dict_mt.published, igt_dict_mt.candidates, igt_dict_mt.audit, igt_dict_mt.training")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
