"""init.sh exits 0 on a fresh clone (criterion P00-C01).

Clones the committed HEAD into a temporary directory and runs `bash init.sh` there:
`uv sync --frozen`, the JAX x64 smoke line, the fast tier and `gate.py --status`. Marked slow,
so the fast tier inside the clone does not recurse into this test.
"""

import os
import pathlib
import shutil
import subprocess

import jax
import pytest
from _bash import find_bash

pytestmark = [pytest.mark.unit, pytest.mark.slow, pytest.mark.private_harness]

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_init_on_fresh_clone(tmp_path):
    """A fresh clone of HEAD passes init.sh end to end."""
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(ROOT), str(clone)], check=True, capture_output=True)
    # A clone carries an `origin` remote; the repo rule is that a working repo never has one (P00-C13).
    subprocess.run(["git", "remote", "remove", "origin"], cwd=clone, check=True, capture_output=True)
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTEST_CURRENT_TEST", "EQHAZARD_METRICS")}
    env["EQHAZARD_METRICS"] = str(tmp_path / "metrics.jsonl")
    uv = shutil.which("uv")
    assert uv, "uv must be on PATH"
    env["PATH"] = os.pathsep.join([str(pathlib.Path(uv).parent), env.get("PATH", "")])
    r = subprocess.run(
        [find_bash(), "init.sh"], cwd=clone, env=env, capture_output=True, text=True, check=False, timeout=3600
    )
    tail = (r.stdout + r.stderr)[-6000:]
    assert r.returncode == 0, tail
    assert f"jax {jax.__version__} cpu" in r.stdout, tail
    assert "Scaffolding and harness" in r.stdout, tail
