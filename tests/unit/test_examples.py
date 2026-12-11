"""The runnable scripts in examples/ exit cleanly and print the documented results."""

import pathlib
import re
import subprocess
import sys

import pytest

from eqhazard.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
TIME_LIMIT_S = 120


def _run(script: str) -> str:
    """Run ``examples/<script>`` in a subprocess with a time limit and return stdout (exit code must be 0)."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / script)],
        capture_output=True,
        text=True,
        timeout=TIME_LIMIT_S,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_analytic_motions_script_reports_exact_peaks_and_synthetic_provenance():
    """01 exits 0, lists all six fixtures as SYNTHETIC_STOCHASTIC analytic sources and agrees to round-off."""
    out = _run("01_analytic_motions.py")
    names = ["harmonic", "damped_harmonic", "impulse", "boxcar", "linear_chirp", "sine_burst"]
    for name in names:
        assert f"source     : analytic:{name}" in out
    assert out.count("provenance : SYNTHETIC_STOCHASTIC") == len(names)
    assert "none is measured data" in out
    diffs = [float(x) for x in re.findall(r"\|difference\|\s+: (\S+)", out)]
    assert len(diffs) == 5
    for d in diffs:
        assert_roundoff(d, scale=3.0, n_ops=400, dtype="float64", label="example peak difference")


def test_provenance_rules_script_prints_the_full_table_and_mixed_suite():
    """02 exits 0, prints the combine table (most synthetic wins), after_scaling and the mixed-suite counts."""
    out = _run("02_provenance_rules.py")
    assert len(re.findall(r"^  combine\(", out, flags=re.M)) == 25
    assert "combine(MEASURED, SYNTHETIC_PHYSICS) = SYNTHETIC_PHYSICS" in out
    assert "combine(SYNTHETIC_PHYSICS, SYNTHETIC_STOCHASTIC) = SYNTHETIC_STOCHASTIC" in out
    assert "after_scaling(MEASURED) = SCALED_MEASURED" in out
    assert "after_scaling(SPECTRALLY_MATCHED) = SPECTRALLY_MATCHED" in out
    assert "'SYNTHETIC_STOCHASTIC': 3" in out
    assert "MEASURED': " not in out.split("provenance_mix()")[-1]


def test_unverified_references_script_refuses_every_registry_key():
    """03 exits 0, refuses every key that is not a VERIFIED leaf and accepts exactly the VERIFIED leaves."""
    import tomllib

    from eqhazard.testing.provenance import REGISTRY

    entries = tomllib.loads(REGISTRY.read_text(encoding="utf-8"))
    # reference(key) accepts only a leaf entry whose own status is VERIFIED; a split container key is refused.
    verified = {k for k, v in entries.items() if v.get("status") == "VERIFIED"}
    out = _run("03_unverified_references_refuse.py")
    total = len(entries)
    refused = total - len(verified)
    assert f"Registry keys found: {total}" in out
    assert f"Refused {refused} of {total} references." in out
    assert out.count("status=UNVERIFIED") == refused
    assert set(re.findall(r"^ACCEPTED (\S+)$", out, flags=re.M)) == verified
    assert "This is deliberate." in out
