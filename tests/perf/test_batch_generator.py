"""P08-C07: chunked batch generation, resume after interruption, peak RSS under the ceiling (owner W7).

Reference key: none read. Configuration (test design): the Boore point simulator with design parameters
(``_batch_runner.py``; it replaced the flat-target test generator after the simulator merged), dt 0.01 s, capacity 8192,
1 component, chunk_size 256, float64. Peak resident memory is measured by the child process itself (Windows
``peak_wset``, Linux ``ru_maxrss``; Decision D3).
"""

import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np
import pytest

from eqhazard.io.hdf5 import read_motion
from eqhazard.motion.provenance import Provenance
from eqhazard.stochastic import batch as B
from eqhazard.testing.tolerances import assert_positive

pytestmark = [pytest.mark.perf, pytest.mark.slow]

RUNNER = pathlib.Path(__file__).with_name("_batch_runner.py")
CAPACITY = 8192
CHUNK = 256
ITEMSIZE = 8
CEILING = 1 << 30  # 1.0 GiB
N_BIG = 32768  # output 32768 x 8192 x 8 B = 2^31 B = 2.0 GiB
N_SMALL = 2048
CHUNK_BYTES = CHUNK * CAPACITY * ITEMSIZE


def run_child(mode, out, n_total, *, ceiling=CEILING, stop_after=None, timeout=500):
    """Run the child runner to completion and return the CompletedProcess."""
    cmd = [sys.executable, str(RUNNER), mode, str(out), "--n-total", str(n_total), "--ceiling", str(ceiling)]
    if stop_after is not None:
        cmd += ["--stop-after-chunks", str(stop_after)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    return proc


def report(proc):
    """Return the runner's JSON report of a successful child (assert exit code 0)."""
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def acc_digest(path):
    """Return the sha256 of the acc bytes of one chunk file."""
    return hashlib.sha256(np.asarray(read_motion(path).acc).tobytes()).hexdigest()


def digests(out):
    """Return chunk file name -> acc sha256 for a batch directory."""
    return {p.name: acc_digest(p) for p in sorted((pathlib.Path(out) / "chunks").glob("*.h5"))}


def dir_bytes(out):
    """Return the total size of the HDF5 files below ``out``."""
    return sum(p.stat().st_size for p in pathlib.Path(out).rglob("*.h5"))


def test_peak_rss_below_ceiling_while_output_exceeds_it(tmp_path):
    """Peak RSS < 1 GiB ceiling while 2 GiB are written; memory does not scale with n_total (E32)."""
    big, small = tmp_path / "big", tmp_path / "small"
    try:
        r1 = report(run_child("run", big, N_BIG))
        assert r1["generated"] == list(range(N_BIG // CHUNK))
        written = dir_bytes(big)
        assert written >= 2 * CEILING, (
            f"output {written} B is not at least twice the ceiling {CEILING} B"
        )  # (a) non-vacuity
        assert_positive([CEILING - r1["peak_rss"]], scale=float(CEILING), label="P08-C07 ceiling minus peak rss")  # (b)
        assert r1["estimate"] < CEILING  # (c) in-library estimate
        delta = r1["peak_rss"] - r1["baseline_rss"]
        bound = B.K_BUF * CHUNK_BYTES
        print(
            f"P08-C07 baseline {r1['baseline_rss']} peak {r1['peak_rss']} delta {delta} k_buf-bound {bound} "
            f"estimate {r1['estimate']} measured k {delta / CHUNK_BYTES:.2f} output {written}"
        )
        assert delta < bound
        shutil.rmtree(big)
        r2 = report(run_child("run", small, N_SMALL))
        print(f"P08-C07 peaks: n_total {N_BIG}: {r1['peak_rss']}, n_total {N_SMALL}: {r2['peak_rss']}")
        assert abs(r1["peak_rss"] - r2["peak_rss"]) < bound  # (d)
    finally:
        shutil.rmtree(big, ignore_errors=True)


def test_refuses_config_over_ceiling(tmp_path):
    """A ceiling below the E32 estimate raises ValueError before any chunk is written (child exit != 0)."""
    out = tmp_path / "o"
    proc = run_child("run", out, N_SMALL, ceiling=CHUNK_BYTES)
    assert proc.returncode != 0
    assert "ValueError" in proc.stderr
    assert "ceiling" in proc.stderr
    assert not list(out.rglob("*.h5")) if out.exists() else True


def test_resume_after_injected_crash(tmp_path):
    """stop_after_chunks=5 exits with code 3; a planted 000006.h5.tmp is removed; resume generates chunks 6 .. end."""
    ref, crash = tmp_path / "ref", tmp_path / "crash"
    report(run_child("run", ref, N_SMALL))
    proc = run_child("run", crash, N_SMALL, stop_after=5)
    assert proc.returncode == 3, proc.stderr[-2000:]
    assert sorted(p.name for p in (crash / "chunks").glob("*.h5")) == [f"{i:06d}.h5" for i in range(6)]
    (crash / "chunks" / "000006.h5.tmp").write_bytes(b"planted partial chunk")
    rep = report(run_child("resume", crash, N_SMALL))
    n_chunks = N_SMALL // CHUNK
    assert rep["generated"] == list(range(6, n_chunks))
    assert rep["skipped"] == list(range(6))
    assert not list(crash.rglob("*.tmp"))
    assert digests(crash) == digests(ref)


def test_resume_after_hard_kill(tmp_path):
    """Kill the child (TerminateProcess / SIGKILL) once two chunks exist; resume; digests equal the clean run."""
    n_total = 8192
    ref, killed = tmp_path / "ref", tmp_path / "killed"
    report(run_child("run", ref, n_total))
    cmd = [sys.executable, str(RUNNER), "run", str(killed), "--n-total", str(n_total)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 400
    try:
        while not (killed / "chunks").exists() or len(list((killed / "chunks").glob("*.h5"))) < 2:
            assert proc.poll() is None, "runner ended before two chunks existed"
            assert time.time() < deadline, "no chunks appeared"
            time.sleep(0.002)
        proc.kill()
    finally:
        proc.kill()
        proc.wait()
    assert len(list((killed / "chunks").glob("*.h5"))) < n_total // CHUNK, "child finished before the kill (vacuous)"
    rep = report(run_child("resume", killed, n_total))
    assert rep["generated"], "nothing was left to regenerate"
    assert not list(killed.rglob("*.tmp"))
    assert digests(killed) == digests(ref)


def test_resume_regenerates_corrupted_chunk(tmp_path):
    """A truncated finished chunk fails the sha256 check, is regenerated, final digests equal."""
    ref, out = tmp_path / "ref", tmp_path / "out"
    report(run_child("run", ref, N_SMALL))
    report(run_child("run", out, N_SMALL))
    bad = out / "chunks" / "000003.h5"
    bad.write_bytes(bad.read_bytes()[: bad.stat().st_size // 2])
    rep = report(run_child("resume", out, N_SMALL))
    assert rep["generated"] == [3]
    assert digests(out) == digests(ref)


def test_resume_refuses_different_config(tmp_path):
    """Resume with a generator whose config differs (other capacity) raises ValueError."""
    out = tmp_path / "out"
    report(run_child("run", out, N_SMALL))
    other = subprocess.run(
        [sys.executable, str(RUNNER), "resume", str(out), "--n-total", str(N_SMALL), "--capacity", "4096"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert other.returncode != 0
    assert "ValueError" in other.stderr
    assert "differs" in other.stderr


def test_finalize_virtual_dataset(tmp_path):
    """batch.h5 acc equals the concatenation of the chunks bitwise for a 3-chunk run; attrs; tag name."""
    out = tmp_path / "out"
    n_total = 3 * CHUNK
    report(run_child("run", out, n_total))
    path = B.finalize(out)
    cat = np.concatenate([np.asarray(read_motion(p).acc) for p in sorted((out / "chunks").glob("*.h5"))])
    with h5py.File(path, "r") as f:
        assert f["acc"].shape == (n_total, 1, CAPACITY)
        assert np.array_equal(f["acc"][()], cat)
        assert f.attrs["format"] == "eqhazard.stochastic_batch"
        assert int(f.attrs["n_total"]) == n_total
        assert f.attrs["provenance"] == Provenance.SYNTHETIC_STOCHASTIC.name
        assert f.attrs["config_hash"] == json.loads((out / "config.json").read_text(encoding="utf-8"))[1]["config_hash"]
