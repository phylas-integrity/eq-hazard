"""Unit tests of ``eqhazard.stochastic.batch`` (contract phase-08 section 2.9, E32; owner W7).

Reference key: none read. The generator is test-local: a flat target spectrum through
``spectral.synthesize_from_target`` with noise from ``_config.record_key`` (E18), so a chunk depends on (config, base
key, chunk index) only. Every size is a test design parameter or a structural integer.
"""

import hashlib
import json
import pathlib

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core.interfaces import Motion
from eqhazard.io.hdf5 import read_motion
from eqhazard.motion.provenance import Provenance
from eqhazard.stochastic import _config as C
from eqhazard.stochastic import batch as B
from eqhazard.stochastic import spectral as S

pytestmark = pytest.mark.unit

DT = 0.0125  # test design parameter [s]
N = 64  # capacity
CHUNK = 4
N_TOTAL = 10  # chunks of 4, 4, 2
COMPONENTS = ("H1", "H2")


def make_config(level: float = 1.0) -> dict:
    """Return the E19 config of the test generator (``level`` is the flat target height)."""
    return {
        "model": "stochastic.test_flat",
        "algorithm_version": 1,
        "dtype": "float64",
        "dt": DT,
        "capacity": N,
        "chunk_size": CHUNK,
        "components": list(COMPONENTS),
        "normalization": "realization",
        "params": {"level": [level]},
        "static": {},
        "tables": {},
    }


class FlatGenerator:
    """Chunk generator: flat target of height ``level``, unit window, records keyed by their global index (E18)."""

    def __init__(self, config: dict, key, n_total: int = N_TOTAL, expose_hash: bool = False):
        self.config = config
        self.key = key
        self.n_total = n_total
        self.digest = C.config_hash(config)
        self.calls: list[int] = []
        if expose_hash:
            self.config_hash = self.digest

    def __call__(self, i: int) -> Motion:
        """Return chunk ``i``."""
        self.calls.append(i)
        start = i * CHUNK
        stop = min(start + CHUNK, self.n_total)
        level = (
            float.fromhex(self.config["params"]["level"][0])
            if isinstance(self.config["params"]["level"][0], str)
            else float(self.config["params"]["level"][0])
        )
        target = jnp.full((N // 2 + 1,), level)
        window = jnp.ones((N,))
        recs = []
        for r in range(start, stop):
            comps = []
            for c in range(len(COMPONENTS)):
                noise = S.normalized_noise_spectrum(C.record_key(self.key, r, c), window, "realization")
                comps.append(S.synthesize_from_target(target, noise, N, DT))
            recs.append(jnp.stack(comps))
        return Motion.create(
            jnp.stack(recs),
            DT,
            provenance=Provenance.SYNTHETIC_STOCHASTIC,
            source="stochastic:stochastic.test_flat",
            components=COMPONENTS,
            config_hash=self.digest,
        )


def make_spec(config=None, **kw) -> B.BatchSpec:
    """Return a BatchSpec of the test generator; keywords override fields."""
    config = config if config is not None else make_config()
    key = jax.random.key(7)
    args = {
        "model_key": "stochastic.test_flat",
        "config": config,
        "base_key_data": tuple(int(v) for v in np.asarray(jax.random.key_data(key)).ravel()),
        "key_impl": str(jax.random.key_impl(key)),
        "n_total": N_TOTAL,
        "chunk_size": CHUNK,
        "memory_ceiling_bytes": 1 << 30,
        "baseline_bytes": 1 << 20,
    }
    args.update(kw)
    return B.BatchSpec(**args)


def chunk_digests(out: pathlib.Path) -> dict[str, str]:
    """Return the sha256 of every chunk's acc bytes read back through ``read_motion``."""
    return {
        p.name: hashlib.sha256(np.asarray(read_motion(p).acc).tobytes()).hexdigest()
        for p in sorted((out / "chunks").glob("*.h5"))
    }


def test_estimate_peak_bytes_is_baseline_plus_kbuf_chunk_bytes():
    """E32: est = baseline + k_buf * chunk_size * n_comp * capacity * itemsize, rebuilt from the formula."""
    spec = make_spec(baseline_bytes=12345, chunk_size=256)
    got = B.estimate_peak_bytes(spec, n_comp=2, capacity=8192, itemsize=8)
    assert got == 12345 + B.K_BUF * 256 * 2 * 8192 * 8
    assert B.K_BUF == 8  # initial design of E32 (the measured value is reported in the module docstring)


def test_run_batch_writes_one_verified_file_per_chunk_and_config_json(tmp_path):
    """Layout of 2.9: config.json first, chunks/<i:06d>.h5 with attrs, the sha256 of acc, no .tmp left."""
    gen = FlatGenerator(make_config(), jax.random.key(7))
    spec = make_spec()
    rep = B.run_batch(spec, gen, tmp_path)
    assert rep.generated == (0, 1, 2)
    assert rep.skipped == ()
    assert rep.n_chunks == 3
    assert rep.config_hash == C.config_hash(spec.config)
    assert sorted(p.name for p in (tmp_path / "chunks").iterdir()) == ["000000.h5", "000001.h5", "000002.h5"]
    assert not list(tmp_path.rglob("*.tmp"))
    for i, p in enumerate(sorted((tmp_path / "chunks").iterdir())):
        with h5py.File(p, "r") as f:
            assert int(f.attrs["chunk_index"]) == i
            assert int(f.attrs["record_start"]) == i * CHUNK
            assert f.attrs["config_hash"] == rep.config_hash
            acc = f["motion"]["acc"][()]
            assert acc.shape == (min(CHUNK, N_TOTAL - i * CHUNK), len(COMPONENTS), N)
            assert f.attrs["sha256_acc"] == hashlib.sha256(acc.tobytes()).hexdigest()
    data = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert C.config_hash(data[0]) == rep.config_hash  # load_store registers the generator config under its own hash
    assert C.load_store(tmp_path / "config.json").lookup(rep.config_hash)["capacity"] == N
    assert data[1]["n_total"] == N_TOTAL
    assert data[1]["chunk_size"] == CHUNK
    assert data[1]["key_impl"] == spec.key_impl


def test_run_batch_refuses_estimate_over_ceiling_before_writing(tmp_path):
    """E32 guard: estimate above the ceiling raises ValueError and nothing (not even config.json) is written."""
    spec = make_spec()
    est = B.estimate_peak_bytes(spec, n_comp=2, capacity=N, itemsize=8)
    spec = make_spec(memory_ceiling_bytes=est - 1)
    gen = FlatGenerator(make_config(), jax.random.key(7))
    with pytest.raises(ValueError, match="ceiling"):
        B.run_batch(spec, gen, tmp_path / "o")
    assert gen.calls == []
    assert not (tmp_path / "o").exists()


def test_run_batch_refuses_existing_batch_and_bad_chunk_hash(tmp_path):
    """A second run_batch into a started directory raises; a chunk whose hash differs from the spec's is refused."""
    gen = FlatGenerator(make_config(), jax.random.key(7))
    B.run_batch(make_spec(), gen, tmp_path / "a")
    with pytest.raises(FileExistsError):
        B.run_batch(make_spec(), gen, tmp_path / "a")
    other = FlatGenerator(make_config(2.0), jax.random.key(7))
    with pytest.raises(ValueError, match="differs"):
        B.run_batch(make_spec(), other, tmp_path / "b")
    assert not list((tmp_path / "b" / "chunks").glob("*.h5"))


def test_rss_probe_over_ceiling_raises_after_valid_chunk(tmp_path):
    """A probe above the ceiling raises MemoryCeilingExceeded; the chunk already written stays valid."""
    gen = FlatGenerator(make_config(), jax.random.key(7))
    spec = make_spec(memory_ceiling_bytes=1 << 30)
    with pytest.raises(B.MemoryCeilingExceeded):
        B.run_batch(spec, gen, tmp_path, rss_probe=lambda: (1 << 30) + 1)
    assert gen.calls == [0]
    assert (tmp_path / "chunks" / "000000.h5").exists()
    rep = B.run_batch(
        make_spec(), FlatGenerator(make_config(), jax.random.key(7)), tmp_path / "ok", rss_probe=lambda: 123
    )
    assert rep.peak_rss_bytes == 123


def test_resume_keeps_verified_chunks_and_regenerates_the_rest(tmp_path):
    """Resume: delete .tmp, keep verified chunks, regenerate missing and corrupted ones; digests equal a clean run."""
    key = jax.random.key(7)
    B.run_batch(make_spec(), FlatGenerator(make_config(), key), tmp_path / "ref")
    ref = chunk_digests(tmp_path / "ref")
    out = tmp_path / "run"
    B.run_batch(make_spec(), FlatGenerator(make_config(), key), out)
    (out / "chunks" / "000002.h5").unlink()
    p1 = out / "chunks" / "000001.h5"
    p1.write_bytes(p1.read_bytes()[:200])  # truncated
    (out / "chunks" / "000002.h5.tmp").write_bytes(b"partial")
    gen = FlatGenerator(make_config(), key)
    rep = B.resume_batch(out, gen)
    assert rep.skipped == (0,)
    assert rep.generated == (1, 2)
    assert gen.calls == [1, 2]
    assert not list(out.rglob("*.tmp"))
    assert chunk_digests(out) == ref


def test_resume_detects_sha_mismatch_with_intact_file_structure(tmp_path):
    """A chunk whose bytes were altered (file still opens) fails the sha256 check and is regenerated."""
    key = jax.random.key(7)
    B.run_batch(make_spec(), FlatGenerator(make_config(), key), tmp_path)
    ref = chunk_digests(tmp_path)
    with h5py.File(tmp_path / "chunks" / "000000.h5", "a") as f:
        f["motion"]["acc"][0, 0, 0] += 1.0
    rep = B.resume_batch(tmp_path, FlatGenerator(make_config(), key))
    assert rep.generated == (0,)
    assert rep.skipped == (1, 2)
    assert chunk_digests(tmp_path) == ref


def test_resume_refuses_different_config(tmp_path):
    """Resume with a generator of another config hash raises ValueError, with or without a hash attribute."""
    key = jax.random.key(7)
    B.run_batch(make_spec(), FlatGenerator(make_config(), key), tmp_path)
    (tmp_path / "chunks" / "000002.h5").unlink()
    (tmp_path / "chunks" / "000002.h5.tmp").write_bytes(b"x")
    other = FlatGenerator(make_config(3.0), key)
    with pytest.raises(ValueError, match="differs"):
        B.resume_batch(tmp_path, FlatGenerator(make_config(3.0), key, expose_hash=True))
    assert (tmp_path / "chunks" / "000002.h5.tmp").exists()  # refused before touching the directory
    with pytest.raises(ValueError, match="differs"):
        B.resume_batch(tmp_path, other)


def test_finalize_virtual_dataset_equals_concatenation(tmp_path):
    """batch.h5 acc equals the concatenated chunks bitwise; attrs, dt, components, provenance name, n_valid."""
    key = jax.random.key(7)
    B.run_batch(make_spec(), FlatGenerator(make_config(), key), tmp_path)
    path = B.finalize(tmp_path)
    cat = np.concatenate([np.asarray(read_motion(p).acc) for p in sorted((tmp_path / "chunks").glob("*.h5"))])
    with h5py.File(path, "r") as f:
        assert f["acc"].shape == (N_TOTAL, len(COMPONENTS), N)
        assert f["acc"].is_virtual
        assert np.array_equal(f["acc"][()], cat)
        assert f.attrs["format"] == "eqhazard.stochastic_batch"
        assert int(f.attrs["format_version"]) == 1
        assert int(f.attrs["n_total"]) == N_TOTAL
        assert f.attrs["config_hash"] == C.config_hash(make_config())
        assert f.attrs["provenance"] == "SYNTHETIC_STOCHASTIC"
        assert float(f["dt"][()]) == DT
        assert [c.decode() if isinstance(c, bytes) else c for c in f["components"][()]] == list(COMPONENTS)
        assert np.array_equal(f["n_valid"][()], np.full(N_TOTAL, N))
    (tmp_path / "chunks" / "000001.h5").unlink()
    with pytest.raises(ValueError, match="resume_batch"):
        B.finalize(tmp_path)


def test_read_record_is_bitwise_equal_to_generation_and_tagged(tmp_path):
    """read_record returns record r (shape (component, capacity)) bitwise equal to the generator's, tag read back."""
    key = jax.random.key(7)
    gen = FlatGenerator(make_config(), key)
    B.run_batch(make_spec(), gen, tmp_path)
    for r in (0, 3, 4, 9):
        m = B.read_record(tmp_path, r)
        ref = FlatGenerator(make_config(), key)(r // CHUNK)
        assert np.array_equal(np.asarray(m.acc), np.asarray(ref.acc[r % CHUNK]))
        assert m.provenance is Provenance.SYNTHETIC_STOCHASTIC
        assert m.config_hash == C.config_hash(make_config())
        assert m.acc.shape == (len(COMPONENTS), N)
    with pytest.raises(IndexError):
        B.read_record(tmp_path, N_TOTAL)


def test_record_content_independent_of_chunking(tmp_path):
    """E18: a record's bits depend on (config, key, r), not on the chunk: record 5 is the same via chunk 1 of size 4."""
    key = jax.random.key(7)
    g = FlatGenerator(make_config(), key)
    a = g(1)  # records 4..7
    b = FlatGenerator(make_config(), key, n_total=6)(1)  # records 4..5
    assert np.array_equal(np.asarray(a.acc[:2]), np.asarray(b.acc))
