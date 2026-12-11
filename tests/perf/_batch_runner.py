"""Child-process runner of the P08-C07 perf tests (contract phase-08 section 4, P08-C07; owner W7).

Run as ``python _batch_runner.py <mode> <out_dir> ...``; prints one JSON line with the child's own measurements.
The generator is test-local: a flat target spectrum through ``spectral.synthesize_from_target`` (the Boore point
simulator replaces it once it has merged). Every size is a test design parameter.

Peak resident memory: Windows ``psutil.Process().memory_info().peak_wset`` (psutil, Decision D3), Linux
``resource.getrusage(RUSAGE_SELF).ru_maxrss`` (KiB), macOS the same call (bytes).
"""

import argparse
import json
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import equinox as eqx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from eqhazard.core.interfaces import Motion  # noqa: E402
from eqhazard.motion.provenance import Provenance  # noqa: E402
from eqhazard.stochastic import _config as C  # noqa: E402
from eqhazard.stochastic import batch as B  # noqa: E402
from eqhazard.stochastic import spectral as S  # noqa: E402

DT = 0.01  # s
LEVEL = 1.0  # flat target height [m/s], test design parameter


def peak_rss_bytes() -> int:
    """Peak resident set of this process in bytes."""
    if sys.platform == "win32":
        import psutil

        return int(psutil.Process().memory_info().peak_wset)
    import resource

    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == "darwin" else peak * 1024


def current_rss_bytes() -> int:
    """Return the current resident set of this process in bytes."""
    import psutil

    return int(psutil.Process().memory_info().rss)


def make_config(capacity: int, chunk_size: int) -> dict:
    return {
        "model": "stochastic.test_flat",
        "algorithm_version": 1,
        "dtype": "float64",
        "dt": DT,
        "capacity": capacity,
        "chunk_size": chunk_size,
        "components": ["H1"],
        "normalization": "realization",
        "params": {"level": [LEVEL]},
        "static": {},
        "tables": {},
    }


class FlatChunkGenerator:
    """Chunk i = records [i * chunk_size, (i + 1) * chunk_size) from the jitted program (static shapes, E18 keys)."""

    def __init__(self, config: dict, key, n_total: int):
        self.config = config
        self.key = key
        self.n_total = n_total
        self.config_hash = C.config_hash(config)
        self.capacity = int(config["capacity"])
        self.chunk_size = int(config["chunk_size"])
        cap = self.capacity
        target = jnp.full((cap // 2 + 1,), LEVEL)
        window = jnp.ones((cap,))

        @eqx.filter_jit
        def program(base, start):
            idx = start + jnp.arange(self.chunk_size)
            keys = jax.vmap(lambda r: C.record_key(base, r, 0))(idx)
            noise = jax.vmap(lambda k: S.normalized_noise_spectrum(k, window, "realization"))(keys)
            return S.synthesize_from_target(target, noise, cap, DT)[:, None, :]

        self._program = program

    def chunk(self, i: int) -> Motion:
        acc = self._program(self.key, jnp.asarray(i * self.chunk_size))
        count = min((i + 1) * self.chunk_size, self.n_total) - i * self.chunk_size
        acc = np.asarray(acc[:count])
        return Motion.create(
            jnp.asarray(acc),
            DT,
            provenance=Provenance.SYNTHETIC_STOCHASTIC,
            source="stochastic:stochastic.test_flat",
            components=("H1",),
            config_hash=self.config_hash,
        )

    def __call__(self, i: int) -> Motion:
        return self.chunk(i)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "resume"])
    p.add_argument("out_dir")
    p.add_argument("--n-total", type=int, default=2048)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--capacity", type=int, default=8192)
    p.add_argument("--ceiling", type=int, default=1 << 30)
    p.add_argument("--stop-after-chunks", type=int, default=None)
    a = p.parse_args()
    t0 = time.perf_counter()
    key = jax.random.key(11)
    config = make_config(a.capacity, a.chunk_size)
    gen = FlatChunkGenerator(config, key, a.n_total)
    gen.chunk(0)  # one compile and one chunk before measuring the baseline (not written)
    baseline = current_rss_bytes()
    spec = B.BatchSpec(
        model_key="stochastic.test_flat",
        config=config,
        base_key_data=tuple(int(v) for v in np.asarray(jax.random.key_data(key)).ravel()),
        key_impl=str(jax.random.key_impl(key)),
        n_total=a.n_total,
        chunk_size=a.chunk_size,
        memory_ceiling_bytes=a.ceiling,
        baseline_bytes=baseline,
    )
    if a.mode == "run":
        rep = B.run_batch(spec, gen, a.out_dir, rss_probe=current_rss_bytes, stop_after_chunks=a.stop_after_chunks)
    else:
        rep = B.resume_batch(a.out_dir, gen, rss_probe=current_rss_bytes)
    out = {
        "baseline_rss": baseline,
        "peak_rss": peak_rss_bytes(),
        "estimate": B.estimate_peak_bytes(spec, n_comp=1, capacity=a.capacity, itemsize=8),
        "generated": list(rep.generated),
        "skipped": list(rep.skipped),
        "n_chunks": rep.n_chunks,
        "seconds": time.perf_counter() - t0,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
