"""Child-process runner of the P08-C07 perf tests (contract phase-08 section 4, P08-C07; owner W7, switched by W8).

Run as ``python _batch_runner.py <mode> <out_dir> ...``; prints one JSON line with the child's own measurements.
The generator is the Boore point simulator (``BoorePointSimulator`` design parameters, ``dt`` 0.01 s, one component),
driven chunk by chunk through the public module-level ``boore_point.synthesize`` with the E18 keys; its config is the
simulator's E19 config. Every size is a test design parameter.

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
from eqhazard.stochastic import boore_point as BP  # noqa: E402
from eqhazard.stochastic.duration_model import BooreDuration  # noqa: E402
from eqhazard.stochastic.path import BoorePath, PiecewiseSpreading, power_law_q  # noqa: E402
from eqhazard.stochastic.site_amp import DiminutionSite, unit_amplification  # noqa: E402
from eqhazard.stochastic.source_spectrum import BruneSource  # noqa: E402
from eqhazard.stochastic.windows import SaragoniHart  # noqa: E402

DT = 0.01  # s
MODEL_KEY = "stochastic.boore_point"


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


def design_params() -> BP.BooreParams:
    """Return design parameters of the point source (test values, not a published set)."""
    c = jnp.asarray
    source = BruneSource(*(c(v) for v in (3.0e18, 2.0e7, 3300.0, 2700.0, 0.55, 0.7, 1.9, 1.5, 5.3e6)))
    path = BoorePath(PiecewiseSpreading(c([40.0]), c([0.5]), c(1.5)), power_law_q(c(180.0), c(0.5), c(3500.0)))
    return BP.BooreParams(
        source=source,
        path=path,
        site=DiminutionSite(unit_amplification(jnp.result_type(float)), c(0.03), c(jnp.inf)),
        duration=BooreDuration(c(0.5), c([0.0]), c([0.0]), c(0.05)),
        window=SaragoniHart(c(0.2), c(0.05), c(0.5), c(0.01)),
        r_km=c(25.0),
    )


def make_simulator(chunk_size: int) -> BP.BoorePointSimulator:
    """Return the one-component simulator with ``dt`` 0.01 s."""
    return BP.BoorePointSimulator(dt=DT, components=("H1",), normalization="realization", chunk_size=chunk_size)


def make_config(capacity: int, chunk_size: int) -> dict:
    """Return the E19 config of the design simulator."""
    return make_simulator(chunk_size).config(design_params(), capacity=capacity)


class BooreChunkGenerator:
    """Chunk i = records [i * chunk_size, (i + 1) * chunk_size) from the jitted program (static shapes, E18 keys)."""

    def __init__(self, config: dict, key, n_total: int):
        self.config = config
        self.key = key
        self.n_total = n_total
        self.config_hash = C.config_hash(config)
        self.capacity = int(config["capacity"])
        self.chunk_size = int(config["chunk_size"])
        params = design_params()
        cap, size = self.capacity, self.chunk_size

        @eqx.filter_jit
        def program(base, start):
            idx = start + jnp.arange(size)
            keys = jax.vmap(lambda r: C.record_key(base, r, 0))(idx)
            return BP.synthesize(params, keys, capacity=cap, dt=DT, normalization="realization")[:, None, :]

        self._program = program

    def chunk(self, i: int) -> Motion:
        acc = self._program(self.key, jnp.asarray(i * self.chunk_size))
        count = min((i + 1) * self.chunk_size, self.n_total) - i * self.chunk_size
        acc = np.asarray(acc[:count])
        return Motion.create(
            jnp.asarray(acc),
            DT,
            provenance=Provenance.SYNTHETIC_STOCHASTIC,
            source=f"stochastic:{MODEL_KEY}",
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
    gen = BooreChunkGenerator(config, key, a.n_total)
    gen.chunk(0)  # one compile and one chunk before measuring the baseline (not written)
    baseline = current_rss_bytes()
    spec = B.BatchSpec(
        model_key=MODEL_KEY,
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
