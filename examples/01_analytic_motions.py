"""Analytic fixture motions: exact peak versus peak computed from the Motion array.

Builds the six analytic fixtures from ``eqhazard.testing.motions`` and, for each, prints the exactly known
peak (from ``exact_ims``) next to the peak computed from the sampled array, the absolute difference, the
provenance tag and the source string. Every fixture is ``SYNTHETIC_STOCHASTIC`` with source
``analytic:<name>``; none of them is measured data. Float64, CPU only, deterministic.

Run with ``uv run python examples/01_analytic_motions.py``.
"""

import jax.numpy as jnp

from eqhazard.config import enable_x64
from eqhazard.core.interfaces import Motion
from eqhazard.testing import motions as fx

DT = 0.01
N = 400


def _cases() -> list[tuple[str, Motion, dict[str, float | int]]]:
    """Return ``(name, motion, params)`` for each fixture, using one set of parameters for both."""
    harmonic = {"amplitude": 2.0, "frequency": 2.0, "dt": DT, "n": N}
    damped = {"amplitude": 1.5, "frequency": 1.0, "zeta": 0.05, "dt": DT, "n": N}
    impulse = {"amplitude": 3.0, "dt": DT, "n": N, "index": 40}
    boxcar = {"amplitude": 1.0, "dt": DT, "n": N, "start": 50, "length": 25}
    chirp = {"amplitude": 0.8, "f0": 1.0, "f1": 8.0, "dt": DT, "n": N}
    burst = {"amplitude": 2.5, "frequency": 5.0, "cycles": 4, "dt": DT, "n": N, "start": 20}
    return [
        ("harmonic", fx.harmonic(**harmonic), harmonic),
        ("damped_harmonic", fx.damped_harmonic(**damped), damped),
        ("impulse", fx.impulse(**impulse), impulse),
        ("boxcar", fx.boxcar(**boxcar), boxcar),
        ("linear_chirp", fx.linear_chirp(**chirp), chirp),
        ("sine_burst", fx.sine_burst(**burst), burst),
    ]


def main() -> None:
    """Print the exact-versus-computed table."""
    enable_x64()
    print("Analytic fixture motions (float64, m/s^2). All are SYNTHETIC_STOCHASTIC; none is measured data.")
    print()
    for name, motion, params in _cases():
        known = fx.exact_ims(name, **params)
        computed = float(jnp.max(jnp.abs(motion.acc)))
        print(f"{name}")
        print(f"  provenance : {motion.provenance.name}")
        print(f"  source     : {motion.source}")
        if "peak" in known:
            diff = abs(computed - known["peak"])
            print(f"  exact peak     : {known['peak']:.12f}")
            print(f"  computed peak  : {computed:.12f}")
            print(f"  |difference|   : {diff:.3e}")
        else:
            bound = known["peak_upper_bound"]
            print(f"  exact peak upper bound : {bound:.12f} (the sampled peak is only bounded)")
            print(f"  computed peak          : {computed:.12f}")
            print(f"  bound minus computed   : {bound - computed:.3e}")
        print()


if __name__ == "__main__":
    main()
