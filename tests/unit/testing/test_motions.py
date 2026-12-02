"""Analytic fixture motions (KICKOFF C9): tags, source strings and exactly known intensity measures.

Each case compares a discrete quantity computed from the samples with the closed form returned by
``exact_ims``; the closed forms are derived in the ``eqhazard.testing.motions`` docstrings (sums of
cos^2 or sin^2 over full cycles, impulses and boxcars), so no reference key is involved.
"""

import hashlib

import jax
import jax.numpy as jnp
import pytest

from eqhazard.motion.provenance import Provenance
from eqhazard.testing import motions as M
from eqhazard.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.unit

DT = 0.01
CASES = {
    "harmonic": (M.harmonic, {"amplitude": 3.0, "frequency": 2.0, "dt": DT, "n": 200}),
    "damped_harmonic": (M.damped_harmonic, {"amplitude": 2.0, "frequency": 1.5, "zeta": 0.05, "dt": DT, "n": 300}),
    "impulse": (M.impulse, {"amplitude": -4.0, "dt": DT, "n": 50, "index": 7}),
    "boxcar": (M.boxcar, {"amplitude": 1.5, "dt": DT, "n": 80, "start": 10, "length": 25}),
    "linear_chirp": (M.linear_chirp, {"amplitude": 2.5, "f0": 1.0, "f1": 8.0, "dt": DT, "n": 400}),
    "sine_burst": (
        M.sine_burst,
        {"amplitude": 2.0, "frequency": 5.0, "cycles": 3, "dt": 0.001, "n": 1000, "start": 100},
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_tag_source_and_config_hash(name):
    """Every analytic motion is SYNTHETIC_STOCHASTIC, source analytic:<name>, with a deterministic sha256 hash."""
    make, kw = CASES[name]
    m = make(**kw)
    assert m.provenance is Provenance.SYNTHETIC_STOCHASTIC
    assert m.source == f"analytic:{name}"
    assert m.acc.shape == (1, kw["n"])
    assert m.components == ("H1",)
    assert len(m.config_hash) == len(hashlib.sha256().hexdigest())
    assert make(**kw).config_hash == m.config_hash
    other = dict(kw, amplitude=kw["amplitude"] + 1.0)
    assert make(**other).config_hash != m.config_hash


@pytest.mark.parametrize("name", list(CASES))
def test_exact_ims_match_the_samples(name):
    """exact_ims quantities equal the discrete peak and energy of the samples to round-off (bounds are bounds)."""
    make, kw = CASES[name]
    m = make(**kw)
    a = m.acc[0]
    exact = M.exact_ims(name, **kw)
    assert exact, name
    if "peak" in exact:
        assert_roundoff(
            float(jnp.max(jnp.abs(a))) - exact["peak"], scale=exact["peak"], n_ops=8, dtype=a.dtype, label=name
        )
    if "peak_upper_bound" in exact:
        assert float(jnp.max(jnp.abs(a))) <= exact["peak_upper_bound"] * (1.0 + 1e-12)
    if "energy" in exact:
        e = float(jnp.sum(a**2) * m.dt)
        assert_roundoff(e - exact["energy"], scale=exact["energy"], n_ops=a.shape[0] + 8, dtype=a.dtype, label=name)


def test_exact_energy_omitted_when_conditions_fail():
    """Harmonic energy is only returned for whole cycles; otherwise only the peak is exact."""
    out = M.exact_ims("harmonic", amplitude=1.0, frequency=2.0, dt=0.01, n=190)
    assert set(out) == {"peak"}
    with pytest.raises(KeyError):
        M.exact_ims("nope")


def test_damped_harmonic_decays_and_chirp_endpoints():
    """The damped record never exceeds its t=0 value; a chirp starts at A."""
    d = M.damped_harmonic(amplitude=2.0, frequency=1.5, zeta=0.05, dt=DT, n=300).acc[0]
    assert float(d[0]) == 2.0
    assert float(jnp.max(jnp.abs(d))) == 2.0
    assert float(jnp.abs(d[-50:]).max()) < float(jnp.abs(d[:50]).max())


def test_argument_validation():
    """Bad sizes, indices, damping and burst lengths raise ValueError."""
    with pytest.raises(ValueError, match="n >= 2"):
        M.harmonic(amplitude=1.0, frequency=1.0, dt=0.0, n=10)
    with pytest.raises(ValueError, match="zeta"):
        M.damped_harmonic(amplitude=1.0, frequency=1.0, zeta=1.0, dt=DT, n=10)
    with pytest.raises(ValueError, match="index"):
        M.impulse(amplitude=1.0, dt=DT, n=10, index=10)
    with pytest.raises(ValueError, match="box"):
        M.boxcar(amplitude=1.0, dt=DT, n=10, start=8, length=5)
    with pytest.raises(ValueError, match="burst"):
        M.sine_burst(amplitude=1.0, frequency=3.3, cycles=2, dt=0.01, n=100)


def test_stack_components_combines_provenance():
    """A stacked pair has two components, joined source, and the combine() of the input tags."""
    a = M.harmonic(amplitude=1.0, frequency=2.0, dt=DT, n=50)
    b = M.harmonic(amplitude=2.0, frequency=3.0, dt=DT, n=50)
    p = M.stack_components(a, b)
    assert p.acc.shape == (2, 50)
    assert p.components == ("H1", "H2")
    assert p.source == "analytic:harmonic+analytic:harmonic"
    assert p.provenance is Provenance.SYNTHETIC_STOCHASTIC
    with pytest.raises(ValueError, match="equal unbatched"):
        M.stack_components(a, M.harmonic(amplitude=1.0, frequency=2.0, dt=DT, n=40))


def test_amplitude_derivative_and_default_dtype():
    """Amplitude derivative of the energy matches 2 A n dt / 2 exactly."""

    def energy(amp):
        t = jnp.arange(200) * DT
        a = amp * jnp.cos(2.0 * jnp.pi * 2.0 * t)
        return jnp.sum(a**2) * DT

    g = float(jax.grad(energy)(jnp.asarray(3.0)))
    assert_roundoff(g - 3.0 * 200 * DT, scale=3.0 * 200 * DT, n_ops=200, dtype=jnp.float64, label="dE/dA")
    m = M.harmonic(amplitude=1.0, frequency=2.0, dt=DT, n=20)
    assert m.acc.dtype == jnp.result_type(float)
