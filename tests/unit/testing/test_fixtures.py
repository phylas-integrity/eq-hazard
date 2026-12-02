"""Toy fixture models behave as documented (closed forms; no reference key)."""

import jax
import jax.numpy as jnp
import pytest

from eqhazard.core import interfaces as I
from eqhazard.motion.provenance import Provenance
from eqhazard.testing import fixtures as F
from eqhazard.testing.motions import harmonic, stack_components
from eqhazard.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.unit


def test_scale_transform_scales_and_follows_provenance_rule():
    """ScaleTransform multiplies acc and scale_factor and maps MEASURED to SCALED_MEASURED."""
    m = I.Motion.create(jnp.ones((1, 5)), 0.01, provenance=Provenance.MEASURED, source="s")
    out = F.ScaleTransform(factor=jnp.asarray(-2.0))(m)
    assert float(out.acc[0, 0]) == -2.0
    assert float(out.scale_factor) == -2.0
    assert out.provenance is Provenance.SCALED_MEASURED
    syn = F.ScaleTransform(factor=jnp.asarray(2.0))(harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=10))
    assert syn.provenance is Provenance.SYNTHETIC_STOCHASTIC


def test_toy_im_closed_forms():
    """For one harmonic component: RotD100 peak = A (angle 0), energy = A^2 n dt / 2, RotD50 = median of A|cos|."""
    amp, n, dt = 2.0, 200, 0.01
    m = harmonic(amplitude=amp, frequency=2.0, dt=dt, n=n)
    v = F.ToyIM()(m, periods=jnp.ones(1), damping=0.05)
    assert v.names == ("RotD50_peak", "RotD100_peak", "energy")
    assert v.degrees == (1, 1, 2)
    assert_roundoff(float(v.values[1]) - amp, scale=amp, n_ops=n, dtype=m.acc.dtype, label="RotD100")
    th = jnp.arange(180) * jnp.pi / 180
    med = float(jnp.median(amp * jnp.abs(jnp.cos(th))))
    assert_roundoff(float(v.values[0]) - med, scale=amp, n_ops=n, dtype=m.acc.dtype, label="RotD50")
    e = amp**2 * n * dt / 2
    assert_roundoff(float(v.values[2]) - e, scale=e, n_ops=n, dtype=m.acc.dtype, label="energy")


def test_toy_im_respects_n_valid_and_batches():
    """Samples beyond n_valid are ignored; a batched motion yields a batched IMVector."""
    m = harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=100)
    clipped = I.Motion.create(m.acc * 5.0, 0.01, provenance=m.provenance, source="s", n_valid=jnp.asarray(0))
    assert float(F.ToyIM()(clipped, periods=jnp.ones(1), damping=0.05).values[2]) == 0.0
    pair = stack_components(m, m)
    batch = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), pair)
    assert F.ToyIM()(batch, periods=jnp.ones(1), damping=0.05).values.shape == (2, 3)


def test_toy_gmm_shapes_and_sigma():
    """ToyGMM returns (scenario, period) arrays with sigma = sqrt(tau^2 + phi^2) from the constructor values."""
    gmm = F.ToyGMM(tau=jnp.asarray(0.3), phi=jnp.asarray(0.4))
    p = gmm.predict(F.toy_rupture(4), F.toy_site(4), I.IMSpec(jnp.asarray([0.1, 1.0, 3.0]), jnp.asarray(0.05)))
    assert p.mean_ln.shape == p.sigma.shape == (4, 3)
    assert_roundoff(float(p.sigma[0, 0]) - 0.5, scale=0.5, n_ops=4, dtype=p.sigma.dtype, label="sigma 3-4-5")


def test_toy_correlation_properties():
    """Rho has unit diagonal, is symmetric and decays with log-period separation."""
    t = jnp.asarray([0.1, 0.3, 1.0])
    r = F.ToyCorrelation().rho(t[:, None], t[None, :])
    assert jnp.allclose(jnp.diag(r), 1.0)
    assert jnp.allclose(r, r.T)
    assert float(r[0, 1]) > float(r[0, 2])


def test_toy_geometry_helpers():
    """toy_rupture satisfies rjb <= rrup and alternates the sign of rx; toy_site has n sites."""
    r, s = F.toy_rupture(5), F.toy_site(5)
    assert bool(jnp.all(r.rjb <= r.rrup))
    assert bool(jnp.any(r.rx < 0))
    assert bool(jnp.any(r.rx > 0))
    assert s.vs30.shape == (5,)


def test_harness_entries_keys_unique_and_invariants_known():
    """Fixture rows have unique keys and a smoke case for each claimed invariant."""
    keys = [e.metadata.key for e in F.HARNESS_ENTRIES]
    assert len(keys) == len(set(keys))
    for e in F.HARNESS_ENTRIES:
        assert set(e.smoke_case()) == set(e.metadata.invariants)
