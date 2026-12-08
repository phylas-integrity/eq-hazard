"""RotatePair and rotate_components (contract 2.5, equation E5; criterion P01-C01, W3 part).

Laws checked: the rotation convention a1' = cos a1 + sin a2, a2' = -sin a1 + cos a2 on a hand-computable case
(theta = pi / 2 swaps the pair with one sign change), components beyond the pair unchanged, dtype preserved, jit,
eager and vmap agree on a batched NaN-padded record, invalid configuration raises, padding is exactly zero and
``n_valid`` is unchanged, provenance and source bookkeeping, registry slot. No reference key.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from eqhazard import registry
from eqhazard.core.interfaces import Motion
from eqhazard.motion.provenance import Provenance, combine
from eqhazard.motion.rotate import RotatePair, rotate_components
from eqhazard.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

CAP = 512
NV = (512, 300, 17)
DT = 0.01
KEY = "motion.rotate.pair"


def _batched(dtype: type = np.float64, tag: Provenance = Provenance.SYNTHETIC_STOCHASTIC) -> Motion:
    """Batched Motion (3, 3, 512), three components, NaN padding beyond n_valid (512, 300, 17)."""
    rng = np.random.default_rng(3)
    acc = rng.normal(size=(3, 3, CAP))
    nv = np.asarray(NV)
    acc[np.broadcast_to(np.arange(CAP)[None, None, :] >= nv[:, None, None], acc.shape)] = np.nan
    return Motion(
        acc=jnp.asarray(acc, dtype=dtype),
        dt=jnp.asarray(DT),
        n_valid=jnp.asarray(nv, dtype=jnp.int32),
        scale_factor=jnp.asarray([1.0, 2.0, 0.5]),
        components=("H1", "H2", "V"),
        units="m/s^2",
        provenance=tag,
        source="analytic:test",
        event="ev",
        station="st",
        distances=(("rrup", 12.5),),
        config_hash="h0",
    )


def test_rotate_hand_case():
    """Rotation by pi / 2 (E5): a1' = a2, a2' = -a1, the third component is bitwise unchanged."""
    acc = jnp.asarray([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]])
    m = Motion.create(
        acc, DT, provenance=Provenance.SYNTHETIC_STOCHASTIC, source="analytic:hand", components=("a", "b", "c")
    )
    out = RotatePair(angle=jnp.asarray(math.pi / 2))(m)
    expected = np.asarray([[[4.0, 5.0, 6.0], [-1.0, -2.0, -3.0], [7.0, 8.0, 9.0]]])
    assert_array_roundoff(out.acc, expected, n_ops=4, dtype=np.float64, label="rotate hand case theta=pi/2")
    assert np.array_equal(np.asarray(out.acc[..., 2, :]), np.asarray(acc[..., 2, :]))
    assert out.components == ("a", "b", "c")
    assert out.units == m.units
    assert float(out.dt) == float(m.dt)


def test_rotate_function_matches_pair_formula_two_components():
    """rotate_components on a two-component array equals the explicit E5 formulas at theta = 0.3."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2, 40))
    th = 0.3
    out = np.asarray(rotate_components(jnp.asarray(a), th))
    c, s = np.cos(th), np.sin(th)
    expected = np.stack([c * a[0] + s * a[1], -s * a[0] + c * a[1]])
    assert_array_roundoff(out, expected, n_ops=4, dtype=np.float64, label="rotate_components E5 theta=0.3")


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_rotate_dtype_preserved(dtype):
    """Output acc keeps the input dtype even when the angle is float64 (library code is dtype-generic)."""
    m = _batched(dtype)
    out = RotatePair(angle=jnp.asarray(0.7, dtype=jnp.float64))(m)
    assert out.acc.dtype == np.dtype(dtype)
    assert out.n_valid.dtype == m.n_valid.dtype


def test_rotate_jit_eager_vmap_agree():
    """Eager, filter_jit and vmap over records agree on (3, 3, 512) with n_valid (512, 300, 17) and NaN padding."""
    m = _batched()
    t = RotatePair(angle=jnp.asarray(1.1))
    eager = t(m)
    jitted = eqx.filter_jit(t)(m)
    assert_array_roundoff(jitted.acc, eager.acc, n_ops=CAP + 16, dtype=m.acc.dtype, label="rotate jit vs eager")

    def one(acc, n_valid):
        rec = Motion.create(
            acc, m.dt, provenance=m.provenance, source=m.source, n_valid=n_valid, components=m.components
        )
        return t(rec).acc

    mapped = jax.vmap(one)(m.acc, m.n_valid)
    assert_array_roundoff(mapped, eager.acc, n_ops=CAP + 16, dtype=m.acc.dtype, label="rotate vmap vs batched")
    assert not np.any(np.isnan(np.asarray(eager.acc)))


def test_rotate_invalid_config_raises():
    """A single component, a non-scalar angle and an invalid Motion raise ValueError."""
    one = Motion.create(jnp.ones((1, 8)), DT, provenance=Provenance.SYNTHETIC_STOCHASTIC, source="analytic:x")
    with pytest.raises(ValueError, match="at least two components"):
        RotatePair(angle=jnp.asarray(0.1))(one)
    with pytest.raises((ValueError, TypeCheckError)):  # the jaxtyping hook fires before __check_init__ when active
        RotatePair(angle=jnp.zeros(3))
    with pytest.raises(ValueError, match="at least two components"):
        rotate_components(jnp.ones((1, 8)), 0.1)
    bad = eqx.tree_at(lambda r: r.dt, _batched(), jnp.asarray(-1.0))
    with pytest.raises(ValueError, match="dt must be positive"):
        RotatePair(angle=jnp.asarray(0.1))(bad)


def test_rotate_padding_zero_and_n_valid():
    """Samples at k >= n_valid are exactly 0 (NaN padding does not leak); n_valid and scale_factor unchanged."""
    m = _batched()
    out = RotatePair(angle=jnp.asarray(0.4))(m)
    mask = np.asarray(m.mask)[:, None, :] & np.ones((3, 3, CAP), dtype=bool)
    assert np.all(np.asarray(out.acc)[~mask] == 0.0)
    assert np.array_equal(np.asarray(out.n_valid), np.asarray(m.n_valid))
    assert np.array_equal(np.asarray(out.scale_factor), np.asarray(m.scale_factor))


@pytest.mark.parametrize("tag", list(Provenance), ids=lambda t: t.name)
def test_rotate_provenance_source_hash(tag):
    """Provenance is combine(tag), source gains '|key', config_hash and identifiers are unchanged."""
    m = _batched(tag=tag)
    out = RotatePair(angle=jnp.asarray(0.2))(m)
    assert out.provenance is combine(tag)
    assert out.source == f"{m.source}|{KEY}"
    assert (out.config_hash, out.event, out.station, out.distances) == (m.config_hash, m.event, m.station, m.distances)


def test_rotate_registered_once_with_declared_metadata():
    """The registry holds one row for the key; AD modes jvp and vjp, no non-smooth points, family transform."""
    rows = [e for e in registry.ALL if e.metadata.key == KEY]
    assert len(rows) == 1
    md = rows[0].metadata
    assert md.family == "transform"
    assert md.ad_modes == frozenset({"jvp", "vjp"})
    assert md.non_smooth == ()
    assert md.invariants == frozenset({"provenance_propagation"})
    assert isinstance(rows[0].factory(), RotatePair)
    assert set(rows[0].smoke_case()) >= set(md.invariants)
