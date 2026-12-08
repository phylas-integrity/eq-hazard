"""Husid curve, crossing times and significant durations (contract phase-02 section 2.5, equation E13).

Laws: Husid curve E_k / E_tot of the piecewise-linear energy (E11); exact inverse of the cubic energy on the
crossing segment (E13). Reference keys: trifunac_brady1975 is read only in ``tests/verification/im/test_scalar_ims.py``.
"""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core.interfaces import Motion
from eqhazard.core.units import TIME_UNITS
from eqhazard.im.duration import SignificantDuration, crossing_time, husid
from eqhazard.motion.provenance import Provenance
from eqhazard.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

_DT = 0.5  # dyadic test design value
_N_VALID = 4
_CAP = 6
# Hand record: a = [0, 1, 1, 0] (times dt), NaN padding. Segment energies are dt/3, dt, dt/3, total 5 dt / 3,
# so the Husid curve is [0, 1/5, 4/5, 1] exactly and stays at 1 after the last valid sample.
_HAND = np.asarray([[0.0, 1.0, 1.0, 0.0, np.nan, np.nan], [0.0, -2.0, -2.0, 0.0, np.nan, np.nan]])


def test_husid_hand_case():
    """E13: the Husid curve of the hand record is [0, 1/5, 4/5, 1, 1, 1] for both components (amplitude-free)."""
    h = husid(jnp.asarray(_HAND), jnp.asarray(_N_VALID), jnp.asarray(_DT))
    assert h.shape == (2, _CAP)
    expected = np.broadcast_to(np.asarray([0.0, 0.2, 0.8, 1.0, 1.0, 1.0]), (2, _CAP))
    assert_array_roundoff(
        np.asarray(h), expected, n_ops=4 * _N_VALID + 8, dtype=np.float64, label="duration unit husid"
    )


@pytest.mark.parametrize(
    ("level", "in_dt"),
    [
        (0.1, math.cbrt(0.5)),  # ramp up: E = tau^3 / (3 dt^2) = dt / 6  ->  tau = cbrt(1/2) dt (cube-root branch)
        (0.2, 1.0),  # exactly the first knot: E_1 = dt / 3 = 0.2 * 5 dt / 3
        (0.5, 1.5),  # plateau: E(1) = dt / 3, rises at a^2 = 1, so tau = (5 / 6 - 1 / 3) dt = dt / 2
        (0.9, 3.0 - math.cbrt(0.5)),  # ramp down, mirror of 0.1
    ],
    ids=["ramp-up", "knot", "plateau", "ramp-down"],
)
def test_crossing_time_hand_case(level, in_dt):
    """E13: crossing times of the hand record equal the closed forms (cube-root, plateau and knot cases).

    Expected values are derived by hand from the segment energies dt / 3, dt, dt / 3 (the second component has
    amplitude -2: the crossing time is scale free). Reference key: none.
    """
    t = crossing_time(jnp.asarray(_HAND), jnp.asarray(_N_VALID), jnp.asarray(_DT), jnp.asarray(level))
    assert t.shape == (2,)
    assert_array_roundoff(
        np.asarray(t),
        np.full(2, in_dt * _DT),
        n_ops=8 * _N_VALID + 32,
        dtype=np.float64,
        label=f"duration unit t_{level}",
    )
    with pytest.raises(ValueError, match="level"):
        crossing_time(jnp.asarray(_HAND), jnp.asarray(_N_VALID), jnp.asarray(_DT), 1.5)


_PERIODS = jnp.asarray([0.5, 1.0])  # accepted and ignored (design values)
_DAMPING = 0.05  # accepted and ignored (design value)


def _motion() -> Motion:
    return Motion.create(
        jnp.asarray(_HAND),
        _DT,
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:hand",
        components=("H1", "H2"),
        n_valid=jnp.asarray(_N_VALID),
    )


def test_significant_duration_hand_case():
    """E13: D<lo>-<hi> = t_hi - t_lo with percent levels parsed from the names; entries are name-major.

    D10-90 spans the two cube-root ramps, D20-50 spans knot to plateau (hand closed forms of the test above).
    Reference key: none (the D5-95 reference test lives in the verification file).
    """
    out = SignificantDuration(names=("D10-90", "D20-50"))(_motion(), periods=_PERIODS, damping=_DAMPING)
    assert out.names == ("D10-90:H1", "D10-90:H2", "D20-50:H1", "D20-50:H2")
    expected = np.repeat([(3.0 - 2.0 * math.cbrt(0.5)) * _DT, 0.5 * _DT], 2)
    assert_array_roundoff(
        np.asarray(out.values), expected, n_ops=8 * _N_VALID + 32, dtype=np.float64, label="duration unit significant"
    )


# ---------------------------------------------------------------------------------------------------------
# Contract C03 tests
# ---------------------------------------------------------------------------------------------------------
_IM = SignificantDuration(names=("D5-75", "D5-95"))
_BCAP = 40
_NV = (40, 25, 12)  # three records of different valid length (design values)


def _batch(dtype=np.float64, pad: float = np.nan) -> Motion:
    """Build a batch of 3 records, 2 components, capacity 40, with ``pad`` written beyond each ``n_valid``."""
    rng = np.random.default_rng(21)
    acc = rng.standard_normal((3, 2, _BCAP))
    nv = np.asarray(_NV)
    acc[np.broadcast_to(np.arange(_BCAP)[None, None, :] >= nv[:, None, None], acc.shape)] = pad
    return Motion.create(
        jnp.asarray(acc, dtype=dtype),
        0.01,
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:random",
        components=("H1", "H2"),
        n_valid=jnp.asarray(nv),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_significant_duration_dtype_preserved(dtype):
    """The output dtype equals the record dtype (library code is dtype-generic). Reference key: none."""
    out = _IM(_batch(dtype), periods=_PERIODS.astype(dtype), damping=_DAMPING)
    assert out.values.dtype == np.dtype(dtype)
    assert out.periods.dtype == np.dtype(dtype)
    assert np.all(np.isfinite(np.asarray(out.values)))


def _single(m: Motion, i: int) -> Motion:
    return Motion.create(
        m.acc[i], m.dt, provenance=m.provenance, source=m.source, components=m.components, n_valid=m.n_valid[i]
    )


def test_significant_duration_jit_eager_vmap_agree():
    """Eager, ``eqx.filter_jit``, ``eqx.filter_vmap`` over the batch and a Python loop give the same durations.

    Same arithmetic, so the bound is round-off with ``n_ops = 32 n + 64`` (capacity 40). Reference key: none.
    """
    m = _batch()
    kw = {"periods": _PERIODS, "damping": _DAMPING}
    eager = np.asarray(_IM(m, **kw).values)
    jitted = np.asarray(eqx.filter_jit(lambda mm: _IM(mm, **kw))(m).values)

    def one(acc, nv):
        rec = Motion.create(acc, m.dt, provenance=m.provenance, source=m.source, components=m.components, n_valid=nv)
        return _IM(rec, **kw).values

    vmapped = np.asarray(eqx.filter_vmap(one)(m.acc, m.n_valid))
    looped = np.stack([np.asarray(_IM(_single(m, i), **kw).values) for i in range(3)])
    for label, other in (("jit", jitted), ("vmap", vmapped), ("loop", looped)):
        assert other.shape == eager.shape
        assert_array_roundoff(
            other, eager, n_ops=32 * _BCAP + 64, dtype=np.float64, label=f"duration unit significant {label}"
        )


def test_significant_duration_one_trace_per_shape():
    """Three calls with equal shapes and different values trace once (periods are arrays, not static)."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m: Motion, periods, damping):
        return _IM(m, periods=periods, damping=damping).values

    fast = eqx.filter_jit(run)
    for scale in (1.0, 2.0, -3.0):
        m = _batch()
        m = Motion.create(
            m.acc * scale, m.dt, provenance=m.provenance, source=m.source, components=m.components, n_valid=m.n_valid
        )
        fast(m, _PERIODS * scale, jnp.asarray(_DAMPING * abs(scale)))


@pytest.mark.parametrize("bad", ["D95-5", "D5-5", "D0-50", "D5-100", "D5", "d5-95", "D5-95x", "D-1-5", ""])
def test_significant_duration_invalid_config_raises(bad):
    """Malformed names, reversed or degenerate levels and level 0 or 100 raise ValueError at construction.

    Also: empty and repeated name tuples, units not m/s^2, a record with one valid sample, and a concrete zero
    energy record (``eqx.error_if``). Reference key: none.
    """
    with pytest.raises(ValueError, match="D"):
        SignificantDuration(names=(bad,))
    with pytest.raises(ValueError, match="names"):
        SignificantDuration(names=())
    with pytest.raises(ValueError, match="names"):
        SignificantDuration(names=("D5-95", "D5-95"))
    m = _batch()
    kw = {"periods": _PERIODS, "damping": _DAMPING}
    cm = Motion.create(m.acc, m.dt, provenance=m.provenance, source=m.source, units="cm/s^2", n_valid=m.n_valid)
    with pytest.raises(ValueError, match="cm/s"):
        _IM(cm, **kw)
    short = Motion.create(m.acc, m.dt, provenance=m.provenance, source=m.source, n_valid=jnp.asarray([40, 1, 7]))
    with pytest.raises(ValueError, match="n_valid"):
        _IM(short, **kw)
    zero = Motion.create(jnp.zeros((2, 8)), 0.01, provenance=m.provenance, source=m.source)
    with pytest.raises(eqx.EquinoxRuntimeError, match="positive energy"):
        _IM(zero, **kw)
    assert np.all(np.isnan(np.asarray(eqx.filter_jit(lambda z: _IM(z, **kw).values)(zero))))


def test_significant_duration_nan_padding_ignored():
    """Samples beyond ``n_valid`` never reach the result: NaN, huge and zero padding give identical durations.

    The three records have n_valid 40, 25 and 12 of capacity 40. Reference key: none.
    """
    kw = {"periods": _PERIODS, "damping": _DAMPING}
    ref = np.asarray(_IM(_batch(pad=0.0), **kw).values)
    assert np.all(np.isfinite(ref))
    for pad in (np.nan, 1.0e6):
        out = np.asarray(_IM(_batch(pad=pad), **kw).values)
        assert np.all(np.isfinite(out))
        assert_array_roundoff(
            out, ref, n_ops=32 * _BCAP + 64, dtype=np.float64, label=f"duration unit significant pad={pad}"
        )


def test_significant_duration_entry_names_units_degrees():
    """Entry names are name-major then component, unit s, degree 0, periods 0. Reference key: none."""
    out = _IM(_batch(), periods=_PERIODS, damping=_DAMPING)
    assert out.names == ("D5-75:H1", "D5-75:H2", "D5-95:H1", "D5-95:H2")
    assert out.units == (TIME_UNITS[0],) * 4
    assert out.degrees == (0, 0, 0, 0)
    assert out.values.shape == (3, 4)
    np.testing.assert_array_equal(np.asarray(out.periods), np.zeros(4))
    meta = SignificantDuration.metadata
    assert meta.family == "im"
    assert meta.key == "im.duration.significant"
    assert {"amplitude_linearity", "time_shift_invariance"} <= meta.invariants
    assert {"jvp", "vjp"} <= meta.ad_modes
    values = np.asarray(out.values)
    assert np.all(values[..., :2] <= values[..., 2:] + 0.0), "D5-75 cannot exceed D5-95"
