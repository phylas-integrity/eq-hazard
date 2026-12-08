"""Scalar intensity measures PGA, PGV, PGD, Arias, CAV (contract phase-02 section 2.4, equations E11 and E12).

Laws: piecewise-linear integration rules E11 (one convention for every integral), Arias factor pi / (2 g_n) E12.
Reference keys: standard_gravity (VERIFIED, read only through ``core.units``); arias1970 is read only in
``tests/verification/im/test_scalar_ims.py``.
"""

import itertools
import math
from fractions import Fraction

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core.interfaces import Motion
from eqhazard.core.units import ACC_UNITS, LENGTH_UNITS, VELOCITY_UNITS, standard_gravity
from eqhazard.im.scalar import CAV, AriasIntensity, PeakMotion, pl_abs_integral, pl_energy, pl_velocity_displacement
from eqhazard.motion.provenance import Provenance
from eqhazard.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

_DT = Fraction(1, 2)  # dyadic test design value: every hand number below is exact in binary floating point
_ACC = (  # two components, six valid samples then NaN padding to capacity 8 (design values, not reference values)
    (Fraction(0), Fraction(2), Fraction(2), Fraction(-2), Fraction(0), Fraction(1)),
    (Fraction(1), Fraction(1), Fraction(-3), Fraction(-3), Fraction(4), Fraction(0)),
)
_N_VALID = 6
_CAP = 8


def _padded() -> np.ndarray:
    out = np.full((len(_ACC), _CAP), np.nan)
    for c, row in enumerate(_ACC):
        out[c, :_N_VALID] = [float(x) for x in row]
    return out


def _hand_velocity_displacement(row: tuple[Fraction, ...]) -> tuple[list[Fraction], list[Fraction]]:
    """Integrate the piecewise-linear record in exact rational arithmetic.

    On a segment a(s) = a0 + (a1 - a0) s / dt: v(s) = v0 + a0 s + (a1 - a0) s^2 / (2 dt) and
    d(dt) = d0 + v0 dt + a0 dt^2 / 2 + (a1 - a0) dt^2 / 6 (term-by-term integration, not the E11 grouping).
    """
    v, d = [Fraction(0)], [Fraction(0)]
    for a0, a1 in itertools.pairwise(row):
        d.append(d[-1] + v[-1] * _DT + a0 * _DT**2 / 2 + (a1 - a0) * _DT**2 / 6)
        v.append(v[-1] + a0 * _DT + (a1 - a0) * _DT / 2)
    return v, d


def test_pl_velocity_displacement_hand_case():
    """E11: v and d of a piecewise-linear record equal the exact rational integrals at every valid sample.

    NaN padding must not leak (masking is inside the helper). Reference key: none (hand arithmetic).
    """
    acc = jnp.asarray(_padded())
    v, d = pl_velocity_displacement(acc, jnp.asarray(_N_VALID), jnp.asarray(float(_DT)))
    assert v.shape == d.shape == (len(_ACC), _CAP)
    assert not np.any(np.isnan(np.asarray(v))), "NaN padding leaked into the velocity"
    assert not np.any(np.isnan(np.asarray(d))), "NaN padding leaked into the displacement"
    for c, row in enumerate(_ACC):
        ev, ed = _hand_velocity_displacement(row)
        assert_array_roundoff(
            np.asarray(v[c, :_N_VALID]),
            np.asarray([float(x) for x in ev]),
            n_ops=2 * _N_VALID,
            dtype=np.float64,
            label=f"scalar unit pl_velocity c={c}",
        )
        assert_array_roundoff(
            np.asarray(d[c, :_N_VALID]),
            np.asarray([float(x) for x in ed]),
            n_ops=4 * _N_VALID,
            dtype=np.float64,
            label=f"scalar unit pl_displacement c={c}",
        )


def _hand_energy(row: tuple[Fraction, ...]) -> list[Fraction]:
    """Cumulative int a^2 dt of a PL record by Simpson's rule, exact for the quadratic a^2 on each segment."""
    out = [Fraction(0)]
    for a0, a1 in itertools.pairwise(row):
        mid = (a0 + a1) / 2
        out.append(out[-1] + _DT * (a0**2 + 4 * mid**2 + a1**2) / 6)
    return out


def test_pl_energy_hand_case():
    """E11: cumulative int a^2 dt equals the exact Simpson integral on every valid sample; flat after n_valid.

    Reference key: none (hand arithmetic; Simpson is a different route from the E11 closed form).
    """
    acc = jnp.asarray(_padded())
    e = pl_energy(acc, jnp.asarray(_N_VALID), jnp.asarray(float(_DT)))
    assert e.shape == (len(_ACC), _CAP)
    assert not np.any(np.isnan(np.asarray(e))), "NaN padding leaked into the energy"
    for c, row in enumerate(_ACC):
        expected = _hand_energy(row)
        assert_array_roundoff(
            np.asarray(e[c, :_N_VALID]),
            np.asarray([float(x) for x in expected]),
            n_ops=4 * _N_VALID,
            dtype=np.float64,
            label=f"scalar unit pl_energy c={c}",
        )
        np.testing.assert_array_equal(
            np.asarray(e[c, _N_VALID:]), np.full(_CAP - _N_VALID, np.asarray(e[c, _N_VALID - 1]))
        )


def _hand_abs_integral(row: tuple[Fraction, ...]) -> Fraction:
    """Integral of |a| over a PL record: a trapezoid per segment, or two triangles split at the zero crossing."""
    total = Fraction(0)
    for a0, a1 in itertools.pairwise(row):
        if a0 * a1 >= 0:
            total += _DT * (abs(a0) + abs(a1)) / 2
        else:
            t0 = _DT * abs(a0) / (abs(a0) + abs(a1))  # time of the zero crossing inside the segment
            total += t0 * abs(a0) / 2 + (_DT - t0) * abs(a1) / 2
    return total


def test_pl_abs_integral_hand_case():
    """E11: int |a| dt equals the hand integral, including the sign-change branch (two triangles).

    Both rows contain a sign change (+2 to -2 and -3 to 4 across one segment). Reference key: none.
    """
    acc = jnp.asarray(_padded())
    cav = pl_abs_integral(acc, jnp.asarray(_N_VALID), jnp.asarray(float(_DT)))
    assert cav.shape == (len(_ACC),)
    expected = np.asarray([float(_hand_abs_integral(row)) for row in _ACC])
    assert_array_roundoff(
        np.asarray(cav), expected, n_ops=4 * _N_VALID, dtype=np.float64, label="scalar unit pl_abs_integral"
    )


_PERIODS = jnp.asarray([0.5, 1.0])  # accepted and ignored by every scalar measure (design values)
_DAMPING = 0.05  # accepted and ignored (design value)


def _motion() -> Motion:
    """Build the hand record as a Motion: capacity 8, 6 valid samples, NaN padding, synthetic provenance."""
    return Motion.create(
        jnp.asarray(_padded()),
        float(_DT),
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:hand",
        components=("H1", "H2"),
        n_valid=jnp.asarray(_N_VALID),
    )


def test_peak_motion_hand_case():
    """E11 / R3: PGA is the exact PL peak, PGV and PGD the sample peaks of the exact integrals.

    Entries are kind-major then component, in the order given by ``kinds``. Reference key: none (hand arithmetic).
    """
    out = PeakMotion(kinds=("PGA", "PGV", "PGD"))(_motion(), periods=_PERIODS, damping=_DAMPING)
    expected = []
    for kind in ("PGA", "PGV", "PGD"):
        for row in _ACC:
            ev, ed = _hand_velocity_displacement(row)
            series = {"PGA": list(row), "PGV": ev, "PGD": ed}[kind]
            expected.append(float(max(abs(x) for x in series)))
    assert out.names == ("PGA:H1", "PGA:H2", "PGV:H1", "PGV:H2", "PGD:H1", "PGD:H2")
    assert out.values.shape == (6,)
    assert_array_roundoff(
        np.asarray(out.values), np.asarray(expected), n_ops=8 * _N_VALID, dtype=np.float64, label="scalar unit peak"
    )


def test_arias_hand_case():
    """Check E12, I_A = pi / (2 g_n) int a^2 dt per component.

    g_n comes from ``core.units.standard_gravity`` (key standard_gravity, VERIFIED); the integral is the exact
    Simpson value of the hand record.
    """
    out = AriasIntensity()(_motion(), periods=_PERIODS, damping=_DAMPING)
    g = standard_gravity()
    expected = [float(_hand_energy(row)[-1]) * math.pi / (2.0 * g) for row in _ACC]
    assert out.names == ("AI:H1", "AI:H2")
    assert_array_roundoff(
        np.asarray(out.values),
        np.asarray(expected),
        n_ops=4 * _N_VALID + 8,
        dtype=np.float64,
        label="scalar unit arias",
    )


def test_cav_hand_case():
    """Check CAV = int |a| dt per component (E11) on the hand record, including its sign-change segments."""
    out = CAV()(_motion(), periods=_PERIODS, damping=_DAMPING)
    expected = [float(_hand_abs_integral(row)) for row in _ACC]
    assert out.names == ("CAV:H1", "CAV:H2")
    assert_array_roundoff(
        np.asarray(out.values), np.asarray(expected), n_ops=4 * _N_VALID, dtype=np.float64, label="scalar unit cav"
    )


# ---------------------------------------------------------------------------------------------------------
# Contract C03 tests, shared by every class of the module (the classes are listed in ``_IMS``)
# ---------------------------------------------------------------------------------------------------------
_IMS = {"peak": PeakMotion(kinds=("PGA", "PGV", "PGD")), "arias": AriasIntensity(), "cav": CAV()}
_BCAP = 40
_NV = (40, 25, 7)  # three records of different valid length (design values)


def _batch(dtype=np.float64, pad: float = np.nan) -> Motion:
    """Build a batch of 3 records, 2 components, capacity 40, with ``pad`` written beyond each ``n_valid``."""
    rng = np.random.default_rng(12)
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
@pytest.mark.parametrize("name", list(_IMS))
def test_scalar_im_dtype_preserved(name, dtype):
    """The output dtype equals the record dtype (library code is dtype-generic). Reference key: none."""
    out = _IMS[name](_batch(dtype), periods=_PERIODS.astype(dtype), damping=_DAMPING)
    assert out.values.dtype == np.dtype(dtype)
    assert out.periods.dtype == np.dtype(dtype)
    assert np.all(np.isfinite(np.asarray(out.values)))


def _single(m: Motion, i: int) -> Motion:
    return Motion.create(
        m.acc[i],
        m.dt,
        provenance=m.provenance,
        source=m.source,
        components=m.components,
        n_valid=m.n_valid[i],
    )


@pytest.mark.parametrize("name", list(_IMS))
def test_scalar_im_jit_eager_vmap_agree(name):
    """Eager, ``eqx.filter_jit``, ``eqx.filter_vmap`` over the batch and a Python loop give the same values.

    All are the same arithmetic, so the bound is round-off with ``n_ops = 32 n + 64`` (capacity 40). Reference
    key: none.
    """
    im, m = _IMS[name], _batch()
    kw = {"periods": _PERIODS, "damping": _DAMPING}
    eager = np.asarray(im(m, **kw).values)
    jitted = np.asarray(eqx.filter_jit(lambda mm: im(mm, **kw))(m).values)
    vmapped = np.asarray(
        eqx.filter_vmap(
            lambda acc, nv: (
                im(
                    Motion.create(
                        acc, m.dt, provenance=m.provenance, source=m.source, components=m.components, n_valid=nv
                    ),
                    **kw,
                ).values
            )
        )(m.acc, m.n_valid)
    )
    looped = np.stack([np.asarray(im(_single(m, i), **kw).values) for i in range(3)])
    n_ops = 32 * _BCAP + 64
    for label, other in (("jit", jitted), ("vmap", vmapped), ("loop", looped)):
        assert other.shape == eager.shape
        assert_array_roundoff(other, eager, n_ops=n_ops, dtype=np.float64, label=f"scalar unit {name} {label}")


@pytest.mark.parametrize("name", list(_IMS))
def test_scalar_im_one_trace_per_shape(name):
    """Three calls with equal shapes and different values trace once (periods are arrays, not static)."""
    im = _IMS[name]

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m: Motion, periods, damping):
        return im(m, periods=periods, damping=damping).values

    fast = eqx.filter_jit(run)
    for scale in (1.0, 2.0, -3.0):
        m = _batch()
        m = Motion.create(
            m.acc * scale, m.dt, provenance=m.provenance, source=m.source, components=m.components, n_valid=m.n_valid
        )
        fast(m, _PERIODS * scale, jnp.asarray(_DAMPING * abs(scale)))


_BAD_CONFIGS = {
    "arias": (),  # no static configuration to get wrong
    "cav": (),
    "peak": (
        lambda: PeakMotion(kinds=()),
        lambda: PeakMotion(kinds=("PGA", "PGA")),
        lambda: PeakMotion(kinds=("PGA", "PSA")),
    ),
}


@pytest.mark.parametrize("name", list(_IMS))
def test_scalar_im_invalid_config_raises(name):
    """Bad static configuration raises ValueError at construction; bad records raise ValueError at call.

    Records: acceleration not in m/s^2 and a record with a single valid sample (no PL segment). Reference key: none.
    """
    for build in _BAD_CONFIGS[name]:
        with pytest.raises(ValueError, match="kind"):
            build()
    m = _batch()
    bad_units = Motion.create(m.acc, m.dt, provenance=m.provenance, source=m.source, units="cm/s^2", n_valid=m.n_valid)
    with pytest.raises(ValueError, match="cm/s"):
        _IMS[name](bad_units, periods=_PERIODS, damping=_DAMPING)
    short = Motion.create(m.acc, m.dt, provenance=m.provenance, source=m.source, n_valid=jnp.asarray([40, 1, 7]))
    with pytest.raises(ValueError, match="n_valid"):
        _IMS[name](short, periods=_PERIODS, damping=_DAMPING)


@pytest.mark.parametrize("name", list(_IMS))
def test_scalar_im_nan_padding_ignored(name):
    """Samples beyond ``n_valid`` never reach the result: NaN, huge and zero padding give identical values.

    The three records have n_valid 40, 25 and 7 of capacity 40. Reference key: none.
    """
    kw = {"periods": _PERIODS, "damping": _DAMPING}
    ref = np.asarray(_IMS[name](_batch(pad=0.0), **kw).values)
    assert np.all(np.isfinite(ref))
    for pad in (np.nan, 1.0e6):
        out = np.asarray(_IMS[name](_batch(pad=pad), **kw).values)
        assert_array_roundoff(out, ref, n_ops=32 * _BCAP + 64, dtype=np.float64, label=f"scalar unit {name} pad={pad}")
        assert np.all(np.isfinite(out))


_LAYOUT = {  # (names, units, degrees) written out by hand: kind-major, then component
    "peak": (
        ("PGA:H1", "PGA:H2", "PGV:H1", "PGV:H2", "PGD:H1", "PGD:H2"),
        (ACC_UNITS, ACC_UNITS, VELOCITY_UNITS[0], VELOCITY_UNITS[0], LENGTH_UNITS[1], LENGTH_UNITS[1]),
        (1, 1, 1, 1, 1, 1),
    ),
    "arias": (("AI:H1", "AI:H2"), (VELOCITY_UNITS[0], VELOCITY_UNITS[0]), (2, 2)),
    "cav": (("CAV:H1", "CAV:H2"), (VELOCITY_UNITS[0], VELOCITY_UNITS[0]), (1, 1)),
}


@pytest.mark.parametrize("name", list(_IMS))
def test_scalar_im_entry_names_units_degrees(name):
    """Entry names, units and homogeneity degrees follow the IMVector layout; periods are 0. Reference key: none."""
    out = _IMS[name](_batch(), periods=_PERIODS, damping=_DAMPING)
    names, unit_names, degrees = _LAYOUT[name]
    assert out.names == names
    assert out.units == unit_names
    assert out.degrees == degrees
    assert out.values.shape == (3, len(names))
    np.testing.assert_array_equal(np.asarray(out.periods), np.zeros(len(names)))
    meta = _IMS[name].metadata
    assert meta.family == "im"
    assert {"amplitude_linearity", "time_shift_invariance"} <= meta.invariants
    assert {"jvp", "vjp"} <= meta.ad_modes
