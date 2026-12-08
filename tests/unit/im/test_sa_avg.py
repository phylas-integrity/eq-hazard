"""Unit tests of ``eqhazard.im.sa_avg`` (contract phase-02, E14). No reference key is read.

Law: E14, the geometric mean of the spectral ordinates ``PSA(T_i)`` over the requested periods (definition only, no
reference value). Expected values are rebuilt from the NumPy recurrence (``sdof_peaks_np``) and, for the exactness test,
from the closed-form impulse response at 50 digits.
"""

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.core import units
from eqhazard.im import _common
from eqhazard.im.sa_avg import SaAvg
from eqhazard.im.sdof import sdof_peaks_np
from eqhazard.testing.motions import impulse
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

KEY = "im.sa_avg"


def test_sa_avg_is_registered_with_declared_modes():
    """The class registers under its contract key in the im family with the declared AD modes and invariants."""
    entry = registry.get(KEY)
    meta = entry.metadata
    assert meta is SaAvg.metadata
    assert meta.family == "im"
    assert meta.ad_modes == frozenset({"jvp", "vjp"})
    assert meta.invariants == frozenset({"amplitude_linearity", "time_shift_invariance"})
    assert len(meta.non_smooth) >= 1
    assert isinstance(entry.factory(), SaAvg)
    assert set(entry.smoke_case()) == set(meta.invariants)
    motion, periods, damping = _common.smoke_pair()
    out = entry.factory()(motion, periods=periods, damping=damping)
    assert out.names == ("Sa_avg:H1", "Sa_avg:H2")


def test_sa_avg_is_the_geometric_mean_of_the_numpy_psa_and_layout():
    """E14 against the independent NumPy recurrence (E8): one entry per component, m/s^2, degree 1, period 0."""
    motion, periods, damping = _common.smoke_pair()
    out = SaAvg()(motion, periods=periods, damping=damping)
    n_valid = int(motion.n_valid)
    expected = []
    for c in range(len(motion.components)):
        psa = sdof_peaks_np(
            np.asarray(motion.acc)[c], n_valid, float(motion.dt), np.asarray(periods), np.asarray([damping])
        )["PSA"][:, 0]
        expected.append(np.exp(np.mean(np.log(psa))))
    assert out.names == tuple(f"Sa_avg:{c}" for c in motion.components)
    assert out.units == (units.ACCELERATION_UNITS[0],) * 2
    assert out.degrees == (1, 1)
    assert out.values.shape == (2,)
    assert_array_roundoff(out.periods, np.zeros(2), n_ops=4, dtype=np.float64, label="Sa_avg periods")
    assert_array_roundoff(
        out.values, np.asarray(expected), n_ops=32 * n_valid + 64 + 4 * len(periods), dtype=np.float64, label="Sa_avg"
    )


_DPS = 50
_IMPULSE_N = 64
_IMPULSE_INDEX = 10
_IMPULSE_AMPLITUDE = 1.0  # test design values, not reference values
_DT = 0.01


def _exact_impulse_sa_avg(periods: tuple[float, ...], zeta: float) -> mp.mpf:
    """E14 at 50 digits from E9, ``u(t_k) = -int g(t_k - tau) a(tau) d tau`` over the PL triangle."""
    with mp.workdps(_DPS):
        h, amp, z = mp.mpf(_DT), mp.mpf(_IMPULSE_AMPLITUDE), mp.mpf(zeta)
        t_lo, t_mid, t_hi = ((_IMPULSE_INDEX + d) * h for d in (-1, 0, 1))
        logs = []
        for period in periods:
            om = 2 * mp.pi / mp.mpf(period)
            wd = om * mp.sqrt(1 - z * z)

            def g(t, om=om, wd=wd):
                return mp.exp(-z * om * t) * mp.sin(wd * t) / wd

            peak = mp.mpf(0)
            for k in range(_IMPULSE_N):
                t = k * h
                u = mp.mpf(0)
                if t > t_lo:  # rising ramp a = amp (tau - t_lo) / h on [t_lo, t_mid]
                    u -= mp.quad(lambda tau, t=t: g(t - tau) * amp * (tau - t_lo) / h, [t_lo, min(t, t_mid)])
                if t > t_mid:  # falling ramp a = amp (t_hi - tau) / h on [t_mid, t_hi]
                    u -= mp.quad(lambda tau, t=t: g(t - tau) * amp * (t_hi - tau) / h, [t_mid, min(t, t_hi)])
                peak = max(peak, abs(u))
            logs.append(mp.log(om * om * peak))
        return mp.exp(sum(logs) / len(logs))


def test_sa_avg_exact_on_impulse():
    """E14 on the PL triangle of a one-sample impulse: SD from the closed-form damped response (E9) at 50 digits."""
    periods, zeta = (0.1, 0.5, 1.0, 2.0), 0.05
    motion = impulse(amplitude=_IMPULSE_AMPLITUDE, dt=_DT, n=_IMPULSE_N, index=_IMPULSE_INDEX)
    out = SaAvg()(motion, periods=jnp.asarray(periods), damping=zeta)
    exact = _exact_impulse_sa_avg(periods, zeta)
    with mp.workdps(_DPS):
        defect = float(abs(mp.mpf(float(out.values[0])) - exact))
    n_ops = 32 * _IMPULSE_N + 64 + 4 * len(periods)
    assert_roundoff(defect, scale=float(exact), n_ops=n_ops, dtype=np.float64, label="Sa_avg impulse")


def _with_padding(motion, fill: float):
    """Return the record with samples from index 150 on replaced by ``fill`` and ``n_valid = 150``."""
    acc = motion.acc[..., :200].at[..., 150:].set(fill)
    return motion.__class__.create(
        acc, 0.01, provenance=motion.provenance, source=motion.source, n_valid=jnp.asarray(150)
    )


def test_sa_avg_ignores_nan_padding_and_uses_the_damping():
    """NaN past ``n_valid`` cannot leak (zero padding gives the same value); a different damping changes the value."""
    motion, periods, damping = _common.smoke_pair()
    im = SaAvg()
    dirty = im(_with_padding(motion, jnp.nan), periods=periods, damping=damping)
    clean = im(_with_padding(motion, 0.0), periods=periods, damping=damping)
    assert bool(jnp.all(jnp.isfinite(dirty.values)))
    assert_array_roundoff(dirty.values, clean.values, n_ops=32 * 150 + 64 + 16, dtype=np.float64, label="Sa_avg NaN")
    damped = im(_with_padding(motion, 0.0), periods=periods, damping=0.3)
    assert bool(jnp.all(damped.values < 0.9 * clean.values))  # 30 percent damping lowers every ordinate


def test_sa_avg_zero_record_fails_loudly():
    """A zero record has PSA = 0 and ln PSA = -inf: the call raises instead of returning 0 silently (E14 validity)."""
    motion, periods, damping = _common.smoke_pair()
    zero = motion.__class__.create(jnp.zeros_like(motion.acc), 0.01, provenance=motion.provenance, source=motion.source)
    with pytest.raises(Exception, match="PSA"):
        SaAvg()(zero, periods=periods, damping=damping)


def test_sa_avg_validation():
    """Wrong units, empty periods, non-positive periods and out-of-range damping are refused."""
    motion, periods, damping = _common.smoke_pair()
    im = SaAvg()
    bad = motion.__class__.create(motion.acc, 0.01, provenance=motion.provenance, source=motion.source, units="g")
    with pytest.raises(ValueError, match="m/s"):
        im(bad, periods=periods, damping=damping)
    with pytest.raises(ValueError, match="periods"):
        im(motion, periods=jnp.zeros((0,)), damping=damping)
    with pytest.raises(ValueError, match="period"):
        im(motion, periods=jnp.asarray([0.5, 0.0]), damping=damping)
    with pytest.raises(ValueError, match="damping"):
        im(motion, periods=periods, damping=1.5)


def test_sa_avg_is_a_geometric_not_arithmetic_mean():
    """E14: one period gives that PSA; for spread ordinates the geometric mean is strictly below the arithmetic one."""
    motion, periods, damping = _common.smoke_pair()
    n_valid = int(motion.n_valid)
    acc, dt = np.asarray(motion.acc)[0], float(motion.dt)
    psa = sdof_peaks_np(acc, n_valid, dt, np.asarray(periods), np.asarray([damping]))["PSA"][:, 0]
    im = SaAvg()
    single = im(motion, periods=periods[1:2], damping=damping).values[0]
    assert_array_roundoff(single, psa[1], n_ops=32 * n_valid + 64 + 4, dtype=np.float64, label="Sa_avg single period")
    full = float(im(motion, periods=periods, damping=damping).values[0])
    assert full < float(np.mean(psa)) - 1e-3 * float(np.mean(psa))  # non-vacuity: differs from the arithmetic mean
    assert full > float(np.min(psa))


def test_sa_avg_gradient_is_finite_and_satisfies_euler_identity():
    """Degree 1 (E14 homogeneity): sum_k a_k dSa/da_k = Sa_avg (Euler), with finite reverse-mode gradients."""
    motion, periods, damping = _common.smoke_pair()
    im = SaAvg()
    acc = motion.acc[:1]  # first component only

    def f(a):
        m = motion.__class__.create(a, 0.01, provenance=motion.provenance, source=motion.source)
        return im(m, periods=periods, damping=damping).values[0]

    value, grad = jax.value_and_grad(f)(acc)
    assert bool(jnp.all(jnp.isfinite(grad)))
    assert bool(jnp.any(grad != 0.0))
    euler = float(jnp.sum(acc * grad))
    assert_roundoff(
        euler - float(value),
        scale=float(value),
        n_ops=32 * acc.shape[-1] + 64 + 16,
        dtype=np.float64,
        label="Sa_avg Euler",
    )
