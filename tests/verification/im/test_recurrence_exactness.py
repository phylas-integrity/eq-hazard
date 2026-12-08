"""P02-C02: the exact recurrence is exact under refinement; Newmark average acceleration is second order (E4, E10).

Law: Nigam and Jennings (1969) exactness for piecewise-linear input (key nigam_jennings1969, derive-and-check) and
Newmark (1959) average acceleration (key newmark1959, derive-and-check). The reference is the 50-digit mpmath
propagation of E4 (matrix exponential of the 4 x 4 matrix K) over the knot intervals; nothing is read from
``eqhazard`` to build a reference value.
"""

import functools

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp

from eqhazard.im import sdof
from eqhazard.testing.tolerances import ToleranceError, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.verification

DPS = 50
DELTA = 0.02  # knot spacing [s]
N_KNOTS = 501
_OMEGA_UNIT = 2.0 * np.pi  # float(2 pi): omega = _OMEGA_UNIT / T
# (T [s], zeta, levels): theta = 2 pi dt / T <= 0.13 at the coarsest level keeps Newmark asymptotic (E10).
CASES = [(1.0, 0.05, range(0, 6)), (3.0, 0.2, range(0, 6)), (0.3, 0.0, range(2, 7))]


def _knots() -> np.ndarray:
    return np.random.default_rng(1).standard_normal(N_KNOTS)


def _level_samples(level: int) -> np.ndarray:
    """PL samples of the knot function at dt_l = DELTA / 2^l (np.interp is exact on the knots)."""
    n = (N_KNOTS - 1) * 2**level + 1
    return np.interp(np.arange(n) * (DELTA / 2**level), np.arange(N_KNOTS) * DELTA, _knots())


@functools.cache
def _reference(period: float, zeta: float):
    """Scaled exact states (omega u, v) at the knots: exp(K) applied 500 times at 50 digits, from rest."""
    a = _knots()
    omega = _OMEGA_UNIT / period
    with mp.workdps(DPS):
        z, th = mp.mpf(zeta), mp.mpf(omega) * mp.mpf(DELTA)
        K = mp.matrix([[0, th, 0, 0], [-th, -2 * z * th, -1, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
        E = mp.expm(K)
        y = mp.matrix([0, 0])
        states = [(mp.mpf(0), mp.mpf(0))]
        for k in range(N_KNOTS - 1):
            q0, q1 = (
                mp.mpf(DELTA) * mp.mpf(float(a[k])),
                mp.mpf(DELTA) * (mp.mpf(float(a[k + 1])) - mp.mpf(float(a[k]))),
            )
            y = E[0:2, 0:2] * y + E[0:2, 2] * q0 + E[0:2, 3] * q1
            states.append((y[0], y[1]))
        return states


def _defect(lib_u: np.ndarray, lib_v: np.ndarray, period: float, level: int, ref) -> tuple[float, float]:
    """Return (max over knots |y_lib - y_ref| in scaled coordinates, S_y) with the difference at 50 digits."""
    omega, stride = _OMEGA_UNIT / period, 2**level
    with mp.workdps(DPS):
        err = max(
            max(
                abs(mp.mpf(float(omega * lib_u[j * stride])) - ref[j][0]),
                abs(mp.mpf(float(lib_v[j * stride])) - ref[j][1]),
            )
            for j in range(N_KNOTS)
        )
        peak = max(max(abs(r[0]), abs(r[1])) for r in ref)
        dt_amp = mp.mpf(DELTA) / stride * mp.mpf(float(np.max(np.abs(_knots()))))
        return float(err), float(max(peak, dt_amp))


def _nj(level: int, period: float, zeta: float) -> tuple[np.ndarray, np.ndarray]:
    acc = _level_samples(level)
    u, v = sdof.sdof_history(
        jnp.asarray(acc)[None, :], jnp.asarray(acc.size), DELTA / 2**level, jnp.array([period]), jnp.array([zeta])
    )
    return np.asarray(u)[0, 0, 0], np.asarray(v)[0, 0, 0]


def _n_ops(level: int) -> int:
    return 32 * ((N_KNOTS - 1) * 2**level + 1) + 64


@pytest.mark.parametrize(("period", "zeta", "levels"), CASES)
def test_nj_exact_under_refinement(period, zeta, levels):
    """E4 is exact for PL input: every level reproduces the knot states at round-off (E19, nigam_jennings1969)."""
    ref = _reference(period, zeta)
    for level in levels:
        u, v = _nj(level, period, zeta)
        defect, s_y = _defect(u, v, period, level, ref)
        assert_roundoff(
            defect,
            scale=s_y,
            n_ops=_n_ops(level),
            dtype=np.float64,
            label=f"C02 exact T={period} zeta={zeta} level={level}",
        )


def _newmark(level: int, period: float, zeta: float) -> tuple[np.ndarray, np.ndarray]:
    acc = _level_samples(level)
    u, v = sdof.newmark_history(
        jnp.asarray(acc)[None, :], jnp.asarray(acc.size), DELTA / 2**level, jnp.array([period]), jnp.array([zeta])
    )
    return np.asarray(u)[0, 0, 0], np.asarray(v)[0, 0, 0]


@pytest.mark.parametrize(("period", "zeta", "levels"), CASES)
def test_newmark_converges_order_2(period, zeta, levels):
    """E10: Newmark average acceleration (trapezoidal rule) converges at order 2 to the exact knot displacement."""
    ref = _reference(period, zeta)
    omega = _OMEGA_UNIT / period
    hs, errs = [], []
    for level in levels:
        u, _ = _newmark(level, period, zeta)
        stride = 2**level
        with mp.workdps(DPS):
            errs.append(
                float(max(abs(mp.mpf(float(u[j * stride])) - ref[j][0] / mp.mpf(omega)) for j in range(N_KNOTS)))
            )
        hs.append(DELTA / stride)
    with mp.workdps(DPS):
        u_max = float(max(abs(r[0]) for r in ref) / mp.mpf(omega))
    assert_convergence_order(
        hs,
        errs,
        expected=2.0,
        reference_abs=u_max,
        label=f"C02 newmark order T={period} zeta={zeta}",
        n_ops_hint=_n_ops(max(levels)),
    )


@pytest.mark.parametrize(("period", "zeta", "levels"), CASES)
def test_newmark_is_not_exact(period, zeta, levels):
    """Non-vacuity: the exactness assertion applied to Newmark raises (its defect is O(dt^2), far above round-off)."""
    ref = _reference(period, zeta)
    level = levels[0]
    u, v = _newmark(level, period, zeta)
    defect, s_y = _defect(u, v, period, level, ref)
    with pytest.raises(ToleranceError):
        assert_roundoff(
            defect,
            scale=s_y,
            n_ops=_n_ops(level),
            dtype=np.float64,
            label=f"C02 newmark must fail exactness T={period} zeta={zeta} level={level}",
        )


@pytest.mark.parametrize(("period", "zeta", "levels"), CASES)
def test_newmark_jax_matches_numpy(period, zeta, levels):
    """The scan implementation of E10 equals the Python-loop implementation (cross-implementation identity)."""
    level = levels[0]
    acc = _level_samples(level)
    u, v = _newmark(level, period, zeta)
    un, vn = sdof.newmark_history_np(acc, acc.size, DELTA / 2**level, period, zeta)
    omega = _OMEGA_UNIT / period
    scale = float(max(np.max(np.abs(omega * un)), np.max(np.abs(vn))))
    assert_roundoff(
        float(max(np.max(np.abs(u - un)) * omega, np.max(np.abs(v - vn)))),
        scale=scale,
        n_ops=_n_ops(level),
        dtype=np.float64,
        label=f"C02 newmark jax vs numpy T={period} zeta={zeta}",
    )


def test_newmark_parameters_derived():
    """E10 (newmark1959, derive-and-check): gamma = 1/2 and beta = 1/4 follow from a constant average acceleration."""
    s, h, ak, ak1, v0, u0, gam, bet = sp.symbols("s h a_k a_k1 v_k u_k gamma beta")
    avg = (ak + ak1) / 2  # assumption of the method: the acceleration on the step is constant
    v1 = v0 + sp.integrate(avg, (s, 0, h))
    u1 = u0 + h * v0 + sp.integrate(sp.integrate(avg, (s, 0, s)), (s, 0, h))
    general_v = v0 + h * ((1 - gam) * ak + gam * ak1)
    general_u = u0 + h * v0 + h**2 * ((sp.Rational(1, 2) - bet) * ak + bet * ak1)
    sol = sp.solve([sp.expand(v1 - general_v).coeff(ak1, 1), sp.expand(u1 - general_u).coeff(ak1, 1)], [gam, bet])
    assert sol == {gam: sp.Rational(1, 2), bet: sp.Rational(1, 4)}
    assert sp.expand(v1 - general_v.subs(sol)) == 0
    assert sp.expand(u1 - general_u.subs(sol)) == 0
