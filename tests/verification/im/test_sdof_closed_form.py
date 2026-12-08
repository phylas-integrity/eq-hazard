"""P02-C01: the exact SDOF recurrence against closed forms at 50 digits (contract phase-02 E4 to E9, E19).

Law: Nigam and Jennings (1969) exact step for piecewise-linear input (key nigam_jennings1969, derive-and-check). The
reference is rebuilt here: the E7 SymPy derivation (impulse response, exponential integrals, no ``simplify``) is
evaluated by mpmath at 50 digits and checked against the matrix exponential of the 4 x 4 matrix K of E4. Nothing is
read from ``eqhazard`` to build a reference value.
"""

import functools

import equinox as eqx
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp

from eqhazard.im import sdof
from eqhazard.testing.motions import impulse
from eqhazard.testing.tolerances import (
    ToleranceError,
    assert_array_roundoff,
    assert_convergence_order,
    assert_roundoff,
)

pytestmark = pytest.mark.verification

DPS = 50
ZETAS = (0.0, 0.02, 0.05, 0.2)
THETAS = tuple(float(x) for x in np.geomspace(1e-5, 4.0 * np.pi, 12))
_OMEGA = 2.0 * np.pi  # float(2 pi): T = 1 s gives omega exactly this float; the reference uses the same float


@functools.cache
def _derivation():
    """E7: SymPy one-step map of the oscillator for PL input, lambdified to mpmath (computed once per session)."""
    l1, l2 = sp.symbols("l1 l2", nonzero=True)
    t, tau, dt, ak, ak1, u0, v0 = sp.symbols("t tau dt ak ak1 u0 v0")
    g = (sp.exp(l1 * t) - sp.exp(l2 * t)) / (l1 - l2)
    w = ak + (ak1 - ak) * tau / dt
    forced = -sp.integrate(g.subs(t, t - tau) * w, (tau, 0, t))
    homog = u0 * sp.diff(g, t) + (v0 - (l1 + l2) * u0) * g
    u = homog + forced
    v = sp.diff(u, t)
    fn = sp.lambdify((l1, l2, t, dt, u0, v0, ak, ak1), (u.subs(t, t), v), modules="mpmath")
    return fn


def _step_matrix_e7(zeta: float, theta: float, omega: float, dt: float):
    """Scaled E4 coefficients (Phi, Gamma0, Gamma1) from the E7 derivation at 50 digits."""
    with mp.workdps(DPS):
        z, om, h = mp.mpf(zeta), mp.mpf(omega), mp.mpf(dt)
        wd = om * mp.sqrt(1 - z * z)
        l1, l2 = -z * om + 1j * wd, -z * om - 1j * wd
        fn = _derivation()

        def col(u0, v0, ak, ak1):
            u, v = fn(l1, l2, h, h, u0, v0, ak, ak1)
            return mp.re(u), mp.re(v)

        uu0, vu0 = col(1, 0, 0, 0)
        uv0, vv0 = col(0, 1, 0, 0)
        uak, vak = col(0, 0, 1, 0)
        uak1, vak1 = col(0, 0, 0, 1)
        phi = [[uu0, om * uv0], [vu0 / om, vv0]]
        g0 = [om * (uak + uak1) / h, (vak + vak1) / h]
        g1 = [om * uak1 / h, vak1 / h]
        return phi, g0, g1


def _step_matrix_expm(zeta: float, omega: float, dt: float):
    """Scaled E4 coefficients from exp(K) with the 4 x 4 matrix K of E4 at 50 digits."""
    with mp.workdps(DPS):
        z, th = mp.mpf(zeta), mp.mpf(omega) * mp.mpf(dt)
        K = mp.matrix([[0, th, 0, 0], [-th, -2 * z * th, -1, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
        E = mp.expm(K)
        phi = [[E[0, 0], E[0, 1]], [E[1, 0], E[1, 1]]]
        return phi, [E[0, 2], E[1, 2]], [E[0, 3], E[1, 3]]


def _flat_mp(m) -> list:
    phi, g0, g1 = m
    return [*phi[0], *phi[1], *g0, *g1]


def _flat(m) -> np.ndarray:
    return np.array([float(x) for x in _flat_mp(m)])


@pytest.mark.parametrize("zeta", [0.0, 0.2])
@pytest.mark.parametrize("theta", [0.01, 1.0, 7.0])
def test_e7_derivation_matches_matrix_exponential(zeta, theta):
    """E7 vs the E4 definition: the SymPy derivation equals exp(K) at 50 digits (key nigam_jennings1969)."""
    dt = theta / _OMEGA
    e7, ek = _step_matrix_e7(zeta, theta, _OMEGA, dt), _step_matrix_expm(zeta, _OMEGA, dt)
    with mp.workdps(DPS):
        worst = max(abs(x - y) for x, y in zip(_flat_mp(e7), _flat_mp(ek), strict=True))
        assert worst < mp.mpf(10) ** -40


@pytest.mark.parametrize("zeta", list(ZETAS))
@pytest.mark.parametrize("theta", list(THETAS))
@pytest.mark.parametrize("impl", ["jax", "numpy"])
def test_coefficients_match_derivation(zeta, theta, impl):
    """E5 vs E7 at 50 digits: |coef - exact| <= 10 gamma_4 max|coef| (E19 i; key nigam_jennings1969)."""
    dt = theta / _OMEGA
    exact = _flat(_step_matrix_e7(zeta, theta, _OMEGA, dt))
    if impl == "jax":
        c = sdof.sdof_coefficients(jnp.array([1.0]), jnp.array([zeta]), dt)
        lib = np.concatenate(
            [np.ravel(np.asarray(c.phi)), np.ravel(np.asarray(c.gamma0)), np.ravel(np.asarray(c.gamma1))]
        )
    else:
        c = sdof.sdof_coefficients_np(np.array([1.0]), np.array([zeta]), dt)
        lib = np.concatenate([np.ravel(c["phi"]), np.ravel(c["gamma0"]), np.ravel(c["gamma1"])])
    assert_array_roundoff(lib, exact, n_ops=4, dtype=np.float64, label=f"C01 coef zeta={zeta} theta={theta:.3e} {impl}")


# ---------------------------------------------------------------------------------------------------------------
# E9 closed-form histories at 50 digits (exact reference), compared with the recurrence at round-off.

DT = 0.01
N_VALID = 2000
CAPACITY = 2048
PERIODS = (0.05, 0.3, 1.0, 3.0, 10.0)
_IMPULSE_INDEX = 10
_IMPULSE_AMPLITUDE = 1.0
_PERTURBATION = 1e-6  # relative defect of the non-vacuity test (E19 vi); a test design value
_FREE_Y0 = (0.3, -0.7)  # scaled initial state (omega u0, v0) [m/s]; test design values, not reference values


@functools.cache
def _free_vibration_fns():
    """E9 with SymPy: free-vibration u(t) and v(t) = u'(t) from (u0, v0), lambdified to mpmath."""
    t, om, ze, u0, v0 = sp.symbols("t omega zeta u0 v0", positive=True)
    wd = om * sp.sqrt(1 - ze**2)
    u = sp.exp(-ze * om * t) * (u0 * sp.cos(wd * t) + (v0 + ze * om * u0) / wd * sp.sin(wd * t))
    return sp.lambdify((t, om, ze, u0, v0), (u, sp.diff(u, t)), modules="mpmath")


def _free_states(zeta: float, omega: float, u0, v0, dt: float, n: int, k0: int = 0):
    """Scaled exact states (omega u, v) at t = (k - k0) dt for k = k0 .. n - 1 (mpmath, 50 digits)."""
    fn = _free_vibration_fns()
    with mp.workdps(DPS):
        z, om, a, b, h = (mp.mpf(x) for x in (zeta, omega, u0, v0, dt))
        out = []
        for k in range(k0, n):
            u, v = fn((k - k0) * h, om, z, a, b)
            out.append((om * u, v))
        return out


@functools.cache
def _exact_free(zeta: float, period: float):
    omega = _OMEGA / period
    u0 = _FREE_Y0[0] / omega
    return _free_states(zeta, omega, u0, _FREE_Y0[1], DT, N_VALID)


@functools.cache
def _exact_impulse(zeta: float, period: float):
    """Exact response to a_i = A (PL triangle): E7 over the two nonzero segments, then E9 free vibration."""
    omega, i = _OMEGA / period, _IMPULSE_INDEX
    fn = _derivation()
    with mp.workdps(DPS):
        z, om, h, amp = mp.mpf(zeta), mp.mpf(omega), mp.mpf(DT), mp.mpf(_IMPULSE_AMPLITUDE)
        wd = om * mp.sqrt(1 - z * z)
        l1, l2 = -z * om + 1j * wd, -z * om - 1j * wd
        states = [(mp.mpf(0), mp.mpf(0))] * i  # k = 0 .. i - 1: at rest
        u, v = mp.mpf(0), mp.mpf(0)
        for ak, ak1 in ((0, amp), (amp, 0)):  # segments [t_{i-1}, t_i] and [t_i, t_{i+1}]
            uc, vc = fn(l1, l2, h, h, u, v, ak, ak1)
            u, v = mp.re(uc), mp.re(vc)
            states.append((om * u, v))
        tail = _free_states(zeta, omega, u, v, DT, N_VALID, k0=i + 1)
    return [*states, *tail[1:]]


def _metrics(lib_y: np.ndarray, exact: list) -> tuple[float, float]:
    """Return (max |lib - exact| over both components and samples, S_y of E19); the difference is taken at 50 digits."""
    with mp.workdps(DPS):
        err = max(abs(mp.mpf(float(lib_y[k, c])) - exact[k][c]) for k in range(len(exact)) for c in (0, 1))
        peak = max(abs(x) for st in exact for x in st)
        return float(err), float(max(peak, mp.mpf(DT) * mp.mpf(_IMPULSE_AMPLITUDE)))


def _padded(acc: np.ndarray) -> np.ndarray:
    """Place the record in a NaN-padded buffer of CAPACITY samples (padding must never leak)."""
    out = np.full((1, CAPACITY), np.nan)
    out[0, : acc.shape[-1]] = acc
    return out


def _library_history(impl: str, acc: np.ndarray, period: float, zeta: float, u0: float, v0: float) -> np.ndarray:
    """Return the library state history (time, 2) = (omega u, v) for one oscillator, JAX or NumPy."""
    omega = _OMEGA / period
    if impl == "jax":
        u, v = sdof.sdof_history(
            jnp.asarray(_padded(acc)),
            jnp.asarray(N_VALID),
            DT,
            jnp.array([period]),
            jnp.array([zeta]),
            u0=u0,
            v0=v0,
        )
        return np.stack([omega * np.asarray(u)[0, 0, 0, :N_VALID], np.asarray(v)[0, 0, 0, :N_VALID]], axis=-1)
    u, v = sdof.sdof_history_np(_padded(acc)[0], N_VALID, DT, np.array([period]), np.array([zeta]), u0=u0, v0=v0)
    return np.stack([omega * u[0, 0, :N_VALID], v[0, 0, :N_VALID]], axis=-1)


@pytest.mark.parametrize("impl", ["jax", "numpy"])
@pytest.mark.parametrize("period", list(PERIODS))
@pytest.mark.parametrize("zeta", list(ZETAS))
def test_free_vibration_matches_closed_form(zeta, period, impl):
    """E9 free vibration (RU-1 harmonic response) at 50 digits; E19 tolerance (key nigam_jennings1969)."""
    omega = _OMEGA / period
    lib = _library_history(impl, np.zeros(N_VALID), period, zeta, _FREE_Y0[0] / omega, _FREE_Y0[1])
    err, s_y = _metrics(lib, _exact_free(zeta, period))
    assert_roundoff(
        err, scale=s_y, n_ops=32 * N_VALID + 64, dtype=np.float64, label=f"C01 free T={period} zeta={zeta} {impl}"
    )


@pytest.mark.parametrize("impl", ["jax", "numpy"])
@pytest.mark.parametrize("period", list(PERIODS))
@pytest.mark.parametrize("zeta", list(ZETAS))
def test_impulse_matches_closed_form(zeta, period, impl):
    """Response to the PL triangle of a one-sample impulse at 50 digits (E7 plus E9); E19 tolerance."""
    acc = np.asarray(impulse(amplitude=_IMPULSE_AMPLITUDE, dt=DT, n=N_VALID, index=_IMPULSE_INDEX).acc)[0]
    lib = _library_history(impl, acc, period, zeta, 0.0, 0.0)
    err, s_y = _metrics(lib, _exact_impulse(zeta, period))
    assert_roundoff(
        err, scale=s_y, n_ops=32 * N_VALID + 64, dtype=np.float64, label=f"C01 impulse T={period} zeta={zeta} {impl}"
    )


@functools.cache
def _impulse_case(zeta: float, period: float):
    acc = np.asarray(impulse(amplitude=_IMPULSE_AMPLITUDE, dt=DT, n=N_VALID, index=_IMPULSE_INDEX).acc)[0]
    return acc, _exact_impulse(zeta, period)


def _scan_history(coeffs, acc: np.ndarray) -> np.ndarray:
    """Run ``sdof_scan`` on the padded record and return the (time, 2) scaled history of the single oscillator."""
    ys = sdof.sdof_scan(jnp.asarray(_padded(acc)), jnp.asarray(N_VALID), coeffs)
    return np.asarray(ys)[0, 0, 0, :N_VALID]


def _perturbed(coeffs, which: str):
    """Return the coefficients with gamma1 (both entries) or Phi[0, 0] multiplied by 1 + 1e-6."""
    if which == "gamma1":
        return eqx.tree_at(lambda c: c.gamma1, coeffs, coeffs.gamma1 * (1.0 + _PERTURBATION))
    return eqx.tree_at(lambda c: c.phi, coeffs, coeffs.phi.at[..., 0, 0].multiply(1.0 + _PERTURBATION))


@pytest.mark.parametrize("which", ["gamma1", "phi11"])
@pytest.mark.parametrize("period", list(PERIODS))
@pytest.mark.parametrize("zeta", list(ZETAS))
def test_perturbed_coefficients_fail(zeta, period, which):
    """Non-vacuity of the impulse assertion: a 1e-6 relative error in Gamma1 or Phi[0, 0] must raise (E19 vi)."""
    acc, exact = _impulse_case(zeta, period)
    coeffs = sdof.sdof_coefficients(jnp.array([period]), jnp.array([zeta]), DT)
    err, s_y = _metrics(_scan_history(coeffs, acc), exact)  # unperturbed: passes
    assert_roundoff(err, scale=s_y, n_ops=32 * N_VALID + 64, dtype=np.float64, label=f"C01 control {which} {period}")
    err_bad, _ = _metrics(_scan_history(_perturbed(coeffs, which), acc), exact)
    with pytest.raises(ToleranceError):
        assert_roundoff(
            err_bad,
            scale=s_y,
            n_ops=32 * N_VALID + 64,
            dtype=np.float64,
            label=f"C01 perturbed {which} T={period} zeta={zeta}",
        )


@functools.cache
def _forced_response_fn():
    """SymPy closed form of the response to a_g = A sin(Omega t) from rest: steady state plus transient (E9)."""
    t, om, ze, big, amp = sp.symbols("t omega zeta Omega A", positive=True)
    c1, c2 = sp.symbols("c1 c2")
    up = c1 * sp.sin(big * t) + c2 * sp.cos(big * t)
    resid = sp.expand(sp.diff(up, t, 2) + 2 * ze * om * sp.diff(up, t) + om**2 * up + amp * sp.sin(big * t))
    sol = sp.solve([resid.coeff(sp.sin(big * t)), resid.coeff(sp.cos(big * t))], [c1, c2])
    up = up.subs(sol)
    u0, v0 = -up.subs(t, 0), -sp.diff(up, t).subs(t, 0)
    wd = om * sp.sqrt(1 - ze**2)
    uh = sp.exp(-ze * om * t) * (u0 * sp.cos(wd * t) + (v0 + ze * om * u0) / wd * sp.sin(wd * t))
    return sp.lambdify((t, om, ze, big, amp), up + uh, modules="mpmath")


def test_harmonic_forcing_converges_order_2():
    """Sampled sinusoidal forcing: PL interpolation makes the exact recurrence converge at order 2 (RU-1, E2)."""
    zeta, period, amp, big = 0.05, 1.0, 1.0, 2.0 * np.pi * 0.7
    omega, dt0, n0 = _OMEGA / period, 0.02, 250
    levels = range(5)
    with mp.workdps(DPS):
        exact = [
            mp.mpf(0) if j == 0 else _forced_response_fn()(j * mp.mpf(dt0), omega, zeta, big, amp)
            for j in range(n0 + 1)
        ]
    hs, errs = [], []
    for lv in levels:
        dt, stride = dt0 / 2**lv, 2**lv
        n = n0 * stride + 1
        acc = amp * np.sin(big * dt * np.arange(n))[None, :]
        u, _ = sdof.sdof_history(jnp.asarray(acc), jnp.asarray(n), dt, jnp.array([period]), jnp.array([zeta]))
        lib = np.asarray(u)[0, 0, 0, ::stride]
        with mp.workdps(DPS):
            errs.append(float(max(abs(mp.mpf(float(lib[j])) - exact[j]) for j in range(n0 + 1))))
        hs.append(dt)
    assert_convergence_order(
        hs,
        errs,
        expected=2.0,
        reference_abs=float(max(abs(float(x)) for x in exact)),
        label="C01 harmonic forcing order 2",
        n_ops_hint=32 * (n0 * 2 ** (len(levels) - 1) + 1) + 64,
    )
