"""Unit tests of ``eqhazard.stochastic.rvt`` (contract phase-08 E4, E20 to E22; owner W5).

Reference key: none read (the gated derivation check against ``cartwright_lh1956`` lives in the C02 file). Every
number is a test design parameter or a structural integer. Expected values are rebuilt here with NumPy, SciPy and
mpmath from the cited equations, never from the library. ``boore_point`` does not exist on this branch; the
``RVTPeak`` tests install a test double for it (``sys.modules``), recorded limitation: not verified against the real
``target_fas``.
"""

import sys
import types
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
from scipy.special import digamma, gammainc
from scipy.special import gamma as gamma_fn

from eqhazard.stochastic import rvt
from eqhazard.stochastic.duration_model import BooreDuration
from eqhazard.testing.tolerances import (
    assert_array_roundoff,
    assert_convergence_order,
    assert_exponential_convergence,
    assert_positive,
    assert_roundoff,
    assert_taylor_slopes,
)

pytestmark = pytest.mark.unit

ZETA = 0.05  # design damping


def test_oscillator_gain2_matches_numpy_rebuild_and_limits():
    """E20: ``|H|^2`` vs the NumPy rebuild; ``|H(0)|^2 = 1`` and ``|H(f_o)|^2 = 1 / (4 zeta^2)``.

    Mutant that must fail: ``f_o^2`` in the numerator (the gain at f = 0 becomes ``f_o^-4 * f_o^2 != 1``).
    """
    f = np.linspace(0.0, 30.0, 301)
    fo = np.array([0.1, 1.0, 5.0, 12.5])
    got = np.asarray(rvt.oscillator_gain2(jnp.asarray(f), jnp.asarray(fo), ZETA))
    want = fo[:, None] ** 4 / ((fo[:, None] ** 2 - f[None] ** 2) ** 2 + (2 * ZETA * fo[:, None] * f[None]) ** 2)
    assert got.shape == (4, 301)
    assert_array_roundoff(got, want, n_ops=16, dtype=jnp.float64, label="E20 gain2 vs NumPy")
    assert_roundoff(got[:, 0].max() - 1.0, scale=1.0, n_ops=16, dtype=jnp.float64, label="E20 |H(0)|^2 = 1")
    peak = np.asarray(rvt.oscillator_gain2(jnp.asarray(fo), jnp.asarray(fo), ZETA)).diagonal()
    assert_array_roundoff(peak, np.full(4, 1.0 / (4 * ZETA**2)), n_ops=16, dtype=jnp.float64, label="E20 |H(f_o)|^2")


def test_spectral_moments_second_order_against_truncated_gamma_moments():
    """E4: trapezoid moments of ``|Y|^2 = exp(-f / f0)`` converge at order 2 to the truncated gamma moment.

    Exact value ``2 (2 pi)^j f0^{j+1} Gamma(j+1) P(j+1, f_max / f0)``.

    The exact value uses ``scipy.special.gammainc`` (regularized lower incomplete gamma). Orders j = 0, 2, 4
    on grids of 40, 80, 160, 320 intervals. Mutant that must fail: dropping the factor 2 of E4 (error is 50 percent).
    """
    f0, f_max = 2.5, 20.0
    for j in (0, 2, 4):
        exact = 2 * (2 * np.pi) ** j * f0 ** (j + 1) * gamma_fn(j + 1) * gammainc(j + 1, f_max / f0)
        hs, errs = [], []
        for n in (40, 80, 160, 320):
            f = np.linspace(0.0, f_max, n + 1)
            got = float(rvt.spectral_moments(jnp.asarray(f), jnp.asarray(np.exp(-f / f0)), (j,))[0])
            hs.append(f_max / n)
            errs.append(abs(got - exact))
        assert_convergence_order(hs, errs, expected=2.0, reference_abs=exact, label=f"E4 moment order j={j}")


def test_spectral_moments_batch_shape_and_orders():
    """``spectral_moments`` accepts leading batch axes and returns ``(*batch, order)`` in the order requested."""
    f = jnp.linspace(0.0, 10.0, 101)
    y2 = jnp.stack([jnp.exp(-f), jnp.exp(-f / 2)])
    out = rvt.spectral_moments(f, y2, (4, 0))
    assert out.shape == (2, 2)
    ref = np.array(
        [
            [2 * np.trapezoid((2 * np.pi * np.asarray(f)) ** j * np.asarray(r), np.asarray(f)) for j in (4, 0)]
            for r in y2
        ]
    )
    assert_array_roundoff(out, ref, n_ops=210, dtype=jnp.float64, label="E4 batch moments")


def _pf_mpmath(n_e, xi, dps=30):
    mp.mp.dps = dps
    n_e, xi = mp.mpf(n_e), mp.mpf(xi)
    return mp.sqrt(2) * mp.quad(lambda z: 1 - (1 - xi * mp.exp(-(z**2))) ** n_e, [0, 1, 2, 3, 4, 6, 9])


def test_peak_factor_converges_exponentially_in_n_nodes_to_mpmath_quadrature():
    """E21: Gauss-Legendre peak factor at ``N_e = 300``, ``xi = 0.6`` vs an mpmath integral of the same integrand.

    ``n_nodes`` = 16, 24, 32, 40, 48, 64; the error decreases exponentially (fit of log error, R^2 above the harness
    minimum) until the round-off floor. Mutant that must fail: a fixed ``z_max`` that cuts the transition region.
    """
    n_e, xi = 300.0, 0.6
    ref = float(_pf_mpmath(n_e, xi))
    ns = (16, 24, 32, 40, 48, 64)
    errs = [abs(float(rvt.peak_factor_clh(jnp.asarray(n_e), jnp.asarray(xi), n_nodes=n)) - ref) for n in ns]
    assert_exponential_convergence(ns, errs, reference_abs=ref, label="E21 PF vs mpmath, n_nodes")


@pytest.mark.parametrize(("n_e", "xi"), [(1, 1.0), (1, 0.4), (5, 0.6), (12, 1.0), (40, 0.25)])
def test_peak_factor_matches_closed_form_for_integer_n_e(n_e, xi):
    """E22: ``PF(N, xi) = sum_j (-1)^{j+1} C(N, j) xi^j sqrt(pi / (2 j))`` in mpmath (60 digits).

    Also ``PF(1, xi) = xi sqrt(pi / 2)``.

    Mutant that must fail: the prefactor 2 of the misprinted Boore eq (29) (the value is then 41 percent larger).
    """
    mp.mp.dps = 60
    want = mp.fsum(
        (-1) ** (j + 1) * mp.binomial(n_e, j) * mp.mpf(xi) ** j * mp.sqrt(mp.pi / (2 * j)) for j in range(1, n_e + 1)
    )
    got = float(rvt.peak_factor_clh(jnp.asarray(float(n_e)), jnp.asarray(float(xi)), n_nodes=48))
    assert_roundoff(got - float(want), scale=float(want), n_ops=64, dtype=jnp.float64, label=f"E22 PF N={n_e} xi={xi}")
    if n_e == 1:
        assert_roundoff(got - xi * np.sqrt(np.pi / 2), scale=got, n_ops=64, dtype=jnp.float64, label="E22 PF(1, xi)")


def test_peak_factor_asymptote_of_eq_31_and_the_misprinted_prefactor():
    """E21 against the paper's own large-N asymptote (31): ``sqrt(2 ln N) + 0.5772 / sqrt(2 ln N)`` at ``xi = 1``.

    At ``N_e = 1e4`` the ``sqrt(2)`` form is within a small relative distance of (31) while the prefactor 2 printed in
    eq (29) is about 40 percent away. Resolution guard (E31, relative form): ``delta |mu| - |diff|`` must be positive
    with ``delta`` = 1 percent (test design parameter). The Euler constant is the number printed in eq (31), read here
    as the closed form ``-digamma(1)``, never typed.
    """
    n = 1.0e4
    pf = float(rvt.peak_factor_clh(jnp.asarray(n), jnp.asarray(1.0), n_nodes=96))
    s = np.sqrt(2 * np.log(n))
    asym = s + float(-digamma(1.0)) / s
    delta = 0.01
    assert_positive([delta * asym - abs(pf - asym)], scale=asym, label="E21 sqrt(2) form vs eq (31), 1 percent")
    assert abs(np.sqrt(2) * pf - asym) > 10 * delta * asym  # the factor 2 (sqrt(2) times larger) misses by far


def test_peak_factor_clamps_xi_and_rejects_fewer_than_one_extremum():
    """Contract 2.7: ``xi > 1`` is clamped to 1 (identical values); ``N_e < 1`` raises through ``eqx.error_if``."""
    n_e = jnp.asarray(20.0)
    a = rvt.peak_factor_clh(n_e, jnp.asarray(1.0), n_nodes=32)
    b = rvt.peak_factor_clh(n_e, jnp.asarray(1.7), n_nodes=32)
    assert float(a) == float(b)
    with pytest.raises(RuntimeError, match="N_e"):
        rvt.peak_factor_clh(jnp.asarray(0.5), jnp.asarray(0.5), n_nodes=16)


def test_peak_factor_dtype_jit_vmap_and_taylor_slopes_in_xi():
    """float32 agrees with float64; ``jit`` and ``vmap`` equal the loop; AD in ``xi`` passes the Taylor test.

    Taylor test at ``N_e = 60``, ``xi = 0.5`` with ``h`` = 0.08 .. 0.005 (zeroth-order remainder slope 1, first-order
    slope 2), derivative by ``jax.grad``. Mutant that must fail: a ``stop_gradient`` on ``xi``.
    """
    ne = np.array([3.0, 25.0, 400.0])
    xs = np.array([0.9, 0.5, 0.2])
    ref = np.array(
        [float(rvt.peak_factor_clh(jnp.asarray(a), jnp.asarray(b), n_nodes=64)) for a, b in zip(ne, xs, strict=True)]
    )
    f32 = rvt.peak_factor_clh(jnp.asarray(ne, jnp.float32), jnp.asarray(xs, jnp.float32), n_nodes=64)
    assert f32.dtype == jnp.float32
    assert_array_roundoff(f32, ref, n_ops=64, dtype=jnp.float32, label="E21 float32 vs float64")
    fast = jax.jit(lambda a, b: rvt.peak_factor_clh(a, b, n_nodes=64))(jnp.asarray(ne), jnp.asarray(xs))
    assert_array_roundoff(fast, ref, n_ops=64, dtype=jnp.float64, label="E21 jit+batch vs loop")

    def f(x):
        return rvt.peak_factor_clh(jnp.asarray(60.0), x, n_nodes=64)

    x0 = jnp.asarray(0.5)
    g = float(jax.grad(f)(x0))
    hs = np.array([0.08, 0.04, 0.02, 0.01, 0.005])
    r0 = [abs(float(f(x0 + h)) - float(f(x0))) for h in hs]
    r1 = [abs(float(f(x0 + h)) - float(f(x0)) - h * g) for h in hs]
    assert_taylor_slopes(hs, r0, r1, scale=float(f(x0)), label="E21 Taylor in xi")


# ---- RVTPeak with a test double for boore_point (not on this branch) ----

FC, R_KM, F_MAX, N_FREQ = 1.3, 30.0, 40.0, 801  # design values


class _Source:
    """Test double of a source spectrum: only ``duration_corner`` is used by ``RVTPeak``."""

    def duration_corner(self):
        return jnp.asarray(FC)


def _amp(c):
    """Design target FAS (smooth, band limited): ``c f^2 / (1 + (f / 3)^2) exp(-pi 0.03 f)`` (numbers are design)."""
    return lambda f: c * f**2 / (1.0 + (f / 3.0) ** 2) * jnp.exp(-jnp.pi * 0.03 * f)


def _params(c=2.0e-3):
    dur = BooreDuration(jnp.asarray(0.5), jnp.asarray([0.0]), jnp.asarray([0.0]), jnp.asarray(0.05))
    return SimpleNamespace(source=_Source(), duration=dur, r_km=jnp.asarray(R_KM), amp=_amp(c))


@pytest.fixture
def fake_boore_point(monkeypatch):
    """Install a test double of ``eqhazard.stochastic.boore_point`` (``target_fas(params, f) = params.amp(f)``)."""
    mod = types.ModuleType("eqhazard.stochastic.boore_point")
    mod.target_fas = lambda params, f: params.amp(f)
    monkeypatch.setitem(sys.modules, "eqhazard.stochastic.boore_point", mod)


def _rebuild(c, periods, zeta, mode, n_bj=None, alpha=None, pga=False):
    """E4, E20, E21 rebuilt with NumPy and an mpmath quadrature (independent of the library)."""
    f = np.linspace(0.0, F_MAX, N_FREQ)
    a = np.asarray(_amp(c)(jnp.asarray(f)))
    t_gm = 0.5 / FC + 0.05 * R_KM
    out = []
    for T in [None] if pga else periods:
        if pga:
            y2, t_rms = a**2, t_gm
        else:
            fo = 1.0 / T
            y2 = fo**4 / ((fo**2 - f**2) ** 2 + (2 * zeta * fo * f) ** 2) * a**2
            if mode == "gm":
                t_rms = t_gm
            else:
                t_o = 1.0 / (2 * np.pi * zeta * fo)
                g = t_gm / t_o
                t_rms = t_gm + t_o * g**n_bj / (g**n_bj + alpha)
        m = [2 * np.trapezoid((2 * np.pi * f) ** j * y2, f) for j in (0, 2, 4)]
        nz = np.sqrt(m[1] / m[0]) * t_gm / np.pi
        ne = np.sqrt(m[2] / m[1]) * t_gm / np.pi
        out.append(float(_pf_mpmath(ne, min(nz / ne, 1.0), dps=20)) * np.sqrt(m[0] / t_rms))
    return np.array(out)


PERIODS = np.array([0.05, 0.4, 2.0])


def test_psa_gm_duration_and_pga_match_independent_rebuild(fake_boore_point):
    """E21 with ``T_rms = T_gm``: PSA at three periods and PGA equal the NumPy plus mpmath rebuild at round-off.

    n_ops = 4096 covers the 801-point trapezoid sums, the square roots and the 48-node quadrature. Mutant that must
    fail: moments without the factor 2 of E4 (``y_rms`` changes by ``sqrt(2)``); prefactor 2 in the peak factor.
    """
    peak = rvt.RVTPeak(n_nodes=64, rms_duration="gm", f_max=F_MAX, n_freq=N_FREQ)
    got = np.asarray(peak.psa(_params(), jnp.asarray(PERIODS), ZETA))
    want = _rebuild(2.0e-3, PERIODS, ZETA, "gm")
    assert_array_roundoff(got, want, n_ops=4096, dtype=jnp.float64, label="E21 PSA (gm) vs rebuild")
    pga = float(peak.pga(_params()))
    want_pga = float(_rebuild(2.0e-3, PERIODS, ZETA, "gm", pga=True)[0])
    assert_roundoff(pga - want_pga, scale=want_pga, n_ops=4096, dtype=jnp.float64, label="E21 PGA vs rebuild")


def test_boore_joyner_rms_duration_with_injected_constants(fake_boore_point):
    """E21 (38): ``T_rms = T_gm + T_o gamma^n / (gamma^n + alpha)`` with design constants injected (no registry read).

    The constants are test design values; the constructor refuses the variant without them (``from_reference``
    supplies the published values in production and is not exercised here: its keys are UNVERIFIED).
    """
    n_bj, alpha = 2.0, 0.4  # design values, deliberately not the published ones
    peak = rvt.RVTPeak(
        n_nodes=64, rms_duration="boore_joyner1984", f_max=F_MAX, n_freq=N_FREQ, bj_n=n_bj, bj_alpha=alpha
    )
    got = np.asarray(peak.psa(_params(), jnp.asarray(PERIODS), ZETA))
    want = _rebuild(2.0e-3, PERIODS, ZETA, "bj", n_bj, alpha)
    assert_array_roundoff(got, want, n_ops=4096, dtype=jnp.float64, label="E21 PSA (BJ84) vs rebuild")
    with pytest.raises(ValueError, match="bj_n"):
        rvt.RVTPeak(n_nodes=16, rms_duration="boore_joyner1984", f_max=F_MAX, n_freq=N_FREQ)
    with pytest.raises(ValueError, match="n_freq"):
        rvt.RVTPeak(n_nodes=16, rms_duration="gm", f_max=F_MAX, n_freq=2)


def test_psa_is_linear_in_amplitude_and_differentiable(fake_boore_point):
    """E21 invariants: PSA scales with the target amplitude, so ``d PSA / dc = PSA / c`` by ``jax.grad``."""
    peak = rvt.RVTPeak(n_nodes=48, rms_duration="gm", f_max=F_MAX, n_freq=N_FREQ)
    per = jnp.asarray(PERIODS)

    def f(c):
        return peak.psa(_params(c), per, ZETA)[1]

    c0 = jnp.asarray(2.0e-3)
    v = float(f(c0))
    assert_roundoff(float(f(2 * c0)) - 2 * v, scale=v, n_ops=4096, dtype=jnp.float64, label="E21 linearity")
    g = float(jax.grad(f)(c0))
    assert_roundoff(g - v / float(c0), scale=v / float(c0), n_ops=4096, dtype=jnp.float64, label="E21 d PSA / dc")
    assert_roundoff(float(jax.jit(f)(c0)) - v, scale=v, n_ops=4096, dtype=jnp.float64, label="E21 jit vs eager")


def test_peak_factor_error_when_too_few_extrema_through_psa(fake_boore_point):
    """Contract: ``N_e < 1`` raises. A very short duration (``T_gm`` of 0.01 s) gives ``N_e`` far below 1."""
    short = BooreDuration(jnp.asarray(0.0), jnp.asarray([0.0]), jnp.asarray([0.0]), jnp.asarray(1.0e-4))
    p = _params()
    p = SimpleNamespace(source=p.source, duration=short, r_km=jnp.asarray(100.0), amp=p.amp)
    peak = rvt.RVTPeak(n_nodes=16, rms_duration="gm", f_max=F_MAX, n_freq=N_FREQ)
    with pytest.raises(RuntimeError, match="N_e"):
        peak.psa(p, jnp.asarray(PERIODS), ZETA)
