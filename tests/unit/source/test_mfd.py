"""Unit tests of ``eqhazard.source.mfd`` (contract phase-04 section 2.5, equations E11 to E16; owner W4).

Every test states the law it checks. No test here reads an UNVERIFIED registry key: the moment magnitude constants of
E11 are stubbed (``_stub_registry``, test design values that are deliberately not the printed constants) and the
Youngs and Coppersmith 1985 offsets are passed to the constructor as test design values.
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest

from eqhazard.source import mfd as M
from eqhazard.testing import provenance as prov
from eqhazard.testing.tolerances import ToleranceError, assert_roundoff

pytestmark = pytest.mark.unit

mp.mp.dps = 50


def _exprel_ref(z: float) -> Any:
    """exprel(z) = expm1(z) / z (exprel(0) = 1) at 50 digits."""
    zz = mp.mpf(z)
    return mp.mpf(1) if zz == 0 else mp.expm1(zz) / zz


def _zs(dtype: str) -> float:
    """z_s = u_mach^(1/4) of ``dtype`` (E13), rebuilt in the test from ``numpy.finfo``."""
    return float((np.finfo(dtype).eps / 2.0) ** 0.25)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_exprel_matches_mpmath_across_the_removable_point(dtype):
    """E13 safe exprel against ``expm1(z)/z`` in mpmath at 50 digits, both sides of z = 0 and of +-z_s.

    The sample holds the removable point 0, the switch points +-z_s and a neighbour on each side, small values on the
    polynomial branch, and moderate and large values of both signs. n_ops 8 at scale exprel(z): the quotient branch
    has one expm1 and one division, the polynomial branch a degree-4 Horner evaluation.
    """
    zs = _zs(dtype)
    zs_values = [zs * f for f in (0.5, 1.0, 1.5)]
    zs_values += [-v for v in zs_values]
    z = np.array([0.0, *zs_values, 2.0**-20, -(2.0**-20), 0.25, -0.25, 1.0, -1.0, 10.0, -10.0, 20.0, -30.0], float)
    got = np.asarray(M.exprel(jnp.asarray(z, dtype=dtype)))
    assert got.dtype == jnp.dtype(dtype)
    for zi, gi in zip(z, got, strict=True):
        ref = _exprel_ref(float(np.asarray(zi, dtype)))
        assert_roundoff(
            abs(float(gi) - float(ref)),
            scale=float(ref),
            n_ops=8,
            dtype=dtype,
            label=f"exprel({zi:.6g}) {np.dtype(dtype)}",
        )


def test_exprel_is_finite_with_exact_derivative_at_zero_and_mutant_fails():
    """exprel(0) = 1 and exprel'(0) = 1/2 (series 1 + z/2 + ...), values and gradients finite, jit equals eager.

    A naive ``expm1(z) / z`` gives NaN at 0 and the gradient test rejects it (so the test can fail).
    """
    val, grad = jax.value_and_grad(M.exprel)(jnp.asarray(0.0))
    assert float(val) == 1.0
    assert_roundoff(abs(float(grad) - 0.5), scale=0.5, n_ops=8, dtype="float64", label="exprel'(0)")
    assert float(jax.jit(M.exprel)(jnp.asarray(0.0))) == 1.0

    def naive(z):
        return jnp.expm1(z) / z

    assert not np.isfinite(float(jax.grad(naive)(jnp.asarray(0.0))))
    with pytest.raises(ToleranceError):
        assert_roundoff(
            float(jax.grad(naive)(jnp.asarray(0.0))) - 0.5, scale=0.5, n_ops=8, dtype="float64", label="naive"
        )


# ---------------------------------------------------------------------------------------------------------------
# Truncated Gutenberg-Richter (E12). The numbers below are test design parameters, not published values.
# ---------------------------------------------------------------------------------------------------------------
GR_B, GR_MMIN, GR_MMAX, GR_N, GR_DM = 0.9, 4.8, 7.3, 0.125, 0.5


def _gr(dtype: str = "float64", **over: float) -> M.TruncatedGR:
    p = {"b_value": GR_B, "m_min": GR_MMIN, "m_max": GR_MMAX, "total_rate": GR_N} | over
    a = {k: jnp.asarray(v, dtype=dtype) for k, v in p.items()}
    return M.TruncatedGR(**a, bin_width=GR_DM)


@pytest.mark.parametrize(
    "over",
    [{"b_value": 0.0}, {"b_value": -1.0}, {"m_max": GR_MMIN}, {"m_max": GR_MMIN - 1.0}, {"b_value": float("nan")}],
    ids=["b0", "bneg", "mmax_eq_mmin", "mmax_lt_mmin", "b_nan"],
)
def test_tgr_invalid_concrete_inputs_raise_value_error(over):
    """The conditions b > 0, m_max > m_min and finite values are checked at construction (contract 2.5)."""
    with pytest.raises(ValueError, match=r"b_value|m_max"):
        _gr(**over)


@pytest.mark.parametrize("width", [0.0, -0.5, float("nan")])
def test_tgr_invalid_bin_width_raises_value_error(width):
    """The static ``bin_width`` must be positive and finite."""
    one = jnp.asarray(1.0)
    with pytest.raises(ValueError, match="bin_width"):
        M.TruncatedGR(b_value=one, m_min=4.0 * one, m_max=7.0 * one, total_rate=one, bin_width=width)


def test_tgr_traced_invalid_inputs_fail_through_error_if():
    """A traced violation fails at run time through ``eqx.error_if`` (the concrete check cannot run on tracers)."""

    @eqx.filter_jit
    def cdf_at(b):
        return M.TruncatedGR(b, jnp.asarray(GR_MMIN), jnp.asarray(GR_MMAX), jnp.asarray(GR_N), GR_DM).cdf(
            jnp.asarray(6.0)
        )

    assert 0.0 < float(cdf_at(jnp.asarray(GR_B))) < 1.0
    with pytest.raises((eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError), match="b_value"):
        cdf_at(jnp.asarray(-1.0))


def _gr_cdf_ref(m: float) -> Any:
    """E12 at 50 digits: expm1(-beta (m - m_min)) / expm1(-beta X), clipped to [m_min, m_max]."""
    beta = mp.mpf(GR_B) * mp.log(10)
    mm = min(max(mp.mpf(m), mp.mpf(GR_MMIN)), mp.mpf(GR_MMAX))
    return mp.expm1(-beta * (mm - mp.mpf(GR_MMIN))) / mp.expm1(-beta * (mp.mpf(GR_MMAX) - mp.mpf(GR_MMIN)))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_tgr_cdf_matches_mpmath_and_is_exact_at_the_ends(dtype):
    """E12 CDF against mpmath at 50 digits (n_ops 16 at scale 1); 0 below m_min and 1 at and above m_max exactly.

    A CDF of the untruncated exponential (no normalization by ``expm1(-beta X)``) is shown to fail the same
    assertion, so the test can fail.
    """
    m = np.array([GR_MMIN - 1.0, GR_MMIN, 5.0, 5.5, 6.0, 6.9, GR_MMAX, GR_MMAX + 2.0])
    got = np.asarray(_gr(dtype).cdf(jnp.asarray(m, dtype=dtype)))
    assert got.dtype == jnp.dtype(dtype)
    assert list(got[:2]) == [0.0, 0.0]
    assert list(got[-2:]) == [1.0, 1.0]
    for mi, gi in zip(m, got, strict=True):
        ref = _gr_cdf_ref(float(np.asarray(mi, dtype)))
        assert_roundoff(abs(float(gi) - float(ref)), scale=1.0, n_ops=16, dtype=dtype, label=f"tgr cdf({mi}) {dtype}")
    beta = GR_B * math.log(10.0)
    untruncated = -math.expm1(-beta * (6.9 - GR_MMIN))
    with pytest.raises(ToleranceError):
        assert_roundoff(
            untruncated - float(_gr_cdf_ref(6.9)), scale=1.0, n_ops=16, dtype=dtype, label="untruncated mutant"
        )


# ---------------------------------------------------------------------------------------------------------------
# Rates (E12) and moment (E11, E13, E15, E16). The Hanks-Kanamori entry is STUBBED with test design values.
# ---------------------------------------------------------------------------------------------------------------
STUB_K, STUB_C = 1.25, 4.5  # deliberately not the printed constants; 1 / STUB_K = 0.8 is the beta = gamma b-value
_DYNE_CM_EXP = -5 + -2  # newton per dyne is 10^-5 and metre per centimetre is 10^-2 (CGS definition)


def _stub_registry(monkeypatch) -> None:
    def fake(key: str):
        value = {"hanks_kanamori1979.slope": STUB_K, "hanks_kanamori1979.offset": STUB_C}[key]
        return prov.Reference(key, value, 0.0, "defined", "", "stub", "stub", "stub")

    monkeypatch.setattr(prov, "reference", fake)


def _k_ref() -> Any:
    """K of E11 at 50 digits from the stub constants: 10^(c / k) dyne cm in N m."""
    return mp.mpf(10) ** (mp.mpf(STUB_C) / mp.mpf(STUB_K)) * mp.mpf(10) ** _DYNE_CM_EXP


def _gamma_ref() -> Any:
    return mp.log(10) / mp.mpf(STUB_K)


def _e13_ref(b: float, m_min: float, m_max: float, gamma: Any) -> Any:
    """E[exp(gamma m)] of the truncated GR density by numerical integration at 50 digits (no exprel)."""
    beta = mp.mpf(b) * mp.log(10)
    lo, hi = mp.mpf(m_min), mp.mpf(m_max)
    norm = -mp.expm1(-beta * (hi - lo))
    return mp.quad(lambda m: mp.exp(gamma * m) * beta * mp.exp(-beta * (m - lo)) / norm, [lo, hi])


def _n_ops_moment(b: float, m_max: float, gamma: float) -> int:
    """n_ops = 16 + 4 ceil(gamma m_max + beta m_max) (contract P04-C03; the relative error of exp(x) grows as |x| u)."""
    return 16 + 4 * math.ceil(gamma * m_max + b * math.log(10.0) * m_max)


@pytest.mark.parametrize("n_bins", [5, 25, 125])
def test_tgr_rates_tile_and_sum_to_total_rate(n_bins):
    """Bins tiling [m_min, m_max] telescope to N (E12): defect within n_ops 4 n_bins + 16 at scale N.

    The midpoint-density mutant ``N f(m_i) Delta`` misses the sum by order ``N (beta Delta)^2 / 24`` and is rejected.
    """
    width = (GR_MMAX - GR_MMIN) / n_bins
    centres = GR_MMIN + width * (np.arange(n_bins) + 0.5)
    mfd = M.TruncatedGR(*(jnp.asarray(v) for v in (GR_B, GR_MMIN, GR_MMAX, GR_N)), bin_width=width)
    r = np.asarray(mfd.rates(jnp.asarray(centres)))
    assert np.all(r > 0.0)
    assert_roundoff(
        abs(float(r.sum()) - GR_N), scale=GR_N, n_ops=4 * n_bins + 16, dtype="float64", label=f"tgr tile {n_bins}"
    )
    beta = GR_B * math.log(10.0)
    density = beta * np.exp(-beta * (centres - GR_MMIN)) / -math.expm1(-beta * (GR_MMAX - GR_MMIN))
    with pytest.raises(ToleranceError):
        assert_roundoff(
            abs(float((GR_N * density * width).sum()) - GR_N),
            scale=GR_N,
            n_ops=4 * n_bins + 16,
            dtype="float64",
            label="midpoint mutant",
        )


def test_tgr_rates_match_mpmath_per_bin_with_partial_edge_bins():
    """Each rate is N [F(hi) - F(lo)] with edges clipped to [m_min, m_max] (E12), against mpmath at 50 digits.

    The first and last bins straddle the truncation limits, so only their parts inside the range count.
    """
    centres = np.array([GR_MMIN + 0.125, 5.3, 6.1, 6.9, GR_MMAX - 0.125])
    got = np.asarray(_gr().rates(jnp.asarray(centres)))
    for c, g in zip(centres, got, strict=True):
        ref = GR_N * (_gr_cdf_ref(c + GR_DM / 2) - _gr_cdf_ref(c - GR_DM / 2))
        assert_roundoff(abs(float(g) - float(ref)), scale=GR_N, n_ops=32, dtype="float64", label=f"tgr rate {c}")
    assert got[0] > 0.0
    assert got[-1] > 0.0


@pytest.mark.parametrize("b", [0.6, GR_B, 1.3])
def test_tgr_moment_per_event_matches_numerical_integral(monkeypatch, b):
    """E13 closed form against mpmath quadrature of ``exp(gamma m) f(m)`` at 50 digits (stub k gives gamma).

    gamma is None, so it is ``ln(10) / k`` from the stubbed Hanks-Kanamori slope; explicit gamma gives the same value.
    """
    _stub_registry(monkeypatch)
    mfd = _gr(b_value=b)
    gamma = _gamma_ref()
    ref = _e13_ref(b, GR_MMIN, GR_MMAX, gamma)
    n_ops = _n_ops_moment(b, GR_MMAX, float(gamma))
    got = float(M.moment_per_event(mfd))
    assert_roundoff(abs(got - float(ref)), scale=float(ref), n_ops=n_ops, dtype="float64", label=f"E13 b={b}")
    explicit = float(M.moment_per_event(mfd, gamma=jnp.asarray(float(gamma))))
    assert_roundoff(abs(explicit - got), scale=float(ref), n_ops=n_ops, dtype="float64", label=f"E13 explicit b={b}")


def test_tgr_moment_rate_is_total_rate_times_k_times_moment_per_event(monkeypatch):
    """``moment_rate() = N K E[exp(gamma m)]`` (E13), K = 10^(c / k) dyne cm in N m, rebuilt in the test (stub k, c)."""
    _stub_registry(monkeypatch)
    mfd = _gr()
    ref = GR_N * float(_k_ref() * _e13_ref(GR_B, GR_MMIN, GR_MMAX, _gamma_ref()))
    got = float(mfd.moment_rate())
    n_ops = _n_ops_moment(GR_B, GR_MMAX, float(_gamma_ref())) + 8
    assert_roundoff(abs(got - ref), scale=ref, n_ops=n_ops, dtype="float64", label="tgr moment_rate")


def test_tgr_moment_per_event_at_gamma_equal_beta_and_across_it(monkeypatch):
    """The removable point beta = gamma (b = 1 / k) of E13: value, neighbours and gradient in b, all finite.

    At b = 1 / k the closed form reduces to ``beta exp(gamma m_min) X / (1 - exp(-beta X))``; neighbours
    ``b (1 +- 2^-20)`` differ from it by the first-order term and must agree with quadrature; the reverse-mode
    gradient in b is finite on both sides and at the point, and the naive ``expm1(z)/z`` formulation is NaN there.
    """
    _stub_registry(monkeypatch)
    b0 = 1.0 / STUB_K
    for factor in (1.0, 1.0 + 2.0**-20, 1.0 - 2.0**-20):
        b = b0 * factor
        ref = _e13_ref(b, GR_MMIN, GR_MMAX, _gamma_ref())
        got = float(M.moment_per_event(_gr(b_value=b)))
        n_ops = _n_ops_moment(b, GR_MMAX, float(_gamma_ref()))
        assert_roundoff(
            abs(got - float(ref)), scale=float(ref), n_ops=n_ops, dtype="float64", label=f"E13 b0 x {factor}"
        )

    def at_b(b):
        mfd = M.TruncatedGR(b, jnp.asarray(GR_MMIN), jnp.asarray(GR_MMAX), jnp.asarray(GR_N), GR_DM)
        return M.moment_per_event(mfd)

    for factor in (1.0 - 2.0**-20, 1.0, 1.0 + 2.0**-20):
        b = b0 * factor
        grad = float(jax.grad(at_b)(jnp.asarray(b)))
        ref = float(mp.diff(lambda bb: _e13_ref(bb, GR_MMIN, GR_MMAX, _gamma_ref()), mp.mpf(b)))
        n_ops = 2 * _n_ops_moment(b, GR_MMAX, float(_gamma_ref()))
        assert_roundoff(abs(grad - ref), scale=abs(ref), n_ops=n_ops, dtype="float64", label=f"dE13/db b0 x {factor}")


def test_tgr_from_moment_rate_reproduces_target(monkeypatch):
    """``from_moment_rate`` solves ``N = Mdot / (K E)`` exactly (E15), so ``moment_rate()`` returns Mdot."""
    _stub_registry(monkeypatch)
    target = 3.0 * 10.0 ** (15 + 1)  # N m / yr, a test design value
    mfd = M.TruncatedGR.from_moment_rate(GR_B, GR_MMIN, GR_MMAX, target, GR_DM)
    n_ops = 2 * (_n_ops_moment(GR_B, GR_MMAX, float(_gamma_ref())) + 8)
    assert_roundoff(abs(float(mfd.moment_rate()) - target), scale=target, n_ops=n_ops, dtype="float64", label="balance")
    assert float(mfd.total_rate) > 0.0


def test_fault_moment_rate_is_mu_area_slip_rate_in_si():
    """E15: ``mu A s_dot`` with A = L W in m^2 and s_dot in m/yr against a Decimal evaluation (powers as exponents)."""
    from decimal import Decimal

    mu, length, width, slip = 2.5, 40.0, 12.0, 3.0  # test design values; mu in units of 10^10 Pa
    pa_exp = 10  # the shear modulus argument below is mu x 10^10 Pa
    km_exp, mm_exp = 3, -3  # metres per kilometre and per millimetre
    expected = (
        Decimal(mu)
        * Decimal(10) ** pa_exp
        * (Decimal(length) * Decimal(10) ** km_exp)
        * (Decimal(width) * Decimal(10) ** km_exp)
        * (Decimal(slip) * Decimal(10) ** mm_exp)
    )
    got = float(M.fault_moment_rate(mu * 10.0**pa_exp, length, width, slip))
    assert_roundoff(abs(got - float(expected)), scale=float(expected), n_ops=16, dtype="float64", label="mu A s_dot")


def test_binned_moment_rate_is_the_rate_weighted_sum_of_moments(monkeypatch):
    """E16 equals ``sum r_i K exp(gamma m_i)`` rebuilt in the test with the stub K, gamma; explicit values agree."""
    _stub_registry(monkeypatch)
    centres = np.array([5.1, 5.6, 6.1, 6.6, 7.1])
    mfd = _gr()
    r = np.asarray(mfd.rates(jnp.asarray(centres)))
    ref = float(
        sum(
            mp.mpf(float(ri)) * _k_ref() * mp.exp(_gamma_ref() * mp.mpf(float(c)))
            for ri, c in zip(r, centres, strict=True)
        )
    )
    got = float(M.binned_moment_rate(mfd, jnp.asarray(centres)))
    n_ops = 8 + 4 * math.ceil(float(_gamma_ref()) * 7.1) + 4 * len(centres)
    assert_roundoff(abs(got - ref), scale=ref, n_ops=n_ops, dtype="float64", label="binned moment rate")
    explicit = float(
        M.binned_moment_rate(mfd, jnp.asarray(centres), gamma=float(_gamma_ref()), prefactor=float(_k_ref()))
    )
    assert_roundoff(abs(explicit - got), scale=ref, n_ops=n_ops, dtype="float64", label="binned explicit")


# ---------------------------------------------------------------------------------------------------------------
# Youngs and Coppersmith (1985) characteristic model (E14). Delta1, Delta2 are test design values, deliberately not
# the printed ones, passed to the constructor.
# ---------------------------------------------------------------------------------------------------------------
YC_B, YC_MMIN, YC_MMAX, YC_N, YC_D1, YC_D2, YC_DM = 0.85, 4.9, 7.4, 0.2, 0.7, 0.9, 0.5


def _yc(dtype: str = "float64", **over: float) -> M.YoungsCoppersmith1985:
    p = {
        "b_value": YC_B,
        "m_min": YC_MMIN,
        "m_max": YC_MMAX,
        "total_rate": YC_N,
        "delta_m1": YC_D1,
        "delta_m2": YC_D2,
    } | over
    return M.YoungsCoppersmith1985(**{k: jnp.asarray(v, dtype=dtype) for k, v in p.items()}, bin_width=YC_DM)


@pytest.mark.parametrize(
    "over",
    [
        {"b_value": 0.0},
        {"delta_m1": 0.0},
        {"delta_m2": -0.1},
        {"m_min": 5.0, "m_max": 7.0, "delta_m1": 1.0, "delta_m2": 1.0},  # m_c - m_min = delta_m1 exactly
        {"m_max": YC_MMIN + YC_D2 + YC_D1 - 0.25},
        {"delta_m1": float("nan")},
    ],
    ids=["b0", "d1_zero", "d2_neg", "mc_minus_mmin_eq_d1", "mc_minus_mmin_lt_d1", "d1_nan"],
)
def test_yc85_invalid_concrete_inputs_raise_value_error(over):
    """The conditions b > 0, both deltas > 0 and m_c - m_min > delta_m1 are checked at construction (contract 2.5)."""
    with pytest.raises(ValueError, match=r"b_value|delta_m|m_max"):
        _yc(**over)


def test_yc85_traced_invalid_inputs_fail_through_error_if():
    """A traced ``delta_m1`` that violates ``m_c - m_min > delta_m1`` fails at run time through ``eqx.error_if``."""

    @eqx.filter_jit
    def cdf_at(d1):
        base = _yc()
        mfd = eqx.tree_at(lambda t: t.delta_m1, base, d1)
        return mfd.cdf(jnp.asarray(6.0))

    assert 0.0 < float(cdf_at(jnp.asarray(YC_D1))) < 1.0
    with pytest.raises((eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError), match="delta_m1"):
        cdf_at(jnp.asarray(YC_MMAX - YC_D2 - YC_MMIN + 0.5))


def _yc_density_pieces(b: float, m_min: float, m_max: float, d1: float, d2: float) -> tuple[Any, Any, Any]:
    """Return mpmath density ``f``, ``m_c`` and ``C`` of E14 written from the printed density, not from the library."""
    beta = mp.mpf(b) * mp.log(10)
    lo, hi, dd1, dd2 = mp.mpf(m_min), mp.mpf(m_max), mp.mpf(d1), mp.mpf(d2)
    mc = hi - dd2
    x = mc - lo
    d = 1 - mp.exp(-beta * x)
    c = dd2 * beta * mp.exp(-beta * (x - dd1)) / d

    def f(m: Any) -> Any:
        if m <= mc:
            return beta * mp.exp(-beta * (m - lo)) / (d * (1 + c))
        return beta * mp.exp(-beta * (x - dd1)) / (d * (1 + c))

    return f, mc, c


def _yc_cdf_ref(m: float) -> Any:
    f, mc, _ = _yc_density_pieces(YC_B, YC_MMIN, YC_MMAX, YC_D1, YC_D2)
    lo, hi = mp.mpf(YC_MMIN), mp.mpf(YC_MMAX)
    mm = min(max(mp.mpf(m), lo), hi)
    pts = [lo, mm] if mm <= mc else [lo, mc, mm]
    return mp.quad(f, pts)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_yc85_cdf_matches_integrated_density(dtype):
    """E14 CDF against mpmath quadrature of the printed density (50 digits), n_ops 24 at scale 1.

    The sample straddles m_c; the CDF is 0 below m_min, 1/(1 + C) at m_c and exactly 1 from m_max up. A box density
    without the ``1/(1 + C)`` normalization (mutant) fails the same assertion at m_max.
    """
    _, mc, c = _yc_density_pieces(YC_B, YC_MMIN, YC_MMAX, YC_D1, YC_D2)
    m_c = float(mc)
    m = np.array([YC_MMIN - 1.0, YC_MMIN, 5.5, 6.2, m_c - 2.0**-10, m_c, m_c + 2.0**-10, 7.1, YC_MMAX, 9.0])
    got = np.asarray(_yc(dtype).cdf(jnp.asarray(m, dtype=dtype)))
    assert got.dtype == jnp.dtype(dtype)
    assert list(got[:2]) == [0.0, 0.0]
    assert list(got[-2:]) == [1.0, 1.0]
    for mi, gi in zip(m, got, strict=True):
        ref = _yc_cdf_ref(float(np.asarray(mi, dtype)))
        assert_roundoff(
            abs(float(gi) - float(ref)), scale=1.0, n_ops=24, dtype=dtype, label=f"yc cdf({mi:.6g}) {dtype}"
        )
    at_mc = float(_yc(dtype).cdf(jnp.asarray(m_c, dtype=dtype)))
    assert_roundoff(abs(at_mc - float(1 / (1 + c))), scale=1.0, n_ops=24, dtype=dtype, label=f"yc cdf at m_c {dtype}")
    with pytest.raises(ToleranceError):
        assert_roundoff(float(1 / (1 + c)) - 1.0, scale=1.0, n_ops=24, dtype=dtype, label="no 1/(1+C) mutant")


def _yc_e14_ref(gamma: Any, **over: float) -> Any:
    """E[exp(gamma m)] of the printed E14 density by quadrature at 50 digits (breakpoint at m_c)."""
    p = {"b": YC_B, "m_min": YC_MMIN, "m_max": YC_MMAX, "d1": YC_D1, "d2": YC_D2} | over
    f, mc, _ = _yc_density_pieces(p["b"], p["m_min"], p["m_max"], p["d1"], p["d2"])
    return mp.quad(lambda m: mp.exp(gamma * m) * f(m), [mp.mpf(p["m_min"]), mc, mp.mpf(p["m_max"])])


@pytest.mark.parametrize("b", [0.6, YC_B, 1.2])
def test_yc85_moment_per_event_matches_numerical_integral(monkeypatch, b):
    """E14 closed form against mpmath quadrature of ``exp(gamma m) f(m)`` (stubbed gamma = ln(10) / k)."""
    _stub_registry(monkeypatch)
    ref = _yc_e14_ref(_gamma_ref(), b=b)
    got = float(M.moment_per_event(_yc(b_value=b)))
    n_ops = _n_ops_moment(b, YC_MMAX, float(_gamma_ref())) + 16
    assert_roundoff(abs(got - float(ref)), scale=float(ref), n_ops=n_ops, dtype="float64", label=f"E14 b={b}")
    moment = float(_yc(b_value=b).moment_rate())
    ref_rate = YC_N * float(_k_ref() * ref)
    assert_roundoff(
        abs(moment - ref_rate), scale=ref_rate, n_ops=n_ops + 8, dtype="float64", label=f"yc moment_rate b={b}"
    )


def test_yc85_moment_per_event_continuous_at_gamma_equal_beta(monkeypatch):
    """The exprel argument ``(gamma - beta) X`` is 0 at b = 1 / k: the value matches quadrature there and nearby."""
    _stub_registry(monkeypatch)
    b0 = 1.0 / STUB_K
    for factor in (1.0, 1.0 + 2.0**-20, 1.0 - 2.0**-20):
        b = b0 * factor
        ref = _yc_e14_ref(_gamma_ref(), b=b)
        got = float(M.moment_per_event(_yc(b_value=b)))
        n_ops = _n_ops_moment(b, YC_MMAX, float(_gamma_ref())) + 16
        assert_roundoff(
            abs(got - float(ref)), scale=float(ref), n_ops=n_ops, dtype="float64", label=f"E14 b0 x {factor}"
        )


@pytest.mark.parametrize("n_bins", [4, 20, 100])
def test_yc85_rates_tile_and_sum_to_total_rate(n_bins):
    """Bins tiling [m_min, m_max] telescope to N for E14 as for E12 (n_ops 4 n_bins + 16 at scale N)."""
    width = (YC_MMAX - YC_MMIN) / n_bins
    centres = YC_MMIN + width * (np.arange(n_bins) + 0.5)
    mfd = M.YoungsCoppersmith1985(
        *(jnp.asarray(v) for v in (YC_B, YC_MMIN, YC_MMAX, YC_N, YC_D1, YC_D2)), bin_width=width
    )
    r = np.asarray(mfd.rates(jnp.asarray(centres)))
    assert np.all(r > 0.0)
    assert_roundoff(
        abs(float(r.sum()) - YC_N), scale=YC_N, n_ops=4 * n_bins + 16, dtype="float64", label=f"yc tile {n_bins}"
    )


def test_yc85_from_moment_rate_reproduces_target(monkeypatch):
    """``from_moment_rate`` solves ``N = Mdot / (K E)`` exactly (E15) for the characteristic model."""
    _stub_registry(monkeypatch)
    target = 7.0 * 10.0 ** (15 + 1)  # N m / yr, a test design value
    mfd = M.YoungsCoppersmith1985.from_moment_rate(YC_B, YC_MMIN, YC_MMAX, YC_D1, YC_D2, target, YC_DM)
    n_ops = 2 * (_n_ops_moment(YC_B, YC_MMAX, float(_gamma_ref())) + 24)
    assert_roundoff(
        abs(float(mfd.moment_rate()) - target), scale=target, n_ops=n_ops, dtype="float64", label="yc balance"
    )


def test_yc85_from_reference_reads_the_two_registry_leaves(monkeypatch):
    """``from_reference`` takes ``delta_m1`` and ``delta_m2`` from ``reference(...)`` (stubbed with design values)."""
    values = {"youngs_coppersmith1985.delta_m1": YC_D1, "youngs_coppersmith1985.delta_m2": YC_D2}

    def fake(key: str):
        return prov.Reference(key, values[key], 0.0, "defined", "", "stub", "stub", "stub")

    monkeypatch.setattr(prov, "reference", fake)
    one = jnp.asarray(1.0)
    mfd = M.YoungsCoppersmith1985.from_reference(YC_B * one, YC_MMIN * one, YC_MMAX * one, YC_N * one, YC_DM)
    assert float(mfd.delta_m1) == YC_D1
    assert float(mfd.delta_m2) == YC_D2
    assert tuple(M.REFERENCE_KEYS["source.mfd.youngs_coppersmith1985"]) == tuple(values)


def test_yc85_from_reference_and_moment_rate_raise_while_unverified():
    """While the registry leaves are UNVERIFIED, ``from_reference`` and the default-gamma moment functions raise."""
    one = jnp.asarray(1.0)
    with pytest.raises(prov.UnverifiedReference):
        M.YoungsCoppersmith1985.from_reference(YC_B * one, YC_MMIN * one, YC_MMAX * one, YC_N * one, YC_DM)
    with pytest.raises(prov.UnverifiedReference):
        _gr().moment_rate()
    with pytest.raises(prov.UnverifiedReference):
        M.moment_per_event(_gr())
    # no key is read when gamma and the prefactor are explicit (the blocked path is not entered)
    value = float(M.moment_per_event(_gr(), gamma=1.0))
    assert np.isfinite(value)
    assert np.isfinite(float(M.binned_moment_rate(_gr(), jnp.asarray([5.2, 5.7]), gamma=1.0, prefactor=1.0)))


def test_registry_entries_declare_modes_and_keys():
    """The two entries carry family ``mfd``, modes exactly {jvp, vjp}, no invariants, and a REFERENCE_KEYS row."""
    assert {e.metadata.key for e in M.ENTRIES} == set(M.REFERENCE_KEYS)
    for entry in M.ENTRIES:
        meta = entry.metadata
        assert meta.family == "mfd"
        assert meta.ad_modes == frozenset({"jvp", "vjp"})
        assert meta.invariants == frozenset()
        assert meta.non_smooth


def test_mfd_defines_no_moment_magnitude_function_or_constant():
    """AST check (own unblocked test): ``mfd.py`` defines no moment magnitude function, imports the single home.

    It must not define ``moment_from_magnitude``, ``magnitude_from_moment`` or ``moment_magnitude_constants``, must
    import ``moment_from_magnitude`` and ``moment_magnitude_constants`` from ``eqhazard.core.units``, and every float
    literal in the module must be integer valued (structural: 1.0, 2.0, 6.0 ...), so no constant such as the printed
    slope or offset is typed (the two registry factories hold labelled design values and are exempt).
    A mutant source that defines the function is shown to be caught.
    """
    import ast
    import pathlib

    banned = {"moment_from_magnitude", "magnitude_from_moment", "moment_magnitude_constants"}

    factories = {
        "_truncated_gr",
        "_youngs_coppersmith",
    }  # design values of the registry entries, labelled in the module

    def findings(src: str) -> list[str]:
        tree = ast.parse(src)
        exempt = {
            id(n) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name in factories for n in ast.walk(f)
        }
        out = []
        for node in ast.walk(tree):
            if id(node) in exempt:
                continue
            if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name in banned:
                out.append(f"defines {node.name}")
            if isinstance(node, ast.Assign):
                out += [f"assigns {t.id}" for t in node.targets if isinstance(t, ast.Name) and t.id in banned]
            if isinstance(node, ast.Constant) and isinstance(node.value, float) and not node.value.is_integer():
                out.append(f"non-integer float literal {node.value}")
        return out

    src = pathlib.Path(M.__file__).read_text(encoding="utf-8")
    assert findings(src) == []
    imported = {
        a.name
        for node in ast.walk(ast.parse(src))
        if isinstance(node, ast.ImportFrom) and node.module == "eqhazard.core.units"
        for a in node.names
    }
    assert {"moment_from_magnitude", "moment_magnitude_constants"} <= imported
    assert findings("def moment_from_magnitude(M):\n    return 10 ** ((M + 10.7) / 0.667)\n") != []


def test_provenance_records_name_equations_units_and_keys():
    """Each class labels its output by definition (no Provenance tag exists for an MFD): equations, units, keys."""
    for cls in (M.TruncatedGR, M.YoungsCoppersmith1985):
        rec = cls.provenance_record()
        assert {"equations", "units", "reference_keys"} <= set(rec)
        assert "N m/yr" in rec["units"]
        assert "hanks_kanamori1979.slope" in rec["reference_keys"]
    assert "youngs_coppersmith1985.delta_m1" in M.YoungsCoppersmith1985.provenance_record()["reference_keys"]
