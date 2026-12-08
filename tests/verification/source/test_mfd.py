"""Verification of ``eqhazard.source.mfd`` (criterion P04-C03, unblocked part; owner W4).

Laws checked: normalization and telescoping of the truncated Gutenberg-Richter bins (E12), the E12 and E14 CDFs
against symbolic integrals of the printed densities (SymPy, evaluated with mpmath at 50 digits), continuity and
normalization of the characteristic density (E14), the removable point of ``exprel`` (E13), and second-order
convergence of the binned moment rate (E16) to E13 and E14.

Reference keys: ``youngs_coppersmith1985`` and ``hanks_kanamori1979`` are UNVERIFIED, so nothing here reads them. The
tests that need their values (``test_mfd_moment_uses_units_hk``, the closed-form moment rates at the printed slope,
``test_moment_rate_at_gamma_equals_beta`` at ``b = 1 / k``, ``test_balanced_mfd_reproduces_target``,
``test_fault_moment_rate_mu_A_sdot`` on the default path, ``test_yc85_constants_match_quote``) are
``reference_blocked`` and are NOT in this file until the keys are VERIFIED (contract section 4, DECISIONS-04 item 2).
All parameters below are test design values; Delta1 and Delta2 are deliberately not the printed ones. ``gamma`` of the
convergence test is ``1.4 ln 10`` (DECISIONS-04 item 6a), not the value implied by the printed Hanks-Kanamori slope.
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from scipy import integrate

from eqhazard.source import mfd as M
from eqhazard.testing.tolerances import (
    ToleranceError,
    assert_convergence_order,
    assert_roundoff,
    roundoff_atol,
)

pytestmark = pytest.mark.verification

mp.mp.dps = 50

# ---- symbolic densities (E12, E14), built once -----------------------------------------------------------------
_m, _x = sp.symbols("m x", real=True)
_beta, _lo, _hi, _d1, _d2 = sp.symbols("beta lo hi d1 d2", positive=True)
_mc = _hi - _d2
_width = _mc - _lo
_big_d = 1 - sp.exp(-_beta * _width)
_h = _beta * sp.exp(-_beta * (_width - _d1)) / _big_d
_c = _d2 * _h
_gr_density = _beta * sp.exp(-_beta * (_m - _lo)) / (1 - sp.exp(-_beta * (_hi - _lo)))
_yc_exp_density = _beta * sp.exp(-_beta * (_m - _lo)) / (_big_d * (1 + _c))
_yc_box_density = _h / (1 + _c)

_GR_CDF = sp.integrate(_gr_density, (_m, _lo, _x), conds="none")
_YC_CDF_EXP = sp.integrate(_yc_exp_density, (_m, _lo, _x), conds="none")  # first piece, x <= m_c
_YC_CDF_BOX = _YC_CDF_EXP.subs(_x, _mc) + sp.integrate(_yc_box_density, (_m, _mc, _x), conds="none")  # x > m_c
_GR_CDF_FN = sp.lambdify((_x, _beta, _lo, _hi), _GR_CDF, "mpmath")
_YC_EXP_FN = sp.lambdify((_x, _beta, _lo, _hi, _d1, _d2), _YC_CDF_EXP, "mpmath")
_YC_BOX_FN = sp.lambdify((_x, _beta, _lo, _hi, _d1, _d2), _YC_CDF_BOX, "mpmath")

GR = {"b": 0.95, "m_min": 4.9, "m_max": 7.35, "n": 0.2}
YC = {"b": 0.85, "m_min": 4.9, "m_max": 7.4, "n": 0.2, "d1": 0.7, "d2": 0.9}


def _gr_ref(m: float) -> Any:
    """E12 CDF from the symbolic integral at 50 digits (clipped to the range)."""
    beta = mp.mpf(GR["b"]) * mp.log(10)
    lo, hi = mp.mpf(GR["m_min"]), mp.mpf(GR["m_max"])
    mm = min(max(mp.mpf(m), lo), hi)
    return _GR_CDF_FN(mm, beta, lo, hi)


def _yc_ref(m: float) -> Any:
    """E14 CDF from the symbolic integral at 50 digits (piecewise at m_c, clipped to the range)."""
    beta = mp.mpf(YC["b"]) * mp.log(10)
    lo, hi, d1, d2 = (mp.mpf(YC[k]) for k in ("m_min", "m_max", "d1", "d2"))
    mm = min(max(mp.mpf(m), lo), hi)
    fn = _YC_EXP_FN if mm <= hi - d2 else _YC_BOX_FN
    return fn(mm, beta, lo, hi, d1, d2)


def _gr(width: float, n: float = GR["n"]) -> M.TruncatedGR:
    return M.TruncatedGR(
        jnp.asarray(GR["b"]), jnp.asarray(GR["m_min"]), jnp.asarray(GR["m_max"]), jnp.asarray(n), bin_width=width
    )


def _yc(width: float) -> M.YoungsCoppersmith1985:
    a = (YC[k] for k in ("b", "m_min", "m_max", "n", "d1", "d2"))
    return M.YoungsCoppersmith1985(*(jnp.asarray(v) for v in a), bin_width=width)


def _bins(m_min: float, m_max: float, n_bins: int) -> tuple[np.ndarray, float]:
    """Return the centres of ``n_bins`` bins tiling [m_min, m_max] and their width."""
    width = (m_max - m_min) / n_bins
    return m_min + width * (np.arange(n_bins) + 0.5), width


# ---- GR normalization, telescoping, CDF ------------------------------------------------------------------------
@pytest.mark.parametrize("n_bins", [5, 25, 125])
def test_tgr_bins_sum_to_total_rate(n_bins):
    """Truncated GR bins tiling [m_min, m_max] sum to N (E12, telescoping): n_ops 4 n_bins + 16 at scale N."""
    centres, width = _bins(GR["m_min"], GR["m_max"], n_bins)
    rates = np.asarray(_gr(width).rates(jnp.asarray(centres)))
    assert_roundoff(
        abs(float(rates.sum()) - GR["n"]),
        scale=GR["n"],
        n_ops=4 * n_bins + 16,
        dtype="float64",
        label=f"tgr sum {n_bins} bins",
    )


@pytest.mark.parametrize("n_bins", [5, 25, 125])
def test_tgr_midpoint_mutant_fails(n_bins):
    """The midpoint-density defect ``N f(m_i) Delta`` misses the sum by ~ N (beta Delta)^2 / 24: the assertion fails."""
    centres, width = _bins(GR["m_min"], GR["m_max"], n_bins)
    beta = GR["b"] * math.log(10.0)
    dens = beta * np.exp(-beta * (centres - GR["m_min"])) / -math.expm1(-beta * (GR["m_max"] - GR["m_min"]))
    mutant = GR["n"] * dens * width
    with pytest.raises(ToleranceError):
        assert_roundoff(
            abs(float(mutant.sum()) - GR["n"]),
            scale=GR["n"],
            n_ops=4 * n_bins + 16,
            dtype="float64",
            label=f"midpoint mutant {n_bins}",
        )


def test_tgr_cdf_matches_sympy():
    """E12 CDF and per-bin rates against the SymPy symbolic integral of the density (mpmath 50 digits), n_ops 32.

    SymPy also proves the density integrates to 1 and that its CDF equals the ``expm1`` form of E12 (both
    ``simplify(...) == 0``), so the test reference itself is checked.
    """
    assert sp.simplify(sp.integrate(_gr_density, (_m, _lo, _hi), conds="none") - 1) == 0
    expm1_form = (sp.exp(-_beta * (_x - _lo)) - 1) / (sp.exp(-_beta * (_hi - _lo)) - 1)
    assert sp.simplify(_GR_CDF - expm1_form) == 0
    centres, width = _bins(GR["m_min"], GR["m_max"], 25)
    got = np.asarray(_gr(width).rates(jnp.asarray(centres)))
    for c, g in zip(centres, got, strict=True):
        ref = GR["n"] * (_gr_ref(c + width / 2) - _gr_ref(c - width / 2))
        assert_roundoff(abs(float(g) - float(ref)), scale=GR["n"], n_ops=32, dtype="float64", label=f"tgr bin {c:.4f}")


# ---- YC85 normalization, continuity, CDF, mutant ---------------------------------------------------------------
def test_yc85_density_normalized_and_continuous_sympy():
    """SymPy proves ``integral f = 1`` and ``f_box = f_exp(m_c - Delta1)`` (E14); the library CDF obeys both.

    Library CDF at m_max against 1 and at m_c against ``1 / (1 + C)`` (C evaluated in mpmath from E14), n_ops 32.
    """
    total = sp.integrate(_yc_exp_density, (_m, _lo, _mc), conds="none") + sp.integrate(
        _yc_box_density, (_m, _mc, _hi), conds="none"
    )
    assert sp.simplify(total - 1) == 0
    assert sp.simplify(_yc_box_density - _yc_exp_density.subs(_m, _mc - _d1)) == 0
    assert sp.simplify(_YC_CDF_EXP.subs(_x, _mc) - 1 / (1 + _c)) == 0
    mfd = _yc(0.5)
    m_c = YC["m_max"] - YC["d2"]
    at_max = float(mfd.cdf(jnp.asarray(YC["m_max"])))
    assert_roundoff(abs(at_max - 1.0), scale=1.0, n_ops=32, dtype="float64", label="yc cdf(m_max)")
    beta = mp.mpf(YC["b"]) * mp.log(10)
    big_d = 1 - mp.exp(-beta * (mp.mpf(m_c) - mp.mpf(YC["m_min"])))
    c = mp.mpf(YC["d2"]) * beta * mp.exp(-beta * (mp.mpf(m_c) - mp.mpf(YC["m_min"]) - mp.mpf(YC["d1"]))) / big_d
    at_mc = float(mfd.cdf(jnp.asarray(m_c)))
    assert_roundoff(abs(at_mc - float(1 / (1 + c))), scale=1.0, n_ops=32, dtype="float64", label="yc cdf(m_c)")


def test_yc85_bins_match_sympy_cdf():
    """E14 per-bin rates against the SymPy CDF (mpmath 50 digits), bins tiling the range, n_ops 32 at scale N."""
    centres, width = _bins(YC["m_min"], YC["m_max"], 25)
    got = np.asarray(_yc(width).rates(jnp.asarray(centres)))
    total = 0.0
    for c, g in zip(centres, got, strict=True):
        ref = YC["n"] * (_yc_ref(c + width / 2) - _yc_ref(c - width / 2))
        assert_roundoff(abs(float(g) - float(ref)), scale=YC["n"], n_ops=32, dtype="float64", label=f"yc bin {c:.4f}")
        total += float(g)
    assert_roundoff(abs(total - YC["n"]), scale=YC["n"], n_ops=4 * 25 + 16, dtype="float64", label="yc tile sum")


def test_yc85_mutant_fails():
    """A box density without the ``1 / (1 + C)`` factor does not normalize; the CDF assertion at m_max rejects it."""
    beta = YC["b"] * math.log(10.0)
    m_c = YC["m_max"] - YC["d2"]
    width = m_c - YC["m_min"]
    big_d = -math.expm1(-beta * width)
    h = beta * math.exp(-beta * (width - YC["d1"])) / big_d
    c = YC["d2"] * h
    mutant_at_max = 1.0 / (1.0 + c) + h * YC["d2"]  # exponential part normalized, box density h (not h / (1 + C))
    assert mutant_at_max > 1.0 + 2.0**-4  # test design check: the mutant defect is far above round-off
    with pytest.raises(ToleranceError):
        assert_roundoff(mutant_at_max - 1.0, scale=1.0, n_ops=32, dtype="float64", label="yc no-normalization mutant")


# ---- exprel removable point ------------------------------------------------------------------------------------
def test_exprel_removable_point():
    """``exprel`` and its derivative are continuous across z = 0 and across +-z_s, against the SymPy series.

    Values: n_ops 8 at scale 1 at 0, +-z_s and neighbours (series to z^8 in SymPy, error below 1e-36). Derivative:
    the quotient branch differentiates ``(z e^z - expm1 z) / z^2``, which cancels like ``u / z``; with ``z >= z_s``
    that is ``n_ops = 1 / z_s`` (about 1e4) and the test uses it, stating the loss.
    """
    z = sp.symbols("z")
    series = sp.series((sp.exp(z) - 1) / z, z, 0, 9).removeO()
    series_fn = sp.lambdify(z, series, "mpmath")
    dseries_fn = sp.lambdify(z, sp.diff(series, z), "mpmath")
    z_s = float((np.finfo(np.float64).eps / 2.0) ** 0.25)
    pts = [0.0, z_s * 0.5, z_s, z_s * 1.5, -z_s * 0.5, -z_s, -z_s * 1.5]
    for p in pts:
        val = float(M.exprel(jnp.asarray(p)))
        assert_roundoff(
            abs(val - float(series_fn(mp.mpf(p)))),
            scale=1.0,
            n_ops=8,
            dtype="float64",
            label=f"exprel({p:.3e})",
        )
        slope = float(jax.grad(M.exprel)(jnp.asarray(p)))
        assert_roundoff(
            abs(slope - float(dseries_fn(mp.mpf(p)))),
            scale=0.5,
            n_ops=math.ceil(1.0 / z_s) + 8,
            dtype="float64",
            label=f"exprel'({p:.3e})",
        )


# ---- binned moment rate: order 2 (E16) -------------------------------------------------------------------------
GAMMA = 1.4 * math.log(10.0)  # test design value (DECISIONS-04 item 6a): not implied by the printed HK slope


def _exprel_np(z: float) -> float:
    return 1.0 if z == 0.0 else math.expm1(z) / z


def _continuous_gr(b: float, lo: float, hi: float) -> float:
    """E13 rebuilt in the test (closed form)."""
    beta, width = b * math.log(10.0), hi - lo
    return beta * math.exp(GAMMA * lo) * width * _exprel_np((GAMMA - beta) * width) / -math.expm1(-beta * width)


def _continuous_yc(b: float, lo: float, hi: float, d1: float, d2: float) -> float:
    """E14 moment per event rebuilt in the test (closed form)."""
    beta, m_c = b * math.log(10.0), hi - d2
    width = m_c - lo
    big_d = -math.expm1(-beta * width)
    h = beta * math.exp(-beta * (width - d1)) / big_d
    first = beta * math.exp(GAMMA * lo) * width * _exprel_np((GAMMA - beta) * width) / big_d
    box = h * math.exp(GAMMA * m_c) * d2 * _exprel_np(GAMMA * d2)
    return (first + box) / (1.0 + d2 * h)


def _quad(b: float, lo: float, hi: float) -> float:
    """Cross-check of the closed forms: ``scipy.integrate.quad`` of ``exp(GAMMA m) f(m)`` (GR only, E12)."""
    beta = b * math.log(10.0)
    norm = -math.expm1(-beta * (hi - lo))
    val, _ = integrate.quad(lambda m: math.exp(GAMMA * m) * beta * math.exp(-beta * (m - lo)) / norm, lo, hi)
    return val


CASES = {
    "tgr-b1.0": {"kind": "gr", "b": 1.0, "lo": 5.0, "hi": 7.5},
    "tgr-b1.1": {"kind": "gr", "b": 1.1, "lo": 5.0, "hi": 7.7},
    "yc85": {"kind": "yc", "b": 1.0, "lo": 5.0, "hi": 7.5, "d1": 0.75, "d2": 1.0},
}


@pytest.mark.parametrize("case", list(CASES))
def test_binned_moment_rate_converges_order_2(case):
    """E16: ``sum r_i exp(gamma m_i)`` (prefactor 1, gamma = 1.4 ln 10) converges to E13 or E14 at order 2.

    Bins ``Delta_k = 0.5 / 2^k``, k = 0..5, edges ``linspace(m_min, m_max, round(X / Delta_k) + 1)`` so that m_min,
    m_c and m_max are edges at every level (asserted before computing; a misaligned box edge would be first order).
    Errors are relative to the continuous value (rebuilt here from E13 or E14 and, for GR, cross-checked against
    ``scipy.integrate.quad``), so the reference magnitude is 1. ``assert_convergence_order`` also requires monotone
    decrease.
    """
    p = CASES[case]
    lo, hi = p["lo"], p["hi"]
    if p["kind"] == "gr":
        cont = _continuous_gr(p["b"], lo, hi)
        assert_roundoff(abs(cont - _quad(p["b"], lo, hi)), scale=cont, n_ops=64, dtype="float64", label=f"{case} quad")
        edges_needed = (lo, hi)
    else:
        cont = _continuous_yc(p["b"], lo, hi, p["d1"], p["d2"])
        edges_needed = (lo, hi - p["d2"], hi)
    hs, errs = [], []
    for k in range(6):
        n_bins = round((hi - lo) / (0.5 / 2.0**k))
        edges = np.linspace(lo, hi, n_bins + 1)
        width = float(edges[1] - edges[0])
        for e in edges_needed:
            assert np.min(np.abs(edges - e)) <= roundoff_atol(4, hi, "float64"), f"{case}: {e} is not a bin edge"
        centres = 0.5 * (edges[:-1] + edges[1:])
        if p["kind"] == "gr":
            mfd = M.TruncatedGR(*(jnp.asarray(v) for v in (p["b"], lo, hi, 1.0)), bin_width=width)
        else:
            mfd = M.YoungsCoppersmith1985(
                *(jnp.asarray(v) for v in (p["b"], lo, hi, 1.0, p["d1"], p["d2"])), bin_width=width
            )
        binned = float(M.binned_moment_rate(mfd, jnp.asarray(centres), gamma=GAMMA, prefactor=1.0))
        hs.append(width)
        errs.append(abs(binned - cont) / cont)
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0, label=case)
