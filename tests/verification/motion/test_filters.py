"""Verification of the Butterworth IIR filter against its analytic response (criterion P01-C08, contract E10 to E16).

Every expected value is derived here from the stated equation, in NumPy, by code that does not call
``eqhazard.motion.filters``: the section coefficients from E12 (quadratic-coefficient formula, complex roots from
``numpy`` for the bandpass pairs), the magnitude from E13, the section conditioning from E16 (powers of ``exp``).
The round-off budget of the response comparison is built from the conditioning of the TEST's own sections, never from
the library's output (a broken design must not enlarge its own bound). Reference keys: none.

Non-vacuity: designs with a pole radius off by 1e-6 or a corner off by 1e-6 (relative) exceed the same pointwise
tolerance (computed with ``roundoff_atol``, so the failing records are not written to the metrics log as failures).
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core.interfaces import Motion
from eqhazard.motion.filters import (
    ButterworthIIR,
    butterworth_poles,
    butterworth_sos,
    section_conditioning,
    sos_response,
)
from eqhazard.motion.provenance import Provenance
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol, unit_roundoff

pytestmark = pytest.mark.verification

FL, FH = 0.5, 20.0
DTS = (0.005, 0.01)
KINDS = ("bandpass", "lowpass", "highpass")
ORDERS = (1, 2, 3, 4)
U = unit_roundoff(np.float64)
TAG = Provenance.SYNTHETIC_STOCHASTIC


# ----------------------------------------------------------------------------------------------------------
# Independent derivation (E10 to E13, E16)
# ----------------------------------------------------------------------------------------------------------
def _prewarp(fl: float, fh: float, dt: float) -> tuple[float, float, float, float, float]:
    """E10: c, Omega_l, Omega_h, Omega_0 = sqrt(Omega_l Omega_h) and B = Omega_h - Omega_l."""
    c = 2.0 / dt
    ol, oh = c * math.tan(math.pi * fl * dt), c * math.tan(math.pi * fh * dt)
    return c, ol, oh, math.sqrt(ol * oh), oh - ol


def _quad_row(num: tuple[float, float, float], beta: float, gamma: float, c: float) -> np.ndarray:
    """E12 second-order factor s^2 + beta s + gamma, normalised by a0."""
    a0 = c * c + beta * c + gamma
    return np.array([*num, 1.0, (2.0 * gamma - 2.0 * c * c) / a0, (c * c - beta * c + gamma) / a0])


def _first_row(num: tuple[float, float, float], sigma: float, c: float) -> np.ndarray:
    """E12 first-order factor s + sigma, normalised by a0."""
    return np.array([*num, 1.0, (sigma - c) / (c + sigma), 0.0])


def _ref_sos(kind: str, n: int, fl: float, fh: float, dt: float) -> np.ndarray:
    """Sections of E12 in the order: pole pairs by k, then the real-pole factor; first numerator gain-scaled."""
    c, ol, oh, o0, b = _prewarp(fl, fh, dt)
    k = np.arange(1, n + 1)
    p = np.exp(1j * np.pi * (2 * k + n - 1) / (2 * n))
    upper = p[p.imag > 1e-12]
    rows: list[np.ndarray] = []
    if kind == "bandpass":
        for pk in upper:
            disc = np.sqrt(pk**2 * b**2 - 4.0 * o0**2 + 0j)
            rows.extend(
                _quad_row((1.0, 0.0, -1.0), -2.0 * s.real, abs(s) ** 2, c)
                for s in ((pk * b + disc) / 2.0, (pk * b - disc) / 2.0)
            )
        if n % 2:
            rows.append(_quad_row((1.0, 0.0, -1.0), b, o0**2, c))
        w0 = 2.0 * math.atan(o0 / c)
        zi = np.exp(-1j * w0)
    else:
        w = oh if kind == "lowpass" else ol
        num2 = (1.0, 2.0, 1.0) if kind == "lowpass" else (1.0, -2.0, 1.0)
        num1 = (1.0, 1.0, 0.0) if kind == "lowpass" else (1.0, -1.0, 0.0)
        rows.extend(_quad_row(num2, -2.0 * w * pk.real, w**2, c) for pk in upper)
        if n % 2:
            rows.append(_first_row(num1, w, c))
        zi = 1.0 + 0.0j if kind == "lowpass" else -1.0 + 0.0j
    sos = np.array(rows)
    h = np.prod([(r[0] + r[1] * zi + r[2] * zi**2) / (r[3] + r[4] * zi + r[5] * zi**2) for r in sos])
    sos[0, :3] /= abs(h)
    return sos


def _e13(kind: str, n: int, fl: float, fh: float, dt: float, f: np.ndarray) -> np.ndarray:
    """E13: analytic squared magnitude."""
    c, ol, oh, o0, b = _prewarp(fl, fh, dt)
    om = c * np.tan(np.pi * f * dt)
    if kind == "lowpass":
        return 1.0 / (1.0 + (om / oh) ** (2 * n))
    if kind == "highpass":
        return 1.0 / (1.0 + (ol / om) ** (2 * n))
    return 1.0 / (1.0 + ((om**2 - o0**2) / (b * om)) ** (2 * n))


def _kappa(sos: np.ndarray, f: np.ndarray, dt: float) -> np.ndarray:
    """E16 with powers of ``exp``."""
    z = np.exp(-2j * np.pi * f * dt)
    out = np.zeros_like(f)
    for r in sos:
        out = out + np.sum(np.abs(r[3:])) / np.abs(r[3] + r[4] * z + r[5] * z**2)
        out = out + np.sum(np.abs(r[:3])) / np.abs(r[0] + r[1] * z + r[2] * z**2)
    return out


def _freqs(dt: float) -> np.ndarray:
    """f_j = (j + 1/2) f_Nyq / 50, j = 0 .. 49."""
    return (np.arange(50) + 0.5) * (1.0 / (2.0 * dt)) / 50.0


def _pointwise_tol(kappa: np.ndarray, n: int) -> np.ndarray:
    return np.array([roundoff_atol(math.ceil(k) + 16 * n, 1.0, np.float64) for k in kappa])


def _lib_defect(sos, kind: str, n: int, dt: float) -> np.ndarray:
    """| |H_lib(f_j)| - sqrt(E13(f_j)) | for the given (possibly perturbed) library sections, true corners."""
    f = _freqs(dt)
    resp = np.asarray(sos_response(jnp.asarray(sos), jnp.asarray(f), dt))
    return np.abs(np.abs(resp) - np.sqrt(_e13(kind, n, FL, FH, dt, f)))


def _model(kind: str, n: int, zero_phase: bool, dt: float) -> ButterworthIIR:
    del dt
    return ButterworthIIR(
        f_low=jnp.asarray(FL),
        f_high=jnp.asarray(FH),
        order=n,
        kind=kind,  # pyright: ignore[reportArgumentType]  # why: parametrized str
        zero_phase=zero_phase,
    )


def _impulse(n: int, index: int, dt: float) -> Motion:
    acc = np.zeros((1, n))
    acc[0, index] = 1.0
    return Motion.create(jnp.asarray(acc), dt, provenance=TAG, source="analytic:impulse")


def _n_tail(sos: np.ndarray) -> int:
    """E14: ceil(ln u / ln r_max), r_max the largest pole modulus of the TEST's sections."""
    r_max = max(float(np.max(np.abs(np.roots([1.0, r[4]] if r[5] == 0.0 else [1.0, r[4], r[5]])))) for r in sos)
    return math.ceil(math.log(U) / math.log(r_max))


# ----------------------------------------------------------------------------------------------------------
# P01-C08
# ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dt", DTS)
@pytest.mark.parametrize("n", ORDERS)
@pytest.mark.parametrize("kind", KINDS)
def test_sos_response_matches_analytic(kind, n, dt, request):
    """|H(f_j)| from the library sections equals sqrt(E13) within the E16 budget n_ops = ceil(kappa_j) + 16 N."""
    f = _freqs(dt)
    ref_sos = _ref_sos(kind, n, FL, FH, dt)
    kappa = _kappa(ref_sos, f, dt)
    defect = _lib_defect(butterworth_sos(kind, n, FL, FH, dt), kind, n, dt)
    for j, fj in enumerate(f):
        assert_roundoff(
            float(defect[j]),
            scale=1.0,
            n_ops=math.ceil(float(kappa[j])) + 16 * n,
            dtype=np.float64,
            label=f"{request.node.name} f_j={fj:.4f} kappa={float(kappa[j]):.1f}",
        )


@pytest.mark.parametrize("dt", DTS)
@pytest.mark.parametrize("n", ORDERS)
@pytest.mark.parametrize("kind", KINDS)
def test_butterworth_sos_matches_independent_design(kind, n, dt, request):
    """The library sections equal the E12 sections built independently here (same section order)."""
    lib = np.asarray(butterworth_sos(kind, n, FL, FH, dt))
    ref = _ref_sos(kind, n, FL, FH, dt)
    assert lib.shape == ref.shape
    assert_array_roundoff(lib, ref, n_ops=64, dtype=np.float64, label=f"{request.node.name} sections")


@pytest.mark.parametrize("dt", DTS)
@pytest.mark.parametrize("n", ORDERS)
@pytest.mark.parametrize("kind", KINDS)
def test_section_conditioning_matches_test_kappa(kind, n, dt, request):
    """Library ``section_conditioning`` (Horner with cos and sin) equals the test's kappa (powers of ``exp``)."""
    f = _freqs(dt)
    sos = np.asarray(butterworth_sos(kind, n, FL, FH, dt))
    lib = np.asarray(section_conditioning(jnp.asarray(sos), jnp.asarray(f), dt))
    ref = _kappa(sos, f, dt)
    assert_roundoff(
        float(np.max(np.abs(lib - ref))),
        scale=float(np.max(ref)),
        n_ops=math.ceil(float(np.max(ref))) + 8 * n,
        dtype=np.float64,
        label=f"{request.node.name} max kappa={float(np.max(ref)):.1f}",
    )


@pytest.mark.parametrize("dt", DTS)
@pytest.mark.parametrize("n", ORDERS)
def test_causal_response_matches_analytic_magnitude(n, dt, request):
    """DTFT (E15) of the causal impulse response equals sqrt(E13); the tail past N_h is at round-off."""
    ref_sos = _ref_sos("bandpass", n, FL, FH, dt)
    n_tail = _n_tail(ref_sos)
    # the library's largest pole modulus agrees with the test's, so n_tail from either gives the same record length
    lib_r = float(np.max(np.abs(np.asarray(butterworth_poles("bandpass", n, FL, FH, dt)))))
    assert math.ceil(math.log(U) / math.log(lib_r)) == n_tail
    n_h = 2 * n_tail + 1
    h = np.asarray(_model("bandpass", n, False, dt)(_impulse(2 * n_h, 0, dt)).acc[0])
    f = _freqs(dt)
    z = np.exp(-2j * np.pi * np.outer(f, np.arange(n_h)) * dt)
    meas = np.abs(z @ h[:n_h])
    ref = np.sqrt(_e13("bandpass", n, FL, FH, dt, f))
    scale = max(1.0, float(np.sum(np.abs(h[:n_h]))))
    n_ops = 2 * n_h + 16 * n
    assert_roundoff(
        float(np.max(np.abs(meas - ref))), scale=scale, n_ops=n_ops, dtype=np.float64, label=f"{request.node.name} |H|"
    )
    tail = float(np.sum(np.abs(h[n_h:])))
    assert_roundoff(tail, scale=scale, n_ops=n_ops, dtype=np.float64, label=f"{request.node.name} tail N_h..2N_h")


@pytest.mark.parametrize("dt", DTS)
@pytest.mark.parametrize("n", ORDERS)
def test_zero_phase_response_real_and_squared(n, dt, request):
    """Centred impulse: the DTFT about the centre is real (E14) and equals |H|^2 = E13."""
    ref_sos = _ref_sos("bandpass", n, FL, FH, dt)
    n_h = 2 * _n_tail(ref_sos) + 1
    y = np.asarray(_model("bandpass", n, True, dt)(_impulse(2 * n_h + 1, n_h, dt)).acc[0])
    f = _freqs(dt)
    m = np.arange(-n_h, n_h + 1)
    spec = np.exp(-2j * np.pi * np.outer(f, m) * dt) @ y
    scale = max(1.0, float(np.sum(np.abs(y))))
    n_ops = 2 * n_h + 16 * n
    assert_roundoff(
        float(np.max(np.abs(spec.imag))), scale=scale, n_ops=n_ops, dtype=np.float64, label=f"{request.node.name} Im"
    )
    assert_roundoff(
        float(np.max(np.abs(spec.real - _e13("bandpass", n, FL, FH, dt, f)))),
        scale=scale,
        n_ops=n_ops,
        dtype=np.float64,
        label=f"{request.node.name} Re vs E13",
    )


@pytest.mark.parametrize("n", ORDERS)
def test_zero_phase_operator_symmetric(n, request):
    """E14: H^T H is symmetric, so the response at j to an impulse at i equals the response at i to one at j."""
    dt, cap = 0.01, 1024
    model = _model("bandpass", n, True, dt)
    rng = np.random.default_rng(100 + n)
    for pair in range(5):
        i, j = (int(v) for v in rng.choice(cap, size=2, replace=False))
        yi = np.asarray(model(_impulse(cap, i, dt)).acc[0])
        yj = np.asarray(model(_impulse(cap, j, dt)).acc[0])
        assert_roundoff(
            abs(float(yi[j] - yj[i])),
            scale=float(max(np.max(np.abs(yi)), np.max(np.abs(yj)))),
            n_ops=4 * n * cap,
            dtype=np.float64,
            label=f"{request.node.name} pair {pair} i={i} j={j}",
        )


def test_odd_order_real_pole_section_from_quadratic():
    """For odd N the real-pole section equals E12's quadratic-coefficient formula (no square root).

    Bandpass: s^2 + B s + Omega_0^2 (the last row for N = 3, the only row for N = 1). Lowpass and highpass: the
    first-order factor s + sigma, sigma = Omega_h or Omega_l (last row). The first row carries the gain scaling.
    """
    for dt in DTS:
        c, ol, oh, o0, b = _prewarp(FL, FH, dt)
        for n in (1, 3):
            for kind in KINDS:
                lib = np.asarray(butterworth_sos(kind, n, FL, FH, dt))[-1]
                if kind == "bandpass":
                    row = _quad_row((1.0, 0.0, -1.0), b, o0**2, c)
                    zi = np.exp(-1j * 2.0 * math.atan(o0 / c))
                else:
                    w = oh if kind == "lowpass" else ol
                    row = _first_row((1.0, 1.0, 0.0) if kind == "lowpass" else (1.0, -1.0, 0.0), w, c)
                    zi = 1.0 + 0.0j if kind == "lowpass" else -1.0 + 0.0j
                if n == 1:  # the only section is the first one: its numerator carries the unit-gain scale
                    row[:3] /= abs((row[0] + row[1] * zi + row[2] * zi**2) / (row[3] + row[4] * zi + row[5] * zi**2))
                assert_array_roundoff(
                    lib, row, n_ops=8, dtype=np.float64, label=f"real-pole section {kind} N={n} dt={dt}"
                )


# ----------------------------------------------------------------------------------------------------------
# Non-vacuity: wrong designs must exceed the same tolerance
# ----------------------------------------------------------------------------------------------------------
def _worst_ratio(sos, kind: str, n: int, dt: float) -> float:
    """max_j defect_j / tol_j with the tolerance of the correct design (kappa from the test's sections)."""
    f = _freqs(dt)
    tol = _pointwise_tol(_kappa(_ref_sos(kind, n, FL, FH, dt), f, dt), n)
    return float(np.max(_lib_defect(sos, kind, n, dt) / tol))


@pytest.mark.parametrize("dt", DTS)
@pytest.mark.parametrize("n", ORDERS)
@pytest.mark.parametrize("kind", KINDS)
def test_correct_design_below_budget_and_wrong_designs_exceed_it(kind, n, dt, request):
    """The correct design has ratio < 1; a pole radius off by 1e-6 or a used corner off by 1e-6 has ratio > 1."""
    good = _worst_ratio(butterworth_sos(kind, n, FL, FH, dt), kind, n, dt)
    assert good < 1.0, f"{request.node.name}: correct design ratio {good:.3f}"
    sos = np.asarray(butterworth_sos(kind, n, FL, FH, dt))
    shrink = 1.0 - 1e-6
    radius = sos.copy()
    radius[:, 4] *= shrink
    radius[:, 5] *= shrink**2
    wrong = {"pole radius x(1-1e-6)": _worst_ratio(radius, kind, n, dt)}
    if kind in ("bandpass", "highpass"):
        wrong["f_low x(1+1e-6)"] = _worst_ratio(butterworth_sos(kind, n, FL * (1 + 1e-6), FH, dt), kind, n, dt)
    if kind in ("bandpass", "lowpass"):
        wrong["f_high x(1+1e-6)"] = _worst_ratio(butterworth_sos(kind, n, FL, FH * (1 + 1e-6), dt), kind, n, dt)
    print(f"{request.node.name}: correct ratio {good:.3f}; wrong designs {wrong}")
    for name, ratio in wrong.items():
        assert ratio > 1.0, f"{request.node.name}: {name} ratio {ratio:.3e} does not exceed the budget"
