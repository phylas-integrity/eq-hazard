"""Kaiser-windowed sinc resampling and horizontal rotation (criterion P01-C06; contract equations E5 to E9).

Laws checked, all derived in the test from the stated equations and never from a stored number:

* E7: the taps are rebuilt here with ``np.sinc`` and ``np.kaiser`` (the Kaiser window cross-checked against
  ``scipy.special.i0`` on E7's argument) without calling ``eqhazard``; the library taps agree at round-off, and three
  deliberate design errors (cutoff off by 1e-6, no window, beta 8.001) are rejected by the same comparison.
* E8, E9: ``delta_p``, ``delta_s``, the exact bound ``B_exact`` and the design bound ``B_design`` are computed from the
  TEST's taps; the measured resampling error of in-band tones stays below ``B_exact``, ``B_exact`` stays below
  ``B_design``, and every image frequency lies in the stopband. A resampler without the window violates the bound.
* E5: ``R(-theta) R(theta) = I`` for theta = 2 pi j / 360 and for 200 Hypothesis records, in float32 and float64, and
  the library agrees with ``eqhazard.testing.invariants.rotate_pair``.

No reference key. Design parameters (half width, beta, band edges) are test parameters, not reference values.
"""

import functools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import special

from eqhazard.core.interfaces import Motion
from eqhazard.motion.provenance import Provenance
from eqhazard.motion.resample import SincResample, design_bounds, kaiser_sinc_taps
from eqhazard.motion.rotate import RotatePair, rotate_components
from eqhazard.testing.invariants import rotate_pair
from eqhazard.testing.strategies import synthetic_records
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.verification

RATES = [(2, 1), (1, 2), (3, 2)]
RATE_IDS = ["2/1", "1/2", "3/2"]
HALF_WIDTH, BETA, PASS_EDGE, STOP_EDGE = 32, 8.0, 0.8, 1.0
DT, CAPACITY, N_VALID, N_GRID = 0.01, 4096, 4000, 2**16
IN_BAND_FRACTIONS, IN_BAND_AMPS = (0.1, 0.45, 0.9), (1.0, 0.5, 0.25)
OUT_BAND_FRACTIONS, OUT_BAND_AMPS = (0.3, 0.7), (0.5, 0.25)


def _design_taps(up: int, down: int, half_width: int, beta: float, pe: float, se: float) -> np.ndarray:
    """E7 rebuilt independently: ``np.sinc`` and ``np.kaiser``, never ``eqhazard``."""
    r = max(up, down)
    q = half_width * r
    n = np.arange(-q, q + 1)
    omega_c = math.pi * (0.5 * (pe + se)) / r
    return up * (omega_c / math.pi) * np.sinc(omega_c * n / math.pi) * np.kaiser(2 * q + 1, beta)


def _gain(taps: np.ndarray, up: int, omega: np.ndarray) -> np.ndarray:
    """E8: ``G(omega) = (1 / L) sum_n h[n] cos(omega n)``, chunked."""
    q = (len(taps) - 1) // 2
    n = np.arange(-q, q + 1)
    omega = np.atleast_1d(np.asarray(omega, dtype=np.float64))
    out = np.empty(omega.shape[0])
    for i in range(0, omega.shape[0], 4096):
        out[i : i + 4096] = np.cos(np.outer(omega[i : i + 4096], n)) @ taps / up
    return out


def _fold(omega: np.ndarray) -> np.ndarray:
    w = np.mod(omega, 2.0 * math.pi)
    return np.minimum(w, 2.0 * math.pi - w)


def _tones(up: int, down: int) -> list[tuple[float, float, float, bool]]:
    """(theta [rad / input sample], amplitude [m/s^2], phase [rad], in_band) with seeded phases (E9 inputs)."""
    r = max(up, down)
    omega_p, omega_s = math.pi * PASS_EDGE / r, math.pi * STOP_EDGE / r
    rng = np.random.default_rng(1000 * up + down)
    tones = [
        (up * f * omega_p, a, float(rng.uniform(0, 2 * math.pi)), True)
        for f, a in zip(IN_BAND_FRACTIONS, IN_BAND_AMPS, strict=True)
    ]
    if down > up:  # output Nyquist below input Nyquist: tones between the stopband edge and the input Nyquist
        tones += [
            (up * (omega_s + f * (math.pi / up - omega_s)), a, float(rng.uniform(0, 2 * math.pi)), False)
            for f, a in zip(OUT_BAND_FRACTIONS, OUT_BAND_AMPS, strict=True)
        ]
    return tones


def _image_omegas(theta: float, up: int, in_band: bool) -> np.ndarray:
    """Frequencies (theta + 2 pi r) / L of E9: ``r = 1 .. L - 1`` in band, ``r = 0 .. L - 1`` out of band."""
    return np.asarray([(theta + 2.0 * math.pi * r) / up for r in range(1 if in_band else 0, up)])


def _record(tones: list[tuple[float, float, float, bool]]) -> Motion:
    k = np.arange(CAPACITY)
    x = sum(a * np.cos(th * k + ph) for th, a, ph, _ in tones)
    x = np.where(k < N_VALID, x, np.nan)  # NaN padding must never leak
    return Motion.create(
        jnp.asarray(x[None, :]),
        DT,
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:tones",
        n_valid=jnp.asarray(N_VALID),
    )


def _interior_error(y: np.ndarray, tones: list[tuple[float, float, float, bool]], up: int, down: int, q: int) -> float:
    """Max over interior output samples of ``|y - exact in-band tones at t_m = m dt_out|``."""
    m = np.arange(len(y))
    interior = (m * down - q >= 0) & (m * down + q <= (N_VALID - 1) * up) & (m < (N_VALID - 1) * up // down + 1)
    exact = sum(a * np.cos(th * m * down / up + ph) for th, a, ph, in_band in tones if in_band)
    return float(np.max(np.abs(y - exact)[interior]))


@functools.cache
def _case(up: int, down: int) -> dict[str, float | np.ndarray]:
    """Everything the three E9 tests share for one rate: test taps, bounds from the TEST taps, measured error."""
    r = max(up, down)
    q = HALF_WIDTH * r
    taps = _design_taps(up, down, HALF_WIDTH, BETA, PASS_EDGE, STOP_EDGE)
    tones = _tones(up, down)
    omega_p, omega_s = math.pi * PASS_EDGE / r, math.pi * STOP_EDGE / r
    extra = np.concatenate(
        [[th / up for th, _, _, ib in tones if ib]] + [_image_omegas(th, up, ib) for th, _, _, ib in tones]
    )
    extra = _fold(extra)
    pass_w = np.concatenate([np.linspace(0.0, omega_p, N_GRID), extra[extra <= omega_p]])
    stop_w = np.concatenate([np.linspace(omega_s, math.pi, N_GRID), extra[extra >= omega_s]])
    delta_p = float(np.max(np.abs(_gain(taps, up, pass_w) - 1.0)))
    delta_s = float(np.max(np.abs(_gain(taps, up, stop_w))))
    b_exact = b_design = 0.0
    for th, a, _, in_band in tones:
        images = np.abs(_gain(taps, up, _image_omegas(th, up, in_band)))
        if in_band:
            b_exact += a * (abs(float(_gain(taps, up, np.asarray([th / up]))[0]) - 1.0) + float(np.sum(images)))
            b_design += a * (delta_p + (up - 1) * delta_s)
        else:
            b_exact += a * float(np.sum(images))
            b_design += a * up * delta_s
    rs = SincResample(
        up=up, down=down, half_width=HALF_WIDTH, beta=BETA, passband_edge=PASS_EDGE, stopband_edge=STOP_EDGE
    )
    motion = _record(tones)
    out = rs(motion)
    err = _interior_error(np.asarray(out.acc[0]), tones, up, down, q)
    bad = SincResample(
        up=up, down=down, half_width=HALF_WIDTH, beta=0.0, passband_edge=PASS_EDGE, stopband_edge=STOP_EDGE
    )
    err_nowin = _interior_error(np.asarray(bad(motion).acc[0]), tones, up, down, q)
    return {
        "q": q,
        "taps": taps,
        "tones": tones,
        "delta_p": delta_p,
        "delta_s": delta_s,
        "b_exact": b_exact,
        "b_design": b_design,
        "err": err,
        "err_nowin": err_nowin,
        "sum_a": float(sum(a for _, a, _, _ in tones)),
        "out": out,
        "omega_p": omega_p,
        "omega_s": omega_s,
    }


@pytest.mark.parametrize(("up", "down"), RATES, ids=RATE_IDS)
def test_resample_taps_match_independent_design(up, down, request):
    """E7 taps equal the independent ``np.sinc`` / ``np.kaiser`` rebuild; broken designs are rejected (non-vacuity)."""
    c = _case(up, down)
    q = int(c["q"])
    ref = np.asarray(c["taps"])
    r = max(up, down)
    n = np.arange(-q, q + 1)
    window = special.i0(BETA * np.sqrt(1.0 - (n / q) ** 2)) / special.i0(BETA)
    assert_array_roundoff(
        np.kaiser(2 * q + 1, BETA),
        window,
        n_ops=16,
        dtype=np.float64,
        label=f"{request.node.name} np.kaiser vs scipy i0",
    )
    lib = kaiser_sinc_taps(up, down, HALF_WIDTH, BETA, PASS_EDGE, STOP_EDGE)
    assert lib.shape == ref.shape == (2 * HALF_WIDTH * r + 1,)
    assert_array_roundoff(lib, ref, n_ops=16, dtype=np.float64, label=f"{request.node.name} taps {up}/{down} Q={q}")
    rs = SincResample(
        up=up, down=down, half_width=HALF_WIDTH, beta=BETA, passband_edge=PASS_EDGE, stopband_edge=STOP_EDGE
    )
    assert_array_roundoff(
        rs.taps(jnp.float64), ref, n_ops=16, dtype=np.float64, label=f"{request.node.name} SincResample.taps"
    )
    atol = roundoff_atol(16, float(np.max(np.abs(ref))), np.float64)
    broken = {
        "cutoff +1e-6": kaiser_sinc_taps(up, down, HALF_WIDTH, BETA, PASS_EDGE + 1e-6, STOP_EDGE),
        "no window": kaiser_sinc_taps(up, down, HALF_WIDTH, 0.0, PASS_EDGE, STOP_EDGE),
        "beta 8.001": kaiser_sinc_taps(up, down, HALF_WIDTH, BETA + 1e-3, PASS_EDGE, STOP_EDGE),
    }
    for name, taps in broken.items():
        defect = float(np.max(np.abs(taps - ref)))
        print(f"non-vacuity {up}/{down} {name}: defect {defect:.3e} vs atol {atol:.3e} (ratio {defect / atol:.3e})")
        assert defect > atol, f"{name} would pass the tap comparison"


@pytest.mark.parametrize(("up", "down"), RATES, ids=RATE_IDS)
def test_resample_error_below_design_bound(up, down, request):
    """E9: interior error <= B_exact <= B_design, both from the test's taps; a window-free design violates it."""
    c = _case(up, down)
    q = int(c["q"])
    err, b_exact, b_design = float(c["err"]), float(c["b_exact"]), float(c["b_design"])
    delta_p, delta_s, sum_a = float(c["delta_p"]), float(c["delta_s"]), float(c["sum_a"])
    tag = (
        f"{request.node.name} err={err:.3e} B_exact={b_exact:.3e} B_design={b_design:.3e} "
        f"dp={delta_p:.3e} ds={delta_s:.3e}"
    )
    print(f"{tag} err/B_exact={err / b_exact:.3f} B_exact/B_design={b_exact / b_design:.3f} sumA={sum_a}")
    assert err > 0.0
    assert_roundoff(
        max(err - b_exact, 0.0), scale=sum_a, n_ops=2 * q + 16, dtype=np.float64, label=f"{tag} err-B_exact"
    )
    assert_roundoff(
        max(b_exact - b_design, 0.0), scale=sum_a, n_ops=2 * q + 16, dtype=np.float64, label=f"{tag} B_exact-B_design"
    )
    lib_dp, lib_ds = design_bounds(
        SincResample(
            up=up, down=down, half_width=HALF_WIDTH, beta=BETA, passband_edge=PASS_EDGE, stopband_edge=STOP_EDGE
        ),
        N_GRID,
    )
    assert_roundoff(lib_dp - delta_p, scale=1.0, n_ops=2 * q + 16, dtype=np.float64, label=f"{tag} library delta_p")
    assert_roundoff(lib_ds - delta_s, scale=1.0, n_ops=2 * q + 16, dtype=np.float64, label=f"{tag} library delta_s")
    # Non-vacuity: removing the window (beta = 0) gives a stopband far above the bound, so the same assertion fails.
    err_nowin = float(c["err_nowin"])
    atol = roundoff_atol(2 * q + 16, sum_a, np.float64)
    print(f"non-vacuity {up}/{down} no window: err {err_nowin:.3e} vs B_exact {b_exact:.3e}")
    assert err_nowin - b_exact > atol
    out = c["out"]
    assert isinstance(out, Motion)
    assert int(out.n_valid) == (N_VALID - 1) * up // down + 1
    assert not np.any(np.isnan(np.asarray(out.acc)))


@pytest.mark.parametrize(("up", "down"), RATES, ids=RATE_IDS)
def test_resample_images_in_stopband(up, down, request):
    """E9: tones lie in the passband (in band) or stopband (out of band) and every image folds into [omega_s, pi]."""
    c = _case(up, down)
    omega_p, omega_s = float(c["omega_p"]), float(c["omega_s"])
    tones = c["tones"]
    assert isinstance(tones, list)
    n_images = 0
    for th, _, _, in_band in tones:
        assert 0.0 <= th < math.pi
        if in_band:
            assert th / up <= omega_p, f"in-band tone theta/L={th / up} above the passband edge {omega_p}"
        else:
            assert omega_s <= th / up <= math.pi / up
        for w in _fold(_image_omegas(th, up, in_band)):
            n_images += 1
            assert omega_s <= w <= math.pi, f"image {w} outside the stopband [{omega_s}, pi]"
    print(f"{request.node.name}: {len(tones)} tones, {n_images} images in [{omega_s:.4f}, pi]")
    assert n_images == sum(up - 1 if ib else up for _, _, _, ib in tones)
    assert (down > up) == any(not ib for _, _, _, ib in tones)


def _record_rot(dtype: type, seed: int = 0) -> Motion:
    rng = np.random.default_rng(seed)
    return Motion.create(
        jnp.asarray(rng.normal(size=(3, 256)), dtype=dtype),
        DT,
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:noise",
        components=("H1", "H2", "V"),
    )


def _inverse_defect(m: Motion, theta: float) -> Motion:
    th = jnp.asarray(theta, dtype=m.acc.dtype)
    return RotatePair(angle=-th)(RotatePair(angle=th)(m))


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_rotation_inverse_is_identity(dtype, request):
    """R(-theta) R(theta) a = a to round-off for theta_j = 2 pi j / 360 (j = 0 .. 359), n_ops = 8."""
    m = _record_rot(dtype)
    a = np.asarray(m.acc)
    run = eqx.filter_jit(_inverse_defect)
    worst = 0.0
    for j in range(360):
        back = np.asarray(run(m, 2.0 * math.pi * j / 360.0).acc)
        defect = float(np.max(np.abs(back - a)))
        worst = max(worst, defect)
        assert_roundoff(
            defect,
            scale=float(np.max(np.abs(a))),
            n_ops=8,
            dtype=m.acc.dtype,
            label=f"{request.node.name} R(-t)R(t)a j={j}",
        )
    tol = roundoff_atol(8, float(np.max(np.abs(a))), m.acc.dtype)
    print(f"{request.node.name}: worst defect {worst:.3e}, tolerance {tol:.3e}, ratio {worst / tol:.3f}")


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@given(rec=synthetic_records(), theta=st.floats(min_value=-2.0 * math.pi, max_value=2.0 * math.pi))
def test_rotation_inverse_is_identity_hypothesis(dtype, rec, theta):
    """R(-theta) R(theta) a = a (n_ops 8) and R(theta) a = rotate_pair(a, theta) (n_ops 4) on generated records."""
    m = eqx.tree_at(lambda r: r.acc, rec, rec.acc.astype(dtype))
    a = np.asarray(m.acc)
    back = _inverse_defect(m, theta)
    assert_array_roundoff(back.acc, a, n_ops=8, dtype=a.dtype, label=f"hypothesis {np.dtype(dtype).name} R(-t)R(t)a")
    th = jnp.asarray(theta, dtype=m.acc.dtype)
    fwd = RotatePair(angle=th)(m)
    assert_array_roundoff(
        fwd.acc,
        rotate_pair(m.acc, float(theta)),
        n_ops=4,
        dtype=a.dtype,
        label=f"hypothesis {np.dtype(dtype).name} vs rotate_pair",
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_rotation_matches_catalog_convention(dtype, request):
    """The library equals ``testing.invariants.rotate_pair`` (E5) at 360 angles; a flipped sign would not."""
    m = _record_rot(dtype, seed=1)
    a = np.asarray(m.acc)
    scale = float(np.max(np.abs(a)))
    jit_rot = jax.jit(rotate_components)
    for j in range(360):
        theta = 2.0 * math.pi * j / 360.0
        lib = jit_rot(m.acc, jnp.asarray(theta, dtype=m.acc.dtype))
        assert_array_roundoff(
            lib, rotate_pair(m.acc, theta), n_ops=4, dtype=a.dtype, label=f"{request.node.name} vs rotate_pair j={j}"
        )
    # Non-vacuity (float64 only: the 1e-6 offset is below the float32 tolerance): wrong sign, wrong angle.
    if dtype is np.float64:
        atol4 = roundoff_atol(4, scale, np.float64)
        theta = 0.3
        flipped = np.asarray(rotate_components(m.acc, -theta))
        assert float(np.max(np.abs(flipped - np.asarray(rotate_pair(m.acc, theta))))) > atol4
        off = RotatePair(angle=jnp.asarray(-(theta + 1e-6)))(RotatePair(angle=jnp.asarray(theta))(m))
        assert float(np.max(np.abs(np.asarray(off.acc) - a))) > roundoff_atol(8, scale, np.float64)
