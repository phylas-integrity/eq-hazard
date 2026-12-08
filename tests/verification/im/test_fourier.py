"""Verification of the Fourier amplitude spectrum and the Konno-Ohmachi smoother (criterion P02-C08; E16 to E18).

Laws: E16 (rectangle-rule transform, one-sided amplitude ``|X_k|``), E18 (analytic Dirichlet-kernel spectrum of a
boxcar, closed form of a geometric series), E17 (Konno-Ohmachi window, unconfirmed form). Every expected value is
derived here from the stated equation in NumPy, by code that does not call ``eqhazard.im.fourier`` or ``numpy.fft``.
Round-off bounds follow the radix-2 Cooley-Tukey bound (Higham 2002, Thm 24.2), so only power-of-two ``N`` is claimed.
Reference key: ``konno_ohmachi1998`` is UNVERIFIED; its test (``test_ko_registry_definition``) is reference_blocked and
is not committed here (contract P02-C08; DECISIONS-02 item 2).

Non-vacuity: each check is paired with a deliberately wrong input or implementation that must exceed the same
tolerance (computed with ``roundoff_atol`` so the failing values are not logged as failures).
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.im.fourier import fourier_amplitude, konno_ohmachi_smooth, konno_ohmachi_weights
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.verification

DT = 0.01  # test design value [s]
AMP = 2.5  # test design value [m/s^2]
START = 17  # first boxcar sample
LENGTH = 100  # boxcar length [samples]
CAPACITY = 300  # record capacity [samples]


def _n_ops_fft(n_fft: int) -> int:
    return 8 * int(math.log2(n_fft)) + 16


def _boxcar(length: int = LENGTH) -> np.ndarray:
    a = np.zeros(CAPACITY)
    a[START : START + length] = AMP
    return a


def _dirichlet(n_fft: int, length: int = LENGTH) -> np.ndarray:
    """E18: ``|X_k| = |A| dt |sin(pi k L / N) / sin(pi k / N)|`` for k != 0 and ``A L dt`` at k = 0."""
    k = np.arange(1, n_fft // 2 + 1)
    out = np.empty(n_fft // 2 + 1)
    out[0] = AMP * length * DT
    out[1:] = AMP * DT * np.abs(np.sin(np.pi * k * length / n_fft) / np.sin(np.pi * k / n_fft))
    return out


def _amplitude(acc: np.ndarray, n_fft: int) -> tuple[np.ndarray, np.ndarray]:
    f, fas = fourier_amplitude(jnp.asarray(acc)[None, :], jnp.asarray(acc.shape[-1]), DT, n_fft)
    return np.asarray(f), np.asarray(fas)[0]


@pytest.mark.parametrize("n_fft", [512, 1024, 2048])
def test_fas_boxcar_matches_dirichlet(n_fft):
    """E18 vs ``fourier_amplitude`` at round-off; the frequency axis is ``k / (N dt)`` for ``k = 0 .. N/2``."""
    f, fas = _amplitude(_boxcar(), n_fft)
    exact = _dirichlet(n_fft)
    assert f.shape == fas.shape == (n_fft // 2 + 1,)
    assert_roundoff(
        float(np.max(np.abs(f - np.arange(n_fft // 2 + 1) / (n_fft * DT)))),
        scale=0.5 / DT,  # Nyquist frequency of the grid, from E16
        n_ops=4,
        dtype=np.float64,
        label=f"E16 frequency axis N={n_fft}",
    )
    assert_roundoff(
        float(np.max(np.abs(fas - exact))),
        scale=float(np.linalg.norm(exact)),
        n_ops=_n_ops_fft(n_fft),
        dtype=np.float64,
        label=f"E18 boxcar N={n_fft}",
    )


def test_fas_boxcar_wrong_length_fails():
    """Non-vacuity: a boxcar one sample too long exceeds the E18 tolerance of the intended length."""
    n_fft = 1024
    exact = _dirichlet(n_fft)
    _, fas = _amplitude(_boxcar(LENGTH + 1), n_fft)
    defect = float(np.max(np.abs(fas - exact)))
    assert defect > roundoff_atol(_n_ops_fft(n_fft), float(np.linalg.norm(exact)), np.float64)


@pytest.mark.parametrize("n_fft", [512, 1024])
def test_fas_harmonic_integer_cycles(n_fft):
    """A harmonic with ``m`` whole cycles in ``N`` samples has ``|X_m| = |A| N dt / 2`` and every other bin zero."""
    m = 37  # whole cycles in the window (test design value)
    n = np.arange(n_fft)
    acc = AMP * np.cos(2.0 * np.pi * m * n / n_fft + 0.3)
    f, fas = _amplitude(acc, n_fft)
    exact = np.zeros(n_fft // 2 + 1)
    exact[m] = AMP * n_fft * DT / 2.0
    assert_roundoff(
        float(np.max(np.abs(fas - exact))),
        scale=AMP * n_fft * DT / 2.0,
        n_ops=_n_ops_fft(n_fft),
        dtype=np.float64,
        label=f"harmonic whole cycles N={n_fft}",
    )
    assert int(np.argmax(fas)) == m
    assert_roundoff(
        float(f[m] - m / (n_fft * DT)), scale=m / (n_fft * DT), n_ops=4, dtype=np.float64, label="peak bin frequency"
    )


def test_fas_harmonic_fractional_cycles_fails():
    """Non-vacuity: a harmonic with 37.5 cycles leaks into other bins beyond the whole-cycle tolerance."""
    n_fft = 1024
    n = np.arange(n_fft)
    acc = AMP * np.cos(2.0 * np.pi * 37.5 * n / n_fft)
    _, fas = _amplitude(acc, n_fft)
    exact = np.zeros(n_fft // 2 + 1)
    exact[37] = AMP * n_fft * DT / 2.0
    defect = float(np.max(np.abs(fas - exact)))
    assert defect > roundoff_atol(_n_ops_fft(n_fft), AMP * n_fft * DT / 2.0, np.float64)


def _one_sided_energy(fas: np.ndarray, n_fft: int, *, weight: float = 2.0) -> float:
    """``df (|X_0|^2 + weight sum_{0<k<N/2} |X_k|^2 + [N even] |X_{N/2}|^2)`` with ``df = 1 / (N dt)``."""
    df = 1.0 / (n_fft * DT)
    p = fas**2
    if n_fft % 2 == 0:
        return float(df * (p[0] + weight * np.sum(p[1:-1]) + p[-1]))
    return float(df * (p[0] + weight * np.sum(p[1:])))


def test_fas_one_sided_parseval():
    """E16: ``sum a_n^2 dt`` equals the one-sided spectral energy of the library amplitude, N = 1024."""
    n_fft = 1024
    rng = np.random.default_rng(11)
    acc = rng.standard_normal(n_fft)
    _, fas = _amplitude(acc, n_fft)
    e_t = float(np.sum(acc**2) * DT)
    assert_roundoff(
        _one_sided_energy(fas, n_fft) - e_t, scale=e_t, n_ops=n_fft + 16, dtype=np.float64, label="one-sided Parseval"
    )
    # non-vacuity: forgetting the factor 2 of the two-sided fold exceeds the same tolerance
    assert abs(_one_sided_energy(fas, n_fft, weight=1.0) - e_t) > roundoff_atol(n_fft + 16, e_t, np.float64)


@pytest.mark.parametrize("n_fft", [1023, 1024])
def test_one_sided_weights(n_fft):
    """The one-sided weighted sum equals the two-sided sum of the same library transform (Hermitian symmetry).

    Summation round-off only (no FFT accuracy claim), so odd ``N`` is allowed.
    """
    rng = np.random.default_rng(12)
    acc = rng.standard_normal(600)
    _, fas = _amplitude(acc, n_fft)
    two_sided = float(np.sum(np.abs(np.fft.fft(acc, n=n_fft)) ** 2) * DT**2 / (n_fft * DT))  # NumPy two-sided E16
    one_sided = _one_sided_energy(fas, n_fft)
    assert_roundoff(
        one_sided - two_sided, scale=two_sided, n_ops=n_fft + 16, dtype=np.float64, label=f"one-sided weights N={n_fft}"
    )


BANDWIDTHS = (10.0, 30.0, 80.0)  # test design values (no published default is used)


@pytest.mark.parametrize("bandwidth", BANDWIDTHS)
def test_ko_window_center_and_first_zero(bandwidth):
    """E17: ``W(f_c; f_c) = 1`` and the first zeros sit at ``f_c 10^{+-pi / b}`` (``sin(+-pi) = 0``)."""
    f_c = jnp.asarray([0.7, 2.0, 11.0])
    zero_at = f_c * 10.0 ** (np.pi / bandwidth)
    below = f_c * 10.0 ** (-np.pi / bandwidth)
    freqs = jnp.concatenate([f_c, zero_at, below])
    w = np.asarray(konno_ohmachi_weights(freqs, f_c, bandwidth))
    diag = np.stack([w[i, i] for i in range(3)])
    assert_roundoff(
        float(np.max(np.abs(diag - 1.0))), scale=1.0, n_ops=8, dtype=np.float64, label=f"W(f_c)=1 b={bandwidth}"
    )
    zeros = np.stack([w[i, 3 + i] for i in range(3)] + [w[i, 6 + i] for i in range(3)])
    assert_roundoff(
        float(np.max(np.abs(zeros))), scale=1.0, n_ops=8, dtype=np.float64, label=f"W first zero b={bandwidth}"
    )
    # non-vacuity: a window with the zero at the wrong place (b / 2) is far from zero there
    wrong = (np.sin(0.5 * bandwidth * np.log10(10.0 ** (np.pi / bandwidth))) / (0.5 * np.pi)) ** 4
    assert wrong > roundoff_atol(8, 1.0, np.float64)


N_GRID = 1024  # spectrum length for the smoothing tests (power of two)


def _grid() -> np.ndarray:
    """One-sided frequency grid ``f_k = k / (N dt)``, ``k = 0 .. N/2`` (E16), rebuilt here."""
    return np.arange(N_GRID // 2 + 1) / (N_GRID * DT)


def _centers(freqs: np.ndarray) -> np.ndarray:
    """Centers on exact bins (W = 1 there) and off the grid."""
    return np.concatenate([freqs[[3, 40, 200]], np.asarray([0.55, 2.345, 17.77])])


@pytest.mark.parametrize("bandwidth", BANDWIDTHS)
def test_ko_constant_spectrum_preserved(bandwidth):
    """E17: a constant spectrum is returned unchanged (weights are normalised to unit sum)."""
    freqs = _grid()
    c = 3.75  # test design value [m/s]
    fas = np.full((2, 1, freqs.size), c)
    smoothed = np.asarray(
        konno_ohmachi_smooth(jnp.asarray(freqs), jnp.asarray(fas), jnp.asarray(_centers(freqs)), bandwidth)
    )
    assert smoothed.shape == (2, 1, 6)
    assert_array_roundoff(
        smoothed,
        np.full_like(smoothed, c),
        n_ops=2 * freqs.size + 16,
        dtype=np.float64,
        label=f"KO constant b={bandwidth}",
    )
    # non-vacuity: the un-normalised weighted sum is far from the constant
    unnormalised = (
        np.asarray(konno_ohmachi_weights(jnp.asarray(freqs), jnp.asarray(_centers(freqs)), bandwidth)) @ fas[0, 0]
    )
    assert float(np.max(np.abs(unnormalised - c))) > roundoff_atol(2 * freqs.size + 16, c, np.float64)


def _window_np(freqs: np.ndarray, f_c: float, bandwidth: float, *, exponent: int = 4) -> np.ndarray:
    """E17 as written, rebuilt in NumPy: ``(sin x / x)^4`` with ``x = b log10(f / f_c)``, 1 at x = 0, 0 at f = 0."""
    w = np.zeros(freqs.size)
    pos = freqs > 0.0
    x = bandwidth * np.log10(freqs[pos] / f_c)
    safe = np.where(x == 0.0, 1.0, x)
    w[pos] = np.where(x == 0.0, 1.0, np.sin(safe) / safe) ** exponent
    return w


def _smooth_np(freqs: np.ndarray, fas: np.ndarray, f_c: float, bandwidth: float, *, exponent: int = 4) -> np.ndarray:
    w = _window_np(freqs, f_c, bandwidth, exponent=exponent)
    return (fas * w).sum(axis=-1) / w.sum()


@pytest.mark.parametrize("bandwidth", BANDWIDTHS)
def test_ko_matches_defining_window(bandwidth):
    """E17 against the window rebuilt in NumPy.

    (a) A single-bin spectrum gives ``W(f_j; f_c) / sum_k W(f_k; f_c)``; (b) a random spectrum matches the explicit
    O(F C) weighted sum.
    """
    freqs = _grid()
    centers = _centers(freqs)
    n_ops = 4 * freqs.size + 32
    for j in (1, 40, 333):  # (a) single-bin spectra, one on a center bin and two elsewhere
        fas = np.zeros((1, freqs.size))
        fas[0, j] = 1.0
        lib = np.asarray(konno_ohmachi_smooth(jnp.asarray(freqs), jnp.asarray(fas), jnp.asarray(centers), bandwidth))[0]
        ref = np.asarray(
            [_window_np(freqs, fc, bandwidth)[j] / _window_np(freqs, fc, bandwidth).sum() for fc in centers]
        )
        assert_array_roundoff(lib, ref, n_ops=n_ops, dtype=np.float64, label=f"KO single bin j={j} b={bandwidth}")
    rng = np.random.default_rng(21)  # (b)
    fas = rng.random((2, 2, freqs.size))
    lib = np.asarray(konno_ohmachi_smooth(jnp.asarray(freqs), jnp.asarray(fas), jnp.asarray(centers), bandwidth))
    ref = np.stack([_smooth_np(freqs, fas, fc, bandwidth) for fc in centers], axis=-1)
    assert lib.shape == ref.shape == (2, 2, centers.size)
    assert_array_roundoff(lib, ref, n_ops=n_ops, dtype=np.float64, label=f"KO random spectrum b={bandwidth}")


def test_wrong_exponent_fails():
    """Non-vacuity: a test-local window with exponent 2 instead of 4 fails the single-bin comparison (a)."""
    freqs = _grid()
    centers = _centers(freqs)
    bandwidth = 30.0
    j = 40
    fas = np.zeros((1, freqs.size))
    fas[0, j] = 1.0
    lib = np.asarray(konno_ohmachi_smooth(jnp.asarray(freqs), jnp.asarray(fas), jnp.asarray(centers), bandwidth))[0]
    wrong = np.asarray(
        [
            _window_np(freqs, fc, bandwidth, exponent=2)[j] / _window_np(freqs, fc, bandwidth, exponent=2).sum()
            for fc in centers
        ]
    )
    defect = float(np.max(np.abs(lib - wrong)))
    assert defect > roundoff_atol(4 * freqs.size + 32, float(np.max(np.abs(wrong))), np.float64)


@pytest.mark.parametrize("bandwidth", BANDWIDTHS)
def test_ko_on_boxcar_spectrum(bandwidth):
    """E17 on the analytic E18 spectrum: library chain (FFT then smoother) vs the test's weighted sum of E18."""
    freqs = _grid()
    centers = _centers(freqs)
    _, fas = _amplitude(_boxcar(), N_GRID)
    lib = np.asarray(
        konno_ohmachi_smooth(jnp.asarray(freqs), jnp.asarray(fas)[None, :], jnp.asarray(centers), bandwidth)
    )[0]
    exact = _dirichlet(N_GRID)
    ref = np.asarray([_smooth_np(freqs, exact, fc, bandwidth) for fc in centers])
    assert_array_roundoff(
        lib,
        ref,
        n_ops=4 * freqs.size + 32 + _n_ops_fft(N_GRID),
        dtype=np.float64,
        label=f"KO on boxcar spectrum b={bandwidth}",
    )
