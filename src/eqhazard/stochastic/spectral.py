# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Fourier conventions, windowed-noise spectra and spectral synthesis for the stochastic method.

Governing equations (contract phase-08 E1 to E3 and E14 to E17; one place for every Fourier convention)
    E1 grid: ``t_n = n dt``, ``n = 0 .. N - 1``, ``N`` even and static (``capacity``); ``f_k = k df``,
    ``df = 1 / (N dt)``; the one-sided grid is ``k = 0 .. N / 2`` (``rfftfreq``).
    E2 transform: ``X_k = dt sum_n a_n exp(-2 pi i k n / N)``; ``FAS(f_k) = |X_k|`` for ``0 <= k <= N / 2``, the
    modulus of the two-sided transform at non-negative frequency, NOT doubled. Inverse
    ``a_n = irfft(X_{0..N/2}, n=N) / dt``.
    E3 Parseval: ``dt sum_n a_n^2 = df sum_{k=0}^{N-1} |X_k|^2 = df sum_{k=0}^{N/2} c_k |X_k|^2`` with
    ``c_0 = c_{N/2} = 1`` and ``c_k = 2`` otherwise.
    E14 noise: ``xi_n ~ N(0, 1)`` iid from the record key (E18); ``nu_n = w_n xi_n``;
    ``V_k = sum_n nu_n exp(-2 pi i k n / N)``.
    E15 normalization: ``S = sum_n nu_n^2`` ("realization", equal by Parseval to
    ``(1 / N) sum_{k=0}^{N-1} |V_k|^2``, the mean over the FULL two-sided set of bins) or ``S = sum_n w_n^2``
    ("expected"); ``N~_k = V_k / sqrt(S)``. The mean over a one-sided set of bins is never used (not exactly unbiased).
    E16 synthesis: ``X_k = A(f_k) N~_k``, ``a_n = irfft(X, n=N)[n] / dt``; no taper or truncation afterwards.
    E17 unbiasedness: ``E|N~_k|^2 = 1`` exactly for every bin and both normalizations (the map ``xi_n -> -xi_n``
    preserves the law and ``S`` and flips the sign of every cross term ``nu_n nu_m``, ``n != m``).
Source reading (mandatory step 0, lesson 6; Boore, D. M. 2003, Pure Appl. Geophys. 160, p. 652, section
"Simulations of Time Series", read from the PDF text layer ``contracts/verify08/pdf/boore2003.txt`` next to the PDF;
the passage is plain prose with no rendering ambiguity)
    "White noise (Gaussian or uniform) is generated for a duration given by the duration of the motion (Fig. 14a);
    this noise is then windowed (Fig. 14b); the windowed noise is transformed into the frequency domain (Fig. 14c);
    the spectrum is normalized by the square-root of the mean square amplitude spectrum (Fig. 14d); the normalized
    spectrum is multiplied by the ground motion spectrum Y (Fig. 14e); the resulting spectrum is transformed back to
    the time domain (Fig. 14f)."
    Eq. (1): ``Y(M0, R, f) = E(M0, f) P(R, f) G(f) I(f)``. p. 654: a window with unit integral of ``w^2`` is for the
    case "the spectrum of the windowed noise is not normalized so that it has a mean square amplitude of unity" (the
    "expected" normalization here divides by ``sum w^2`` for the same reason).
    Agreement with the contract: E14 (white Gaussian noise, windowed, transformed), E15 (division by the square root
    of the mean square amplitude spectrum) and E16 (multiplication by the target, inverse transform) are the paper's
    steps. NOT in the paper, so contract design decisions with no source to quote: the Fourier normalization E2 and
    E3 (a convention, defined by ``CATALOG["parseval"]`` and Phase 02), the mean over all ``N`` bins in E15 (the paper
    says only "mean square amplitude spectrum"; the full-bin mean is the one for which E17 is exact), and E17 to E19
    (derivations and engineering rules, re-derived in the tests).
Design accuracy
    Round-off only: FFT based, ``gamma_n`` with ``n = O(N)`` (``assert_roundoff``). No discretization error.
AD modes and non-smooth points
    ``jvp`` and ``vjp`` for every function here (FFTs and products). ``normalized_noise_spectrum`` is differentiable
    in the window values; non-smooth at ``S = 0`` (every window value zero), which is excluded by ``eqx.error_if``.
Invariants
    ``|fourier_transform| == |fourier_transform_two_sided[:N/2+1]|``; E3 both ways; ``E|N~_k|^2 = 1`` (E17).
Provenance behaviour
    Arrays only; the ``Motion`` (provenance ``SYNTHETIC_STOCHASTIC``) is built by the generators that call this module.
Validity range
    ``capacity`` even and at least 2; ``dt > 0``.
Known limitations
    One record per call of ``normalized_noise_spectrum``; batching is ``jax.vmap`` over keys.
"""

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array, Complex, Float

from eqhazard.core.interfaces import PRNGKey, ScalarF

Normalization = Literal["realization", "expected"]

__all__ = [
    "Normalization",
    "energy_from_spectrum",
    "fourier_transform",
    "fourier_transform_two_sided",
    "normalized_noise_spectrum",
    "one_sided_weights",
    "rfft_grid",
    "synthesize_from_target",
]


def _check_capacity(capacity: int) -> None:
    if capacity < 2 or capacity % 2 != 0:
        raise ValueError(f"capacity must be even and at least 2 (E1), got {capacity}")


def rfft_grid(capacity: int, dt: ScalarF) -> Float[Array, " freq"]:
    """Return the one-sided frequency grid ``f_k = k / (N dt)``, ``k = 0 .. N / 2`` (E1).

    Parameters
    ----------
    capacity : int
        Number of time samples ``N`` (static, even).
    dt : float or scalar Array
        Sample interval [s]; its dtype is the dtype of the result when it is an Array.

    Returns
    -------
    Array of shape ``(N / 2 + 1,)``
        Frequencies [Hz].

    Raises
    ------
    ValueError
        If ``capacity`` is odd or smaller than 2.
    """
    _check_capacity(capacity)
    dt_a = jnp.asarray(dt)
    return jnp.arange(capacity // 2 + 1, dtype=dt_a.dtype) / (capacity * dt_a)


def fourier_transform(acc: Float[Array, "*batch time"], dt: ScalarF) -> Complex[Array, "*batch freq"]:
    """Return the one-sided transform ``X_k = dt sum_n a_n exp(-2 pi i k n / N)``, ``k = 0 .. N / 2`` (E2).

    Parameters
    ----------
    acc : Array of shape ``(*batch, time)``
        Acceleration [m/s^2]; the last axis is time with ``N`` (even) samples.
    dt : float or scalar Array
        Sample interval [s].

    Returns
    -------
    Array of shape ``(*batch, N / 2 + 1)``
        Complex transform [m/s]; the Fourier amplitude spectrum is its modulus (not doubled).

    Raises
    ------
    ValueError
        If the number of samples is odd or smaller than 2.
    """
    _check_capacity(acc.shape[-1])
    return jnp.fft.rfft(acc, axis=-1) * jnp.asarray(dt, dtype=acc.dtype)


def fourier_transform_two_sided(acc: Float[Array, "*batch time"], dt: ScalarF) -> Complex[Array, "*batch time"]:
    """Return the full transform ``X_k = dt sum_n a_n exp(-2 pi i k n / N)``, ``k = 0 .. N - 1`` (E2, E3).

    This is the adapter for ``CATALOG["parseval"]`` (``ParsevalCase.fft``), whose checker sums ``|X_k|^2 df`` over every
    returned bin without weights; only the two-sided transform satisfies that sum (the unweighted one-sided sum is
    about half the time-domain energy).

    Parameters
    ----------
    acc : Array of shape ``(*batch, time)``
        Acceleration [m/s^2].
    dt : float or scalar Array
        Sample interval [s].

    Returns
    -------
    Array of shape ``(*batch, N)``
        Complex transform [m/s].
    """
    _check_capacity(acc.shape[-1])
    return jnp.fft.fft(acc, axis=-1) * jnp.asarray(dt, dtype=acc.dtype)


def one_sided_weights(capacity: int, dtype: DTypeLike) -> Float[Array, " freq"]:
    """Return the Parseval weights ``c_k`` of the one-sided grid (E3): 1 at DC and Nyquist, 2 elsewhere.

    Parameters
    ----------
    capacity : int
        Number of time samples ``N`` (static, even).
    dtype : dtype-like
        Floating dtype of the result.

    Returns
    -------
    Array of shape ``(N / 2 + 1,)``
        Weights with ``sum_k c_k = N``.

    Raises
    ------
    ValueError
        If ``capacity`` is odd or smaller than 2.
    """
    _check_capacity(capacity)
    c = jnp.full(capacity // 2 + 1, 2.0, dtype=dtype)
    return c.at[0].set(1.0).at[capacity // 2].set(1.0)


def energy_from_spectrum(x: Complex[Array, "*batch freq"], capacity: int, dt: ScalarF) -> Float[Array, "*batch"]:
    """Return ``df sum_{k=0}^{N/2} c_k |X_k|^2``, the time-domain energy ``dt sum a_n^2`` of the record (E3).

    Parameters
    ----------
    x : Array of shape ``(*batch, N / 2 + 1)``
        One-sided transform from ``fourier_transform`` or ``synthesize_from_target`` [m/s].
    capacity : int
        Number of time samples ``N`` of the record (static, even).
    dt : float or scalar Array
        Sample interval [s].

    Returns
    -------
    Array of shape ``(*batch,)``
        Energy [m^2/s^3].

    Raises
    ------
    ValueError
        If ``capacity`` is invalid or ``x`` does not have ``N / 2 + 1`` bins.
    """
    _check_capacity(capacity)
    if x.shape[-1] != capacity // 2 + 1:
        raise ValueError(f"expected {capacity // 2 + 1} one-sided bins for capacity {capacity}, got {x.shape[-1]}")
    dtype = jnp.real(x).dtype
    df = 1.0 / (capacity * jnp.asarray(dt, dtype=dtype))
    c = one_sided_weights(capacity, dtype)
    return df * jnp.sum(c * jnp.abs(x) ** 2, axis=-1)


def normalized_noise_spectrum(
    key: PRNGKey, window: Float[Array, " time"], normalization: Normalization
) -> Complex[Array, " freq"]:
    """Return the normalized spectrum ``N~_k = V_k / sqrt(S)`` of windowed white Gaussian noise (E14, E15).

    ``xi_n ~ N(0, 1)`` iid is drawn from ``key`` in the dtype of ``window``; ``nu_n = w_n xi_n``;
    ``V_k = rfft(nu)``. With ``normalization="realization"`` ``S = sum nu_n^2`` (by Parseval the mean over all ``N``
    two-sided bins of ``|V_k|^2``); with ``"expected"`` ``S = sum w_n^2`` (deterministic). Both give
    ``E|N~_k|^2 = 1`` at every bin (E17).

    Parameters
    ----------
    key : PRNGKey
        Typed key of this record and component (derive it with ``_config.record_key``, E18).
    window : Array of shape ``(N,)``
        Shaping window ``w_n`` (E13); at least one value non-zero.
    normalization : {"realization", "expected"}
        Normalization of E15.

    Returns
    -------
    Array of shape ``(N / 2 + 1,)``
        Unitless complex spectrum.

    Raises
    ------
    ValueError
        If ``normalization`` is unknown or ``N`` is not even.
    Exception
        ``eqx.error_if`` raises (a runtime error) if ``S`` is not positive (every window value zero).
    """
    _check_capacity(window.shape[-1])
    if normalization not in ("realization", "expected"):
        raise ValueError(f"normalization must be 'realization' or 'expected', got {normalization!r}")
    xi = jax.random.normal(key, window.shape, dtype=window.dtype)
    nu = window * xi
    s = jnp.sum(nu**2) if normalization == "realization" else jnp.sum(window**2)
    s = eqx.error_if(s, s <= 0.0, "normalized_noise_spectrum needs S > 0: the window is identically zero")
    return jnp.fft.rfft(nu) / jnp.sqrt(s)


def synthesize_from_target(
    target: Float[Array, " freq"], noise: Complex[Array, "*batch freq"], capacity: int, dt: ScalarF
) -> Float[Array, "*batch time"]:
    """Return ``a_n = irfft(A_k N~_k, n=N)[n] / dt``, the time series with Fourier amplitude ``A N~`` (E16).

    The record is neither tapered nor truncated, so ``dt DFT(a)_k = A_k N~_k`` to round-off and E3 holds exactly. The
    imaginary parts of the DC and Nyquist products are discarded by the real inverse transform, so the identity
    requires real DC and Nyquist noise bins, as ``normalized_noise_spectrum`` returns.

    Parameters
    ----------
    target : Array of shape ``(N / 2 + 1,)``
        Target Fourier amplitude ``A(f_k)`` [m/s] (E11); broadcast against the batch of ``noise``.
    noise : Array of shape ``(*batch, N / 2 + 1)``
        Normalized noise spectra ``N~_k`` (E15).
    capacity : int
        Number of time samples ``N`` (static, even).
    dt : float or scalar Array
        Sample interval [s].

    Returns
    -------
    Array of shape ``(*batch, N)``
        Acceleration [m/s^2]; ``n_valid = N``.

    Raises
    ------
    ValueError
        If ``capacity`` is invalid or the frequency axes do not have ``N / 2 + 1`` bins.
    """
    _check_capacity(capacity)
    n_freq = capacity // 2 + 1
    if target.shape[-1] != n_freq or noise.shape[-1] != n_freq:
        raise ValueError(
            f"target and noise need {n_freq} bins for capacity {capacity}, got {target.shape[-1]}, {noise.shape[-1]}"
        )
    dtype = jnp.real(noise).dtype
    return jnp.fft.irfft(target.astype(dtype) * noise, n=capacity, axis=-1) / jnp.asarray(dt, dtype=dtype)
