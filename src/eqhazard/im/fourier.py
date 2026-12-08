# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Fourier amplitude spectrum and Konno-Ohmachi smoothing (contract phase-02, section 2.7).

Governing equations
    E16 (rectangle-rule Fourier transform, ``N = n_fft``, record zero padded to ``N``):
    ``X_k = dt sum_{n=0}^{N-1} a_n exp(-2 pi i k n / N)`` [m/s], ``f_k = k / (N dt)``, ``k = 0 .. floor(N / 2)``,
    ``FAS_k = |X_k|``. One-sided Parseval: ``sum_n a_n^2 dt = df (|X_0|^2 + 2 sum_{0<k<N/2} |X_k|^2 + |X_{N/2}|^2)``
    for even ``N``, ``df = 1 / (N dt)``.
    E17 (Konno-Ohmachi window; THE FORM IS UNCONFIRMED, see below): for ``f > 0``, ``f_c > 0``, ``b > 0``,
    ``W(f; f_c) = [sin(b log10(f / f_c)) / (b log10(f / f_c))]^4``, ``W(f_c; f_c) = 1``, ``W(0; f_c) = 0``.
    The smoothed spectrum is ``S(f_c) = sum_{k>=1} W(f_k; f_c) FAS_k / sum_{k>=1} W(f_k; f_c)`` (full window, no
    truncation, cost ``n_center x n_freq``).
Design accuracy
    E16 inherits the FFT backend accuracy (``O(log2 N)`` u for radix-2 sizes, Higham 2002, Thm 24.2); accuracy is
    claimed only for powers of two. E17 weights and ``S`` are sums of ``n_freq`` terms (round-off ``gamma_{n_freq}``).
AD modes and non-smooth points
    ``SmoothedFAS``: ``jvp`` and ``vjp``. Non-smooth where some ``|X_k| = 0`` (modulus of a complex number). The
    window is smooth in ``f_c`` and ``b`` (``jnp.sinc`` carries the removable singularity at ``f = f_c``).
Invariants
    ``amplitude_linearity`` (degree 1), ``time_shift_invariance`` (a zero-padded shift changes only phases) and
    ``parseval`` (the checker is run with ``fourier_transform`` at ``n_fft = capacity``). A constant spectrum is
    returned unchanged by the smoother; the smoother is linear in the spectrum.
Provenance behaviour
    Functions return arrays and ``SmoothedFAS`` returns an ``IMVector``; no provenance is constructed here (IMs
    carry none). The input record's tag is not altered.
Validity range
    ``n_fft >= capacity`` (``ValueError``); bandwidth ``b > 0``; centers ``f_c = 1 / T`` with ``0 < f_c <= f_Nyq``
    (``eqx.error_if``); records in m/s^2.
Known limitations
    UNCONFIRMED FORM OF E17: no auditor quote of Konno and Ohmachi (1998) exists yet. The window above is implemented
    as written in the contract, which rests on secondary sources only (geopsy and pykooh pages). Reference key
    ``konno_ohmachi1998`` is UNVERIFIED; any later disagreement between the quote and E17 must be reported before
    merge. No default bandwidth exists (a published recommended value would be a reference value).

References: Konno and Ohmachi, Bull. Seismol. Soc. Am. 88(1), 1998 (window, unconfirmed form); Higham, Accuracy and
Stability of Numerical Algorithms, 2nd ed., 2002 (FFT error bound).
"""

from typing import Any, ClassVar, cast

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float, Int

from eqhazard.core.interfaces import (
    AbstractIntensityMeasure,
    IMVector,
    ModelEntry,
    ModelMetadata,
    Motion,
    ScalarF,
)
from eqhazard.core.units import VELOCITY_UNITS
from eqhazard.im._common import assemble, check_im_motion, entry_names
from eqhazard.motion.motion import masked_acc

__all__ = [
    "ENTRIES",
    "SmoothedFAS",
    "fourier_amplitude",
    "fourier_transform",
    "konno_ohmachi_smooth",
    "konno_ohmachi_weights",
]

_KEY = "im.fourier.konno_ohmachi"


def fourier_transform(
    acc: Float[Array, "*batch component time"], dt: ScalarF, n_fft: int
) -> Complex[Array, "*batch component freq2"]:
    """Return the two-sided rectangle-rule Fourier transform of E16, zero padded to ``n_fft``.

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Acceleration [m/s^2]; samples that are padding must already be zero.
    dt : float or scalar Array
        Sample interval [s].
    n_fft : int
        Transform length ``N`` (static); at least ``time``. Accuracy is claimed for powers of two only.

    Returns
    -------
    Array of shape ``(*batch, component, n_fft)``
        ``X_k = dt sum_n a_n exp(-2 pi i k n / N)`` [m/s].

    Raises
    ------
    ValueError
        If ``n_fft`` is smaller than the record capacity.
    """
    if n_fft < acc.shape[-1]:
        raise ValueError(f"n_fft={n_fft} is smaller than the record capacity {acc.shape[-1]}")
    return jnp.fft.fft(acc, n=n_fft, axis=-1) * dt


def fourier_amplitude(
    acc: Float[Array, "*batch component time"], n_valid: Int[Array, "*batch"], dt: ScalarF, n_fft: int
) -> tuple[Float[Array, " freq"], Float[Array, "*batch component freq"]]:
    """Return the one-sided Fourier amplitude spectrum ``(f_k, |X_k|)`` of E16.

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Acceleration [m/s^2]; samples at index ``>= n_valid`` are replaced by zero (NaN padding cannot leak).
    n_valid : Array of shape ``(*batch,)``
        Number of valid leading samples per record.
    dt : float or scalar Array
        Sample interval [s].
    n_fft : int
        Transform length ``N`` (static); at least ``time``.

    Returns
    -------
    freqs : Array of shape ``(freq,)``
        ``f_k = k / (N dt)`` [Hz], ``k = 0 .. floor(N / 2)``.
    fas : Array of shape ``(*batch, component, freq)``
        ``|X_k|`` [m/s].

    Raises
    ------
    ValueError
        If ``n_fft`` is smaller than the record capacity.
    """
    k_time = jnp.arange(acc.shape[-1])
    valid = k_time < jnp.asarray(n_valid)[..., None, None]
    x = fourier_transform(jnp.where(valid, acc, 0.0), dt, n_fft)
    n_half = n_fft // 2 + 1
    freqs = jnp.arange(n_half, dtype=x.real.dtype) / (n_fft * dt)
    return freqs, jnp.abs(x[..., :n_half])


def konno_ohmachi_weights(
    freqs: Float[Array, " freq"], centers: Float[Array, " center"], bandwidth: ScalarF
) -> Float[Array, "center freq"]:
    """Return the Konno-Ohmachi window of E17 (form unconfirmed, see the module docstring).

    Parameters
    ----------
    freqs : Array of shape ``(freq,)``
        Frequencies ``f`` [Hz]; entries ``f <= 0`` get weight 0 (the ``k = 0`` bin of a spectrum).
    centers : Array of shape ``(center,)``
        Center frequencies ``f_c > 0`` [Hz].
    bandwidth : float or scalar Array
        Bandwidth ``b > 0`` (dimensionless).

    Returns
    -------
    Array of shape ``(center, freq)``
        ``W(f; f_c) = [sin(x) / x]^4`` with ``x = b log10(f / f_c)`` (``W = 1`` at ``f = f_c``), 0 where ``f <= 0``.
    """
    f = freqs[None, :]
    positive = f > 0.0
    safe_f = jnp.where(positive, f, 1.0)  # guard the log; the unused branch must stay finite for gradients
    x = bandwidth * jnp.log10(safe_f / centers[:, None])
    return jnp.where(positive, jnp.sinc(x / jnp.pi) ** 4, 0.0)


def konno_ohmachi_smooth(
    freqs: Float[Array, " freq"],
    fas: Float[Array, "*batch component freq"],
    centers: Float[Array, " center"],
    bandwidth: ScalarF,
) -> Float[Array, "*batch component center"]:
    """Return the Konno-Ohmachi smoothed spectrum ``S(f_c)`` of E17 at each center.

    Parameters
    ----------
    freqs : Array of shape ``(freq,)``
        Frequencies [Hz] of ``fas``; the ``f = 0`` bin has weight 0 and does not enter.
    fas : Array of shape ``(*batch, component, freq)``
        Fourier amplitudes [m/s].
    centers : Array of shape ``(center,)``
        Center frequencies ``f_c > 0`` [Hz].
    bandwidth : float or scalar Array
        Bandwidth ``b > 0``.

    Returns
    -------
    Array of shape ``(*batch, component, center)``
        ``S(f_c) = sum_k W(f_k; f_c) FAS_k / sum_k W(f_k; f_c)`` [m/s]; linear in ``fas``; a constant ``fas`` is
        returned unchanged.
    """
    w = konno_ohmachi_weights(freqs, centers, bandwidth)
    return jnp.einsum("...f,cf->...c", fas, w) / jnp.sum(w, axis=-1)


class SmoothedFAS(AbstractIntensityMeasure):
    """Final. Konno-Ohmachi smoothed Fourier amplitude spectrum at ``f_c = 1 / T`` (E16, E17).

    Parameters
    ----------
    n_fft : int
        Transform length ``N`` (static), at least the record capacity. Accuracy is claimed for powers of two.
    bandwidth : float
        Konno-Ohmachi bandwidth ``b > 0`` (static); no default exists.

    Notes
    -----
    E16 gives the transform and E17 the window (form unconfirmed, see the module docstring). Entries are named
    ``"FAS_KO:<component>"`` (one per requested period, component-major), in m/s, homogeneity degree 1. ``damping`` is
    ignored. ``periods`` must satisfy ``0 < T`` and ``1 / T <= f_Nyq`` (``eqx.error_if``).
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_KEY,
        name="Konno-Ohmachi smoothed Fourier amplitude spectrum",
        # why: no DOI is confirmed by the auditor yet; Konno and Ohmachi 1998 is cited by journal in NOTICE
        references=(),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=("|X_k| = 0 for some k (modulus of a complex number)",),
        invariants=frozenset({"amplitude_linearity", "time_shift_invariance", "parseval"}),
        family="im",
    )
    n_fft: int = eqx.field(static=True)
    bandwidth: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static design.

        Raises
        ------
        ValueError
            If ``n_fft < 2`` or ``bandwidth <= 0``.
        """
        if self.n_fft < 2:
            raise ValueError(f"n_fft must be at least 2, got {self.n_fft}")
        if not self.bandwidth > 0.0:
            raise ValueError(f"bandwidth must be positive, got {self.bandwidth}")

    def __call__(self, motion: Motion, *, periods: Float[Array, " period"], damping: ScalarF) -> IMVector:
        """Evaluate ``S(1 / T)`` for each component and period.

        Parameters
        ----------
        motion : Motion
            Record in m/s^2.
        periods : Array of shape ``(period,)``
            Periods ``T`` [s]; the smoothing center is ``f_c = 1 / T`` [Hz].
        damping : float or scalar Array
            Ignored (a Fourier measure has no oscillator).

        Returns
        -------
        IMVector
            Values of shape ``(*batch, component * period)`` in m/s.

        Raises
        ------
        ValueError
            If the record is not in m/s^2, has fewer than 2 valid samples, or capacity exceeds ``n_fft``.
        EquinoxRuntimeError
            If a period is not positive or its center exceeds the Nyquist frequency.
        """
        del damping
        check_im_motion(motion)
        if motion.acc.shape[-1] > self.n_fft:
            raise ValueError(f"n_fft={self.n_fft} is smaller than the record capacity {motion.acc.shape[-1]}")
        freqs, fas = fourier_amplitude(masked_acc(motion), motion.n_valid, motion.dt, self.n_fft)
        periods = jnp.asarray(periods)
        bad = jnp.any(~((periods > 0.0) & (periods * freqs[-1] >= 1.0)))
        periods = cast(Array, eqx.error_if(periods, bad, "periods must be positive with 1 / T <= Nyquist frequency"))
        smoothed = konno_ohmachi_smooth(freqs, fas, 1.0 / jnp.where(bad, 1.0, periods), self.bandwidth)
        n_comp = len(motion.components)
        values = smoothed.reshape(*smoothed.shape[:-2], n_comp * periods.shape[0])
        names = entry_names(("FAS_KO",), motion.components, periods.shape[0])
        n = len(names)
        return assemble(values, jnp.tile(periods, n_comp), names, (VELOCITY_UNITS[0],) * n, (1,) * n)


def _smoke_case() -> dict[str, Any]:
    from eqhazard.im._common import smoke_pair  # lazy: library modules never import testing at top level
    from eqhazard.testing.invariants import IMCase, ParsevalCase, TimeShiftCase

    motion, periods, damping = smoke_pair()
    im = IMCase(motion, periods, damping)
    return {
        "amplitude_linearity": im,
        "time_shift_invariance": TimeShiftCase(im, n_pad=17),
        "parseval": ParsevalCase(motion, fft=lambda acc, dt: fourier_transform(acc, dt, acc.shape[-1])),
    }


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(SmoothedFAS.metadata, factory=lambda: SmoothedFAS(n_fft=1024, bandwidth=30.0), smoke_case=_smoke_case),
)
