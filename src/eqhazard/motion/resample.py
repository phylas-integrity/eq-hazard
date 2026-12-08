# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Rational resampling by a Kaiser-windowed sinc FIR (contract phase-01, section 2.4, equations E6 to E9).

Governing equations
    E6 (Crochiere and Rabiner 1981): up-sample by ``L`` (zero insertion), filter with the centred symmetric FIR
    ``h[n]``, ``n = -Q .. Q``, keep every ``M``-th sample: ``y[m] = sum_k x[k] h[m M - k L]``; ``dt' = dt M / L``.
    Output capacity ``floor((capacity - 1) L / M) + 1`` and ``n_valid' = floor((n_valid - 1) L / M) + 1`` (0 for 0).

    E7 (Kaiser and Schafer 1980): ``r = max(L, M)``, ``Q = half_width r``, ``nu = (passband_edge + stopband_edge) / 2``,
    ``omega_c = pi nu / r``,
    ``h[n] = L (omega_c / pi) sinc(omega_c n / pi) I_0(beta sqrt(1 - (n / Q)^2)) / I_0(beta)``.
    The edges are in units of the smaller of the input and output Nyquist frequencies. Taps are computed in NumPy
    float64 at trace time and cast to ``acc.dtype``.

    E8: ``G(omega) = (1 / L) sum_n h[n] cos(omega n)``; passband ``[0, pi passband_edge / r]``, stopband
    ``[pi stopband_edge / r, pi]``; ``delta_p = max |G - 1|`` on the passband, ``delta_s = max |G|`` on the stopband
    (``design_bounds``, float64, uniform grid united with caller-supplied frequencies).

    E9 (steady state, interior samples): a tone ``A cos(theta k + phi)``, ``0 <= theta < pi``, has images at
    ``(theta + 2 pi r) / L``; in band the error is at most ``A |G(theta / L) - 1| + A sum_{r=1}^{L-1} |G(image_r)|``,
    out of band the output is at most ``A sum_{r=0}^{L-1} |G(image_r)|``. With every image in the stopband the
    design bound is ``A (delta_p + (L - 1) delta_s)`` in band and ``A L delta_s`` out of band.
Design accuracy
    The tap values equal the independent rebuild of E7 to round-off (``n_ops = 16``); the resampling error of
    in-band tones stays below the E9 sum computed from those taps (verification test P01-C06). With
    ``half_width=32, beta=8, passband_edge=0.8, stopband_edge=1.0`` the verifier measured ``delta_p`` 7.4e-5 and
    ``delta_s`` 7.9e-5.
AD modes and non-smooth points
    Linear in ``acc``: ``jvp`` and ``vjp``. No non-smooth points (static gather, no data-dependent control flow).
Invariants
    ``provenance_propagation``.
Provenance behaviour
    ``combine(motion.provenance)``; ``source`` gains ``"|motion.resample.kaiser_sinc"``; ``config_hash`` unchanged.
Validity range
    ``L, M >= 1`` coprime, ``half_width >= 1``, ``beta >= 0``, ``0 < passband_edge < stopband_edge <= 1``. Static
    rational ratios only (``rational_ratio`` derives ``(L, M)`` from two sample intervals, exactly).
Known limitations
    The first and last ``Q / L`` input samples of the valid region see the zero padding (edge transient). Samples at
    index ``>= n_valid`` are read through ``jnp.where`` and written as zeros. The FIR is symmetric (zero phase, no
    group delay); a transition band wider than ``stopband_edge - passband_edge`` is not supported.

References
----------
Crochiere, R. E. and Rabiner, L. R. (1981), Proc. IEEE 69(3); Kaiser, J. F. and Schafer, R. W. (1980),
IEEE Trans. Acoust. Speech Signal Process. 28(1). DOIs are confirmed by the provenance auditor and recorded in NOTICE;
until then ``ModelMetadata.references`` stays empty.
"""

import functools
import math
from fractions import Fraction
from typing import Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from eqhazard.core.interfaces import AbstractMotionTransform, ModelEntry, ModelMetadata, Motion
from eqhazard.motion.motion import check_motion, masked_acc, step_source
from eqhazard.motion.provenance import combine

__all__ = ["ENTRIES", "SincResample", "design_bounds", "fir_response", "kaiser_sinc_taps", "rational_ratio"]

_KEY = "motion.resample.kaiser_sinc"
_CHUNK = 4096


def _check_design(up: int, down: int, half_width: int, beta: float, passband_edge: float, stopband_edge: float) -> None:
    """Raise ValueError for an invalid design (shared by ``kaiser_sinc_taps`` and ``SincResample``)."""
    if not up >= 1:
        raise ValueError(f"up must be an integer >= 1, got {up!r}")
    if not down >= 1:
        raise ValueError(f"down must be an integer >= 1, got {down!r}")
    if math.gcd(up, down) != 1:
        raise ValueError(f"up and down must be coprime, got {up} and {down}")
    if not half_width >= 1:
        raise ValueError(f"half_width must be an integer >= 1, got {half_width!r}")
    if not beta >= 0.0:
        raise ValueError(f"beta must be >= 0, got {beta}")
    if not 0.0 < passband_edge < stopband_edge <= 1.0:
        raise ValueError(f"need 0 < passband_edge < stopband_edge <= 1, got {passband_edge} and {stopband_edge}")


def kaiser_sinc_taps(
    up: int, down: int, half_width: int, beta: float, passband_edge: float, stopband_edge: float
) -> np.ndarray:
    """Return the Kaiser-windowed sinc taps of E7 in float64.

    Parameters
    ----------
    up, down : int
        Coprime up-sampling factor ``L`` and decimation factor ``M``.
    half_width : int
        Half width in units of ``r = max(L, M)`` up-sampled samples; ``Q = half_width r``.
    beta : float
        Kaiser window shape parameter, ``>= 0``.
    passband_edge, stopband_edge : float
        Band edges in units of the smaller of the input and output Nyquist frequencies,
        ``0 < passband < stopband <= 1``.

    Returns
    -------
    numpy.ndarray of shape ``(2 Q + 1,)``
        ``h[n]`` for ``n = -Q .. Q`` (dimensionless; DC gain ``L``), symmetric.

    Raises
    ------
    ValueError
        If the design is invalid.
    """
    _check_design(up, down, half_width, beta, passband_edge, stopband_edge)
    r = max(up, down)
    q = half_width * r
    n = np.arange(-q, q + 1, dtype=np.float64)
    nu = 0.5 * (passband_edge + stopband_edge)
    omega_c = math.pi * nu / r
    arg = np.sqrt(np.maximum(1.0 - (n / q) ** 2, 0.0))
    window = np.i0(beta * arg) / np.i0(beta)
    return up * (omega_c / math.pi) * np.sinc(omega_c * n / math.pi) * window


def fir_response(taps: Float[Array, " tap"], up: int, omega: Float[Array, " freq"]) -> Float[Array, " freq"]:
    """Return ``G(omega) = (1 / L) sum_n h[n] cos(omega n)`` of E8.

    Parameters
    ----------
    taps : Array of shape ``(2 Q + 1,)``
        Symmetric taps ``h[n]``, ``n = -Q .. Q`` (dimensionless).
    up : int
        Up-sampling factor ``L``.
    omega : Array of shape ``(freq,)``
        Frequencies [rad per up-sampled sample].

    Returns
    -------
    Array of shape ``(freq,)``
        Dimensionless gain, in the dtype of ``taps``.
    """
    q = (taps.shape[0] - 1) // 2
    n = jnp.arange(-q, q + 1, dtype=taps.dtype)
    return jnp.sum(taps[None, :] * jnp.cos(omega.astype(taps.dtype)[:, None] * n[None, :]), axis=-1) / up


def _gain_np(taps: np.ndarray, up: int, omega: np.ndarray) -> np.ndarray:
    """E8 in NumPy float64, chunked over ``omega``."""
    q = (taps.shape[0] - 1) // 2
    n = np.arange(-q, q + 1, dtype=np.float64)
    out = np.empty(omega.shape[0])
    for i in range(0, omega.shape[0], _CHUNK):
        w = omega[i : i + _CHUNK]
        out[i : i + _CHUNK] = np.sum(taps[None, :] * np.cos(w[:, None] * n[None, :]), axis=-1) / up
    return out


def design_bounds(
    resampler: "SincResample", n_grid: int, extra_omega: Float[Array, " freq"] | None = None
) -> tuple[float, float]:
    """Return ``(delta_p, delta_s)`` of E8 in float64.

    Parameters
    ----------
    resampler : SincResample
        Design to evaluate.
    n_grid : int
        Uniform grid points per band (both band edges included).
    extra_omega : Array of shape ``(freq,)``, optional
        Extra frequencies [rad per up-sampled sample] united with the grid. Each is folded into ``[0, pi]``
        (``G`` is even and ``2 pi`` periodic) and assigned to the passband or the stopband when it lies in one.

    Returns
    -------
    tuple of float
        ``delta_p = max |G - 1|`` on the passband and ``delta_s = max |G|`` on the stopband (dimensionless).
    """
    up, down = resampler.up, resampler.down
    taps = kaiser_sinc_taps(
        up, down, resampler.half_width, resampler.beta, resampler.passband_edge, resampler.stopband_edge
    )
    r = max(up, down)
    omega_p, omega_s = math.pi * resampler.passband_edge / r, math.pi * resampler.stopband_edge / r
    pass_w = np.linspace(0.0, omega_p, n_grid)
    stop_w = np.linspace(omega_s, math.pi, n_grid)
    if extra_omega is not None:
        w = np.mod(np.asarray(extra_omega, dtype=np.float64), 2.0 * math.pi)
        w = np.minimum(w, 2.0 * math.pi - w)
        pass_w = np.concatenate([pass_w, w[w <= omega_p]])
        stop_w = np.concatenate([stop_w, w[w >= omega_s]])
    delta_p = float(np.max(np.abs(_gain_np(taps, up, pass_w) - 1.0)))
    delta_s = float(np.max(np.abs(_gain_np(taps, up, stop_w))))
    return delta_p, delta_s


def rational_ratio(dt_in: float, dt_out: float, max_denominator: int) -> tuple[int, int]:
    """Return the coprime ``(L, M)`` with ``dt_out = dt_in M / L``.

    The ratio ``dt_in / dt_out`` is formed exactly from the decimal representations (``Fraction(repr(dt))``), with
    no tolerance.

    Parameters
    ----------
    dt_in, dt_out : float
        Input and output sample intervals [s], positive.
    max_denominator : int
        Largest allowed ``L`` or ``M``.

    Returns
    -------
    tuple of int
        ``(up, down)`` in lowest terms.

    Raises
    ------
    ValueError
        If an interval is not positive or the reduced ratio exceeds ``max_denominator``.
    """
    if not (dt_in > 0.0 and dt_out > 0.0):
        raise ValueError(f"sample intervals must be positive, got {dt_in} and {dt_out}")
    ratio = Fraction(repr(float(dt_in))) / Fraction(repr(float(dt_out)))
    up, down = ratio.numerator, ratio.denominator
    if max(up, down) > max_denominator:
        raise ValueError(f"ratio {up}/{down} of {dt_in} to {dt_out} exceeds max_denominator={max_denominator}")
    return up, down


@functools.lru_cache(maxsize=32)
def _plan(
    up: int, down: int, half_width: int, beta: float, passband_edge: float, stopband_edge: float, capacity: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the static polyphase gather indices ``(n_out, width)`` and float64 weights for one design and capacity."""
    q = half_width * max(up, down)
    taps = kaiser_sinc_taps(up, down, half_width, beta, passband_edge, stopband_edge)
    n_out = (capacity - 1) * up // down + 1
    width = (2 * q) // up + 1
    m = np.arange(n_out, dtype=np.int64)[:, None]
    j = np.arange(width, dtype=np.int64)[None, :]
    k = -((-(m * down - q)) // up) + j  # first k with m M - k L <= Q, then consecutive inputs
    n = m * down - k * up
    ok = (np.abs(n) <= q) & (k >= 0) & (k < capacity)
    weights = np.where(ok, taps[np.clip(n + q, 0, 2 * q)], 0.0)
    kidx = np.clip(k, 0, capacity - 1)
    kidx.setflags(write=False)
    weights.setflags(write=False)
    return kidx, weights


class SincResample(AbstractMotionTransform):
    """Final. Rational resampling by ``up / down`` with Kaiser-windowed sinc taps (E6, E7).

    Parameters
    ----------
    up, down : int
        Coprime factors ``L`` and ``M``; output interval ``dt' = dt M / L``.
    half_width : int
        Filter half width in units of ``r = max(L, M)`` up-sampled samples.
    beta : float
        Kaiser window shape parameter.
    passband_edge, stopband_edge : float
        Band edges in units of the smaller of the input and output Nyquist frequencies.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_KEY,
        name="Kaiser-windowed sinc rational resampler",
        references=(),  # why: DOIs are confirmed by the provenance auditor first (contract section 5)
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(),
        invariants=frozenset({"provenance_propagation"}),
        family="transform",
    )
    up: int = eqx.field(static=True)
    down: int = eqx.field(static=True)
    half_width: int = eqx.field(static=True)
    beta: float = eqx.field(static=True)
    passband_edge: float = eqx.field(static=True)
    stopband_edge: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static design.

        Raises
        ------
        ValueError
            If a factor, the half width, ``beta`` or a band edge is out of range, or ``up`` and ``down`` share a factor.
        """
        _check_design(self.up, self.down, self.half_width, self.beta, self.passband_edge, self.stopband_edge)

    def taps(self, dtype: DTypeLike) -> Float[Array, " tap"]:
        """Return the E7 taps cast to ``dtype``.

        Parameters
        ----------
        dtype : dtype-like
            Floating dtype of the result.

        Returns
        -------
        Array of shape ``(2 Q + 1,)``
            ``h[n]``, ``n = -Q .. Q`` (dimensionless).
        """
        h = kaiser_sinc_taps(self.up, self.down, self.half_width, self.beta, self.passband_edge, self.stopband_edge)
        return jnp.asarray(h, dtype=dtype)

    def __call__(self, motion: Motion) -> Motion:
        """Resample ``motion`` by ``up / down`` (E6).

        Parameters
        ----------
        motion : Motion
            Input record, acceleration in m/s^2, interval ``dt`` [s].

        Returns
        -------
        Motion
            Record with interval ``dt M / L``, capacity ``floor((capacity - 1) L / M) + 1``, ``n_valid`` per E6,
            zeros at padded samples and provenance ``combine(motion.provenance)``.

        Raises
        ------
        ValueError
            If the record is invalid.
        """
        check_motion(motion)
        capacity = motion.acc.shape[-1]
        kidx, weights = _plan(
            self.up, self.down, self.half_width, self.beta, self.passband_edge, self.stopband_edge, capacity
        )
        x = masked_acc(motion)
        gathered = x[..., kidx]  # (*batch, component, n_out, width)
        y = jnp.einsum("...cmj,mj->...cm", gathered, jnp.asarray(weights, dtype=x.dtype))
        nv = motion.n_valid
        n_valid = jnp.where(nv > 0, ((nv - 1) * self.up) // self.down + 1, 0).astype(nv.dtype)
        keep = jnp.arange(y.shape[-1]) < n_valid[..., None]
        acc = jnp.where(keep[..., None, :], y, 0)
        return Motion(
            acc=acc,
            dt=motion.dt * self.down / self.up,
            n_valid=n_valid,
            scale_factor=motion.scale_factor,
            components=motion.components,
            units=motion.units,
            provenance=combine(motion.provenance),
            source=step_source(motion, _KEY),
            event=motion.event,
            station=motion.station,
            distances=motion.distances,
            config_hash=motion.config_hash,
        )


def _smoke_case() -> dict[str, Any]:
    from eqhazard.testing.invariants import ProvenanceCase  # lazy: library modules never import testing at load
    from eqhazard.testing.motions import harmonic

    return {
        "provenance_propagation": ProvenanceCase(
            motion=harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=128), effect=combine
        )
    }


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(
        metadata=SincResample.metadata,
        factory=lambda: SincResample(up=3, down=2, half_width=8, beta=8.0, passband_edge=0.8, stopband_edge=1.0),
        smoke_case=_smoke_case,
    ),
)
