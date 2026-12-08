# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Butterworth IIR filters as cascades of second-order sections, by the bilinear transform (contract phase-01, 2.6).

Governing equations (contract equation numbers; ``c = 2 / dt``, ``u`` the unit round-off)
    E10  bilinear prewarp ``Omega(f) = c tan(pi f dt)``; ``Omega_l = Omega(f_low)``, ``Omega_h = Omega(f_high)``,
         ``Omega_0^2 = Omega_l Omega_h``, ``B = Omega_h - Omega_l``.
    E11  analog Butterworth prototype poles ``p_k = exp(i pi (2 k + N - 1) / (2 N))``, ``k = 1 .. N``.
    E12  every analog factor ``s^2 + beta s + gamma`` maps, with ``s = c (1 - z^-1) / (1 + z^-1)``, to the
         denominator ``a0 = c^2 + beta c + gamma``, ``a1 = 2 gamma - 2 c^2``, ``a2 = c^2 - beta c + gamma``
         (normalised by ``a0``); a first-order factor ``s + sigma`` maps to ``a0 = c + sigma``, ``a1 = sigma - c``,
         ``a2 = 0``. Lowpass: ``beta = -2 Omega_h Re p_k``, ``gamma = Omega_h^2``; highpass: the same with
         ``Omega_l`` (``s -> Omega_l / s``); bandpass: each prototype pole with ``Im p_k > 0`` gives the two roots of
         ``s^2 - p_k B s + Omega_0^2`` (complex square root, never on its branch cut because ``p_k^2`` is not real),
         each root forming a real factor with its conjugate. The real prototype pole of an odd order is the real
         factor ``s^2 + B s + Omega_0^2`` (bandpass) or ``s + Omega_h`` (``s + Omega_l``) built from the quadratic's
         coefficients, so there is no square-root (non-smooth) point at ``B = 2 Omega_0``. The first section's
         numerator is scaled so that ``|H| = 1`` at ``z = 1`` (lowpass), ``z = -1`` (highpass) or
         ``z = exp(i omega_0)``, ``omega_0 = 2 arctan(Omega_0 / c)`` (bandpass). Sections run as direct form II
         transposed in ``jax.lax.scan``.
    E13  analytic magnitude (exact for E10 to E12): lowpass ``1 / (1 + (Omega / Omega_h)^(2 N))``, highpass
         ``1 / (1 + (Omega_l / Omega)^(2 N))``, bandpass ``1 / (1 + ((Omega^2 - Omega_0^2) / (B Omega))^(2 N))``
         for ``|H|^2``.
    E14  zero phase: forward-backward filtering over the valid region with zero initial state is ``H^T H`` (``H`` the
         causal lower-triangular Toeplitz operator), symmetric for any record length; its DTFT about a centred
         impulse is real and equals E13.
    E16  section conditioning ``kappa(f) = sum_i (||a_i||_1 / |A_i(z)| + ||b_i||_1 / |B_i(z)|)`` with
         ``z = exp(-2 pi i f dt)``; the round-off budget of the frequency response is ``n_ops = ceil(kappa) + 16 N``
         (Higham 2002, eq. 5.3).
Design accuracy
    The response of the sections equals E13 to ``C gamma_{ceil(kappa) + 16 N}`` in magnitude; ``kappa`` reaches
    about 1.6e4 near ``z = +-1`` for N = 4 (poles at radius up to 0.994, zeros on the unit circle). The sections are
    designed in the dtype of the record (float32 designs are correspondingly coarser).
AD modes and non-smooth points
    ``jvp``, ``vjp`` and ``vjp_checkpointed`` (the scan body is wrapped in ``jax.checkpoint``, so ``jax.vjp``
    recomputes the section arithmetic of each step); linear in ``acc``, smooth in ``f_low`` and ``f_high`` except
    at ``f -> 1 / (2 dt)`` (tangent pole), ``f_low = f_high`` (``B = 0``), ``f_low -> 0`` for bandpass and
    highpass, and ``f = 0`` in ``analytic_magnitude``. Uses ``lax.scan`` only (no ``while_loop``).
Invariants
    ``provenance_propagation``. The output is zero on the padding and independent of the padding contents.
Provenance behaviour
    ``provenance = combine(input tag)``; ``source`` gains ``"|motion.filters.butterworth"``; ``config_hash`` is
    unchanged.
Validity range
    ``0 < f_low < f_high < 1 / (2 dt)`` (bandpass), ``0 < f_high < 1 / (2 dt)`` (lowpass), ``0 < f_low < 1 / (2 dt)``
    (highpass), checked with ``eqx.error_if``; ``order >= 1`` (bandpass: prototype order ``N``, digital order
    ``2 N``). The unused corner of a lowpass or highpass is ignored.
Known limitations
    Samples at ``k >= n_valid`` enter as 0 and are written as 0: ringing past the record is truncated (pad with
    ``ZeroPad`` first). Zero phase uses zero initial state on both passes (no edge padding or state matching).
    Time-scan memory is one carry per step in reverse mode (checkpointing recomputes only the in-step arithmetic).
    ``ModelMetadata.references`` is empty until the DOIs are confirmed by the auditor (contract section 5).
"""

import math
from collections.abc import Callable
from typing import Any, ClassVar, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jaxtyping import Array, Complex, Float, Int

from eqhazard.core.interfaces import AbstractMotionTransform, ModelEntry, ModelMetadata, Motion, ScalarF
from eqhazard.motion.motion import check_motion, step_source
from eqhazard.motion.provenance import combine

__all__ = [
    "ENTRIES",
    "ButterworthIIR",
    "FilterKind",
    "analytic_magnitude",
    "butterworth_poles",
    "butterworth_sos",
    "section_conditioning",
    "sos_filter",
    "sos_filtfilt",
    "sos_response",
]

FilterKind = Literal["bandpass", "lowpass", "highpass"]
_KINDS = ("bandpass", "lowpass", "highpass")
_KEY = "motion.filters.butterworth"


# ---------------------------------------------------------------------------------------------------------
# Static structure
# ---------------------------------------------------------------------------------------------------------
def _check_static(kind: str, order: int) -> None:
    """Raise ValueError for an unknown kind or an order below 1."""
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")


def _section_orders(kind: str, order: int) -> tuple[int, ...]:
    """Polynomial degree (2 or 1) of each section: bandpass N second-order, lowpass and highpass ceil(N / 2)."""
    if kind == "bandpass":
        return (2,) * order
    return (2,) * (order // 2) + ((1,) if order % 2 else ())


def _prototype_upper(order: int) -> np.ndarray:
    """E11 poles with Im p > 0: k = 1 .. N // 2 (the real pole p = -1 of an odd order is handled separately)."""
    k = np.arange(1, order // 2 + 1)
    return np.exp(1j * np.pi * (2 * k + order - 1) / (2 * order))


# ---------------------------------------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------------------------------------
def _horner(coeffs: Float[Array, " three"], zi: Any) -> Any:
    """``c0 + zi (c1 + zi c2)`` for a section polynomial in ``zi = z^-1``."""
    return coeffs[0] + zi * (coeffs[1] + zi * coeffs[2])


def _design(kind: str, order: int, f_low: ScalarF, f_high: ScalarF, dt: ScalarF) -> Float[Array, "section 6"]:
    """E10 to E12: rows ``(b0, b1, b2, 1, a1, a2)``; the first numerator carries the unit-gain scale."""
    _check_static(kind, order)
    dtype = jnp.result_type(f_low, f_high, dt, 1.0)
    fl, fh, dtj = (jnp.asarray(v, dtype=dtype) for v in (f_low, f_high, dt))
    pi = jnp.asarray(math.pi, dtype=dtype)
    c = jnp.asarray(2.0, dtype=dtype) / dtj

    def const(v: float) -> Any:
        return jnp.asarray(v, dtype=dtype)

    def quad(num: tuple[float, float, float], beta: Any, gamma: Any) -> Any:
        a0 = c * c + beta * c + gamma
        return jnp.stack(
            [
                const(num[0]),
                const(num[1]),
                const(num[2]),
                const(1.0),
                (2 * gamma - 2 * c * c) / a0,
                (c * c - beta * c + gamma) / a0,
            ]
        )

    def first(num: tuple[float, float, float], sigma: Any) -> Any:
        a0 = c + sigma
        return jnp.stack([const(num[0]), const(num[1]), const(num[2]), const(1.0), (sigma - c) / a0, const(0.0)])

    upper = _prototype_upper(order)
    rows: list[Any] = []
    if kind == "bandpass":
        omega_l, omega_h = (c * jnp.tan(pi * f * dtj) for f in (fl, fh))
        o0sq, bw = omega_l * omega_h, omega_h - omega_l
        cdtype = jnp.promote_types(dtype, jnp.complex64)
        for pk in upper:
            p = lax.complex(const(float(pk.real)), const(float(pk.imag))).astype(cdtype)
            d = jnp.sqrt(p * p * (bw * bw) - 4 * o0sq)
            rows.extend(
                quad((1.0, 0.0, -1.0), -2 * s.real, s.real**2 + s.imag**2) for s in ((p * bw + d) / 2, (p * bw - d) / 2)
            )
        if order % 2:
            rows.append(quad((1.0, 0.0, -1.0), bw, o0sq))
        w0 = 2 * jnp.arctan(jnp.sqrt(o0sq) / c)
        zi = lax.complex(jnp.cos(w0), -jnp.sin(w0))
    else:
        w = c * jnp.tan(pi * (fh if kind == "lowpass" else fl) * dtj)
        num2 = (1.0, 2.0, 1.0) if kind == "lowpass" else (1.0, -2.0, 1.0)
        num1 = (1.0, 1.0, 0.0) if kind == "lowpass" else (1.0, -1.0, 0.0)
        rows.extend(quad(num2, -2 * w * const(float(pk.real)), w * w) for pk in upper)
        if order % 2:
            rows.append(first(num1, w))
        zi = const(1.0 if kind == "lowpass" else -1.0)
    sos = jnp.stack(rows)
    h = jnp.ones_like(zi)
    for i in range(sos.shape[0]):
        h = h * _horner(sos[i, :3], zi) / _horner(sos[i, 3:], zi)
    return sos.at[0, :3].multiply(1 / jnp.abs(h))


def butterworth_sos(
    kind: FilterKind, order: int, f_low: ScalarF, f_high: ScalarF, dt: ScalarF
) -> Float[Array, "section 6"]:
    """Return the second-order sections of a digital Butterworth filter (E10 to E12).

    Parameters
    ----------
    kind : {"bandpass", "lowpass", "highpass"}
        Filter type.
    order : int
        Prototype order ``N >= 1`` (bandpass: digital order ``2 N``, ``N`` sections; lowpass and highpass:
        ``ceil(N / 2)`` sections).
    f_low, f_high : float or scalar Array
        Corner frequencies [Hz]; the unused one is ignored for a lowpass (``f_low``) or highpass (``f_high``).
    dt : float or scalar Array
        Sample interval [s].

    Returns
    -------
    Array of shape ``(section, 6)``
        Rows ``(b0, b1, b2, a0, a1, a2)`` with ``a0 = 1`` exactly; the first row's numerator carries the gain
        that makes ``|H| = 1`` at the reference point of E12. The dtype follows the inputs.

    Raises
    ------
    ValueError
        If ``kind`` is unknown or ``order < 1``.
    """
    return _design(kind, order, f_low, f_high, dt)


def butterworth_poles(
    kind: FilterKind, order: int, f_low: ScalarF, f_high: ScalarF, dt: ScalarF
) -> Complex[Array, " pole"]:
    """Return the digital poles (roots of the section denominators) of the filter of ``butterworth_sos``.

    Parameters
    ----------
    kind, order, f_low, f_high, dt
        See ``butterworth_sos``.

    Returns
    -------
    Array of shape ``(pole,)``
        ``order`` poles (lowpass, highpass) or ``2 * order`` poles (bandpass), each with modulus below 1 for valid
        corners.

    Raises
    ------
    ValueError
        If ``kind`` is unknown or ``order < 1``.
    """
    sos = _design(kind, order, f_low, f_high, dt)
    poles: list[Any] = []
    for i, degree in enumerate(_section_orders(kind, order)):
        a1, a2 = sos[i, 4], sos[i, 5]
        if degree == 2:
            disc = a1 * a1 - 4 * a2
            d = jnp.sqrt(lax.complex(disc, jnp.zeros_like(disc)))
            poles.extend([(-a1 + d) / 2, (-a1 - d) / 2])
        else:
            poles.append(lax.complex(-a1, jnp.zeros_like(a1)))
    return jnp.stack(poles)


# ---------------------------------------------------------------------------------------------------------
# Response and conditioning
# ---------------------------------------------------------------------------------------------------------
def _inverse_z(f: Float[Array, " freq"], dt: ScalarF, dtype: Any) -> Any:
    """``z^-1 = exp(-2 pi i f dt)`` from cosine and sine."""
    theta = jnp.asarray(2 * math.pi, dtype=dtype) * f.astype(dtype) * jnp.asarray(dt, dtype=dtype)
    return lax.complex(jnp.cos(theta), -jnp.sin(theta))


def section_conditioning(
    sos: Float[Array, "section 6"], f: Float[Array, " freq"], dt: ScalarF
) -> Float[Array, " freq"]:
    """Return the section conditioning ``kappa(f)`` of E16 (polynomials evaluated by Horner's rule).

    Parameters
    ----------
    sos : Array of shape ``(section, 6)``
        Rows ``(b0, b1, b2, a0, a1, a2)``.
    f : Array of shape ``(freq,)``
        Frequencies [Hz].
    dt : float or scalar Array
        Sample interval [s].

    Returns
    -------
    Array of shape ``(freq,)``
        ``sum_i (||a_i||_1 / |A_i(z)| + ||b_i||_1 / |B_i(z)|)`` at ``z = exp(-2 pi i f dt)``; ``inf`` where a
        section polynomial vanishes (zeros on the unit circle at ``f = 0`` and ``f = 1 / (2 dt)``).
    """
    zi = _inverse_z(f, dt, sos.dtype)
    kappa = jnp.zeros(f.shape, dtype=sos.dtype)
    for i in range(sos.shape[0]):
        num, den = sos[i, :3], sos[i, 3:]
        kappa = (
            kappa
            + jnp.sum(jnp.abs(den)) / jnp.abs(_horner(den, zi))
            + jnp.sum(jnp.abs(num)) / jnp.abs(_horner(num, zi))
        )
    return kappa


def sos_response(sos: Float[Array, "section 6"], f: Float[Array, " freq"], dt: ScalarF) -> Complex[Array, " freq"]:
    """Return the complex frequency response ``H(f) = prod_i B_i(z) / A_i(z)`` at ``z = exp(2 pi i f dt)``.

    Parameters
    ----------
    sos : Array of shape ``(section, 6)``
        Rows ``(b0, b1, b2, a0, a1, a2)``.
    f : Array of shape ``(freq,)``
        Frequencies [Hz].
    dt : float or scalar Array
        Sample interval [s].

    Returns
    -------
    Array of shape ``(freq,)``
        Complex response (dimensionless), evaluated by Horner's rule in ``z^-1``.
    """
    zi = _inverse_z(f, dt, sos.dtype)
    h = jnp.ones_like(zi)
    for i in range(sos.shape[0]):
        h = h * _horner(sos[i, :3], zi) / _horner(sos[i, 3:], zi)
    return h


def analytic_magnitude(
    kind: FilterKind, order: int, f_low: ScalarF, f_high: ScalarF, dt: ScalarF, f: Float[Array, " freq"]
) -> Float[Array, " freq"]:
    """Return ``|H(f)|``, the square root of E13, on the open interval ``0 < f < 1 / (2 dt)``.

    Parameters
    ----------
    kind, order, f_low, f_high, dt
        See ``butterworth_sos``.
    f : Array of shape ``(freq,)``
        Frequencies [Hz], strictly between 0 and ``1 / (2 dt)``.

    Returns
    -------
    Array of shape ``(freq,)``
        Magnitude (dimensionless, at most 1).

    Raises
    ------
    ValueError
        If ``kind`` is unknown or ``order < 1``.
    """
    _check_static(kind, order)
    dtype = jnp.result_type(f_low, f_high, dt, f, 1.0)
    fl, fh, dtj = (jnp.asarray(v, dtype=dtype) for v in (f_low, f_high, dt))
    pi = jnp.asarray(math.pi, dtype=dtype)
    c = jnp.asarray(2.0, dtype=dtype) / dtj
    omega = c * jnp.tan(pi * f.astype(dtype) * dtj)
    if kind == "lowpass":
        h2 = 1 / (1 + (omega / (c * jnp.tan(pi * fh * dtj))) ** (2 * order))
    elif kind == "highpass":
        h2 = 1 / (1 + ((c * jnp.tan(pi * fl * dtj)) / omega) ** (2 * order))
    else:
        omega_l, omega_h = (c * jnp.tan(pi * v * dtj) for v in (fl, fh))
        h2 = 1 / (1 + ((omega**2 - omega_l * omega_h) / ((omega_h - omega_l) * omega)) ** (2 * order))
    return jnp.sqrt(h2)


# ---------------------------------------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------------------------------------
def _step(
    sos: Float[Array, "section 6"],
    carry: Float[Array, "*batch component section 2"],
    x: Float[Array, "*batch component"],
) -> tuple[Float[Array, "*batch component section 2"], Float[Array, "*batch component"]]:
    """One time step of the cascade of direct form II transposed sections."""
    new: list[Any] = []
    v = x
    for i in range(sos.shape[0]):
        b0, b1, b2 = sos[i, 0] / sos[i, 3], sos[i, 1] / sos[i, 3], sos[i, 2] / sos[i, 3]
        a1, a2 = sos[i, 4] / sos[i, 3], sos[i, 5] / sos[i, 3]
        y = b0 * v + carry[..., i, 0]
        new.append(jnp.stack([b1 * v - a1 * y + carry[..., i, 1], b2 * v - a2 * y], axis=-1))
        v = y
    return jnp.stack(new, axis=-2), v


def _run(
    sos: Float[Array, "section 6"], x: Float[Array, "*batch component time"]
) -> Float[Array, "*batch component time"]:
    """Causal cascade over the time axis with zero initial state (scan, checkpointed step)."""
    body = cast("Callable[..., Any]", jax.checkpoint(_step))
    carry0 = jnp.zeros((*x.shape[:-1], sos.shape[0], 2), dtype=x.dtype)

    def scan_fn(carry: Any, xt: Any) -> Any:
        return body(sos, carry, xt)

    ys: Array = lax.scan(scan_fn, carry0, jnp.moveaxis(x, -1, 0))[1]
    return jnp.moveaxis(ys, 0, -1)


def _reverse_valid(
    x: Float[Array, "*batch component time"], n_valid: Int[Array, "*batch"]
) -> Float[Array, "*batch component time"]:
    """Reverse the valid region (``k -> n_valid - 1 - k``) by a gather; padding is written as 0."""
    k = jnp.arange(x.shape[-1])
    idx = n_valid[..., None] - 1 - k
    valid = idx >= 0
    gathered = jnp.take_along_axis(x, jnp.broadcast_to(jnp.where(valid, idx, 0)[..., None, :], x.shape), axis=-1)
    return jnp.where(valid[..., None, :], gathered, 0)


def sos_filter(
    sos: Float[Array, "section 6"], x: Float[Array, "*batch component time"], n_valid: Int[Array, "*batch"]
) -> Float[Array, "*batch component time"]:
    """Filter causally with zero initial state; padding enters as 0 and is written as 0.

    Parameters
    ----------
    sos : Array of shape ``(section, 6)``
        Rows ``(b0, b1, b2, a0, a1, a2)``.
    x : Array of shape ``(*batch, component, time)``
        Signal (any unit); samples at ``k >= n_valid`` are ignored (read through ``jnp.where``).
    n_valid : Array of shape ``(*batch,)``
        Number of valid leading samples per record.

    Returns
    -------
    Array of shape ``(*batch, component, time)``
        Filtered signal in the unit and dtype of ``x``, exactly 0 on the padding.
    """
    sos = sos.astype(x.dtype)
    mask = (jnp.arange(x.shape[-1]) < n_valid[..., None])[..., None, :]
    return jnp.where(mask, _run(sos, jnp.where(mask, x, 0)), 0)


def sos_filtfilt(
    sos: Float[Array, "section 6"], x: Float[Array, "*batch component time"], n_valid: Int[Array, "*batch"]
) -> Float[Array, "*batch component time"]:
    """Zero-phase filtering: forward, reverse the valid region, forward, reverse back (E14, operator ``H^T H``).

    Parameters
    ----------
    sos : Array of shape ``(section, 6)``
        Rows ``(b0, b1, b2, a0, a1, a2)``.
    x : Array of shape ``(*batch, component, time)``
        Signal (any unit); padding is ignored.
    n_valid : Array of shape ``(*batch,)``
        Number of valid leading samples per record.

    Returns
    -------
    Array of shape ``(*batch, component, time)``
        Filtered signal, exactly 0 on the padding; zero initial state on both passes.
    """
    sos = sos.astype(x.dtype)
    mask = (jnp.arange(x.shape[-1]) < n_valid[..., None])[..., None, :]
    forward = _run(sos, jnp.where(mask, x, 0))
    backward = _run(sos, _reverse_valid(forward, n_valid))
    return _reverse_valid(backward, n_valid)


class ButterworthIIR(AbstractMotionTransform):
    """Final. Butterworth bandpass, lowpass or highpass filter of a Motion (causal or zero phase).

    Parameters
    ----------
    f_low, f_high : scalar Array
        Corner frequencies [Hz]; the unused one is ignored for a lowpass (``f_low``) or highpass (``f_high``).
    order : int
        Prototype order ``N >= 1`` (static); bandpass digital order ``2 N``.
    kind : {"bandpass", "lowpass", "highpass"}
        Filter type (static).
    zero_phase : bool
        Forward-backward filtering (static); squares the magnitude response and cancels the phase.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_KEY,
        name="Butterworth IIR filter (bilinear transform, second-order sections)",
        # why: DOIs are recorded only after the auditor confirms them (contract section 5)
        references=(),
        ad_modes=frozenset({"jvp", "vjp", "vjp_checkpointed"}),
        non_smooth=(
            "f -> 1 / (2 dt) (tangent pole of the bilinear prewarp)",
            "f_low = f_high (bandwidth B = 0)",
            "f_low -> 0 for bandpass and highpass",
            "f = 0 in analytic_magnitude",
        ),
        invariants=frozenset({"provenance_propagation"}),
        family="transform",
    )
    f_low: Float[Array, ""]
    f_high: Float[Array, ""]
    order: int = eqx.field(static=True)
    kind: FilterKind = eqx.field(static=True)
    zero_phase: bool = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration.

        Raises
        ------
        ValueError
            If ``kind`` is unknown or ``order < 1``.
        """
        _check_static(self.kind, self.order)

    def __call__(self, motion: Motion) -> Motion:
        """Filter every component of every record.

        Parameters
        ----------
        motion : Motion
            Input record; ``acc`` in m/s^2, ``dt`` in s.

        Returns
        -------
        Motion
            Filtered record, zero on the padding, provenance ``combine(motion.provenance)``, ``source`` extended by
            the registry key, ``config_hash`` unchanged.

        Raises
        ------
        ValueError
            If ``motion`` fails ``check_motion``.
        EquinoxRuntimeError
            If the corner frequencies violate the validity range (checked with ``eqx.error_if``).
        """
        check_motion(motion)
        dtype = motion.acc.dtype
        f_low, f_high = self.f_low.astype(dtype), self.f_high.astype(dtype)
        nyquist = 1 / (2 * motion.dt)
        if self.kind == "bandpass":
            ok = (f_low > 0) & (f_low < f_high) & (f_high < nyquist)
        elif self.kind == "lowpass":
            ok = (f_high > 0) & (f_high < nyquist)
        else:
            ok = (f_low > 0) & (f_low < nyquist)
        checked = cast(
            "tuple[Array, Array]",
            eqx.error_if(
                (f_low, f_high), ~ok, f"{_KEY}: corners must satisfy 0 < f_low < f_high < 1 / (2 dt) (kind-dependent)"
            ),
        )
        sos = _design(self.kind, self.order, checked[0], checked[1], motion.dt)
        run = sos_filtfilt if self.zero_phase else sos_filter
        return Motion(
            acc=run(sos, motion.acc, motion.n_valid),
            dt=motion.dt,
            n_valid=motion.n_valid,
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


def _factory() -> ButterworthIIR:
    """Build the registry instance: bandpass N = 4, 0.5 to 20 Hz, zero phase."""
    return ButterworthIIR(f_low=jnp.asarray(0.5), f_high=jnp.asarray(20.0), order=4, kind="bandpass", zero_phase=True)


def _smoke_case() -> dict[str, Any]:
    """Return the ``provenance_propagation`` case (testing helpers imported lazily, never at module level)."""
    from eqhazard.testing.invariants import ProvenanceCase
    from eqhazard.testing.motions import harmonic

    return {
        "provenance_propagation": ProvenanceCase(
            motion=harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=256), effect=combine
        )
    }


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(metadata=ButterworthIIR.metadata, factory=_factory, smoke_case=_smoke_case),
)
