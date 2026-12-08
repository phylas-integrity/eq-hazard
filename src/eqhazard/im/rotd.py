# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Orientation-independent response spectra RotD50 and RotD100 (Boore 2010; contract phase-02, section 2.3).

Governing equations
    E15: for the horizontal pair (the first two components) and the angle grid ``theta_j = j pi / n_angles``,
    ``j = 0 .. n_angles - 1``, ``y_theta(t) = cos(theta_j) y^(1)(t) + sin(theta_j) y^(2)(t)`` (linearity: rotating the
    responses equals responding to the rotated input), ``peak_j = max_k |y0_theta_j,k|`` over the valid samples,
    ``RotD100 = max_j peak_j`` and ``RotD50 = median_j peak_j`` (``jnp.median``: the mean of the two middle values for
    even ``n_angles``). Angles in ``[0, pi)`` suffice because ``peak(theta + pi) = peak(theta)``. Each component
    responds by the exact piecewise-linear recurrence E4 of ``eqhazard.im.sdof`` (coefficients reused, not edited);
    ``y0 = omega u`` [m/s] is the pseudo-velocity, and SD = PSV / omega, PSA = omega PSV (E8).
Design accuracy
    The state follows E4 to ``10 gamma_{32 n + 64} S_y`` (E19 v); the angle combination adds a few operations per
    sample. Memory is O(period x damping x angle), never O(time x angle): one ``lax.scan`` carries the two component
    states and the running per-angle maximum.
AD modes and non-smooth points
    ``jvp`` and ``vjp`` (the scan body is checkpointed, so reverse mode stores only the carry). Each angle peak is a
    maximum of ``|`` linear functions of ``a |``, and RotD100 and RotD50 are a maximum and a median of those, so the
    maps are piecewise linear in ``a`` and differentiable almost everywhere; at a tie JAX returns one element of the
    generalized gradient. Non-smooth points: argmax over time, argmax and median order changes over angles.
Invariants
    ``amplitude_linearity`` (degree 1), ``rotation_invariance`` (rotation by a multiple of ``pi / n_angles`` maps the
    grid onto itself) and ``time_shift_invariance`` (zero padding at the start); ``RotD100 >= RotD50``.
Provenance behaviour
    The class returns an ``IMVector`` and constructs no provenance; the input record's tag is not altered.
Validity range
    At least 2 components, ``n_angles >= 2``, ``T > 0``, ``0 <= zeta < 1`` (validated range 0 to 0.5), ``dt > 0``,
    ``n_valid >= 2``, records in m/s^2.
Known limitations
    Time-shift invariance holds for records that start from zero samples (a nonzero first sample is a step input
    from rest; zero padding turns it into a one-sample ramp, a different piecewise-linear record).
    Sample peaks (contract R3); free vibration past ``n_valid`` is not included (pad with ``motion.window.ZeroPad``).
    The median convention and the uniform grid follow the contract (R7) pending the ``boore2010_rotd`` quote.
    Discrete-grid statements such as ``RotD100 / RotD50 <= sqrt 2`` (a continuum result) are not guaranteed.

References: Boore, Bull. Seismol. Soc. Am. 100(4), 2010 (RotD); Nigam and Jennings, Bull. Seismol. Soc. Am. 59(2),
1969 (exact step).
"""

from collections.abc import Callable
from typing import Any, ClassVar, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from eqhazard.core.interfaces import (
    AbstractIntensityMeasure,
    IMVector,
    ModelEntry,
    ModelMetadata,
    Motion,
    ScalarF,
)
from eqhazard.core.units import ACCELERATION_UNITS, LENGTH_UNITS, VELOCITY_UNITS
from eqhazard.im._common import assemble, check_im_motion
from eqhazard.im.sdof import sdof_coefficients
from eqhazard.motion.motion import masked_acc

__all__ = ["ENTRIES", "RotD", "rotd_peaks"]

_KEY = "im.rotd"
_UNIT = {"SD": LENGTH_UNITS[1], "PSV": VELOCITY_UNITS[0], "PSA": ACCELERATION_UNITS[0]}


def _concrete_violation(bad: Array, msg: str) -> None:
    """Raise ``ValueError`` when ``bad`` is concrete and true; a traced predicate is left to the caller."""
    try:
        violated = bool(jnp.any(bad))
    except jax.errors.ConcretizationTypeError:  # why: traced predicate, the check moves into the computation
        return
    if violated:
        raise ValueError(msg)


@eqx.filter_jit
def _rotd_scan(
    acc: Float[Array, "*batch component time"],
    n_valid: Int[Array, "*batch"],
    dt: ScalarF,
    periods: Float[Array, " period"],
    dampings: Float[Array, " damping"],
    angles: Float[Array, " angle"],
) -> Float[Array, "*batch period damping angle"]:
    coeffs = sdof_coefficients(periods, dampings, dt)
    dtype = jnp.result_type(acc, coeffs.phi)
    a = jnp.asarray(acc[..., :2, :], dtype)
    n = a.shape[-1]
    k = jnp.arange(n)
    step = (k < (n_valid[..., None] - 1))[..., None, :]  # E4 steps that cross a valid segment
    a_next = jnp.concatenate([a[..., 1:], jnp.zeros_like(a[..., :1])], axis=-1)
    q0 = jnp.where(step, coeffs.dt * a, 0.0)
    q1 = jnp.where(step, coeffs.dt * (a_next - a), 0.0)
    live = k < n_valid[..., None]  # (*batch, time)
    cos_t, sin_t = jnp.cos(angles).astype(dtype), jnp.sin(angles).astype(dtype)
    y_init = jnp.zeros((*a.shape[:-2], 2, *coeffs.omega.shape, 2), dtype)
    peak_init = jnp.zeros((*a.shape[:-2], *coeffs.omega.shape, angles.shape[0]), dtype)

    def body(carry: tuple[Array, Array], x: tuple[Array, Array, Array]) -> tuple[tuple[Array, Array], None]:
        y, peak = carry
        c0, c1, is_live = x[0][..., None, None, None], x[1][..., None, None, None], x[2]
        y0 = y[..., 0]  # (*batch, 2, period, damping): omega u of each component, m/s
        rotated = cos_t * y0[..., 0, :, :, None] + sin_t * y0[..., 1, :, :, None]
        upd = jnp.maximum(peak, jnp.abs(rotated))
        peak = jnp.where(is_live[..., None, None, None], upd, peak)
        y_next = jnp.einsum("pdij,...cpdj->...cpdi", coeffs.phi, y) + coeffs.gamma0 * c0 + coeffs.gamma1 * c1
        return (y_next, peak), None

    checkpointed = cast(
        Callable[[tuple[Array, Array], tuple[Array, Array, Array]], tuple[tuple[Array, Array], None]],
        jax.checkpoint(body),
    )
    xs = (jnp.moveaxis(q0, -1, 0), jnp.moveaxis(q1, -1, 0), jnp.moveaxis(live, -1, 0))
    (_, peak), _ = jax.lax.scan(checkpointed, (y_init, peak_init), xs)
    return peak


def rotd_peaks(
    acc: Float[Array, "*batch component time"],
    n_valid: Int[Array, "*batch"],
    dt: ScalarF,
    periods: Float[Array, " period"],
    dampings: Float[Array, " damping"],
    n_angles: int,
) -> Float[Array, "*batch period damping angle"]:
    """Return the per-angle peaks ``peak_j = max_k |omega u_theta_j,k|`` of E15 in m/s (pseudo-velocity).

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Acceleration [m/s^2]; only the first two components (the horizontal pair) are used; samples at
        ``k >= n_valid`` are ignored (NaN padding cannot leak).
    n_valid : Array of shape ``(*batch,)``
        Number of valid samples, at least 2.
    dt : float or scalar Array
        Sample interval [s].
    periods, dampings : Array
        Oscillator periods [s] and damping ratios [-].
    n_angles : int
        Number of angles of the uniform grid ``theta_j = j pi / n_angles`` on ``[0, pi)``; at least 2.

    Returns
    -------
    Array of shape ``(*batch, period, damping, angle)``
        ``max_k |cos(theta_j) y0^(1)_k + sin(theta_j) y0^(2)_k|`` [m/s], ``y0 = omega u``.

    Raises
    ------
    ValueError
        If ``n_angles < 2``, fewer than 2 components, or (concrete arguments) ``n_valid`` outside
        ``[2, time]`` or oscillator arguments outside the validity range of ``sdof_coefficients``.

    Notes
    -----
    E15 with the E4 recurrence of ``eqhazard.im.sdof``. One checkpointed ``lax.scan`` over time; memory
    O(period x damping x angle). Convert to SD or PSA by dividing or multiplying by ``omega = 2 pi / T`` (E8).
    """
    if n_angles < 2:
        raise ValueError(f"n_angles must be at least 2, got {n_angles}")
    acc = jnp.asarray(acc)
    if acc.shape[-2] < 2:
        raise ValueError(f"RotD needs at least 2 components, got {acc.shape[-2]}")
    nv = jnp.asarray(n_valid)
    _concrete_violation(nv < 2, "n_valid must be at least 2")
    _concrete_violation(nv > acc.shape[-1], "n_valid exceeds the record capacity")
    angles = jnp.arange(n_angles, dtype=acc.dtype) * (jnp.pi / n_angles)
    return _rotd_scan(acc, nv, dt, jnp.asarray(periods, acc.dtype), jnp.asarray(dampings, acc.dtype), angles)


class RotD(AbstractIntensityMeasure):
    """Final. RotD50 and RotD100 of the horizontal pair (the first two components) at each period (E15).

    Parameters
    ----------
    kind : {"SD", "PSV", "PSA"}
        Which response quantity the angle peaks are taken of (static): relative displacement [m], pseudo-velocity
        [m/s] or pseudo-acceleration [m/s^2], E8.
    n_angles : int
        Number of angles of the uniform grid on ``[0, pi)`` (static), at least 2; no default exists.

    Notes
    -----
    Entries are named ``"RotD50:<kind>"`` for every period, then ``"RotD100:<kind>"`` for every period, in the units of
    the kind, with homogeneity degree 1 and ``periods`` repeated per entry. Records of more than two components use
    the first two. ``damping`` is a scalar ratio (the functional API ``rotd_peaks`` takes damping vectors).
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_KEY,
        name="RotD50 and RotD100 orientation-independent response spectra",
        # why: no DOI is confirmed by the auditor yet; Boore 2010 is cited by journal in NOTICE and the docstring
        references=(),
        # why: DECISIONS-02 item 6 reserves vjp_checkpointed for im.response_spectrum (the gate C04 selection)
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(
            "argmax over time switches (ties of the rotated response)",
            "argmax over angles switches (RotD100)",
            "median order of the angle peaks changes (RotD50)",
        ),
        invariants=frozenset({"amplitude_linearity", "rotation_invariance", "time_shift_invariance"}),
        family="im",
    )
    kind: Literal["SD", "PSV", "PSA"] = eqx.field(static=True)
    n_angles: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static design.

        Raises
        ------
        ValueError
            If ``kind`` is not SD, PSV or PSA, or ``n_angles < 2``.
        """
        if self.kind not in _UNIT:
            raise ValueError(f"kind must be one of {tuple(_UNIT)}, got {self.kind!r}")
        if self.n_angles < 2:
            raise ValueError(f"n_angles must be at least 2, got {self.n_angles}")

    def __call__(self, motion: Motion, *, periods: Float[Array, " period"], damping: ScalarF) -> IMVector:
        """Evaluate RotD50 and RotD100 for each period.

        Parameters
        ----------
        motion : Motion
            Record in m/s^2 with at least two components.
        periods : Array of shape ``(period,)``
            Oscillator periods [s].
        damping : float or scalar Array
            Damping ratio.

        Returns
        -------
        IMVector
            Values of shape ``(*batch, 2 * period)``: RotD50 per period, then RotD100 per period.

        Raises
        ------
        ValueError
            If the record is not in m/s^2, has fewer than 2 valid samples or fewer than 2 components, or an
            argument is outside the validity range of ``rotd_peaks``.
        """
        check_im_motion(motion)
        periods = jnp.asarray(periods)
        peaks = rotd_peaks(
            masked_acc(motion), motion.n_valid, motion.dt, periods, jnp.atleast_1d(jnp.asarray(damping)), self.n_angles
        )[..., 0, :]  # (*batch, period, angle), PSV in m/s
        omega = 2.0 * jnp.pi / periods
        scale = {"SD": 1.0 / omega, "PSV": jnp.ones_like(omega), "PSA": omega}[self.kind]
        values = jnp.concatenate(
            [jnp.median(peaks, axis=-1) * scale, jnp.max(peaks, axis=-1) * scale], axis=-1
        )  # E15: RotD50 then RotD100
        n_p = periods.shape[0]
        names = (f"RotD50:{self.kind}",) * n_p + (f"RotD100:{self.kind}",) * n_p
        return assemble(
            values, jnp.concatenate([periods, periods]), names, (_UNIT[self.kind],) * (2 * n_p), (1,) * (2 * n_p)
        )


def _smoke_case() -> dict[str, Any]:
    import math

    import jax.numpy as jnp

    from eqhazard.testing.invariants import IMCase, RotationCase, TimeShiftCase
    from eqhazard.testing.motions import sine_burst, stack_components  # lazy: library modules never import testing

    # why: the shared ``smoke_pair`` chirp starts at a nonzero sample, so zero padding at the start inserts a one-sample
    # ramp into the piecewise-linear record and changes the SDOF response (a real signal change, not round-off); two
    # sine bursts that start from zeros make time_shift_invariance exact. Values are test design values.
    n_angles = 36
    motion = stack_components(
        sine_burst(amplitude=1.0, frequency=2.0, cycles=3, dt=0.01, n=600, start=50),
        sine_burst(amplitude=0.5, frequency=2.5, cycles=5, dt=0.01, n=600, start=20),
    )
    periods = jnp.asarray([0.1, 0.5, 1.0, 2.0])
    damping = 0.05
    im = IMCase(motion, periods, damping)
    return {
        "amplitude_linearity": im,
        "rotation_invariance": RotationCase(im, angle=7.0 * math.pi / n_angles),  # a grid multiple (E15)
        "time_shift_invariance": TimeShiftCase(im, n_pad=17),
    }


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(RotD.metadata, factory=lambda: RotD(kind="PSA", n_angles=36), smoke_case=_smoke_case),
)
