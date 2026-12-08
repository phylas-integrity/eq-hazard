# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Elastic response spectra SD, PSV, PSA, SA (contract phase-02, section 2.2).

Governing equations
    E1 (oscillator ``u'' + 2 zeta omega u' + omega^2 u = -a_g``), E4 (exact step for piecewise-linear input; the
    recurrence lives in ``eqhazard.im.sdof``) and E8 (outputs over ``k < n_valid``): ``SD = max_k |y0_k| / omega``,
    ``PSV = omega SD``, ``PSA = omega^2 SD``, ``SA = omega max_k |y0_k + 2 zeta y1_k|`` (absolute acceleration).
Design accuracy
    Round-off of the recurrence, ``n_ops = 32 n_valid + 64`` in the scale ``max(max PSV, dt max |a|)`` (E19).
AD modes and non-smooth points
    ``jvp``, ``vjp`` and ``vjp_checkpointed`` (reverse mode runs through the checkpointed ``lax.scan`` of the SDOF
    core). Non-smooth: the argmax over time switches at ties of ``|y0_k|``, and ``|y0| = 0`` at the peak.
Invariants
    ``amplitude_linearity`` (degree 1) and ``time_shift_invariance`` (zero padding at the start changes nothing).
Provenance behaviour
    The IM returns an ``IMVector`` and constructs no provenance; the record's tag is not altered.
Validity range
    Records in m/s^2 with ``n_valid >= 2``; periods ``> 0``; damping ``0 <= zeta < 1`` (validated 0 to 0.5).
Known limitations
    Peaks are sample peaks (R3); free vibration past ``n_valid`` is excluded (callers pad with ``ZeroPad``, R4).
    Memory is O(time x period x damping) per record. Vectors of damping ratios go through ``response_spectrum``; the
    class takes the scalar ``damping`` of the core signature.

References: Nigam and Jennings, Bull. Seismol. Soc. Am. 59(2), 1969 (exact piecewise-linear recurrence).
"""

import dataclasses
from typing import Any, ClassVar, Literal, get_args

import equinox as eqx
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
from eqhazard.im._common import assemble, check_im_motion, entry_names
from eqhazard.im.sdof import sdof_peaks
from eqhazard.motion.motion import masked_acc

__all__ = ["ENTRIES", "ResponseSpectrum", "SpectrumKind", "response_spectrum"]

SpectrumKind = Literal["SD", "PSV", "PSA", "SA"]
_KINDS: tuple[str, ...] = get_args(SpectrumKind)
_KEY = "im.response_spectrum"
_UNIT_OF: dict[str, str] = {
    "SD": LENGTH_UNITS[1],
    "PSV": VELOCITY_UNITS[0],
    "PSA": ACCELERATION_UNITS[0],
    "SA": ACCELERATION_UNITS[0],
}


def _check_kinds(kinds: tuple[str, ...]) -> None:
    """Raise ValueError unless ``kinds`` is non-empty, unique and made of known kinds."""
    if not kinds or len(set(kinds)) != len(kinds):
        raise ValueError(f"kinds must be non-empty and unique, got {tuple(kinds)}")
    unknown = [k for k in kinds if k not in _KINDS]
    if unknown:
        raise ValueError(f"unknown spectrum kinds {unknown}; expected a subset of {_KINDS}")


def response_spectrum(
    acc: Float[Array, "*batch component time"],
    n_valid: Int[Array, "*batch"],
    dt: ScalarF,
    periods: Float[Array, " period"],
    dampings: Float[Array, " damping"],
    kinds: tuple[SpectrumKind, ...],
) -> Float[Array, "*batch component kind period damping"]:
    """Return the requested response-spectrum ordinates of E8 for every oscillator.

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Ground acceleration [m/s^2]; samples at ``k >= n_valid`` are ignored.
    n_valid : Array of shape ``(*batch,)``
        Valid samples, at least 2.
    dt : float or Array
        Sample interval [s].
    periods, dampings : Array
        Oscillator periods [s] and damping ratios [-]; every pair is evaluated.
    kinds : tuple of {"SD", "PSV", "PSA", "SA"}
        Static, non-empty and unique; the output kind axis follows this order.

    Returns
    -------
    Array of shape ``(*batch, component, kind, period, damping)``
        SD [m], PSV [m/s], PSA [m/s^2], SA [m/s^2] according to ``kinds``.

    Raises
    ------
    ValueError
        For invalid ``kinds`` or arguments outside the validity range of ``sdof_peaks`` (concrete values; under an
        outer ``jit`` the range checks fail through ``eqx.error_if``).

    Notes
    -----
    The jit boundaries are the ``eqx.filter_jit`` functions of the SDOF core this calls; this wrapper is not jitted
    itself so that concrete invalid arguments raise ``ValueError`` before any tracing.
    """
    _check_kinds(kinds)
    peaks = sdof_peaks(acc, n_valid, dt, periods, dampings)
    ordinates: list[Array] = [peaks[k] for k in kinds]
    return jnp.stack(ordinates, axis=-3)


class ResponseSpectrum(AbstractIntensityMeasure):
    """Final. Elastic response-spectrum ordinates SD, PSV, PSA, SA of a record (E1, E4, E8).

    Parameters
    ----------
    kinds : tuple of {"SD", "PSV", "PSA", "SA"}
        Static, non-empty and unique; no default. The entry order is kind-major, then component, then period.

    Notes
    -----
    Entries are named ``"<kind>:<component>"`` (one per requested period) with units m, m/s, m/s^2, m/s^2 and
    homogeneity degree 1. ``damping`` is the scalar ratio of the core signature; vectors go through
    ``response_spectrum``. Peaks are sample peaks over ``k < n_valid`` (E8, R3).
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_KEY,
        name="Elastic response spectrum (SD, PSV, PSA, SA)",
        # why: no DOI is confirmed by the auditor yet; Nigam and Jennings 1969 is cited by journal in NOTICE
        references=(),
        ad_modes=frozenset({"jvp", "vjp", "vjp_checkpointed"}),
        non_smooth=("argmax over time switches (ties of |y0_k|)", "|y0| = 0 at the peak"),
        invariants=frozenset({"amplitude_linearity", "time_shift_invariance"}),
        family="im",
    )
    kinds: tuple[SpectrumKind, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static design.

        Raises
        ------
        ValueError
            If ``kinds`` is empty, has duplicates or names an unknown kind.
        """
        _check_kinds(self.kinds)

    def __call__(self, motion: Motion, *, periods: Float[Array, " period"], damping: ScalarF) -> IMVector:
        """Evaluate the requested ordinates for each component and period.

        Parameters
        ----------
        motion : Motion
            Record in m/s^2 with at least 2 valid samples.
        periods : Array of shape ``(period,)``
            Oscillator periods [s], positive.
        damping : float or scalar Array
            Damping ratio, ``0 <= zeta < 1``.

        Returns
        -------
        IMVector
            Values of shape ``(*batch, kind * component * period)``.

        Raises
        ------
        ValueError
            If the record is not in m/s^2, has fewer than 2 valid samples, or an argument is out of range.
        """
        check_im_motion(motion)
        acc = masked_acc(motion)
        periods = jnp.asarray(periods, acc.dtype)
        dampings = jnp.asarray(damping, acc.dtype).reshape(1)
        ordinates = response_spectrum(acc, motion.n_valid, motion.dt, periods, dampings, self.kinds)
        by_kind = jnp.swapaxes(ordinates[..., 0], -3, -2)  # (*batch, kind, component, period)
        values = by_kind.reshape(*by_kind.shape[:-3], -1)
        n_comp, n_per = len(motion.components), periods.shape[0]
        names = entry_names(self.kinds, motion.components, n_per)
        units = tuple(_UNIT_OF[k] for k in self.kinds for _ in range(n_comp * n_per))
        return assemble(values, jnp.tile(periods, len(self.kinds) * n_comp), names, units, (1,) * len(names))


def _smoke_case() -> dict[str, Any]:
    from eqhazard.im._common import smoke_pair  # lazy: library modules never import testing at top level
    from eqhazard.testing.invariants import IMCase, TimeShiftCase

    motion, periods, damping = smoke_pair()
    # why: the shared chirp starts at a_0 = 0.5, so zero padding in front would add a piecewise-linear ramp (E2) and the
    # response would change; time-shift invariance holds for records that start at 0, hence the first sample is zeroed
    motion = dataclasses.replace(motion, acc=motion.acc.at[..., 0].set(0.0))
    im = IMCase(motion, periods, damping)
    return {"amplitude_linearity": im, "time_shift_invariance": TimeShiftCase(im, n_pad=17)}


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(
        ResponseSpectrum.metadata,
        factory=lambda: ResponseSpectrum(kinds=("SD", "PSV", "PSA", "SA")),
        smoke_case=_smoke_case,
    ),
)
