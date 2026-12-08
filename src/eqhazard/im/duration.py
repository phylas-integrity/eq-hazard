# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Husid curve, crossing times and significant durations (contract phase-02 section 2.5).

Governing equations
    E13 (significant duration, Husid curve). ``E_k`` is the cumulative piecewise-linear energy of E11 at sample
    ``k`` and ``E_tot = E_{n_valid - 1}``. For a level ``p`` in (0, 1): ``k*`` is the first ``k`` with
    ``E_{k+1} >= p E_tot``; with ``Delta = p E_tot - E_{k*}``, slope ``s = (a_{k*+1} - a_{k*}) / dt`` and
    ``c = cbrt(a_{k*}^3 + 3 s Delta)`` (real cube root), the crossing offset inside the segment is
    ``tau = 3 Delta / (c^2 + c a_{k*} + a_{k*}^2)``, the exact inverse of the cubic
    ``E(tau) = ((a + s tau)^3 - a^3) / (3 s)``, stable as ``s -> 0`` (``tau = 0`` when the denominator is 0).
    ``t_p = (k* + tau / dt) dt``; ``D_{lo-hi} = t_hi - t_lo``, formed in index units and then multiplied by ``dt``.
    Levels come from the entry name ``"D<lo>-<hi>"`` (regex ``D<digits>-<digits>``, percent converted by
    ``core.units.convert_dimensionless``). ``E_tot = 0`` gives NaN by design (``eqx.error_if`` when concrete).
Design accuracy
    Exact for piecewise-linear records up to round-off (``n_ops = 8 n_valid + 32``, see
    ``tests/verification/im/test_scalar_ims.py``); linear interpolation of the Husid curve would be wrong by O(dt).
AD modes and non-smooth points
    jvp and vjp. Non-smooth where the crossing moves to another segment and where the cube-root argument
    ``c = a_{k*} = 0``; the cube root and the quotient are guarded with a double ``jnp.where``.
Invariants
    ``amplitude_linearity`` (degree 0: the Husid curve is scale free) and ``time_shift_invariance`` (leading zero
    samples add zero-energy segments and shift every index by the padding).
Provenance behaviour
    An ``IMVector`` carries no provenance field; no provenance is constructed here.
Validity range
    Records in ``"m/s^2"`` with ``n_valid >= 2`` and positive total energy; levels with ``0 < lo < hi < 100``.
Known limitations
    D5-95 is the significant duration of Trifunac and Brady (1975); other level pairs such as D5-75 are named
    generalizations with no reference claim (R9).

References
----------
Trifunac, M. D. and Brady, A. G. (1975), Bull. Seismol. Soc. Am. 65(3); Husid (1969) only as the name of the
curve ``E_k / E_tot``. DOIs are confirmed by the provenance auditor first; ``ModelMetadata.references`` stays
empty until then.
"""

import re
from typing import Any, ClassVar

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
from eqhazard.core.units import TIME_UNITS, convert_dimensionless
from eqhazard.im._common import assemble, check_im_motion, entry_names
from eqhazard.im.scalar import pl_energy
from eqhazard.motion.motion import masked_acc

__all__ = ["ENTRIES", "SignificantDuration", "crossing_time", "husid"]


def _energy_and_total(
    acc: Float[Array, "*batch component time"], n_valid: Int[Array, "*batch"], dt: Float[Array, ""] | float
) -> tuple[Float[Array, "*batch component time"], Float[Array, "*batch component"]]:
    """Return the cumulative energy (E11) and its total; a concrete zero total raises through ``eqx.error_if``."""
    energy = pl_energy(acc, n_valid, dt)
    total = energy[..., -1]
    try:
        has_zero = bool(jnp.any(total <= 0))
    except jax.errors.TracerBoolConversionError:  # traced: NaN by design, no check
        has_zero = False
    if has_zero:
        total = jnp.asarray(eqx.error_if(total, total <= 0, "significant duration needs a record with positive energy"))
    return energy, total


def husid(
    acc: Float[Array, "*batch component time"], n_valid: Int[Array, "*batch"], dt: Float[Array, ""] | float
) -> Float[Array, "*batch component time"]:
    """Return the Husid curve ``E_k / E_tot`` of a piecewise-linear record (E13).

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Acceleration [m/s^2]; entries at ``k >= n_valid`` are ignored (NaN allowed).
    n_valid : Array of shape ``(*batch,)``
        Valid sample counts.
    dt : float or scalar Array
        Sample interval [s].

    Returns
    -------
    Array of shape ``(*batch, component, time)``
        Dimensionless, 0 at ``k = 0`` and 1 from ``k = n_valid - 1`` on. NaN where the total energy is 0 when
        traced; a concrete zero total raises ``eqx.EquinoxRuntimeError``.
    """
    energy, total = _energy_and_total(acc, n_valid, dt)
    return energy / total[..., None]


def _crossing_index(
    acc: Float[Array, "*batch component time"],
    n_valid: Int[Array, "*batch"],
    dt: Float[Array, ""] | float,
    level: ScalarF,
) -> Float[Array, "*batch component"]:
    """Return the crossing position ``k* + tau / dt`` of the energy level in index units (E13)."""
    try:
        p = float(level)
    except jax.errors.ConcretizationTypeError:  # traced level: validated by the caller's concrete check only
        p = 0.5
    if not 0.0 < p < 1.0:
        raise ValueError(f"level must lie in (0, 1), got {p}")
    energy, total = _energy_and_total(acc, n_valid, dt)
    a = jnp.where(jnp.arange(acc.shape[-1]) < jnp.asarray(n_valid)[..., None, None], acc, 0)
    target = jnp.asarray(level, dtype=energy.dtype) * total
    reached = energy[..., 1:] >= target[..., None]  # segment k is reached when E_{k+1} >= p E_tot
    k = jnp.argmax(reached, axis=-1)[..., None]
    e_k = jnp.take_along_axis(energy, k, axis=-1)[..., 0]
    a0 = jnp.take_along_axis(a, k, axis=-1)[..., 0]
    a1 = jnp.take_along_axis(a, k + 1, axis=-1)[..., 0]
    delta = target - e_k
    slope = (a1 - a0) / dt
    c = jnp.cbrt(a0**3 + 3 * slope * delta)
    denom = c**2 + c * a0 + a0**2
    positive = denom > 0
    tau = jnp.where(positive, 3 * delta / jnp.where(positive, denom, 1), 0)  # double where: tau = 0 if denom = 0
    index = k[..., 0] + tau / dt
    return jnp.where(total > 0, index, jnp.nan)


def crossing_time(
    acc: Float[Array, "*batch component time"],
    n_valid: Int[Array, "*batch"],
    dt: Float[Array, ""] | float,
    level: ScalarF,
) -> Float[Array, "*batch component"]:
    """Return the time at which the Husid curve reaches ``level`` (E13).

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Acceleration [m/s^2]; entries at ``k >= n_valid`` are ignored (NaN allowed).
    n_valid : Array of shape ``(*batch,)``
        Valid sample counts.
    dt : float or scalar Array
        Sample interval [s].
    level : float or scalar Array
        Energy fraction in (0, 1) (a fraction, not a percentage; percent levels go through
        ``core.units.convert_dimensionless``).

    Returns
    -------
    Array of shape ``(*batch, component)``
        ``t_p = (k* + tau / dt) dt`` [s], exact for the piecewise-linear record.

    Raises
    ------
    ValueError
        If a concrete ``level`` is outside (0, 1).
    """
    return _crossing_index(acc, n_valid, dt, level) * dt


_NAME = re.compile(r"^D(\d+)-(\d+)$")


def _levels(name: str) -> tuple[float, float]:
    """Parse ``"D<lo>-<hi>"`` into energy fractions ``(p_lo, p_hi)`` (percent converted in ``core.units``)."""
    match = _NAME.match(name)
    if match is None:
        raise ValueError(f"duration name {name!r} must look like 'D5-95' (percent levels, lo < hi)")
    lo, hi = (float(convert_dimensionless(float(g), "%", "1")) for g in match.groups())
    if not 0.0 < lo < hi < 1.0:
        raise ValueError(f"duration name {name!r} needs 0 < lo < hi < 100 percent")
    return lo, hi


class SignificantDuration(AbstractIntensityMeasure):
    """Final. Significant durations ``D<lo>-<hi>`` of the Husid curve per component (E13), in seconds.

    ``periods`` and ``damping`` are accepted and ignored. Entries ``"D<lo>-<hi>:<component>"`` in name-major,
    then component order; unit s; degree 0.

    Parameters
    ----------
    names : tuple of str
        Non-empty, unique names such as ``("D5-75", "D5-95")``; percent levels with ``0 < lo < hi < 100``;
        static, no default.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="im.duration.significant",
        name="Significant duration (Husid curve)",
        references=(),  # why: no DOI is confirmed by the provenance auditor yet (contract section 5)
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=("crossing moves to another segment", "cube-root argument c = a_k = 0"),
        invariants=frozenset({"amplitude_linearity", "time_shift_invariance"}),
        family="im",
    )
    names: tuple[str, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Reject empty, repeated or malformed names.

        Raises
        ------
        ValueError
            If ``names`` is empty or has a repeat, or a name does not parse (see ``SignificantDuration``).
        """
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError(f"names must be non-empty and unique, got {self.names}")
        for name in self.names:
            _levels(name)

    def __call__(self, motion: Motion, *, periods: Float[Array, " period"], damping: ScalarF) -> IMVector:
        """Compute the significant durations of every component.

        Parameters
        ----------
        motion : Motion
            Record, acceleration in m/s^2, ``n_valid >= 2``, positive energy.
        periods : Array of shape ``(period,)``
            Ignored.
        damping : float or scalar Array
            Ignored.

        Returns
        -------
        IMVector
            ``values`` of shape ``(*batch, len(names) * component)`` in s; ``periods`` all 0.

        Raises
        ------
        ValueError
            If the record is invalid, not in m/s^2, or shorter than 2 valid samples.
        """
        check_im_motion(motion)
        acc = masked_acc(motion)
        cols: list[Array] = []
        for name in self.names:
            lo, hi = _levels(name)
            idx_lo = _crossing_index(acc, motion.n_valid, motion.dt, lo)
            idx_hi = _crossing_index(acc, motion.n_valid, motion.dt, hi)
            cols.append((idx_hi - idx_lo) * motion.dt)  # index units first, then seconds
        values = jnp.concatenate(cols, axis=-1)
        entries = entry_names(self.names, motion.components)
        units = (TIME_UNITS[0],) * len(entries)
        return assemble(values, jnp.zeros(len(entries), dtype=values.dtype), entries, units, (0,) * len(entries))


def _smoke_case() -> dict[str, Any]:
    from eqhazard.testing.invariants import IMCase, TimeShiftCase  # lazy: library modules never import testing
    from eqhazard.testing.motions import boxcar, stack_components

    # Boxcars: both components start at 0 (leading padding then adds only zero-energy segments) and the energy
    # rate is constant on the plateau, so every level is a well-conditioned crossing. A sine burst is not: its
    # energy curve is flat to second order at each zero sample, where tau ~ Delta^(1/3) amplifies round-off
    # (measured defect 1e-7 s against a 4e-13 s round-off bound).
    motion = stack_components(
        boxcar(amplitude=1.0, dt=0.01, n=600, start=50, length=200),
        boxcar(amplitude=0.5, dt=0.01, n=600, start=100, length=300),
    )
    case = IMCase(motion=motion, periods=jnp.asarray([0.1, 0.5, 1.0, 2.0]), damping=0.05)  # design values
    return {"amplitude_linearity": case, "time_shift_invariance": TimeShiftCase(im=case, n_pad=17)}


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(
        metadata=SignificantDuration.metadata,
        factory=lambda: SignificantDuration(names=("D5-75", "D5-95")),
        smoke_case=_smoke_case,
    ),
)
