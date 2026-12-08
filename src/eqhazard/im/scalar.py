# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Scalar intensity measures: PGA, PGV, PGD, Arias intensity and CAV (contract phase-02 section 2.4).

Governing equations
    E11 (piecewise-linear integrals, one convention for every integral IM). On valid segments
    ``k = 0 .. n_valid - 2`` with ``v_0 = d_0 = 0``::

        v_{k+1} = v_k + dt (a_k + a_{k+1}) / 2
        d_{k+1} = d_k + dt v_k + dt^2 (2 a_k + a_{k+1}) / 6
        int a^2 dt = sum_k dt (a_k^2 + a_k a_{k+1} + a_{k+1}^2) / 3
        int |a| dt = sum_k dt (|a_k| + |a_{k+1}|) / 2                    if a_k a_{k+1} >= 0
                   = sum_k dt (a_k^2 + a_{k+1}^2) / (2 (|a_k| + |a_{k+1}|))  otherwise

    all exact for a piecewise-linear (PL) record. PGA = max_k |a_k|; PGV = max_k |v_k|; PGD = max_k |d_k| over
    ``k < n_valid`` (sample-peak convention, R3).
    E12 (Arias intensity): ``I_A = pi / (2 g_n) int a^2 dt`` [m/s], ``g_n = core.units.standard_gravity()``.
Design accuracy
    Exact for PL records up to round-off: each cumulative sum adds at most ``n_valid`` terms of a handful of
    operations each (``n_ops = 8 n_valid`` for displacement, ``4 n_valid`` for velocity and CAV; see
    ``tests/verification/im/test_scalar_ims.py``).
AD modes and non-smooth points
    ``PeakMotion``: jvp and vjp; non-smooth at the argmax switch and at ``|.|`` = 0. ``AriasIntensity``: jvp and
    vjp, smooth. ``CAV``: jvp and vjp; non-smooth at ``a_k = 0`` and at sign changes (the crossing branch is
    guarded with a double ``jnp.where`` so the unused branch never produces NaN).
Invariants
    ``amplitude_linearity`` (degrees 1, 1, 1 for the peaks and CAV, 2 for Arias) and ``time_shift_invariance``
    (leading zero padding adds only zero segments).
Provenance behaviour
    An ``IMVector`` carries no provenance field and these classes construct no provenance; the record's tag stays
    on the ``Motion`` the caller holds (``core/interfaces.py`` is not changed by Phase 02).
Validity range
    Records in ``"m/s^2"`` with ``n_valid >= 2``. ``periods`` and ``damping`` are accepted and ignored: none of
    these measures depends on an oscillator. No baseline correction is applied inside any measure (R6): PGV and
    PGD integrate the record as given from rest; baseline correction is the caller's step
    (``motion.baseline.PolynomialBaseline``, ``motion.filters.ButterworthIIR``).
Known limitations
    PGV and PGD are sample peaks of the PL-exact integrals (the true continuous peak of the displacement can lie
    between samples). PGA is the exact PL peak.

References
----------
Arias, A. (1970), in Seismic Design for Nuclear Power Plants, MIT Press (the DOI and page are confirmed by the
provenance auditor before the key arias1970 is VERIFIED; ``ModelMetadata.references`` stays empty until then).
"""

import math
from typing import Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from eqhazard.core.interfaces import (
    AbstractIntensityMeasure,
    IMVector,
    ModelEntry,
    ModelMetadata,
    Motion,
    ScalarF,
)
from eqhazard.core.units import ACC_UNITS, LENGTH_UNITS, VELOCITY_UNITS, standard_gravity
from eqhazard.im._common import assemble, check_im_motion, entry_names
from eqhazard.motion.motion import masked_acc

__all__ = ["CAV", "ENTRIES", "AriasIntensity", "PeakMotion", "pl_abs_integral", "pl_energy", "pl_velocity_displacement"]

_PEAK_UNITS = {"PGA": ACC_UNITS, "PGV": VELOCITY_UNITS[0], "PGD": LENGTH_UNITS[1]}


def _valid_samples(
    acc: Float[Array, "*batch component time"], n_valid: Int[Array, "*batch"]
) -> tuple[Float[Array, "*batch component time"], Bool[Array, "*#batch #component time"]]:
    """Return ``acc`` with padding set to 0 (``jnp.where``, NaN-safe) and the boolean mask of valid segments.

    A segment ``k`` joins samples ``k`` and ``k + 1`` and is valid when ``k + 1 < n_valid``; the mask has the
    shape of ``acc`` (its last entry is always False).
    """
    k = jnp.arange(acc.shape[-1])
    nv = jnp.asarray(n_valid)[..., None, None]
    clean = jnp.where(k < nv, acc, 0)
    return clean, k + 1 < nv


def _segments(a: Float[Array, "*batch component time"]) -> tuple[Array, Array]:
    """Return the left and right sample of every segment (length ``time - 1`` on the last axis)."""
    return a[..., :-1], a[..., 1:]


def pl_velocity_displacement(
    acc: Float[Array, "*batch component time"], n_valid: Int[Array, "*batch"], dt: Float[Array, ""] | float
) -> tuple[Float[Array, "*batch component time"], Float[Array, "*batch component time"]]:
    """Integrate a piecewise-linear acceleration record to velocity and displacement from rest (E11).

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
    tuple of two Arrays of shape ``(*batch, component, time)``
        ``(v, d)`` in m/s and m with ``v_0 = d_0 = 0``; past ``n_valid - 1`` both stay at their last valid value.
    """
    a, seg = _valid_samples(acc, n_valid)
    left, right = _segments(a)
    seg = seg[..., :-1]
    dv = jnp.where(seg, dt * (left + right) / 2, 0)
    zero = jnp.zeros_like(a[..., :1])
    v = jnp.concatenate([zero, jnp.cumsum(dv, axis=-1)], axis=-1)
    dd = jnp.where(seg, dt * v[..., :-1] + dt**2 * (2 * left + right) / 6, 0)
    d = jnp.concatenate([zero, jnp.cumsum(dd, axis=-1)], axis=-1)
    return v, d


def pl_energy(
    acc: Float[Array, "*batch component time"], n_valid: Int[Array, "*batch"], dt: Float[Array, ""] | float
) -> Float[Array, "*batch component time"]:
    """Return the cumulative integral of ``a^2`` of a piecewise-linear record (E11).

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
        ``E_k`` [m^2/s^3] with ``E_0 = 0`` and ``E_{k+1} - E_k = dt (a_k^2 + a_k a_{k+1} + a_{k+1}^2) / 3``; past
        ``n_valid - 1`` it stays at the total, so ``E[..., -1]`` is the integral over the whole record.
    """
    a, seg = _valid_samples(acc, n_valid)
    left, right = _segments(a)
    inc = jnp.where(seg[..., :-1], dt * (left**2 + left * right + right**2) / 3, 0)
    return jnp.concatenate([jnp.zeros_like(a[..., :1]), jnp.cumsum(inc, axis=-1)], axis=-1)


def pl_abs_integral(
    acc: Float[Array, "*batch component time"], n_valid: Int[Array, "*batch"], dt: Float[Array, ""] | float
) -> Float[Array, "*batch component"]:
    """Return the integral of ``|a|`` of a piecewise-linear record (E11).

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
    Array of shape ``(*batch, component)``
        ``int |a| dt`` [m/s]: a trapezoid on segments without a sign change, two triangles split at the zero
        crossing on segments with one. Non-smooth at ``a_k = 0`` and at sign changes.
    """
    a, seg = _valid_samples(acc, n_valid)
    left, right = _segments(a)
    cross = left * right < 0
    total = jnp.abs(left) + jnp.abs(right)
    safe = jnp.where(cross, total, 1)  # double where: the unused branch never divides by zero
    per_unit = jnp.where(cross, (left**2 + right**2) / (2 * safe), total / 2)
    return jnp.sum(jnp.where(seg[..., :-1], dt * per_unit, 0), axis=-1)


class PeakMotion(AbstractIntensityMeasure):
    """Final. Peak ground acceleration, velocity and displacement per component (E11, sample peaks R3).

    ``periods`` and ``damping`` are accepted and ignored. Entries are ``"<kind>:<component>"`` in kind-major, then
    component order; units m/s^2, m/s, m; every degree is 1.

    Parameters
    ----------
    kinds : tuple of str
        Non-empty, unique subset of ``("PGA", "PGV", "PGD")``; static, no default.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="im.peak",
        name="Peak ground motion (PGA, PGV, PGD)",
        references=(),  # why: no DOI is confirmed by the provenance auditor yet (contract section 5)
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=("argmax switch of the peak", "|a| = 0"),
        invariants=frozenset({"amplitude_linearity", "time_shift_invariance"}),
        family="im",
    )
    kinds: tuple[str, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Reject empty, repeated or unknown kinds.

        Raises
        ------
        ValueError
            If ``kinds`` is empty, has a repeat, or contains a name outside ``("PGA", "PGV", "PGD")``.
        """
        if not self.kinds or len(set(self.kinds)) != len(self.kinds):
            raise ValueError(f"kinds must be non-empty and unique, got {self.kinds}")
        bad = [k for k in self.kinds if k not in _PEAK_UNITS]
        if bad:
            raise ValueError(f"unknown kind(s) {bad}; expected a subset of {tuple(_PEAK_UNITS)}")

    def __call__(self, motion: Motion, *, periods: Float[Array, " period"], damping: ScalarF) -> IMVector:
        """Compute the peaks of every component.

        Parameters
        ----------
        motion : Motion
            Record, acceleration in m/s^2, ``n_valid >= 2``.
        periods : Array of shape ``(period,)``
            Ignored.
        damping : float or scalar Array
            Ignored.

        Returns
        -------
        IMVector
            ``values`` of shape ``(*batch, len(kinds) * component)``; ``periods`` all 0.

        Raises
        ------
        ValueError
            If the record is invalid, not in m/s^2, or shorter than 2 valid samples.
        """
        check_im_motion(motion)
        acc = masked_acc(motion)
        need_integrals = any(k != "PGA" for k in self.kinds)
        v, d = pl_velocity_displacement(acc, motion.n_valid, motion.dt) if need_integrals else (acc, acc)
        series = {"PGA": acc, "PGV": v, "PGD": d}
        values = jnp.concatenate([jnp.max(jnp.abs(series[k]), axis=-1) for k in self.kinds], axis=-1)
        names = entry_names(self.kinds, motion.components)
        units = tuple(_PEAK_UNITS[n.split(":")[0]] for n in names)
        return assemble(values, jnp.zeros(len(names), dtype=values.dtype), names, units, (1,) * len(names))


class AriasIntensity(AbstractIntensityMeasure):
    """Final. Arias intensity per component, ``I_A = pi / (2 g_n) int a^2 dt`` [m/s] (E11, E12).

    ``periods`` and ``damping`` are accepted and ignored. Entries ``"AI:<component>"``, unit m/s, degree 2.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="im.arias",
        name="Arias intensity",
        references=(),  # why: no DOI is confirmed by the provenance auditor yet (contract section 5)
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(),
        invariants=frozenset({"amplitude_linearity", "time_shift_invariance"}),
        family="im",
    )

    def __call__(self, motion: Motion, *, periods: Float[Array, " period"], damping: ScalarF) -> IMVector:
        """Compute the Arias intensity of every component.

        Parameters
        ----------
        motion : Motion
            Record, acceleration in m/s^2, ``n_valid >= 2``.
        periods : Array of shape ``(period,)``
            Ignored.
        damping : float or scalar Array
            Ignored.

        Returns
        -------
        IMVector
            ``values`` of shape ``(*batch, component)`` in m/s; ``periods`` all 0.

        Raises
        ------
        ValueError
            If the record is invalid, not in m/s^2, or shorter than 2 valid samples.
        """
        check_im_motion(motion)
        factor = math.pi / (2.0 * standard_gravity())  # Python float, read once outside the trace
        values = factor * pl_energy(masked_acc(motion), motion.n_valid, motion.dt)[..., -1]
        names = entry_names(("AI",), motion.components)
        units = (VELOCITY_UNITS[0],) * len(names)
        return assemble(values, jnp.zeros(len(names), dtype=values.dtype), names, units, (2,) * len(names))


class CAV(AbstractIntensityMeasure):
    """Final. Cumulative absolute velocity per component, ``CAV = int |a| dt`` [m/s] (E11).

    ``periods`` and ``damping`` are accepted and ignored. Entries ``"CAV:<component>"``, unit m/s, degree 1.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="im.cav",
        name="Cumulative absolute velocity",
        references=(),  # why: no DOI is confirmed by the provenance auditor yet (contract section 5)
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=("a_k = 0", "sign change of a within a segment"),
        invariants=frozenset({"amplitude_linearity", "time_shift_invariance"}),
        family="im",
    )

    def __call__(self, motion: Motion, *, periods: Float[Array, " period"], damping: ScalarF) -> IMVector:
        """Compute the cumulative absolute velocity of every component.

        Parameters
        ----------
        motion : Motion
            Record, acceleration in m/s^2, ``n_valid >= 2``.
        periods : Array of shape ``(period,)``
            Ignored.
        damping : float or scalar Array
            Ignored.

        Returns
        -------
        IMVector
            ``values`` of shape ``(*batch, component)`` in m/s; ``periods`` all 0.

        Raises
        ------
        ValueError
            If the record is invalid, not in m/s^2, or shorter than 2 valid samples.
        """
        check_im_motion(motion)
        values = pl_abs_integral(masked_acc(motion), motion.n_valid, motion.dt)
        names = entry_names(("CAV",), motion.components)
        units = (VELOCITY_UNITS[0],) * len(names)
        return assemble(values, jnp.zeros(len(names), dtype=values.dtype), names, units, (1,) * len(names))


def _smoke_im_case() -> Any:
    """Return the IM smoke case.

    Both components start at 0: a record whose first sample is nonzero gains a
    ramp segment (0, a_0) when padded at the start, so piecewise-linear integrals are shift invariant only for
    records that begin at zero (the shared ``smoke_pair`` chirp starts at a_0 = A, hence not used here).
    """
    import jax.numpy as jnp

    from eqhazard.testing.invariants import IMCase
    from eqhazard.testing.motions import sine_burst, stack_components

    motion = stack_components(
        sine_burst(amplitude=1.0, frequency=2.0, cycles=3, dt=0.01, n=600, start=50),
        sine_burst(amplitude=0.5, frequency=5.0, cycles=4, dt=0.01, n=600, start=120),
    )
    return IMCase(motion=motion, periods=jnp.asarray([0.1, 0.5, 1.0, 2.0]), damping=0.05)  # design values


def _smoke_case() -> dict[str, Any]:
    from eqhazard.testing.invariants import TimeShiftCase  # lazy: library modules never import testing at load

    case = _smoke_im_case()
    return {"amplitude_linearity": case, "time_shift_invariance": TimeShiftCase(im=case, n_pad=17)}


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(
        metadata=PeakMotion.metadata,
        factory=lambda: PeakMotion(kinds=("PGA", "PGV", "PGD")),
        smoke_case=_smoke_case,
    ),
    ModelEntry(metadata=AriasIntensity.metadata, factory=AriasIntensity, smoke_case=_smoke_case),
    ModelEntry(metadata=CAV.metadata, factory=CAV, smoke_case=_smoke_case),
)
