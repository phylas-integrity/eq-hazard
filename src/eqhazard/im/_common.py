# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Shared helpers of the intensity-measure modules (contract phase-02 section 2.8).

Governing equations
    None. The IMVector layout is fixed by contract section 1: the last axis holds entries, ordered kind-major,
    then component, then period; per-component names are ``"<kind>:<component>"``.
Design accuracy
    Not applicable (no arithmetic on values).
AD modes and non-smooth points
    Not applicable; ``assemble`` only wraps its arguments.
Invariants
    ``assemble`` returns the very ``values`` array it was given; every unit is a member of ``IM_UNITS``.
Provenance behaviour
    IMs return an ``IMVector`` and construct no provenance.
Validity range
    Motions in ``"m/s^2"`` with ``n_valid >= 2`` (one sample defines no piecewise-linear segment).
Known limitations
    ``smoke_pair`` imports ``eqhazard.testing`` lazily; no library module imports it at load.
"""

from collections.abc import Sequence

from jaxtyping import Array, Float

from eqhazard.core.interfaces import IMVector, Motion
from eqhazard.core.units import ACC_UNITS, ACCELERATION_UNITS, LENGTH_UNITS, TIME_UNITS, VELOCITY_UNITS
from eqhazard.motion.motion import check_motion

__all__ = ["IM_UNITS", "assemble", "check_im_motion", "entry_names", "smoke_pair"]

IM_UNITS: tuple[str, ...] = (ACCELERATION_UNITS[0], *VELOCITY_UNITS, LENGTH_UNITS[1], TIME_UNITS[0])
_SMOKE_DAMPING = 0.05  # test design value, not a reference value


def check_im_motion(motion: Motion) -> Motion:
    """Validate a record for an intensity measure.

    Parameters
    ----------
    motion : Motion
        Record; acceleration must be in m/s^2.

    Returns
    -------
    Motion
        ``motion`` itself.

    Raises
    ------
    ValueError
        If ``check_motion`` fails, ``motion.units`` is not m/s^2, or (concrete ``n_valid`` only) any ``n_valid < 2``.
    """
    check_motion(motion)
    if motion.units != ACC_UNITS:
        raise ValueError(f"intensity measures need acceleration in {ACC_UNITS!r}, got {motion.units!r}")
    try:
        smallest = int(motion.n_valid.min()) if motion.n_valid.size > 0 else None
    except Exception:  # why: a tracer cannot be concretised; the check is concrete-only by contract
        smallest = None
    if smallest is not None and smallest < 2:
        raise ValueError(f"intensity measures need n_valid >= 2, got {smallest}")
    return motion


def entry_names(kinds: Sequence[str], components: Sequence[str], n_periods: int = 1) -> tuple[str, ...]:
    """Return the entry names ``"<kind>:<component>"`` in kind-major, then component, then period order.

    Parameters
    ----------
    kinds : sequence of str
        Measure kinds, non-empty and unique.
    components : sequence of str
        Component names, non-empty and unique.
    n_periods : int, optional
        Each name is repeated this many times in a row (one per period); default 1.

    Returns
    -------
    tuple of str
        ``len(kinds) * len(components) * n_periods`` names.

    Raises
    ------
    ValueError
        For empty or duplicated ``kinds`` or ``components``, or ``n_periods < 1``.
    """
    if not kinds or len(set(kinds)) != len(kinds):
        raise ValueError(f"kinds must be non-empty and unique, got {tuple(kinds)}")
    if not components or len(set(components)) != len(components):
        raise ValueError(f"components must be non-empty and unique, got {tuple(components)}")
    if n_periods < 1:
        raise ValueError(f"n_periods must be at least 1, got {n_periods}")
    return tuple(f"{k}:{c}" for k in kinds for c in components for _ in range(n_periods))


def assemble(
    values: Float[Array, "*batch entry"],
    periods: Float[Array, " entry"],
    names: tuple[str, ...],
    units: tuple[str, ...],
    degrees: tuple[int, ...],
) -> IMVector:
    """Build an ``IMVector`` after checking units and lengths.

    Parameters
    ----------
    values : Array of shape ``(*batch, entry)``
        Entry values in ``units``.
    periods : Array of shape ``(entry,)``
        Oscillator period of each entry [s]; 0 for peak, integral and duration measures.
    names, units : tuple of str
        One name and one unit per entry; every unit is a member of ``IM_UNITS``.
    degrees : tuple of int
        Homogeneity degree of each entry.

    Returns
    -------
    IMVector
        With ``values`` unchanged.

    Raises
    ------
    ValueError
        For a unit outside ``IM_UNITS`` or names, units and degrees not matching the entry axis of ``values``
        (``periods`` against ``values`` is checked by the shared ``entry`` dimension of the jaxtyping annotations).
    """
    bad = sorted({u for u in units if u not in IM_UNITS})
    if bad:
        raise ValueError(f"unit(s) {bad} not in IM_UNITS {IM_UNITS}")
    return IMVector(values=values, periods=periods, names=names, units=units, degrees=degrees)


def smoke_pair() -> tuple[Motion, Float[Array, " period"], float]:
    """Return the shared smoke case: a two-component record, the periods [s] and the damping ratio.

    Returns
    -------
    tuple
        ``(motion, periods, damping)``: a sine burst (A 1, 2 Hz, 3 cycles, start 50) stacked with a linear chirp
        (A 0.5, 0.5 to 8 Hz), dt 0.01 s, 600 samples; periods (0.1, 0.5, 1, 2) s; damping 0.05. These are test
        design values, not reference values.
    """
    import jax.numpy as jnp

    from eqhazard.testing.motions import linear_chirp, sine_burst, stack_components  # lazy: no testing at load

    pair = stack_components(
        sine_burst(amplitude=1.0, frequency=2.0, cycles=3, dt=0.01, n=600, start=50),
        linear_chirp(amplitude=0.5, f0=0.5, f1=8.0, dt=0.01, n=600),
    )
    return pair, jnp.asarray([0.1, 0.5, 1.0, 2.0]), _SMOKE_DAMPING
