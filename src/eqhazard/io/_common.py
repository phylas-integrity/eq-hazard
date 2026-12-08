# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Shared reader plumbing: the raw parse result, the synthetic-looking guard and Motion building.

Governing equations
    Unit conversion is delegated to ``eqhazard.core.units`` (``a[m/s^2] = a[g] g_n``, ``a[m/s^2] = a[cm/s^2] / 100``).
    ``raw_to_motion`` places the ``c``-th raw component at ``acc[c, :npts]`` and writes exact zeros on
    ``acc[c, npts:capacity]`` (contract E1: ``mask[k] = k < n_valid``).
Design accuracy
    One multiplication or division per sample (round-off only); padding is exactly zero.
AD modes and non-smooth points
    Not differentiable: readers are not registry models, they build data.
Invariants
    The provenance tag of the result is the tag passed in, unchanged (identity). ``reject_synthetic_looking``
    refuses a tag ranked below ``SYNTHETIC_PHYSICS`` (that is ``MEASURED``, ``SCALED_MEASURED`` and
    ``SPECTRALLY_MATCHED``) when any inspected text contains one of ``SYNTHETIC_TOKENS`` (case-insensitive).
Provenance behaviour
    Readers are one of the few places that may hold a provenance tag: they receive it as an explicit argument and
    never infer it. The guard compares through ``eqhazard.motion.provenance.rank``, so a future tag inherits the
    right behaviour.
Validity range
    All raw components have equal ``dt`` (compared exactly) and equal ``npts``; acceleration units are those of
    ``eqhazard.core.units.ACCELERATION_UNITS``. The result is in float64 only if ``jax_enable_x64`` is on.
Known limitations
    One ``n_valid`` per record: components of different lengths are rejected, not zero-extended.
"""

import dataclasses
from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np

from eqhazard.core.interfaces import Motion
from eqhazard.core.units import ACC_UNITS, convert_acceleration
from eqhazard.motion.motion import check_motion
from eqhazard.motion.provenance import Provenance, rank

__all__ = ["SYNTHETIC_TOKENS", "RawRecord", "raw_to_motion", "reject_synthetic_looking"]

SYNTHETIC_TOKENS: tuple[str, ...] = ("synthetic", "simulated", "simulation", "stochastic", "analytic:", "strategy:")


@dataclasses.dataclass(frozen=True, slots=True)
class RawRecord:
    """Final. Exact parse result of one component, in file units.

    Parameters
    ----------
    values : ndarray of float64, shape ``(npts,)``
        Samples exactly as written in the file, in ``units``.
    dt : float
        Sample interval [s].
    units : str
        Acceleration unit of ``values`` (a member of ``eqhazard.core.units.ACCELERATION_UNITS``).
    npts : int
        Number of samples.
    component : str
        Component name, for example ``"H1"``.
    event, station : str
        Event and station identifiers as read.
    header : tuple of str
        Header text lines, inspected by the synthetic-looking guard.
    metadata : tuple of (str, str)
        Further key and value pairs read from the header.
    """

    values: np.ndarray
    dt: float
    units: str
    npts: int
    component: str
    event: str
    station: str
    header: tuple[str, ...]
    metadata: tuple[tuple[str, str], ...]


def reject_synthetic_looking(texts: Sequence[str], provenance: Provenance, *, source: str) -> None:
    """Raise if a low-rank provenance tag is claimed for text that reads as synthetic.

    Parameters
    ----------
    texts : sequence of str
        Header lines, comments, source, event and station strings of the object being read.
    provenance : Provenance
        Tag the caller wants to attach.
    source : str
        Origin (for example the file path) named in the error message.

    Raises
    ------
    ValueError
        If ``rank(provenance) < rank(SYNTHETIC_PHYSICS)`` and a token of ``SYNTHETIC_TOKENS`` occurs
        (case-insensitive) in any of ``texts``.
    """
    if rank(provenance) >= rank(Provenance.SYNTHETIC_PHYSICS):
        return
    for text in texts:
        low = text.lower()
        for token in SYNTHETIC_TOKENS:
            if token in low:
                raise ValueError(
                    f"{source}: synthetic-looking text ({token!r} in {text!r}) cannot carry the {provenance.name} tag; "
                    "pass a synthetic provenance tag or fix the file metadata"
                )


def raw_to_motion(
    raws: Sequence[RawRecord],
    *,
    provenance: Provenance,
    source: str,
    capacity: int | None,
    components: tuple[str, ...] | None = None,
) -> Motion:
    """Stack raw components into one Motion in m/s^2.

    Parameters
    ----------
    raws : sequence of RawRecord
        One entry per component; equal ``dt`` (exactly) and equal ``npts``. Values in the unit named by each record.
    provenance : Provenance
        Tag attached unchanged to the result.
    source : str
        ``Motion.source`` of the result.
    capacity : int or None
        Time-axis length; ``None`` means ``npts``. Must be at least ``npts``. Samples beyond ``npts`` are exact zeros.
    components : tuple of str, optional
        Component names; defaults to the ``component`` fields of ``raws``.

    Returns
    -------
    Motion
        ``acc`` of shape ``(len(raws), capacity)`` in m/s^2, ``dt`` in s, ``n_valid = npts``; ``event`` and
        ``station`` from the first record; validated by ``check_motion``.

    Raises
    ------
    ValueError
        For no records, unequal ``dt`` or ``npts``, ``capacity < npts``, a component-count mismatch or an unknown unit.
    """
    if len(raws) == 0:
        raise ValueError("raw_to_motion needs at least one RawRecord")
    first = raws[0]
    for r in raws:
        if r.dt != first.dt:
            raise ValueError(f"components have different dt: {r.dt} vs {first.dt}")
        if r.npts != first.npts or r.values.shape != (r.npts,):
            raise ValueError(f"components have different npts: {r.npts} vs {first.npts} (values {r.values.shape})")
    cap = first.npts if capacity is None else capacity
    if cap < first.npts:
        raise ValueError(f"capacity {cap} is smaller than npts {first.npts}")
    names = components if components is not None else tuple(r.component for r in raws)
    if len(names) != len(raws):
        raise ValueError(f"{len(names)} component names for {len(raws)} records")
    rows = []
    for r in raws:
        converted = convert_acceleration(jnp.asarray(r.values), r.units, ACC_UNITS)
        rows.append(jnp.pad(converted, (0, cap - first.npts)))
    motion = Motion.create(
        jnp.stack(rows),
        first.dt,
        provenance=provenance,
        source=source,
        n_valid=jnp.asarray(first.npts, dtype=jnp.int32),
        components=names,
        units=ACC_UNITS,
        event=first.event,
        station=first.station,
    )
    return check_motion(motion)
