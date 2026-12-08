# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Validation and helpers for ``Motion`` records (``Motion`` itself lives in ``eqhazard.core.interfaces``).

Governing equations (contract phase-01, E1)
    ``mask[k] = k < n_valid``, ``k = 0 .. capacity - 1`` (E1). Library code reads padded samples only through
    ``jnp.where(mask, acc, 0)`` (never ``mask * acc``), so NaN padding cannot leak into any result.
    ``time_axis`` returns ``t_k = k dt`` [s].
Design accuracy
    Exact selection, padding and concatenation (no arithmetic on valid samples); ``time_axis`` is one
    multiplication per sample.
AD modes and non-smooth points
    ``masked_acc`` and ``pad_to_capacity`` are linear in ``acc`` (jvp and vjp; the gradient of the masked
    energy is exactly zero on padding). No non-smooth points. The structural helpers (``stack_components``,
    ``batch_motions``, ``unbatch``) are linear selections as well.
Invariants
    ``check_motion`` is called at every reader return and at every transform entry, outside the traced body:
    Equinox unflatten skips ``__check_init__``, so a Motion rebuilt by a JAX transformation is not re-validated
    otherwise. Provenance never decreases in rank: ``pad_to_capacity`` and ``unbatch`` use ``combine(tag)``,
    ``stack_components`` uses ``combine(*tags)``, ``batch_motions`` requires equal tags first.
Provenance behaviour
    Tags come only from ``eqhazard.motion.provenance.combine`` (this module never constructs a tag). Mixed-tag
    sets are ``MotionSuite`` objects, never one batched Motion. ``config_hash`` is unchanged by ``pad_to_capacity``
    and ``unbatch``; ``stack_components`` and ``batch_motions`` store the sha256 of the ``"|"``-joined input hashes.
Validity range
    Capacities and ``n_valid`` are static-shape integers; ``dt`` is a positive scalar in seconds. ``check_motion``
    skips value checks on traced arrays (they are not available at trace time).
Known limitations
    Structural helpers run eagerly on concrete arrays (they compare ``dt`` and ``n_valid`` values) and are not
    meant to be traced. ``batch_motions`` keeps ``source`` and ``event``/``station`` when equal across inputs and
    otherwise joins the sources with ``";"`` and clears ``event``, ``station`` and ``distances``.
"""

import hashlib
from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, Float

from eqhazard.core.interfaces import Motion
from eqhazard.motion.provenance import combine

__all__ = [
    "batch_motions",
    "check_motion",
    "masked_acc",
    "pad_to_capacity",
    "stack_components",
    "step_source",
    "time_axis",
    "unbatch",
]


def _concrete(x: Array) -> bool:
    return not isinstance(x, Tracer)


def check_motion(motion: Motion) -> Motion:
    """Validate a Motion, including the concrete-value checks that ``__check_init__`` cannot make.

    Repeats the static checks of ``Motion.__check_init__`` (Equinox unflatten skips it, so a Motion rebuilt by a
    JAX transformation is not re-validated) and, when the arrays are concrete, checks ``0 <= n_valid <= capacity``
    and ``dt > 0``. Called at every reader return and at every transform entry.

    Parameters
    ----------
    motion : Motion
        Record to validate; ``acc`` in the unit named by ``motion.units``, ``dt`` in s.

    Returns
    -------
    Motion
        ``motion`` itself, unchanged.

    Raises
    ------
    ValueError
        If any check fails.
    TypeError
        If ``motion.provenance`` is not a ``Provenance``.
    """
    motion.__check_init__()
    capacity = motion.acc.shape[-1]
    if not jnp.issubdtype(motion.n_valid.dtype, jnp.integer):
        raise ValueError(f"n_valid must be an integer array, got {motion.n_valid.dtype}")
    if not jnp.issubdtype(motion.acc.dtype, jnp.floating):
        raise ValueError(f"acc must be a floating array, got {motion.acc.dtype}")
    if _concrete(motion.n_valid) and motion.n_valid.size > 0:
        # NumPy, not jnp: inside a jit trace a closed-over concrete array stays concrete for NumPy, whereas a jnp
        # reduction would be staged out and int() would then fail with a ConcretizationTypeError.
        n_valid = np.asarray(motion.n_valid)
        lo, hi = int(n_valid.min()), int(n_valid.max())
        if lo < 0 or hi > capacity:
            raise ValueError(f"n_valid must lie in [0, {capacity}], got min {lo}, max {hi}")
    if _concrete(motion.dt) and not float(motion.dt) > 0.0:
        raise ValueError(f"dt must be positive (finite), got {float(motion.dt)}")
    return motion


def masked_acc(motion: Motion) -> Float[Array, "*batch component time"]:
    """Return ``acc`` with every padded sample replaced by 0 (``jnp.where``, so NaN padding cannot leak).

    Parameters
    ----------
    motion : Motion
        Record; ``acc`` in ``motion.units``.

    Returns
    -------
    Array of shape ``(*batch, component, time)``
        ``acc`` on valid samples, exactly 0 elsewhere, same units and dtype.
    """
    return jnp.where(motion.mask[..., None, :], motion.acc, 0)


def time_axis(motion: Motion) -> Float[Array, " time"]:
    """Return the sample times ``t_k = k dt``.

    Parameters
    ----------
    motion : Motion
        Record with sample interval ``dt`` [s].

    Returns
    -------
    Array of shape ``(time,)``
        Times in s, in the dtype of ``motion.acc``.
    """
    return jnp.arange(motion.acc.shape[-1], dtype=motion.acc.dtype) * motion.dt


def pad_to_capacity(motion: Motion, capacity: int) -> Motion:
    """Return ``motion`` with zeros appended so that its time axis has ``capacity`` samples.

    Parameters
    ----------
    motion : Motion
        Record to extend.
    capacity : int
        New number of samples on the time axis; at least the current capacity.

    Returns
    -------
    Motion
        Same records (``n_valid`` unchanged), provenance ``combine(motion.provenance)``, ``config_hash`` unchanged.

    Raises
    ------
    ValueError
        If ``capacity`` is smaller than the current capacity.
    """
    current = motion.acc.shape[-1]
    if capacity < current:
        raise ValueError(f"capacity {capacity} is smaller than the current capacity {current}")
    pad = [(0, 0)] * (motion.acc.ndim - 1) + [(0, capacity - current)]
    return Motion(
        acc=jnp.pad(motion.acc, pad),
        dt=motion.dt,
        n_valid=motion.n_valid,
        scale_factor=motion.scale_factor,
        components=motion.components,
        units=motion.units,
        provenance=combine(motion.provenance),
        source=motion.source,
        event=motion.event,
        station=motion.station,
        distances=motion.distances,
        config_hash=motion.config_hash,
    )


def _joined_hash(motions: Sequence[Motion]) -> str:
    return hashlib.sha256("|".join(m.config_hash for m in motions).encode()).hexdigest()


def _check_compatible(motions: Sequence[Motion], *, same_components: bool) -> None:
    """Raise ValueError unless the records share dt, capacity, units, batch shape (and components if asked)."""
    if len(motions) == 0:
        raise ValueError("need at least one Motion")
    first = motions[0]
    for m in motions:
        check_motion(m)
        if float(m.dt) != float(first.dt):
            raise ValueError(f"dt differs: {float(m.dt)} vs {float(first.dt)}")
        if m.acc.shape[-1] != first.acc.shape[-1]:
            raise ValueError(f"capacity differs: {m.acc.shape[-1]} vs {first.acc.shape[-1]}; pad_to_capacity first")
        if m.units != first.units:
            raise ValueError(f"units differ: {m.units!r} vs {first.units!r}")
        if m.acc.shape[:-2] != first.acc.shape[:-2]:
            raise ValueError(f"batch shapes differ: {m.acc.shape[:-2]} vs {first.acc.shape[:-2]}")
        if same_components and (m.components != first.components or m.acc.shape != first.acc.shape):
            raise ValueError("components and shapes must be identical to batch records")


def stack_components(motions: Sequence[Motion], components: tuple[str, ...]) -> Motion:
    """Concatenate the components of several records into one record.

    Parameters
    ----------
    motions : sequence of Motion
        Records of the same event and station with equal ``dt`` [s], capacity, units, batch shape, ``n_valid`` and
        ``scale_factor``.
    components : tuple of str
        Names of all stacked components, in order; its length must equal the total component count.

    Returns
    -------
    Motion
        Component axis concatenated; provenance ``combine(*tags)``; ``config_hash`` the sha256 of the ``"|"``-joined
        input hashes; ``source`` the ``"+"``-joined sources.

    Raises
    ------
    ValueError
        If the records are not compatible or ``components`` has the wrong length or invalid names.
    """
    _check_compatible(motions, same_components=False)
    first = motions[0]
    for m in motions:
        if not (
            bool(jnp.array_equal(m.n_valid, first.n_valid))
            and bool(jnp.array_equal(m.scale_factor, first.scale_factor))
            and (m.event, m.station, m.distances) == (first.event, first.station, first.distances)
        ):
            raise ValueError("n_valid, scale_factor, event, station and distances must agree to stack components")
    return Motion(
        acc=jnp.concatenate([m.acc for m in motions], axis=-2),
        dt=first.dt,
        n_valid=first.n_valid,
        scale_factor=first.scale_factor,
        components=components,
        units=first.units,
        provenance=combine(*(m.provenance for m in motions)),
        source="+".join(m.source for m in motions),
        event=first.event,
        station=first.station,
        distances=first.distances,
        config_hash=_joined_hash(motions),
    )


def batch_motions(motions: Sequence[Motion]) -> Motion:
    """Stack unbatched-or-batched records along a new leading batch axis.

    Parameters
    ----------
    motions : sequence of Motion
        Records with identical provenance, components, units, shapes and ``dt`` [s]. Mixed provenance belongs in a
        ``MotionSuite``, never in one batched Motion.

    Returns
    -------
    Motion
        ``acc`` of shape ``(len(motions), *batch, component, time)``; provenance ``combine(tag)`` of the common tag;
        ``config_hash`` the sha256 of the ``"|"``-joined input hashes.

    Raises
    ------
    ValueError
        If provenance tags differ or the records are not compatible.
    """
    _check_compatible(motions, same_components=True)
    first = motions[0]
    if any(m.provenance is not first.provenance for m in motions):
        raise ValueError("batch_motions requires identical provenance; use a MotionSuite for mixed tags")
    equal = all(
        (m.source, m.event, m.station, m.distances) == (first.source, first.event, first.station, first.distances)
        for m in motions
    )
    sources = list(dict.fromkeys(m.source for m in motions))
    return Motion(
        acc=jnp.stack([m.acc for m in motions]),
        dt=first.dt,
        n_valid=jnp.stack([m.n_valid for m in motions]),
        scale_factor=jnp.stack([m.scale_factor for m in motions]),
        components=first.components,
        units=first.units,
        provenance=combine(first.provenance),
        source=first.source if equal else ";".join(sources),
        event=first.event if equal else "",
        station=first.station if equal else "",
        distances=first.distances if equal else (),
        config_hash=_joined_hash(motions),
    )


def unbatch(motion: Motion) -> tuple[Motion, ...]:
    """Split a batched record into unbatched records, in C order of the batch indices.

    Parameters
    ----------
    motion : Motion
        Record with ``acc`` of shape ``(*batch, component, time)``.

    Returns
    -------
    tuple of Motion
        ``prod(batch)`` records (one for an unbatched input), each with provenance ``combine(motion.provenance)``
        and ``config_hash`` unchanged.
    """
    batch = motion.acc.shape[:-2]
    n = int(np.prod(batch, dtype=np.int64))
    acc = motion.acc.reshape((n, *motion.acc.shape[-2:]))
    n_valid = motion.n_valid.reshape((n,))
    scale = motion.scale_factor.reshape((n,))
    return tuple(
        Motion(
            acc=acc[i],
            dt=motion.dt,
            n_valid=n_valid[i],
            scale_factor=scale[i],
            components=motion.components,
            units=motion.units,
            provenance=combine(motion.provenance),
            source=motion.source,
            event=motion.event,
            station=motion.station,
            distances=motion.distances,
            config_hash=motion.config_hash,
        )
        for i in range(n)
    )


def step_source(motion: Motion, key: str) -> str:
    """Return the ``source`` string of a record after processing step ``key``.

    Parameters
    ----------
    motion : Motion
        Input record.
    key : str
        Registry key of the step, for example ``"motion.baseline.polynomial"``.

    Returns
    -------
    str
        ``f"{motion.source}|{key}"``.
    """
    return f"{motion.source}|{key}"
