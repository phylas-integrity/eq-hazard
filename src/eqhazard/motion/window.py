# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Tapering and windowing of acceleration records: cosine taper, time window, zero padding.

Governing equations (contract phase-01)
    E1: ``mask[k] = k < n_valid``.
    E4 (cosine taper, Harris 1978): for ``0 <= k < n_start`` the weight is ``w_k = (1 - cos(pi k / n_start)) / 2``;
    for ``0 <= j < n_end`` the weight is ``w_{n_valid - 1 - j} = (1 - cos(pi j / n_end)) / 2``; ``w = 1`` elsewhere on
    the valid region and ``w = 0`` on padding. The two ramps do not overlap because ``n_start + n_end <= n_valid``.
    ``TimeWindow`` keeps samples ``start .. start + length - 1`` (static indices) and sets
    ``n_valid' = clip(n_valid - start, 0, length)``. ``ZeroPad`` prepends ``before`` and appends ``after`` zero samples:
    capacity ``capacity + before + after`` and ``n_valid' = n_valid + before + after``.
Design accuracy
    ``TimeWindow`` and ``ZeroPad`` are exact selections (no arithmetic on valid samples). ``CosineTaper`` is one
    multiplication per sample by a weight with relative error of a few units of round-off (``cos`` evaluation).
AD modes and non-smooth points
    All three are linear in ``acc`` (``jvp`` and ``vjp``). No non-smooth points: window edges and ramps are static
    sample indices, and the weights do not depend on ``acc``.
Invariants
    ``provenance_propagation``. Padding is written as exact zeros and is read only through ``jnp.where`` (NaN padding
    cannot leak).
Provenance behaviour
    ``combine(motion.provenance)`` (never constructed by hand); ``source`` gains ``"|<key>"`` via ``step_source``;
    ``config_hash`` is unchanged.
Validity range
    ``CosineTaper``: ``n_start, n_end >= 0`` static and ``n_start + n_end <= n_valid`` (``eqx.error_if``).
    ``TimeWindow``: ``start >= 0``, ``length >= 1`` static and ``start + length <= capacity`` (checked at call time
    against the static capacity). ``ZeroPad``: ``before, after >= 0`` static.
Known limitations
    A taper acts on the valid region only; it does not know about strong-motion duration. Windowing a record to a
    shorter span changes the record (it is not a pure re-labelling of ``n_valid``).

References: Harris, Proc. IEEE 66(1), 1978 (cosine and related tapers).
"""

import dataclasses
from typing import Any, ClassVar, cast

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from eqhazard.core.interfaces import AbstractMotionTransform, ModelEntry, ModelMetadata, Motion
from eqhazard.motion.motion import check_motion, step_source
from eqhazard.motion.provenance import combine

__all__ = ["ENTRIES", "CosineTaper", "TimeWindow", "ZeroPad", "cosine_taper_weights"]

_TAPER_KEY = "motion.window.cosine_taper"
_WINDOW_KEY = "motion.window.time_window"
_PAD_KEY = "motion.window.zero_pad"


def _is_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def cosine_taper_weights(
    n_valid: Int[Array, "*batch"], capacity: int, n_start: int, n_end: int, dtype: Any
) -> Float[Array, "*batch time"]:
    """Return the cosine-taper weights of E4.

    Parameters
    ----------
    n_valid : Array of shape ``(*batch,)``
        Number of valid leading samples per record.
    capacity : int
        Length of the time axis.
    n_start, n_end : int
        Number of samples of the rising and falling ramps, each ``>= 0``; ``n_start + n_end <= n_valid`` is assumed
        (``CosineTaper`` checks it).
    dtype : dtype-like
        Floating dtype of the weights.

    Returns
    -------
    Array of shape ``(*batch, time)``
        ``w`` of E4: ramps at both ends of the valid region, 1 in between, exactly 0 on padding.
    """
    k = jnp.arange(capacity)
    nv = n_valid[..., None]
    kf = k.astype(dtype)
    rise = 0.5 * (1.0 - jnp.cos(jnp.pi * kf / max(n_start, 1)))
    j = nv - 1 - k
    fall = 0.5 * (1.0 - jnp.cos(jnp.pi * j.astype(dtype) / max(n_end, 1)))
    w = jnp.where(k < n_start, rise, jnp.ones_like(rise)) * jnp.where((j >= 0) & (j < n_end), fall, jnp.ones_like(fall))
    return jnp.where(k < nv, w, jnp.zeros_like(w)).astype(dtype)


def _derived(motion: Motion, key: str, acc: Array, n_valid: Array | None = None) -> Motion:
    """Return ``motion`` with new ``acc`` (and ``n_valid``), provenance by ``combine`` and the step recorded."""
    return dataclasses.replace(
        motion,
        acc=acc,
        n_valid=motion.n_valid if n_valid is None else n_valid,
        provenance=combine(motion.provenance),
        source=step_source(motion, key),
    )


class CosineTaper(AbstractMotionTransform):
    """Final. Multiply each record by the cosine-taper weights of E4.

    Parameters
    ----------
    n_start, n_end : int
        Static ramp lengths in samples at the start and the end of the valid region, each ``>= 0``.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_TAPER_KEY,
        name="Cosine taper",
        # why: no DOI is confirmed by the auditor yet; Harris 1978 is cited by journal in NOTICE (contract sec. 5)
        references=(),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(),
        invariants=frozenset({"provenance_propagation"}),
        family="transform",
    )
    n_start: int = eqx.field(static=True)
    n_end: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static ramp lengths.

        Raises
        ------
        ValueError
            If ``n_start`` or ``n_end`` is not a non-negative integer.
        """
        if not (_is_int(self.n_start) and _is_int(self.n_end) and self.n_start >= 0 and self.n_end >= 0):
            raise ValueError(f"n_start and n_end must be integers >= 0, got {self.n_start!r}, {self.n_end!r}")

    def __call__(self, motion: Motion) -> Motion:
        """Taper the valid region of each component.

        Parameters
        ----------
        motion : Motion
            Input record; ``acc`` in ``motion.units``.

        Returns
        -------
        Motion
            ``w * acc`` with ``w`` of E4 (padding exactly 0); ``n_valid`` unchanged; provenance
            ``combine(motion.provenance)``.

        Raises
        ------
        EquinoxRuntimeError
            If a record has ``n_valid < n_start + n_end``.
        """
        check_motion(motion)
        w = cosine_taper_weights(motion.n_valid, motion.acc.shape[-1], self.n_start, self.n_end, motion.acc.dtype)
        masked = jnp.where(motion.mask[..., None, :], motion.acc, 0)
        msg = "cosine taper: n_start + n_end exceeds n_valid"
        acc = cast(Array, eqx.error_if(masked, jnp.any(motion.n_valid < self.n_start + self.n_end), msg))
        return _derived(motion, _TAPER_KEY, acc * w[..., None, :])


class TimeWindow(AbstractMotionTransform):
    """Final. Keep samples ``start .. start + length - 1`` of each record.

    Parameters
    ----------
    start : int
        Static index of the first kept sample, ``>= 0``.
    length : int
        Static number of kept samples (the new capacity), ``>= 1``.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_WINDOW_KEY,
        name="Time window",
        references=(),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(),
        invariants=frozenset({"provenance_propagation"}),
        family="transform",
    )
    start: int = eqx.field(static=True)
    length: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static window.

        Raises
        ------
        ValueError
            If ``start`` is not an integer ``>= 0`` or ``length`` is not an integer ``>= 1``.
        """
        if not (_is_int(self.start) and _is_int(self.length) and self.start >= 0 and self.length >= 1):
            raise ValueError(f"need integer start >= 0 and length >= 1, got {self.start!r}, {self.length!r}")

    def __call__(self, motion: Motion) -> Motion:
        """Cut the window out of each record.

        Parameters
        ----------
        motion : Motion
            Input record; ``acc`` in ``motion.units``.

        Returns
        -------
        Motion
            ``acc[..., start : start + length]`` with padding exactly 0; ``n_valid' = clip(n_valid - start, 0,
            length)``; provenance ``combine(motion.provenance)``.

        Raises
        ------
        ValueError
            If ``start + length`` exceeds the capacity of ``motion``.
        """
        check_motion(motion)
        capacity = motion.acc.shape[-1]
        if self.start + self.length > capacity:
            raise ValueError(f"window [{self.start}, {self.start + self.length}) exceeds capacity {capacity}")
        n_valid = jnp.clip(motion.n_valid - self.start, 0, self.length).astype(motion.n_valid.dtype)
        cut = jnp.where(motion.mask[..., None, :], motion.acc, 0)[..., self.start : self.start + self.length]
        keep = (jnp.arange(self.length) < n_valid[..., None])[..., None, :]
        return _derived(motion, _WINDOW_KEY, jnp.where(keep, cut, 0), n_valid)


class ZeroPad(AbstractMotionTransform):
    """Final. Prepend ``before`` and append ``after`` zero samples to each record.

    Parameters
    ----------
    before, after : int
        Static numbers of zero samples added at the start and at the end of the valid region, each ``>= 0``.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_PAD_KEY,
        name="Zero padding",
        references=(),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(),
        invariants=frozenset({"provenance_propagation"}),
        family="transform",
    )
    before: int = eqx.field(static=True)
    after: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static pad lengths.

        Raises
        ------
        ValueError
            If ``before`` or ``after`` is not a non-negative integer.
        """
        if not (_is_int(self.before) and _is_int(self.after) and self.before >= 0 and self.after >= 0):
            raise ValueError(f"before and after must be integers >= 0, got {self.before!r}, {self.after!r}")

    def __call__(self, motion: Motion) -> Motion:
        """Pad each record with zeros.

        Parameters
        ----------
        motion : Motion
            Input record; ``acc`` in ``motion.units``.

        Returns
        -------
        Motion
            Capacity ``capacity + before + after``, ``n_valid + before + after`` valid samples, padding exactly 0;
            provenance ``combine(motion.provenance)``.
        """
        check_motion(motion)
        pad = [(0, 0)] * (motion.acc.ndim - 1) + [(self.before, self.after)]
        acc = jnp.pad(jnp.where(motion.mask[..., None, :], motion.acc, 0), pad)
        n_valid = (motion.n_valid + (self.before + self.after)).astype(motion.n_valid.dtype)
        return _derived(motion, _PAD_KEY, acc, n_valid)


def _smoke_case() -> dict[str, Any]:
    from eqhazard.testing.invariants import ProvenanceCase  # lazy: library modules never import testing at top level
    from eqhazard.testing.motions import harmonic

    return {"provenance_propagation": ProvenanceCase(harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=64), combine)}


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(CosineTaper.metadata, factory=lambda: CosineTaper(n_start=8, n_end=8), smoke_case=_smoke_case),
    ModelEntry(TimeWindow.metadata, factory=lambda: TimeWindow(start=4, length=32), smoke_case=_smoke_case),
    ModelEntry(ZeroPad.metadata, factory=lambda: ZeroPad(before=4, after=4), smoke_case=_smoke_case),
)
