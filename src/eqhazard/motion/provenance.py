"""Provenance tags for ground motions and their combination rules.

Governing equations
    None. The tags form a totally ordered "distance from measurement" scale, and ``combine`` is the
    maximum on that scale. Order (least to most synthetic): ``MEASURED`` < ``SCALED_MEASURED`` <
    ``SPECTRALLY_MATCHED`` < ``SYNTHETIC_PHYSICS`` < ``SYNTHETIC_STOCHASTIC``.
Design accuracy
    Exact (discrete labels).
AD modes and non-smooth points
    Not differentiable; tags are static metadata that never enter a traced computation.
Invariants
    ``combine`` is idempotent, commutative and associative; ``combine(t, ...)`` is never less synthetic
    than any argument, so a transform can never launder a synthetic motion into a measured one
    (KICKOFF non-negotiable 5). Checked by ``eqhazard.testing.invariants.CATALOG["provenance_propagation"]``.
Provenance behaviour
    Documented mixed-suite results (``combine`` of the listed tags):

    - MEASURED + SCALED_MEASURED gives SCALED_MEASURED.
    - MEASURED or SCALED_MEASURED + SPECTRALLY_MATCHED gives SPECTRALLY_MATCHED.
    - any non-synthetic tag + SYNTHETIC_PHYSICS gives SYNTHETIC_PHYSICS.
    - SYNTHETIC_PHYSICS + SYNTHETIC_STOCHASTIC gives SYNTHETIC_STOCHASTIC.
    - any tag + SYNTHETIC_STOCHASTIC gives SYNTHETIC_STOCHASTIC.

    ``after_scaling`` maps ``MEASURED`` to ``SCALED_MEASURED`` and leaves every other tag unchanged.
    A suite reports its mix with ``mix`` (tag name to count); it never collapses a mixed suite to one label.
Validity range
    Not applicable.
Known limitations
    Spectral matching of a synthetic motion stays synthetic (the maximum rule); the tag does not record the
    chain of transforms, only the least-measured link. ``Motion.source`` and ``config_hash`` carry the rest.

Only this module, the readers (``eqhazard.io``) and the generators (``eqhazard.stochastic``,
``eqhazard.physics``, ``eqhazard.testing.motions``) construct provenance values; everything else obtains
one through ``combine`` or ``after_scaling``.
"""

import enum
from collections import Counter
from collections.abc import Iterable

__all__ = ["Provenance", "after_scaling", "combine", "mix", "rank"]


class Provenance(enum.Enum):
    """Origin of a ground motion, ordered from measured to most synthetic."""

    MEASURED = "MEASURED"
    SCALED_MEASURED = "SCALED_MEASURED"
    SPECTRALLY_MATCHED = "SPECTRALLY_MATCHED"
    SYNTHETIC_PHYSICS = "SYNTHETIC_PHYSICS"
    SYNTHETIC_STOCHASTIC = "SYNTHETIC_STOCHASTIC"


_ORDER: tuple[Provenance, ...] = (
    Provenance.MEASURED,
    Provenance.SCALED_MEASURED,
    Provenance.SPECTRALLY_MATCHED,
    Provenance.SYNTHETIC_PHYSICS,
    Provenance.SYNTHETIC_STOCHASTIC,
)


def rank(tag: Provenance) -> int:
    """Return the position of ``tag`` on the measured-to-synthetic scale.

    Parameters
    ----------
    tag : Provenance
        Provenance tag.

    Returns
    -------
    int
        0 for ``MEASURED`` up to 4 for ``SYNTHETIC_STOCHASTIC``.
    """
    return _ORDER.index(tag)


def combine(*tags: Provenance) -> Provenance:
    """Return the provenance of an object derived from inputs with the given tags.

    Parameters
    ----------
    *tags : Provenance
        Tags of every input; at least one.

    Returns
    -------
    Provenance
        The most synthetic of ``tags`` (see the module docstring for the mixed-suite results).

    Raises
    ------
    ValueError
        If no tag is given.
    TypeError
        If an argument is not a ``Provenance``.
    """
    if not tags:
        raise ValueError("combine() needs at least one provenance tag")
    for t in tags:
        if not isinstance(t, Provenance):  # pyright: ignore[reportUnnecessaryIsInstance]  # why: runtime guard
            raise TypeError(f"combine() expects Provenance, got {type(t).__name__}")
    return max(tags, key=rank)


def after_scaling(tag: Provenance) -> Provenance:
    """Return the tag of a motion after amplitude scaling.

    Parameters
    ----------
    tag : Provenance
        Tag of the input motion.

    Returns
    -------
    Provenance
        ``SCALED_MEASURED`` for ``MEASURED``; every other tag is returned unchanged.
    """
    return Provenance.SCALED_MEASURED if tag is Provenance.MEASURED else tag


def mix(tags: Iterable[Provenance]) -> dict[str, int]:
    """Return the number of motions per tag, in scale order, omitting absent tags.

    Parameters
    ----------
    tags : iterable of Provenance
        One tag per motion.

    Returns
    -------
    dict of str to int
        ``{tag.name: count}`` for every tag that occurs.
    """
    counts = Counter(tags)
    return {t.name: counts[t] for t in _ORDER if counts[t] > 0}
