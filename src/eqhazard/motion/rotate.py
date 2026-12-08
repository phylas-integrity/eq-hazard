# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Rotation of the horizontal pair of a ground motion (contract phase-01, section 2.5, equation E5).

Governing equations
    E5 (convention of ``eqhazard.testing.invariants.rotate_pair``)::

        a1' =  cos(theta) a1 + sin(theta) a2
        a2' = -sin(theta) a1 + cos(theta) a2

    for the first two components; components 2 and beyond are unchanged. ``theta`` is in rad.
Design accuracy
    Round-off only: each output sample is two products and one sum, so ``n_ops = 4`` bounds the defect against the
    closed form, and ``R(-theta) R(theta) = I`` holds to ``n_ops = 8`` (measured defect over tolerance 0.026 in
    float32 and float64, over theta = 2 pi j / 360 and 200 Hypothesis records).
AD modes and non-smooth points
    ``jvp`` and ``vjp`` in ``acc`` and in ``angle``. No non-smooth points.
Invariants
    ``provenance_propagation``. The map is orthogonal, so it preserves the Euclidean norm of the pair at each time.
Provenance behaviour
    ``combine(motion.provenance)``; ``source`` gains ``"|motion.rotate.pair"``; ``config_hash`` unchanged.
Validity range
    At least two components; any real ``angle``. Component names are not changed (the caller renames them when the
    angle turns "H1", "H2" into another pair of axes).
Known limitations
    Only the first two components are rotated. Samples at index ``>= n_valid`` are read through ``jnp.where`` and
    written as zeros.

References
----------
Boore, D. M., Watson-Lamprey, J. and Abrahamson, N. A. (2006), Bull. Seismol. Soc. Am. 96(4); Boore, D. M. (2010),
Bull. Seismol. Soc. Am. 100(4). DOIs are confirmed by the provenance auditor and recorded in NOTICE; until then
``ModelMetadata.references`` stays empty.
"""

from typing import Any, ClassVar

import jax.numpy as jnp
from jaxtyping import Array, Float

from eqhazard.core.interfaces import AbstractMotionTransform, ModelEntry, ModelMetadata, Motion
from eqhazard.motion.motion import check_motion, masked_acc, step_source
from eqhazard.motion.provenance import combine

__all__ = ["ENTRIES", "RotatePair", "rotate_components"]

_KEY = "motion.rotate.pair"


def rotate_components(
    acc: Float[Array, "*batch component time"], angle: Float[Array, ""] | float
) -> Float[Array, "*batch component time"]:
    """Rotate the first two components by ``angle`` (E5).

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Acceleration [m/s^2] with at least two components.
    angle : float or scalar Array
        Rotation angle [rad]; cast to ``acc.dtype``.

    Returns
    -------
    Array of shape ``(*batch, component, time)``
        ``a1' = cos a1 + sin a2``, ``a2' = -sin a1 + cos a2``; other components unchanged; dtype of ``acc``.

    Raises
    ------
    ValueError
        If ``acc`` has fewer than two components.
    """
    if acc.shape[-2] < 2:
        raise ValueError(f"rotation needs at least two components, got {acc.shape[-2]}")
    theta = jnp.asarray(angle, dtype=acc.dtype)
    c, s = jnp.cos(theta), jnp.sin(theta)
    a1, a2 = acc[..., 0, :], acc[..., 1, :]
    pair = jnp.stack([c * a1 + s * a2, -s * a1 + c * a2], axis=-2)
    return jnp.concatenate([pair, acc[..., 2:, :]], axis=-2)


class RotatePair(AbstractMotionTransform):
    """Final. Rotate the first two components of a motion by ``angle`` (E5).

    Parameters
    ----------
    angle : scalar Array
        Rotation angle [rad], traced (differentiable).
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_KEY,
        name="Horizontal pair rotation",
        references=(),  # why: DOIs are confirmed by the provenance auditor first (contract section 5)
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(),
        invariants=frozenset({"provenance_propagation"}),
        family="transform",
        dtypes_verified=frozenset({"float32", "float64"}),
    )
    angle: Float[Array, ""]

    def __check_init__(self) -> None:
        """Reject a non-scalar ``angle``.

        Raises
        ------
        ValueError
            If ``angle`` is not a scalar.
        """
        if jnp.shape(self.angle) != ():
            raise ValueError(f"angle must be a scalar, got shape {jnp.shape(self.angle)}")

    def __call__(self, motion: Motion) -> Motion:
        """Rotate the first two components of ``motion``.

        Parameters
        ----------
        motion : Motion
            Input record, acceleration in m/s^2, at least two components.

        Returns
        -------
        Motion
            Rotated record with zeros at padded samples; provenance ``combine(motion.provenance)``.

        Raises
        ------
        ValueError
            If the record is invalid or has fewer than two components.
        """
        check_motion(motion)
        acc = rotate_components(masked_acc(motion), self.angle)
        return Motion(
            acc=acc,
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


def _smoke_case() -> dict[str, Any]:
    from eqhazard.testing.invariants import ProvenanceCase  # lazy: library modules never import testing at load
    from eqhazard.testing.motions import harmonic, stack_components

    pair = stack_components(
        harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=128), harmonic(amplitude=0.5, frequency=3.0, dt=0.01, n=128)
    )
    return {"provenance_propagation": ProvenanceCase(motion=pair, effect=combine)}


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(
        metadata=RotatePair.metadata, factory=lambda: RotatePair(angle=jnp.asarray(0.3)), smoke_case=_smoke_case
    ),
)
