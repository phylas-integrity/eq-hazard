# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Polynomial baseline correction of acceleration records (acceleration domain only).

Governing equations (contract phase-01)
    E1: ``mask[k] = k < n_valid``.
    E2: on the valid samples ``x_k = 2 k / (n_valid - 1) - 1`` (``x = 0`` when ``n_valid = 1``). Basis: Legendre
    polynomials by the three-term recurrence ``P_0 = 1``, ``P_1 = x``, ``(j + 1) P_{j+1} = (2 j + 1) x P_j - j P_{j-1}``
    (Abramowitz and Stegun 1964, eq. 22.7.10). Weighted design matrix ``V[k, j] = mask[k] P_j(x_k)``,
    ``j = 0 .. degree``. Trend ``= Q Q^T a_masked`` with ``V = Q R`` (Householder QR, ``jnp.linalg.qr``, reduced; Golub
    and Van Loan 2013, Ch. 5). Output ``a - trend`` on valid samples, 0 on padding. Never the normal equations.
    E3 (used by the verification tier): a signal ``s = Delta^m g`` with ``g`` zero on the first and last ``m`` samples
    has vanishing discrete moments 0 .. m - 1, so it is orthogonal to the fitted space for ``m = degree + 1`` and is
    left unchanged.
Design accuracy
    The operator is an orthogonal projection computed in floating point. It removes polynomials of degree
    <= ``degree`` in time to round-off, ``max|B(p)| <= C gamma_n max|p|`` with ``n = 4 (degree + 1) n_valid`` operations
    (Higham 2002, Sec. 5.1; tolerance helper ``eqhazard.testing.tolerances.assert_roundoff``). The Legendre basis keeps
    ``V`` well conditioned for the allowed degrees (``degree <= 10``).
AD modes and non-smooth points
    Linear in ``acc`` (``jvp`` and ``vjp``); the design matrix does not depend on ``acc``, so QR is never
    differentiated.
    No non-smooth points.
Invariants
    ``provenance_propagation``. The output is the orthogonal complement of the fitted space, so applying the
    transform twice equals applying it once to round-off (idempotency), and padding is written as exact zeros.
Provenance behaviour
    ``combine(motion.provenance)`` (never constructed by hand); ``source`` gains ``"|motion.baseline.polynomial"`` via
    ``step_source``; ``config_hash`` is unchanged.
Validity range
    ``0 <= degree <= 10`` (static, ``ValueError`` otherwise); at least ``degree + 1`` valid samples per record
    (checked with ``eqx.error_if``, since ``n_valid`` is traced).
Known limitations
    Fits in the acceleration domain only (velocity-domain fitting as in Boore and Bommer 2005 is Phase 02 business).
    The fit spans the whole valid record; a record shorter than ``degree + 1`` samples is rejected.

References: Boore, Bull. Seismol. Soc. Am. 91(5), 2001; Boore and Bommer, Soil Dyn. Earthq. Eng. 25(2), 2005.
"""

import dataclasses
from typing import Any, ClassVar, cast

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from eqhazard.core.interfaces import AbstractMotionTransform, ModelEntry, ModelMetadata, Motion, ValidityRange
from eqhazard.motion.motion import check_motion, step_source
from eqhazard.motion.provenance import combine

__all__ = ["ENTRIES", "PolynomialBaseline", "polynomial_trend"]

MAX_DEGREE = 10
_KEY = "motion.baseline.polynomial"


def _design(
    n_valid: Int[Array, "*batch"], capacity: int, degree: int, dtype: Any
) -> Float[Array, "*batch time degree1"]:
    """Return the masked Legendre design matrix ``V[k, j] = mask[k] P_j(x_k)`` of E2 (dtype ``dtype``)."""
    k = jnp.arange(capacity, dtype=dtype)
    nv = n_valid[..., None]
    span = jnp.maximum(nv - 1, 1).astype(dtype)
    x = jnp.where(nv > 1, 2.0 * k / span - 1.0, 0.0).astype(dtype)
    cols = [jnp.ones_like(x), x]
    for j in range(1, degree):
        cols.append(((2 * j + 1) * x * cols[j] - j * cols[j - 1]) / (j + 1))
    mask = jnp.arange(capacity) < nv
    return jnp.where(mask[..., None], jnp.stack(cols[: degree + 1], axis=-1), 0)


def polynomial_trend(
    acc: Float[Array, "*batch component time"], n_valid: Int[Array, "*batch"], degree: int
) -> Float[Array, "*batch component time"]:
    """Return the least-squares polynomial trend of E2 (Legendre basis, Householder QR) of the valid samples.

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Acceleration; samples at ``k >= n_valid`` are read only through ``jnp.where`` (NaN padding cannot leak).
    n_valid : Array of shape ``(*batch,)``
        Number of valid leading samples; at least ``degree + 1`` (``eqx.error_if``).
    degree : int
        Polynomial degree, ``0 <= degree <= 10``.

    Returns
    -------
    Array of shape ``(*batch, component, time)``
        ``Q Q^T a_masked`` in the dtype of ``acc``, exactly 0 on padding.

    Raises
    ------
    ValueError
        If ``degree`` is outside ``[0, 10]``.
    """
    if isinstance(degree, bool) or not 0 <= degree <= MAX_DEGREE:
        raise ValueError(f"degree must be an integer in [0, {MAX_DEGREE}], got {degree!r}")
    capacity = acc.shape[-1]
    mask = (jnp.arange(capacity) < n_valid[..., None])[..., None, :]
    masked = jnp.where(mask, acc, 0)
    msg = "polynomial baseline: n_valid must be at least degree + 1"
    a = cast(Array, eqx.error_if(masked, jnp.any(n_valid < degree + 1), msg))
    q, _ = jnp.linalg.qr(_design(n_valid, capacity, degree, acc.dtype), mode="reduced")
    coef = jnp.einsum("...tj,...ct->...cj", q, a)
    return jnp.where(mask, jnp.einsum("...tj,...cj->...ct", q, coef), 0)


class PolynomialBaseline(AbstractMotionTransform):
    """Final. Remove the least-squares polynomial trend of degree ``degree`` from every component (E2).

    Parameters
    ----------
    degree : int
        Static polynomial degree, ``0 <= degree <= 10``. Degree 0 removes the mean.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_KEY,
        name="Polynomial baseline correction (Legendre QR)",
        # why: no DOI is confirmed by the auditor yet; sources are cited by journal in NOTICE (contract sec. 5)
        references=(),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(),
        invariants=frozenset({"provenance_propagation"}),
        validity=(ValidityRange("degree", 0.0, float(MAX_DEGREE), "1"),),
        family="transform",
    )
    degree: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static degree.

        Raises
        ------
        ValueError
            If ``degree`` is outside ``[0, 10]`` or is a ``bool`` (a non-``int`` raises
            ``TypeError`` from the type hook).
        """
        if isinstance(self.degree, bool) or not 0 <= self.degree <= MAX_DEGREE:
            raise ValueError(f"degree must be an integer in [0, {MAX_DEGREE}], got {self.degree!r}")

    def __call__(self, motion: Motion) -> Motion:
        """Subtract the polynomial trend of each component over the valid samples.

        Parameters
        ----------
        motion : Motion
            Input record; ``acc`` in ``motion.units``, ``dt`` in s.

        Returns
        -------
        Motion
            ``a - trend`` on valid samples and exactly 0 on padding; ``n_valid`` unchanged; provenance
            ``combine(motion.provenance)``; ``source`` extended by ``"|motion.baseline.polynomial"``.

        Raises
        ------
        EquinoxRuntimeError
            If a record has fewer than ``degree + 1`` valid samples.
        """
        check_motion(motion)
        trend = polynomial_trend(motion.acc, motion.n_valid, self.degree)
        acc = jnp.where(motion.mask[..., None, :], motion.acc - trend, 0)
        return dataclasses.replace(
            motion, acc=acc, provenance=combine(motion.provenance), source=step_source(motion, _KEY)
        )


def _smoke_case() -> dict[str, Any]:
    from eqhazard.testing.invariants import ProvenanceCase  # lazy: library modules never import testing at top level
    from eqhazard.testing.motions import harmonic

    return {"provenance_propagation": ProvenanceCase(harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=64), combine)}


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(
        PolynomialBaseline.metadata,
        factory=lambda: PolynomialBaseline(degree=2),
        smoke_case=_smoke_case,
    ),
)
