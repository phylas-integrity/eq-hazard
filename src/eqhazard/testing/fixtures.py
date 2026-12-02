# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Toy models that exercise the core interfaces and the invariant catalog in harness tests.

These are test fixtures, not hazard models: they are not in ``eqhazard.registry.ALL`` (the class hierarchy
test exempts ``eqhazard.testing``) and none of them encodes a published coefficient. Their numbers are
arbitrary and their formulas are the simplest ones that satisfy the invariants they claim.

Governing equations
    ``ScaleTransform``  ``a -> c a``; scale_factor -> c scale_factor.
    ``ToyIM``           entries ``RotD50_peak`` (median over angles of max_t |a1 cos th + a2 sin th|),
                        ``RotD100_peak`` (maximum over the same angles) and ``energy = sum(a1^2 + a2^2) dt``
                        with th = 0, 1, ..., 179 degrees. Homogeneity degrees (1, 1, 2).
    ``ToyGMM``          ``mean_ln = M - ln(1 + Rrup) - ln(1 + T)``; ``sigma = sqrt(tau^2 + phi^2)``.
    ``ToyCorrelation``  ``rho = exp(-|ln t1 - ln t2|)`` (exponential kernel in log period; positive definite).
Design accuracy
    Exact (closed forms), round-off only.
AD modes and non-smooth points
    ``ToyIM`` peaks and medians are non-smooth (max, median); the others are smooth.
Invariants
    Declared in each class ``metadata``; exercised by ``HARNESS_ENTRIES`` smoke cases.
Provenance behaviour
    ``ScaleTransform`` returns ``after_scaling(tag)``; it never lowers the synthetic rank.
Validity range
    ``ToyIM`` needs one or two horizontal components (one is padded with a zero second component).
Known limitations
    Fixtures only; never register them in ``eqhazard.registry.ALL``.
"""

import math
from typing import Any, ClassVar

import jax.numpy as jnp
from jaxtyping import Array, Float

from eqhazard.core.interfaces import (
    AbstractCorrelationModel,
    AbstractGroundMotionModel,
    AbstractIntensityMeasure,
    AbstractMotionTransform,
    GMMPrediction,
    IMSpec,
    IMVector,
    ModelEntry,
    ModelMetadata,
    Motion,
    RuptureContext,
    ScalarF,
    SiteContext,
)
from eqhazard.motion.provenance import after_scaling
from eqhazard.testing import invariants as inv
from eqhazard.testing.motions import harmonic, stack_components

__all__ = [
    "HARNESS_ENTRIES",
    "ScaleTransform",
    "ToyCorrelation",
    "ToyGMM",
    "ToyIM",
    "toy_rupture",
    "toy_site",
]

_N_ANGLES = 180


class ScaleTransform(AbstractMotionTransform):
    """Final. Multiply a motion by a constant factor.

    Parameters
    ----------
    factor : scalar Array
        Amplitude factor (dimensionless).
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="toy.scale",
        name="Toy amplitude scaling",
        ad_modes=frozenset({"jvp", "vjp"}),
        invariants=frozenset({"provenance_propagation"}),
        family="transform",
    )
    factor: Float[Array, ""]

    def __call__(self, motion: Motion) -> Motion:
        """Scale ``motion`` by ``factor``.

        Parameters
        ----------
        motion : Motion
            Input record (m/s^2).

        Returns
        -------
        Motion
            Scaled record with provenance ``after_scaling(motion.provenance)``.
        """
        return Motion(
            acc=self.factor * motion.acc,
            dt=motion.dt,
            n_valid=motion.n_valid,
            scale_factor=self.factor * motion.scale_factor,
            components=motion.components,
            units=motion.units,
            provenance=after_scaling(motion.provenance),
            source=motion.source,
            event=motion.event,
            station=motion.station,
            distances=motion.distances,
            config_hash=motion.config_hash,
        )


class ToyIM(AbstractIntensityMeasure):
    """Final. Peak RotD50, RotD100 and energy of a horizontal pair (``periods`` and ``damping`` unused)."""

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="toy.im",
        name="Toy peak and energy measures",
        non_smooth=("max over time and angle", "median over angle"),
        invariants=frozenset({"amplitude_linearity", "rotation_invariance", "time_shift_invariance"}),
        family="im",
    )

    def __call__(self, motion: Motion, *, periods: Float[Array, " period"], damping: ScalarF) -> IMVector:
        """Compute the three toy measures.

        Parameters
        ----------
        motion : Motion
            Record with one or two components (m/s^2).
        periods : Array of shape ``(period,)``
            Ignored (kept for the interface).
        damping : float or scalar Array
            Ignored (kept for the interface).

        Returns
        -------
        IMVector
            Values ``(RotD50_peak, RotD100_peak, energy)`` with degrees ``(1, 1, 2)``.
        """
        acc = jnp.where(motion.mask[..., None, :], motion.acc, 0.0)
        a1 = acc[..., 0, :]
        a2 = acc[..., 1, :] if acc.shape[-2] > 1 else jnp.zeros_like(a1)
        th = jnp.arange(_N_ANGLES, dtype=acc.dtype) * (jnp.pi / _N_ANGLES)
        proj = a1[..., None, :] * jnp.cos(th)[:, None] + a2[..., None, :] * jnp.sin(th)[:, None]
        peaks = jnp.max(jnp.abs(proj), axis=-1)
        energy = jnp.sum(a1**2 + a2**2, axis=-1) * motion.dt
        values = jnp.stack([jnp.median(peaks, axis=-1), jnp.max(peaks, axis=-1), energy], axis=-1)
        return IMVector(
            values=values,
            periods=jnp.zeros(3, dtype=acc.dtype),
            names=("RotD50_peak", "RotD100_peak", "energy"),
            units=("m/s^2", "m/s^2", "m^2/s^3"),
            degrees=(1, 1, 2),
        )


class ToyGMM(AbstractGroundMotionModel):
    """Final. A non-physical ground-motion model with prescribed standard deviations.

    Parameters
    ----------
    tau, phi : scalar Array
        Between- and within-event standard deviations (ln units), arbitrary fixture values.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="toy.gmm",
        name="Toy ground-motion model",
        ad_modes=frozenset({"jvp", "vjp"}),
        invariants=frozenset({"sigma_positive", "sigma_decomposition"}),
        family="gmm",
    )
    tau: Float[Array, ""]
    phi: Float[Array, ""]

    def predict(self, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> GMMPrediction:
        """Predict a placeholder ln SA and the prescribed sigmas.

        Parameters
        ----------
        rupture : RuptureContext
            Scenario ruptures (km).
        site : SiteContext
            Sites (unused).
        im : IMSpec
            Periods [s].

        Returns
        -------
        GMMPrediction
            Arrays of shape ``(scenario, period)``.
        """
        del site
        mean = rupture.magnitude[:, None] - jnp.log1p(rupture.rrup)[:, None] - jnp.log1p(im.periods)[None, :]
        shape = mean.shape
        tau = jnp.full(shape, self.tau)
        phi = jnp.full(shape, self.phi)
        return GMMPrediction(mean_ln=mean, tau=tau, phi=phi, sigma=jnp.sqrt(tau**2 + phi**2))


class ToyCorrelation(AbstractCorrelationModel):
    """Final. Exponential correlation kernel in log period."""

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="toy.correlation",
        name="Toy log-period correlation",
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=("t1 == t2 (absolute value)",),
        invariants=frozenset({"covariance_psd"}),
        family="correlation",
    )

    def rho(self, t1: Float[Array, "..."], t2: Float[Array, "..."]) -> Float[Array, "..."]:
        """Return ``exp(-|ln t1 - ln t2|)``.

        Parameters
        ----------
        t1, t2 : Array
            Periods [s] (positive); broadcast against each other.

        Returns
        -------
        Array
            Correlation in ``(0, 1]``.
        """
        return jnp.exp(-jnp.abs(jnp.log(t1) - jnp.log(t2)))


def toy_rupture(n: int) -> RuptureContext:
    """Return ``n`` arbitrary but well-formed scenarios (``rjb <= rrup``; ``rx`` of both signs).

    Parameters
    ----------
    n : int
        Number of scenarios.

    Returns
    -------
    RuptureContext
        Fixture geometry (km, degrees).
    """
    k = jnp.arange(n, dtype=jnp.result_type(float))
    rrup = 5.0 + 3.0 * k
    return RuptureContext(
        magnitude=6.0 + 0.1 * k,
        rake=jnp.zeros(n),
        dip=jnp.full(n, 90.0),
        ztor=jnp.zeros(n),
        width=jnp.full(n, 12.0),
        rjb=0.8 * rrup,
        rrup=rrup,
        rx=jnp.where(k % 2 == 0, 1.0, -1.0) * (1.0 + k),
    )


def toy_site(n: int) -> SiteContext:
    """Return ``n`` arbitrary well-formed sites.

    Parameters
    ----------
    n : int
        Number of sites.

    Returns
    -------
    SiteContext
        Fixture site conditions (m/s, km).
    """
    k = jnp.arange(n, dtype=jnp.result_type(float))
    return SiteContext(vs30=300.0 + 50.0 * k, z1p0=0.1 + 0.0 * k, z2p5=1.0 + 0.0 * k)


def _pair() -> Motion:
    a = harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=200)
    b = harmonic(amplitude=0.5, frequency=3.0, dt=0.01, n=200)
    return stack_components(a, b)


def _im_case() -> inv.IMCase:
    return inv.IMCase(motion=_pair(), periods=jnp.asarray([0.5, 1.0]), damping=0.05)


def _im_cases() -> dict[str, Any]:
    base = _im_case()
    return {
        "amplitude_linearity": base,
        "rotation_invariance": inv.RotationCase(base, angle=math.pi / 6.0),
        "time_shift_invariance": inv.TimeShiftCase(base, n_pad=17),
    }


def _gmm_cases() -> dict[str, Any]:
    case = inv.GMMCase(
        rupture=toy_rupture(4),
        site=toy_site(4),
        im=IMSpec(periods=jnp.asarray([0.1, 1.0, 3.0]), damping=jnp.asarray(0.05)),
    )
    return {"sigma_positive": case, "sigma_decomposition": case}


def _corr_cases() -> dict[str, Any]:
    t = jnp.asarray([0.1, 0.3, 1.0, 3.0])
    return {"covariance_psd": ToyCorrelation().rho(t[:, None], t[None, :])}


HARNESS_ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(
        ScaleTransform.metadata,
        factory=lambda: ScaleTransform(factor=jnp.asarray(-2.0)),
        smoke_case=lambda: {"provenance_propagation": inv.ProvenanceCase(_pair(), after_scaling)},
    ),
    ModelEntry(ToyIM.metadata, factory=ToyIM, smoke_case=_im_cases),
    ModelEntry(
        ToyGMM.metadata,
        factory=lambda: ToyGMM(tau=jnp.asarray(0.3), phi=jnp.asarray(0.4)),
        smoke_case=_gmm_cases,
    ),
    ModelEntry(ToyCorrelation.metadata, factory=ToyCorrelation, smoke_case=_corr_cases),
)
