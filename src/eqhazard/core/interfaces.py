# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Abstract interfaces and data classes for eq-hazard (KICKOFF Appendix D1).

Rule: every class is either abstract (has abstract methods or attributes) or final (never
subclassed). Concrete methods are never overridden. Share code by composition. The rule is enforced by
``tests/unit/core/test_class_hierarchy.py``.

Governing equations
    None; this module only declares signatures. Equations live in the implementing modules.
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Each abstract model class declares ``metadata: ModelMetadata`` (a class-level constant) whose
    ``ad_modes`` and ``non_smooth`` fields state the supported differentiation modes and the points where
    the derivative is undefined. Data classes are pytrees; static configuration is ``eqx.field(static=True)``.
Invariants
    ``Motion`` carries ``acc`` of shape ``(*batch, component, time)`` with ``n_valid`` valid samples per
    record (fixed capacity plus mask); ``GMMPrediction`` carries ``(scenario, period)`` arrays with
    ``sigma^2 = tau^2 + phi^2`` (checked by ``CATALOG["sigma_decomposition"]``).
Provenance behaviour
    ``Motion.provenance`` is static metadata; ``MotionSuite.provenance_mix()`` reports counts per tag and
    never collapses a mixed suite. Transforms derive tags through ``eqhazard.motion.provenance.combine``.
Validity range
    Declared per model in ``ModelMetadata.validity``.
Known limitations
    This module deliberately does not use ``from __future__ import annotations``: Equinox detects
    ``AbstractVar`` and ``AbstractClassVar`` from evaluated annotations only. Units follow
    ``eqhazard.core.units`` (acceleration m/s^2, distance km, rate 1/yr).
"""

import abc
import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, Key

from eqhazard.core.units import ACCELERATION_UNITS
from eqhazard.motion.provenance import Provenance, mix

if TYPE_CHECKING:
    # pyright cannot see through eqx.AbstractClassVar (pyright#4965); Equinox documents this import pattern.
    from typing import ClassVar as AbstractClassVar

    PyTree: TypeAlias = Any
else:
    from equinox import AbstractClassVar
    from jaxtyping import PyTree

ADMode = Literal["none", "jvp", "vjp", "vjp_checkpointed", "vjp_implicit"]
ScalarF: TypeAlias = Float[Array, ""] | float
PRNGKey: TypeAlias = Key[Array, ""]

__all__ = [
    "ADMode",
    "AbstractCorrelationModel",
    "AbstractGroundMotionModel",
    "AbstractHazardCalculator",
    "AbstractIntensityMeasure",
    "AbstractMFD",
    "AbstractMagnitudeScaling",
    "AbstractMotionTransform",
    "AbstractSelector",
    "AbstractSource",
    "AbstractStochasticModel",
    "AbstractTargetSpectrum",
    "Constraint",
    "Deaggregation",
    "GMMPrediction",
    "HazardCurve",
    "IMSpec",
    "IMVector",
    "ModelEntry",
    "ModelMetadata",
    "Motion",
    "MotionSuite",
    "PRNGKey",
    "Provenance",
    "PyTree",
    "RuptureContext",
    "RuptureSet",
    "ScalarF",
    "SiteContext",
    "TargetSpectrum",
    "UniformHazardSpectrum",
    "ValidityRange",
]


# ---------------------------------------------------------------------------------------------------------
# Metadata and registry row
# ---------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True, slots=True)
class ValidityRange:
    """Final. Closed interval of an input over which a model is validated.

    Parameters
    ----------
    name : str
        Input name, e.g. ``"magnitude"``, ``"rrup"``, ``"vs30"``, ``"period"``.
    lo, hi : float
        Inclusive bounds, in ``units``.
    units : str
        Units of the bounds (``eqhazard.core.units`` convention).
    """

    name: str
    lo: float
    hi: float
    units: str = ""

    def __post_init__(self) -> None:
        """Reject an empty interval."""
        if not self.lo <= self.hi:
            raise ValueError(f"validity {self.name}: lo={self.lo} > hi={self.hi}")


@dataclasses.dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Final. Static description of a registered model.

    Parameters
    ----------
    key : str
        Unique registry key.
    name : str
        Human-readable name.
    references : tuple of str
        DOIs of the primary sources of the method.
    ad_modes : frozenset of ADMode
        Differentiation modes the model supports; tests exercise exactly these and assert the others raise.
    non_smooth : tuple of str
        Points or regions where the derivative is undefined or discontinuous (empty if none).
    invariants : frozenset of str
        Names from ``eqhazard.testing.invariants.CATALOG`` the model claims.
    validity : tuple of ValidityRange
        Input ranges over which the model is validated.
    gpl_oracles : tuple of str
        External GPL/AGPL codes used only as subprocess oracles, never as code sources.
    oracles : tuple of str
        Permissively licensed oracles (dev dependency group only).
    family : str
        Family label used by ``registry.select(family=...)``, e.g. ``"gmm"``, ``"im"``.
    dtypes_verified : frozenset of str
        Dtypes the verification tier covers.
    reference_keys : tuple of str
        Reference-registry keys (containers or leaves) the model reads; tests derive their ``reference_blocked``
        marks from their status (IF-3, Phase 03).
    """

    key: str
    name: str
    references: tuple[str, ...] = ()
    ad_modes: frozenset[ADMode] = frozenset()
    non_smooth: tuple[str, ...] = ()
    invariants: frozenset[str] = frozenset()
    validity: tuple[ValidityRange, ...] = ()
    gpl_oracles: tuple[str, ...] = ()
    oracles: tuple[str, ...] = ()
    family: str = ""
    dtypes_verified: frozenset[str] = frozenset({"float64"})
    reference_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject an empty key."""
        if not self.key:
            raise ValueError("ModelMetadata.key must be non-empty")


@dataclasses.dataclass(frozen=True, slots=True)
class ModelEntry:
    """Final. One registry row.

    Parameters
    ----------
    metadata : ModelMetadata
        Static model description.
    factory : callable
        Builds the model instance; takes no arguments.
    smoke_case : callable
        Returns a dict mapping each claimed invariant name to the small CPU case object its checker consumes
        (the case type of each checker is in ``eqhazard.testing.invariants``).
    """

    metadata: ModelMetadata
    factory: Callable[[], Any]
    smoke_case: Callable[[], dict[str, Any]]


# ---------------------------------------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------------------------------------
class Motion(eqx.Module):
    """Final. A (possibly batched) ground-motion record at fixed capacity.

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Acceleration [m/s^2 internally; see ``units``].
    dt : scalar Array
        Sample interval [s].
    n_valid : Array of shape ``(*batch,)``
        Number of valid leading samples per record; samples beyond are padding.
    scale_factor : Array of shape ``(*batch,)``
        Cumulative amplitude scale applied to the source record (1 if unscaled).
    components : tuple of str
        Component names, one per component axis entry.
    units : str
        Acceleration unit of ``acc``.
    provenance : Provenance
        Origin tag (static).
    source : str
        Free-text origin, e.g. ``"analytic:harmonic"``.
    event, station : str
        Event and station identifiers (empty for synthetics).
    distances : tuple of (str, float)
        Named source-to-site distances [km] (empty if unknown).
    config_hash : str
        Hash of the generating configuration (empty for readers).
    """

    acc: Float[Array, "*batch component time"]
    dt: Float[Array, ""]
    n_valid: Int[Array, "*batch"]
    scale_factor: Float[Array, "*batch"]
    components: tuple[str, ...] = eqx.field(static=True)
    units: str = eqx.field(static=True)
    provenance: Provenance = eqx.field(static=True)
    source: str = eqx.field(static=True)
    event: str = eqx.field(static=True, default="")
    station: str = eqx.field(static=True, default="")
    distances: tuple[tuple[str, float], ...] = eqx.field(static=True, default=())
    config_hash: str = eqx.field(static=True, default="")

    def __check_init__(self) -> None:
        """Validate static metadata against the array shapes (IF-1).

        Raises
        ------
        ValueError
            For fewer than two array axes, a component count or name problem (not unique or empty), units outside
            ``eqhazard.core.units.ACCELERATION_UNITS``, ``n_valid`` or ``scale_factor`` shapes different from the
            batch shape ``acc.shape[:-2]``, or a ``dt`` that is not a scalar.
        TypeError
            If ``provenance`` is not a ``Provenance``.
        """
        if self.acc.ndim < 2:
            raise ValueError(f"acc needs shape (*batch, component, time), got {self.acc.shape}")
        if len(self.components) != self.acc.shape[-2]:
            raise ValueError(f"{len(self.components)} component names for {self.acc.shape[-2]} components")
        if any(not name for name in self.components) or len(set(self.components)) != len(self.components):
            raise ValueError(f"component names must be unique and non-empty, got {self.components}")
        if self.units not in ACCELERATION_UNITS:
            raise ValueError(f"unknown acceleration unit {self.units!r}; expected one of {ACCELERATION_UNITS}")
        batch = self.acc.shape[:-2]
        if self.n_valid.shape != batch or self.scale_factor.shape != batch:
            raise ValueError(
                f"n_valid {self.n_valid.shape} and scale_factor {self.scale_factor.shape} must match batch {batch}"
            )
        if self.dt.shape != ():
            raise ValueError(f"dt must be a scalar, got shape {self.dt.shape}")
        if not isinstance(self.provenance, Provenance):  # pyright: ignore[reportUnnecessaryIsInstance]  # why: runtime guard
            raise TypeError("Motion.provenance must be a Provenance")

    @classmethod
    def create(
        cls,
        acc: Float[Array, "*batch component time"],
        dt: ScalarF,
        *,
        provenance: Provenance,
        source: str,
        n_valid: Int[Array, "*batch"] | None = None,
        scale_factor: Float[Array, "*batch"] | None = None,
        components: tuple[str, ...] | None = None,
        units: str = "m/s^2",
        event: str = "",
        station: str = "",
        distances: tuple[tuple[str, float], ...] = (),
        config_hash: str = "",
    ) -> "Motion":
        """Build a Motion, filling defaults for ``n_valid``, ``scale_factor`` and ``components``.

        Parameters
        ----------
        acc : Array of shape ``(*batch, component, time)``
            Acceleration in ``units``.
        dt : float or scalar Array
            Sample interval [s].
        provenance : Provenance
            Origin tag.
        source : str
            Free-text origin.
        n_valid : Array of shape ``(*batch,)``, optional
            Valid sample counts; defaults to the full capacity.
        scale_factor : Array of shape ``(*batch,)``, optional
            Amplitude scale; defaults to ones.
        components : tuple of str, optional
            Component names; defaults to ``("C0", "C1", ...)``.
        units, event, station, distances, config_hash
            See the class docstring.

        Returns
        -------
        Motion
            The constructed record.
        """
        batch = acc.shape[:-2]
        names = components if components is not None else tuple(f"C{i}" for i in range(acc.shape[-2]))
        return cls(
            acc=acc,
            dt=jnp.asarray(dt, dtype=acc.dtype),
            n_valid=n_valid if n_valid is not None else jnp.full(batch, acc.shape[-1], dtype=jnp.int32),
            scale_factor=scale_factor if scale_factor is not None else jnp.ones(batch, dtype=acc.dtype),
            components=names,
            units=units,
            provenance=provenance,
            source=source,
            event=event,
            station=station,
            distances=distances,
            config_hash=config_hash,
        )

    @property
    def mask(self) -> Bool[Array, "*batch time"]:
        """Return the validity mask of the time axis (True for the first ``n_valid`` samples)."""
        t = jnp.arange(self.acc.shape[-1])
        return t < self.n_valid[..., None]

    @property
    def n_records(self) -> int:
        """Return the number of records in the batch (1 for an unbatched motion)."""
        n = 1
        for s in self.acc.shape[:-2]:
            n *= int(s)
        return n

    def attribute(self, name: str) -> float:
        """Return a scalar attribute used by selection constraints.

        Parameters
        ----------
        name : str
            ``"scale_factor"`` (unbatched motions only) or a key of ``distances`` [km].

        Returns
        -------
        float
            The attribute value.

        Raises
        ------
        KeyError
            For an unknown name.
        """
        if name == "scale_factor":
            return float(self.scale_factor)
        for k, v in self.distances:
            if k == name:
                return v
        raise KeyError(f"unknown motion attribute {name!r}")


class RuptureContext(eqx.Module):
    """Final. Scenario ruptures, one entry per scenario.

    Parameters
    ----------
    magnitude : Array of shape ``(scenario,)``
        Moment magnitude.
    rake, dip : Array of shape ``(scenario,)``
        Rake and dip [deg].
    ztor, width : Array of shape ``(scenario,)``
        Depth to top of rupture and down-dip width [km].
    rjb, rrup, rx : Array of shape ``(scenario,)``
        Joyner-Boore distance, rupture distance and signed strike-normal distance [km].
    ry0, zhyp : Array of shape ``(scenario,)`` or None
        Distance off the end of the rupture along strike [km] and hypocentre depth [km] (IF-3, Phase 03);
        None means unknown, and a model that needs one raises ``ValueError`` naming it.
    estimated : tuple of str
        Names of inputs that were estimated rather than given (static metadata, see rules/hazard.md).
    """

    magnitude: Float[Array, " scenario"]
    rake: Float[Array, " scenario"]
    dip: Float[Array, " scenario"]
    ztor: Float[Array, " scenario"]
    width: Float[Array, " scenario"]
    rjb: Float[Array, " scenario"]
    rrup: Float[Array, " scenario"]
    rx: Float[Array, " scenario"]
    ry0: Float[Array, " scenario"] | None = None
    zhyp: Float[Array, " scenario"] | None = None
    estimated: tuple[str, ...] = eqx.field(static=True, default=())


class SiteContext(eqx.Module):
    """Final. Site conditions, one entry per scenario.

    Parameters
    ----------
    vs30 : Array of shape ``(scenario,)``
        Time-averaged shear-wave velocity of the top 30 m [m/s].
    z1p0, z2p5 : Array of shape ``(scenario,)`` or None
        Depths to Vs = 1.0 km/s and 2.5 km/s [km]; None means unknown (IF-3): each ground-motion model then
        applies its own paper's default relation and records it in ``GMMPrediction.estimated``.
    vs30_measured : Bool Array of shape ``(scenario,)`` or None
        True where Vs30 was measured rather than inferred (IF-3); a model whose sigma needs it raises
        ``ValueError`` naming it when None.
    estimated : tuple of str
        Names of inputs that were estimated rather than given.
    """

    vs30: Float[Array, " scenario"]
    z1p0: Float[Array, " scenario"] | None = None
    z2p5: Float[Array, " scenario"] | None = None
    vs30_measured: Bool[Array, " scenario"] | None = None
    estimated: tuple[str, ...] = eqx.field(static=True, default=())


class IMSpec(eqx.Module):
    """Final. Requested intensity measures.

    Parameters
    ----------
    periods : Array of shape ``(period,)``
        Oscillator periods [s]; 0 denotes a peak (non-spectral) measure.
    damping : scalar Array
        Damping ratio (dimensionless).
    kind : str
        Measure family, e.g. ``"SA"``.
    component : str
        Component definition, e.g. ``"RotD50"``.
    """

    periods: Float[Array, " period"]
    damping: Float[Array, ""]
    kind: str = eqx.field(static=True, default="SA")
    component: str = eqx.field(static=True, default="RotD50")


class IMVector(eqx.Module):
    """Final. Computed intensity measures.

    Parameters
    ----------
    values : Array of shape ``(*batch, period)``
        Measure values, in ``units`` per entry.
    periods : Array of shape ``(period,)``
        Oscillator period of each entry [s]; 0 for peak and integral measures.
    names : tuple of str
        One name per entry.
    units : tuple of str
        One unit per entry.
    degrees : tuple of int
        Homogeneity degree of each entry under ``a -> c a`` (1 for SA, PGA, PGV; 2 for Arias).
    """

    values: Float[Array, "*batch period"]
    periods: Float[Array, " period"]
    names: tuple[str, ...] = eqx.field(static=True)
    units: tuple[str, ...] = eqx.field(static=True)
    degrees: tuple[int, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Require one name, unit and degree per entry."""
        n = self.values.shape[-1]
        if not (len(self.names) == len(self.units) == len(self.degrees) == n):
            raise ValueError(f"names, units and degrees must each have {n} entries")


class HazardCurve(eqx.Module):
    """Final. Annual exceedance rates with the provenance of the calculation.

    Parameters
    ----------
    im_levels : Array of shape ``(level,)``
        Intensity-measure levels (ascending).
    rates : Array of shape ``(site, level)``
        Mean annual rate of exceedance [1/yr].
    branch_weights : Array of shape ``(branch,)``
        Logic-tree branch weights (sum to one).
    gmm_keys : tuple of str
        Registry keys of the ground-motion models used.
    source_model_hash : str
        Hash of the source model.
    """

    im_levels: Float[Array, " level"]
    rates: Float[Array, "site level"]
    branch_weights: Float[Array, " branch"]
    gmm_keys: tuple[str, ...] = eqx.field(static=True)
    source_model_hash: str = eqx.field(static=True)


class UniformHazardSpectrum(eqx.Module):
    """Final. Spectral ordinates with a common return period.

    Parameters
    ----------
    periods : Array of shape ``(period,)``
        Oscillator periods [s].
    sa : Array of shape ``(site, period)``
        Spectral acceleration [m/s^2].
    return_period : scalar Array
        Return period [yr].
    """

    periods: Float[Array, " period"]
    sa: Float[Array, "site period"]
    return_period: Float[Array, ""]


class Deaggregation(eqx.Module):
    """Final. Fractional contributions to hazard by magnitude, distance and epsilon.

    Parameters
    ----------
    weights : Array of shape ``(magnitude, distance, epsilon)``
        Non-negative contributions summing to one.
    magnitude_edges, distance_edges, epsilon_edges : Array
        Bin edges (``n + 1`` entries each; distance in km).
    """

    weights: Float[Array, "magnitude distance epsilon"]
    magnitude_edges: Float[Array, " magnitude_edge"]
    distance_edges: Float[Array, " distance_edge"]
    epsilon_edges: Float[Array, " epsilon_edge"]


class TargetSpectrum(eqx.Module):
    """Final. Target ln-spectrum for record selection.

    Parameters
    ----------
    periods : Array of shape ``(period,)``
        Oscillator periods [s].
    mean_ln, sigma : Array of shape ``(period,)``
        Mean and standard deviation of ln SA (SA in m/s^2).
    correlation : Array of shape ``(period, period)``
        Correlation of the ln SA residuals.
    t_star : scalar Array
        Conditioning period [s] (NaN for an unconditional target).
    method : str
        Target construction method, e.g. ``"cms"`` or ``"uhs"``.
    """

    periods: Float[Array, " period"]
    mean_ln: Float[Array, " period"]
    sigma: Float[Array, " period"]
    correlation: Float[Array, "period period"]
    t_star: Float[Array, ""]
    method: str = eqx.field(static=True)


class Constraint(eqx.Module):
    """Final. A closed-interval selection constraint on a scalar motion attribute.

    Parameters
    ----------
    name : str
        Attribute name understood by ``Motion.attribute``.
    lo, hi : float
        Inclusive bounds.
    """

    name: str = eqx.field(static=True)
    lo: float = eqx.field(static=True)
    hi: float = eqx.field(static=True)


class MotionSuite(eqx.Module):
    """Final. A set of motions with selection metadata.

    Parameters
    ----------
    motions : tuple of Motion
        Member records.
    selection : tuple of (str, str)
        Free-form selection metadata (algorithm, seed, constraints) as key-value pairs.
    """

    motions: tuple[Motion, ...]
    selection: tuple[tuple[str, str], ...] = eqx.field(static=True, default=())

    def provenance_mix(self) -> dict[str, int]:
        """Return the number of records per provenance tag.

        Returns
        -------
        dict of str to int
            ``{tag name: record count}``; a mixed suite reports every tag present.
        """
        counts: list[Provenance] = []
        for m in self.motions:
            counts.extend([m.provenance] * m.n_records)
        return mix(counts)


class GMMPrediction(eqx.Module):
    """Final. Ground-motion-model output, natural-log units of SA in m/s^2.

    Parameters
    ----------
    mean_ln : Array of shape ``(scenario, period)``
        Median ln SA.
    tau, phi, sigma : Array of shape ``(scenario, period)``
        Between-event, within-event and total standard deviations, ``sigma^2 = tau^2 + phi^2``.
    estimated : tuple of str
        Inputs the model estimated rather than received (IF-3, static metadata); entries read
        ``"<input>=<reference key>:<locator>"``.
    """

    mean_ln: Float[Array, "scenario period"]
    tau: Float[Array, "scenario period"]
    phi: Float[Array, "scenario period"]
    sigma: Float[Array, "scenario period"]
    estimated: tuple[str, ...] = eqx.field(static=True, default=())


class RuptureSet(eqx.Module):
    """Final. Fixed-capacity set of ruptures with a validity mask.

    Parameters
    ----------
    magnitude, rake, dip, ztor, width : Array of shape ``(rupture,)``
        Rupture parameters (units as in ``RuptureContext``).
    rate : Array of shape ``(rupture,)``
        Annual occurrence rate [1/yr].
    mask : Array of shape ``(rupture,)``
        True for populated slots; padded slots carry rate 0.
    strike : Array of shape ``(rupture,)``
        Strike [deg], clockwise from north (IF-04a).
    length : Array of shape ``(rupture,)``
        Along-strike rupture length [km] (IF-04a).
    x0, y0 : Array of shape ``(rupture,)``
        Start of the top edge in the local Cartesian frame (x east, y north) [km] (IF-04a).

    Notes
    -----
    The four position fields are required and have no defaults: a silent default location would give plausible
    but wrong distances. Every field must have the shape of ``mask`` and ``mask`` must be boolean.
    """

    magnitude: Float[Array, " rupture"]
    rake: Float[Array, " rupture"]
    dip: Float[Array, " rupture"]
    ztor: Float[Array, " rupture"]
    width: Float[Array, " rupture"]
    rate: Float[Array, " rupture"]
    mask: Bool[Array, " rupture"]
    strike: Float[Array, " rupture"]
    length: Float[Array, " rupture"]
    x0: Float[Array, " rupture"]
    y0: Float[Array, " rupture"]

    def __check_init__(self) -> None:
        """Require every field to have the shape of ``mask`` and ``mask`` to be boolean (IF-04a).

        Raises
        ------
        ValueError
            For a field whose shape differs from ``mask.shape`` or a non-boolean ``mask``.
        """
        if self.mask.dtype != jnp.bool_:
            raise ValueError(f"mask must be boolean, got {self.mask.dtype}")
        for name in ("magnitude", "rake", "dip", "ztor", "width", "rate", "strike", "length", "x0", "y0"):
            shape = getattr(self, name).shape
            if shape != self.mask.shape:
                raise ValueError(f"{name} has shape {shape}, expected the shape of mask {self.mask.shape}")


# ---------------------------------------------------------------------------------------------------------
# Abstract interfaces
# ---------------------------------------------------------------------------------------------------------
class AbstractMotionTransform(eqx.Module):
    """A map from a Motion to a Motion that propagates provenance."""

    metadata: AbstractClassVar[ModelMetadata]

    @abc.abstractmethod
    def __call__(self, motion: Motion) -> Motion:
        """Transform a motion.

        Parameters
        ----------
        motion : Motion
            Input record (acceleration in m/s^2).

        Returns
        -------
        Motion
            Output record whose provenance is derived with ``eqhazard.motion.provenance.combine``.
        """


class AbstractIntensityMeasure(eqx.Module):
    """A map from a Motion to intensity measures."""

    metadata: AbstractClassVar[ModelMetadata]

    @abc.abstractmethod
    def __call__(self, motion: Motion, *, periods: Float[Array, " period"], damping: ScalarF) -> IMVector:
        """Compute intensity measures.

        Parameters
        ----------
        motion : Motion
            Input record (acceleration in m/s^2).
        periods : Array of shape ``(period,)``
            Oscillator periods [s].
        damping : float or scalar Array
            Damping ratio (dimensionless).

        Returns
        -------
        IMVector
            Measures with their homogeneity degrees.
        """


class AbstractGroundMotionModel(eqx.Module):
    """A ground-motion model returning ln-mean and standard deviations."""

    metadata: AbstractClassVar[ModelMetadata]

    @abc.abstractmethod
    def predict(self, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> GMMPrediction:
        """Predict ln SA and its standard deviations.

        Parameters
        ----------
        rupture : RuptureContext
            Scenario ruptures (magnitude; distances in km).
        site : SiteContext
            Site conditions (Vs30 in m/s; depths in km).
        im : IMSpec
            Requested periods [s] and damping.

        Returns
        -------
        GMMPrediction
            Arrays of shape ``(scenario, period)``.
        """


class AbstractCorrelationModel(eqx.Module):
    """Inter-period correlation of ln SA residuals."""

    metadata: AbstractClassVar[ModelMetadata]

    @abc.abstractmethod
    def rho(self, t1: Float[Array, "..."], t2: Float[Array, "..."]) -> Float[Array, "..."]:
        """Return the correlation coefficient between periods.

        Parameters
        ----------
        t1, t2 : Array
            Periods [s]; broadcast against each other.

        Returns
        -------
        Array
            Correlation in ``[-1, 1]`` with the broadcast shape.
        """


class AbstractMagnitudeScaling(eqx.Module):
    """Magnitude-to-rupture-dimension scaling relations."""

    metadata: AbstractClassVar[ModelMetadata]

    @abc.abstractmethod
    def area(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return rupture area and its standard deviation.

        Parameters
        ----------
        M : Array
            Moment magnitude.
        rake : Array
            Rake [deg].

        Returns
        -------
        (Array, Array)
            Median area [km^2] and the natural-log standard deviation.
        """

    @abc.abstractmethod
    def length(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return rupture length and its standard deviation.

        Parameters
        ----------
        M : Array
            Moment magnitude.
        rake : Array
            Rake [deg].

        Returns
        -------
        (Array, Array)
            Median length [km] and the natural-log standard deviation.
        """

    @abc.abstractmethod
    def width(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return rupture width and its standard deviation.

        Parameters
        ----------
        M : Array
            Moment magnitude.
        rake : Array
            Rake [deg].

        Returns
        -------
        (Array, Array)
            Median down-dip width [km] and the natural-log standard deviation.
        """


class AbstractMFD(eqx.Module):
    """Magnitude-frequency distribution."""

    metadata: AbstractClassVar[ModelMetadata]

    @abc.abstractmethod
    def rates(self, m_bins: Float[Array, " magnitude"]) -> Float[Array, " magnitude"]:
        """Return incremental annual occurrence rates.

        Parameters
        ----------
        m_bins : Array of shape ``(magnitude,)``
            Magnitude bin centres.

        Returns
        -------
        Array of shape ``(magnitude,)``
            Rate per bin [1/yr].
        """

    @abc.abstractmethod
    def moment_rate(self) -> Float[Array, ""]:
        """Return the seismic moment rate.

        Returns
        -------
        scalar Array
            Moment rate [N m / yr].
        """


class AbstractSource(eqx.Module):
    """A seismic source producing a fixed-capacity rupture set."""

    metadata: AbstractClassVar[ModelMetadata]

    @abc.abstractmethod
    def ruptures(self) -> RuptureSet:
        """Return the ruptures of the source.

        Returns
        -------
        RuptureSet
            Static capacity with a validity mask.
        """


class AbstractHazardCalculator(eqx.Module):
    """Probabilistic seismic hazard calculator."""

    metadata: AbstractClassVar[ModelMetadata]

    @abc.abstractmethod
    def curves(
        self,
        sources: tuple[AbstractSource, ...],
        gmms: tuple[AbstractGroundMotionModel, ...],
        sites: SiteContext,
        im_levels: Float[Array, " level"],
    ) -> HazardCurve:
        """Compute hazard curves.

        Parameters
        ----------
        sources : tuple of AbstractSource
            Source model.
        gmms : tuple of AbstractGroundMotionModel
            Ground-motion models (logic-tree branches).
        sites : SiteContext
            Sites.
        im_levels : Array of shape ``(level,)``
            Intensity-measure levels (SA in m/s^2).

        Returns
        -------
        HazardCurve
            Annual exceedance rates [1/yr].
        """

    @abc.abstractmethod
    def deaggregate(
        self,
        sources: tuple[AbstractSource, ...],
        gmms: tuple[AbstractGroundMotionModel, ...],
        sites: SiteContext,
        im_level: Float[Array, ""],
    ) -> Deaggregation:
        """Deaggregate hazard at one intensity level.

        Parameters
        ----------
        sources : tuple of AbstractSource
            Source model.
        gmms : tuple of AbstractGroundMotionModel
            Ground-motion models.
        sites : SiteContext
            Sites.
        im_level : scalar Array
            Intensity-measure level (SA in m/s^2).

        Returns
        -------
        Deaggregation
            Contributions summing to one.
        """


class AbstractTargetSpectrum(eqx.Module):
    """Target-spectrum construction (conditional mean spectrum, UHS, ...)."""

    metadata: AbstractClassVar[ModelMetadata]

    @abc.abstractmethod
    def target(
        self, rupture: RuptureContext, site: SiteContext, im: IMSpec, t_star: Float[Array, ""]
    ) -> TargetSpectrum:
        """Build a target spectrum.

        Parameters
        ----------
        rupture : RuptureContext
            Scenario rupture.
        site : SiteContext
            Site conditions.
        im : IMSpec
            Periods [s] and damping.
        t_star : scalar Array
            Conditioning period [s].

        Returns
        -------
        TargetSpectrum
            Mean, sigma and correlation of ln SA.
        """


class AbstractSelector(eqx.Module):
    """Record selection."""

    metadata: AbstractClassVar[ModelMetadata]

    @abc.abstractmethod
    def select(
        self, target: TargetSpectrum, pool: MotionSuite, constraints: tuple[Constraint, ...], key: PRNGKey
    ) -> MotionSuite:
        """Select records from a pool.

        Parameters
        ----------
        target : TargetSpectrum
            Spectrum to match.
        pool : MotionSuite
            Candidate records.
        constraints : tuple of Constraint
            Hard constraints every selected record must satisfy.
        key : PRNGKey
            Random key (explicit; no global RNG).

        Returns
        -------
        MotionSuite
            Selected records; provenance mix is preserved.
        """


class AbstractStochasticModel(eqx.Module):
    """Stochastic ground-motion simulator."""

    metadata: AbstractClassVar[ModelMetadata]

    @abc.abstractmethod
    def simulate(self, params: PyTree, key: PRNGKey, *, n: int, capacity: int) -> Motion:
        """Simulate ``n`` records.

        Parameters
        ----------
        params : PyTree
            Model parameters.
        key : PRNGKey
            Random key (explicit).
        n : int
            Number of records (static).
        capacity : int
            Number of time samples per record (static).

        Returns
        -------
        Motion
            Batched motion of shape ``(n, component, capacity)`` tagged ``SYNTHETIC_STOCHASTIC`` with a
            ``config_hash``.
        """
