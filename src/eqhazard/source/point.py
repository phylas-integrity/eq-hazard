"""Point source: a magnitude-frequency distribution released at one location over a set of depths.

Governing equations (contract phase-04, E8, E12)
    E8 (point rupture). ``L = W = 0``: ``Rrup = sqrt(u^2 + t^2 + Ztor^2)`` (hypocentral, ``Ztor`` the hypocentral
    depth), ``Rjb = sqrt(u^2 + t^2)`` (epicentral), ``Ry0 = |u|``, ``Rx = t``. ``Rx`` and ``Ry0`` depend on the nominal
    strike; the source sets strike 0 and dip 90 and hanging-wall terms are not meaningful for it.
    Slot ``(i, k)`` of the rupture set (magnitude-major, capacity ``n_magnitude * n_depth``) is a rupture of magnitude
    ``m_i`` at depth ``z_k`` located at ``(x, y)`` with rate ``r_i w_k``, where ``r_i`` is the incremental rate of
    the MFD in bin ``i`` (E12 for ``TruncatedGR``) and ``w_k`` the depth weights, ``sum_k w_k = 1``.
Design accuracy
    The rates are the MFD rates times exact multiplications: the total rate over a tiling of bins equals the MFD total
    to ``n_ops = 16`` round-off.
AD modes and non-smooth points
    ``{"jvp", "vjp"}`` in the location, depths, depth weights and every array field of the MFD (no loop, so no other
    mode holds). Non-smooth: the distance points of ``eqhazard.source.distances`` for the ruptures of this source
    (a site at the epicentre, ``Rrup = 0`` at zero depth) and the MFD bin edges at the truncation magnitudes.
Invariants
    None claimed from the catalog.
Provenance behaviour
    Not applicable: ruptures are not motions, so no ``Provenance`` tag exists.
Validity range
    ``depths >= 0`` [km], ``depth_weights >= 0`` with unit sum; magnitude bins and rake as given. Concrete violations
    raise ``ValueError``; under tracing the weight sum is checked with ``eqx.error_if``.
Known limitations
    Ruptures are points (R13): finite ruptures of a point source are out of scope. The location is in the local
    Cartesian km frame (R14); geographic input is not supported.
"""

from typing import Any, ClassVar, cast

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, Float

from eqhazard.core.interfaces import AbstractMFD, AbstractSource, ModelEntry, ModelMetadata, RuptureSet
from eqhazard.source.mfd import TruncatedGR
from eqhazard.source.rupture import make_rupture_set

__all__ = ["ENTRIES", "REFERENCE_KEYS", "PointSource", "check_depth_weights", "point_rupture_fields"]

_DEPTH_POINT_NON_SMOOTH = (
    "site at the epicentre (Rjb = 0 kink)",
    "Rrup = 0 at zero depth (subgradient 0)",
    "MFD bin edge at a truncation magnitude",
)
_DIP = 90.0  # structural: a vertical point rupture (E8)
_WEIGHT_OPS = 8  # round-off allowance of the weight-sum check: this many operations per weight, in units of eps


def _concrete(*xs: Any) -> bool:
    return not any(isinstance(x, Tracer) for x in xs)


def check_depth_weights(depths: Array, depth_weights: Array) -> None:
    """Raise ``ValueError`` unless depths and weights are 1-D, of equal length, ``depths >= 0``, weights >= 0, sum 1.

    The check runs only when both arrays are concrete; the traced weight sum is checked in
    ``point_rupture_fields`` through ``eqx.error_if``.

    Parameters
    ----------
    depths, depth_weights : Array of shape ``(depth,)``
        Depths [km, positive down] and their weights.
    """
    if depths.ndim != 1 or depth_weights.shape != depths.shape or depths.size == 0:
        raise ValueError(
            f"depths and depth_weights must be non-empty 1-D of equal length, got {depths.shape}, {depth_weights.shape}"
        )
    if not _concrete(depths, depth_weights):
        return
    z, w = np.asarray(depths, float), np.asarray(depth_weights, float)
    if not (np.all(np.isfinite(z)) and np.all(z >= 0.0)):
        raise ValueError("depths must be finite and non-negative [km]")
    if not (np.all(np.isfinite(w)) and np.all(w >= 0.0)):
        raise ValueError("depth_weights must be finite and non-negative")
    tol = _WEIGHT_OPS * w.size * float(np.finfo(depth_weights.dtype).eps)
    if abs(float(w.sum()) - 1.0) > tol:
        raise ValueError(f"depth_weights must sum to 1, got {float(w.sum())!r}")


def point_rupture_fields(
    mfd: AbstractMFD,
    m_bins: Float[Array, " magnitude"],
    depths: Float[Array, " depth"],
    depth_weights: Float[Array, " depth"],
    fraction: Float[Array, "*cell"] | float = 1.0,
) -> tuple[Array, Array, Array]:
    """Return magnitude, ``Ztor`` and rate of the point ruptures, shape ``(*cell, magnitude, depth)`` (E8).

    Parameters
    ----------
    mfd : AbstractMFD
        Provides the bin rates ``r_i``.
    m_bins : Array of shape ``(magnitude,)``
        Bin centres.
    depths, depth_weights : Array of shape ``(depth,)``
        Depths [km] and weights (sum 1).
    fraction : Array of shape ``(*cell,)`` or float
        Share of the source rate released in each location (1 for a point source, ``a_c / A_P`` for an area cell).

    Returns
    -------
    magnitude, ztor, rate : Array of shape ``(*cell, magnitude, depth)``
        Rate ``fraction r_i w_k`` [1/yr].
    """
    if not _concrete(depth_weights):
        eps = float(jnp.finfo(depth_weights.dtype).eps)
        total = jnp.sum(depth_weights)
        depth_weights = cast(
            Array,
            eqx.error_if(
                depth_weights,
                (jnp.abs(total - 1.0) > _WEIGHT_OPS * depth_weights.size * eps) | jnp.any(depth_weights < 0),
                "depth_weights must be non-negative and sum to 1",
            ),
        )
    frac = jnp.asarray(fraction, dtype=m_bins.dtype)[..., None, None]
    r = mfd.rates(m_bins)[:, None]
    rate = frac * r * depth_weights[None, :]
    shape = rate.shape
    mag = jnp.broadcast_to(m_bins[:, None], shape)
    ztor = jnp.broadcast_to(depths[None, :], shape)
    return mag, ztor, rate


class PointSource(AbstractSource):
    """Final. A point source: MFD rates released at ``(x, y)`` over weighted depths (E8).

    Parameters
    ----------
    x, y : scalar Array
        Location in the local Cartesian frame (x east, y north) [km].
    depths : Array of shape ``(depth,)``
        Hypocentral depths [km, positive down].
    depth_weights : Array of shape ``(depth,)``
        Weights of the depths, non-negative with unit sum (checked).
    mfd : AbstractMFD
        Magnitude-frequency distribution; its ``rates`` at ``m_bins`` are the rates released.
    m_bins : Array of shape ``(magnitude,)``
        Magnitude bin centres.
    rake : scalar Array
        Rake of every rupture [deg].

    Notes
    -----
    ``ruptures()`` returns a rupture set of capacity ``n_magnitude * n_depth`` (magnitude-major) of point ruptures
    (strike 0, dip 90, length and width 0). Differentiable (``jvp``, ``vjp``) in every array field.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="source.point",
        name="Point source with depth distribution",
        references=(),
        ad_modes=frozenset({"jvp", "vjp"}),
        invariants=frozenset({"distance_ordering"}),
        non_smooth=_DEPTH_POINT_NON_SMOOTH,
        family="source",
    )
    x: Float[Array, ""]
    y: Float[Array, ""]
    depths: Float[Array, " depth"]
    depth_weights: Float[Array, " depth"]
    mfd: AbstractMFD
    m_bins: Float[Array, " magnitude"]
    rake: Float[Array, ""]

    def __check_init__(self) -> None:
        """Validate depths and weights (``ValueError`` for concrete values)."""
        check_depth_weights(self.depths, self.depth_weights)

    def ruptures(self) -> RuptureSet:
        """Return the point ruptures of capacity ``n_magnitude * n_depth`` (E8), all valid."""
        mag, ztor, rate = point_rupture_fields(self.mfd, self.m_bins, self.depths, self.depth_weights)
        n = mag.size
        flat = lambda a: a.reshape(n)  # noqa: E731
        full = lambda v: jnp.full((n,), v, dtype=mag.dtype)  # noqa: E731
        return make_rupture_set(
            magnitude=flat(mag),
            rake=jnp.broadcast_to(self.rake, (n,)),
            dip=full(_DIP),
            ztor=flat(ztor),
            width=full(0.0),
            rate=flat(rate),
            mask=jnp.ones((n,), dtype=bool),
            strike=full(0.0),
            length=full(0.0),
            x0=jnp.broadcast_to(self.x, (n,)),
            y0=jnp.broadcast_to(self.y, (n,)),
        )

    @staticmethod
    def provenance_record() -> dict[str, str]:
        """Return the definition record of this source (no motion, so no ``Provenance`` tag)."""
        return {
            "equations": "E8 (point rupture), E12 (rates through the MFD)",
            "units": "km, deg, 1/yr",
            "reference_keys": "none",
        }


def _point_source() -> PointSource:
    # design values of a synthetic source (not published values)
    one = jnp.asarray(1.0)
    mfd = TruncatedGR(b_value=one, m_min=5.0 * one, m_max=7.4 * one, total_rate=0.05 * one, bin_width=0.8)
    return PointSource(
        x=2.0 * one,
        y=-1.0 * one,
        depths=jnp.asarray([5.0, 10.0]),
        depth_weights=jnp.asarray([0.25, 0.75]),
        mfd=mfd,
        m_bins=jnp.asarray([5.4, 6.2, 7.0]),
        rake=0.0 * one,
    )


def _smoke() -> dict[str, Any]:
    from eqhazard.source.fault import distance_smoke_case

    axis = jnp.asarray([-20.0, -5.0, 5.0, 20.0])  # 16 sites in a 40 km box (design values)
    sites = jnp.stack(jnp.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    return {"distance_ordering": distance_smoke_case(_point_source().ruptures(), sites)}


ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(PointSource.metadata, factory=_point_source, smoke_case=_smoke),)

# entry key -> registry keys its factory reads
REFERENCE_KEYS: dict[str, tuple[str, ...]] = {"source.point": ()}
