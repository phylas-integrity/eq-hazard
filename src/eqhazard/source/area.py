"""Area source: a convex polygon discretized into clipped square cells, each a point-rupture location (E19).

Governing equations (contract phase-04, E19, E20)
    E19 (area-source discretization). Convex polygon ``P`` (counter-clockwise, checked) of area ``A_P`` (shoelace).
    A grid of square cells of side ``h`` anchored at the bounding-box minimum, ``n_x = ceil(width / h)`` by
    ``n_y = ceil(height / h)``, is clipped against ``P`` (Sutherland and Hodgman 1974, convex clip polygon; in
    ``eqhazard.source.geometry.clip_cells_to_polygon``), giving the piece area ``a_c`` and shoelace centroid
    ``c_c``. Pieces with ``a_c = 0`` are masked. ``sum_c a_c = A_P`` to round-off. Slot ``(c, i, k)`` of the rupture set
    (cell-major, then magnitude, then depth) is a point rupture (E8) at ``c_c`` with ``Ztor = z_k`` and rate
    ``r_i (a_c / A_P) w_k``.
    E20 (discretization error). The centroid rule integrates affine functions exactly on every piece, so a smooth
    site quantity ``g`` has error ``O(h^2)`` (cut pieces ``O(h^3)`` in total); with a positive depth the integrand has
    no cone singularity at a site. A centre-in-polygon mask would commit ``O(h)`` area errors and is not used.
Design accuracy
    ``sum_c a_c = A_P`` to ``n_ops = 8 n_cell`` round-off; the total rate over a tiling of bins is the MFD total to
    round-off. The hazard of the discretization converges with order 2 in ``h`` (criterion P04-C05).
AD modes and non-smooth points
    ``{"jvp", "vjp"}`` in the depths, depth weights, rake and every array field of the MFD. The polygon, the spacing
    and the cell geometry (``cell_area``, ``cell_centroid``, ``cell_mask``) are constants of the derivative: they
    pass through ``stop_gradient``. Non-smooth: the distance points of ``eqhazard.source.distances`` for the cell
    ruptures and the MFD bin edges at the truncation magnitudes.
Invariants
    None claimed from the catalog.
Provenance behaviour
    Not applicable: ruptures are not motions, so no ``Provenance`` tag exists.
Validity range
    Convex counter-clockwise polygon with positive area, spacing positive [km], depths >= 0 and weights with unit sum.
    Violations raise ``ValueError``.
Known limitations
    Convex polygons only (a later phase may add triangulation); the polygon geometry is static NumPy float64 and
    cannot be differentiated. Ruptures are points (R13); the frame is a local Cartesian km frame (R14).
"""

import math
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

from eqhazard.core.interfaces import AbstractMFD, AbstractSource, ModelEntry, ModelMetadata, RuptureSet
from eqhazard.source.geometry import check_convex_ccw, clip_cells_to_polygon, polygon_area_centroid
from eqhazard.source.mfd import TruncatedGR
from eqhazard.source.point import check_depth_weights, point_rupture_fields
from eqhazard.source.rupture import make_rupture_set

__all__ = ["ENTRIES", "REFERENCE_KEYS", "AreaSource"]

_DIP = 90.0  # structural: a vertical point rupture (E8)
_NON_SMOOTH = (
    "site at a cell centroid (Rjb = 0 kink)",
    "Rrup = 0 at zero depth (subgradient 0)",
    "MFD bin edge at a truncation magnitude",
)


def _grid_size(vertices: np.ndarray, spacing: float) -> int:
    """Return ``n_x n_y`` of E19 for the polygon and spacing."""
    extent = (vertices - vertices.min(axis=0)).max(axis=0)
    return max(1, math.ceil(float(extent[0]) / spacing)) * max(1, math.ceil(float(extent[1]) / spacing))


class AreaSource(AbstractSource):
    """Final. A convex polygon source discretized into clipped cells (E19), each releasing point ruptures.

    Parameters
    ----------
    vertices : tuple of (float, float)
        Convex counter-clockwise polygon vertices in the local frame [km] (static).
    spacing : float
        Cell side ``h`` [km] (static, positive).
    cell_area : Array of shape ``(cell,)``
        Clipped piece areas [km^2] (E19; use ``create``).
    cell_centroid : Array of shape ``(cell, 2)``
        Piece centroids [km].
    cell_mask : Array of bool, shape ``(cell,)``
        True where the piece has positive area.
    depths, depth_weights : Array of shape ``(depth,)``
        Depths [km] and weights (sum 1).
    mfd : AbstractMFD
        Magnitude-frequency distribution of the whole source.
    m_bins : Array of shape ``(magnitude,)``
        Magnitude bin centres.
    rake : scalar Array
        Rake of every rupture [deg].

    Notes
    -----
    Build it with ``create``, which runs the clipping. The cell arrays are stop-gradient constants. ``ruptures()``
    has capacity ``n_cell * n_magnitude * n_depth`` (cell-major).
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="source.area",
        name="Convex polygon area source with depth distribution",
        references=(),
        ad_modes=frozenset({"jvp", "vjp"}),
        invariants=frozenset({"distance_ordering"}),
        non_smooth=_NON_SMOOTH,
        family="source",
    )
    vertices: tuple[tuple[float, float], ...] = eqx.field(static=True)
    spacing: float = eqx.field(static=True)
    cell_area: Float[Array, " cell"]
    cell_centroid: Float[Array, "cell 2"]
    cell_mask: Bool[Array, " cell"]
    depths: Float[Array, " depth"]
    depth_weights: Float[Array, " depth"]
    mfd: AbstractMFD
    m_bins: Float[Array, " magnitude"]
    rake: Float[Array, ""]

    def __check_init__(self) -> None:
        """Validate polygon, spacing, grid size and depths (``ValueError``)."""
        if not (math.isfinite(self.spacing) and self.spacing > 0.0):
            raise ValueError(f"spacing must be positive and finite, got {self.spacing}")
        poly = check_convex_ccw(np.asarray(self.vertices, dtype=np.float64))
        if self.cell_area.shape[0] != _grid_size(poly, self.spacing):
            raise ValueError(
                f"cell count {self.cell_area.shape[0]} does not match the grid of the polygon at spacing {self.spacing}"
            )
        check_depth_weights(self.depths, self.depth_weights)

    @classmethod
    def create(
        cls,
        vertices: Any,
        spacing: float,
        depths: Float[Array, " depth"],
        depth_weights: Float[Array, " depth"],
        mfd: AbstractMFD,
        m_bins: Float[Array, " magnitude"],
        rake: Float[Array, ""],
    ) -> "AreaSource":
        """Return the source with the cells of E19 computed from ``vertices`` and ``spacing``.

        Parameters
        ----------
        vertices : array-like of shape ``(n, 2)``
            Convex counter-clockwise polygon [km].
        spacing : float
            Cell side ``h`` [km].
        depths, depth_weights, mfd, m_bins, rake
            As the fields.

        Raises
        ------
        ValueError
            For a clockwise, non-convex or degenerate polygon, or a non-positive spacing.
        """
        poly = check_convex_ccw(np.asarray(vertices, dtype=np.float64))
        area, centroid, mask = clip_cells_to_polygon(poly, float(spacing))
        dtype = jnp.asarray(depths).dtype
        return cls(
            vertices=tuple((float(a), float(b)) for a, b in poly),
            spacing=float(spacing),
            cell_area=jnp.asarray(area, dtype=dtype),
            cell_centroid=jnp.asarray(centroid, dtype=dtype),
            cell_mask=jnp.asarray(mask),
            depths=depths,
            depth_weights=depth_weights,
            mfd=mfd,
            m_bins=m_bins,
            rake=rake,
        )

    def ruptures(self) -> RuptureSet:
        """Return the point ruptures of the cells (E19), capacity ``n_cell * n_magnitude * n_depth``."""
        total, _ = polygon_area_centroid(np.asarray(self.vertices, dtype=np.float64))
        area = jax.lax.stop_gradient(self.cell_area)
        centroid = jax.lax.stop_gradient(self.cell_centroid)
        mask_c = jax.lax.stop_gradient(self.cell_mask)
        mag, ztor, rate = point_rupture_fields(self.mfd, self.m_bins, self.depths, self.depth_weights, area / total)
        n = mag.size
        shape = mag.shape
        flat = lambda a: a.reshape(n)  # noqa: E731
        full = lambda v: jnp.full((n,), v, dtype=mag.dtype)  # noqa: E731
        bc = lambda a: flat(jnp.broadcast_to(a[:, None, None], shape))  # noqa: E731
        return make_rupture_set(
            magnitude=flat(mag),
            rake=jnp.broadcast_to(self.rake, (n,)),
            dip=full(_DIP),
            ztor=flat(ztor),
            width=full(0.0),
            rate=flat(rate),
            mask=bc(mask_c),
            strike=full(0.0),
            length=full(0.0),
            x0=bc(centroid[:, 0]),
            y0=bc(centroid[:, 1]),
        )

    @staticmethod
    def provenance_record() -> dict[str, str]:
        """Return the definition record of this source (no motion, so no ``Provenance`` tag)."""
        return {
            "equations": "E19 (clipped cells and centroids), E8 (point ruptures), E12 (rates through the MFD)",
            "units": "km, km^2, deg, 1/yr",
            "reference_keys": "none",
        }


def _area_source() -> AreaSource:
    # design values of a synthetic source (not published values)
    one = jnp.asarray(1.0)
    mfd = TruncatedGR(b_value=one, m_min=5.0 * one, m_max=7.4 * one, total_rate=0.05 * one, bin_width=0.8)
    return AreaSource.create(
        ((0.0, 0.0), (6.0, 1.0), (5.0, 5.0), (-1.0, 4.0)),
        2.0,
        jnp.asarray([5.0, 10.0]),
        jnp.asarray([0.25, 0.75]),
        mfd,
        jnp.asarray([5.4, 6.2, 7.0]),
        0.0 * one,
    )


def _smoke() -> dict[str, Any]:
    from eqhazard.source.fault import distance_smoke_case

    axis = jnp.asarray([-20.0, -5.0, 5.0, 20.0])  # 16 sites in a 40 km box (design values)
    sites = jnp.stack(jnp.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    return {"distance_ordering": distance_smoke_case(_area_source().ruptures(), sites)}


ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(AreaSource.metadata, factory=_area_source, smoke_case=_smoke),)

# entry key -> registry keys its factory reads
REFERENCE_KEYS: dict[str, tuple[str, ...]] = {"source.area": ()}
