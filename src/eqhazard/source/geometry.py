"""Planar rupture geometry and convex-polygon cell clipping (contract phase-04 E1, E2, E19).

Governing equations
    E1 (rupture frame, Kaklamanos, Baise and Boore 2011 conventions). Strike phi is clockwise from north and dip
    delta lies in (0, 90] deg; the dip direction is 90 deg clockwise from strike. In the local frame (x east,
    y north, z depth down, all km) the unit vectors are ``s = (sin phi, cos phi, 0)`` along strike,
    ``d_h = (cos phi, -sin phi, 0)`` horizontal toward the dip direction and
    ``w = cos(delta) d_h + sin(delta) e_z`` down dip. The rupture is the rectangle
    ``C(a, b) = P0 + a s + b w`` with ``0 <= a <= L``, ``0 <= b <= W`` and ``P0 = (x0, y0, Ztor)``.
    E2 (site coordinates). For a site ``(sx, sy, 0)``: ``dx = sx - x0``, ``dy = sy - y0`` (differences formed
    first), ``u = dx sin(phi) + dy cos(phi)`` and ``t = dx cos(phi) - dy sin(phi)``.
    E19 (area-source cells). A convex counter-clockwise polygon is covered by square cells of side ``h``
    anchored at the bounding-box minimum; each cell is clipped against the polygon (Sutherland and Hodgman,
    Commun. ACM 17(1), 1974, convex clip polygon) and the piece area and shoelace centroid are returned.
Design accuracy
    Plane functions: a few operations on coordinates of size ``extent``, absolute error O(u_mach extent).
    Polygon functions run in NumPy float64; ``sum(piece areas)`` equals the shoelace polygon area to round-off.
AD modes and non-smooth points
    The plane functions are smooth in strike, dip, length, width, ``Ztor`` and the site (forward and reverse
    mode). The polygon functions are static NumPy and not differentiable by design (polygons are static).
Invariants
    ``(s, w)`` is orthonormal and ``d_h`` is a horizontal unit vector perpendicular to ``s`` (unit tests, n_ops 8).
Provenance behaviour
    Not applicable (ruptures are not motions).
Validity range
    Dip in (0, 90] deg is the intended range; values outside are not checked on traced input.
Known limitations
    Local Cartesian km frame only (geographic input is out of scope, R14). Polygons must be convex and
    counter-clockwise (R12); non-convex polygons raise ``ValueError``.
"""

import math

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from eqhazard.core.units import convert_angle

__all__ = [
    "check_convex_ccw",
    "clip_cells_to_polygon",
    "plane_frame",
    "polygon_area_centroid",
    "rupture_corners",
    "site_coordinates",
]

_ArrayOrFloat = Float[Array, "..."] | float


def plane_frame(
    strike: _ArrayOrFloat, dip: _ArrayOrFloat
) -> tuple[Float[Array, "... 3"], Float[Array, "... 3"], Float[Array, "... 3"]]:
    """Return the orthonormal rupture frame ``(s, d_h, w)`` of E1.

    Parameters
    ----------
    strike, dip : Array or float
        Strike [deg] clockwise from north and dip [deg]; broadcast against each other.

    Returns
    -------
    s, d_h, w : Array of shape ``(..., 3)``
        Along-strike, horizontal dip-direction and down-dip unit vectors in (x east, y north, z down).
    """
    phi = convert_angle(jnp.asarray(strike), "deg", "rad")
    delta = convert_angle(jnp.asarray(dip), "deg", "rad")
    phi, delta = jnp.broadcast_arrays(phi, delta)
    zero = jnp.zeros_like(phi)
    sin_p, cos_p = jnp.sin(phi), jnp.cos(phi)
    s = jnp.stack([sin_p, cos_p, zero], axis=-1)
    d_h = jnp.stack([cos_p, -sin_p, zero], axis=-1)
    w = jnp.stack([jnp.cos(delta) * cos_p, -jnp.cos(delta) * sin_p, jnp.sin(delta)], axis=-1)
    return s, d_h, w


def site_coordinates(
    site_x: _ArrayOrFloat, site_y: _ArrayOrFloat, x0: _ArrayOrFloat, y0: _ArrayOrFloat, strike: _ArrayOrFloat
) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
    """Return the along-strike and horizontal dip-ward coordinates ``(u, t)`` of sites (E2).

    Parameters
    ----------
    site_x, site_y : Array or float
        Site coordinates [km] (z = 0).
    x0, y0 : Array or float
        Start of the top edge [km].
    strike : Array or float
        Strike [deg]. All arguments broadcast.

    Returns
    -------
    u, t : Array
        ``u`` along strike from P0 and ``t`` horizontal and positive toward the dip direction [km]; the
        differences ``site - P0`` are formed first, so the error is O(u_mach extent).
    """
    phi = convert_angle(jnp.asarray(strike), "deg", "rad")
    dx = jnp.asarray(site_x) - jnp.asarray(x0)
    dy = jnp.asarray(site_y) - jnp.asarray(y0)
    sin_p, cos_p = jnp.sin(phi), jnp.cos(phi)
    return dx * sin_p + dy * cos_p, dx * cos_p - dy * sin_p


def rupture_corners(
    x0: _ArrayOrFloat,
    y0: _ArrayOrFloat,
    ztor: _ArrayOrFloat,
    strike: _ArrayOrFloat,
    dip: _ArrayOrFloat,
    length: _ArrayOrFloat,
    width: _ArrayOrFloat,
) -> Float[Array, "... 4 3"]:
    """Return the four corners of the rupture rectangle (E1).

    Parameters
    ----------
    x0, y0, ztor : Array or float
        Start of the top edge, ``P0 = (x0, y0, Ztor)`` [km].
    strike, dip : Array or float
        Degrees.
    length, width : Array or float
        Along-strike length ``L`` and down-dip width ``W`` [km]. All arguments broadcast.

    Returns
    -------
    Array of shape ``(..., 4, 3)``
        Corners ``(a, b) = (0, 0), (L, 0), (L, W), (0, W)`` as (x, y, z) with z down [km].
    """
    s, _, w = plane_frame(strike, dip)
    p0 = jnp.stack(jnp.broadcast_arrays(jnp.asarray(x0), jnp.asarray(y0), jnp.asarray(ztor)), axis=-1)
    length_a = jnp.asarray(length)[..., None]
    width_a = jnp.asarray(width)[..., None]
    zero = jnp.zeros_like(length_a)
    a = jnp.stack([zero, length_a, length_a, zero], axis=-2)  # (..., 4, 1)
    b = jnp.stack([zero, zero, width_a, width_a], axis=-2)
    return p0[..., None, :] + a * s[..., None, :] + b * w[..., None, :]


def check_convex_ccw(vertices: np.ndarray) -> np.ndarray:
    """Validate a convex counter-clockwise polygon and return it as float64 of shape ``(n, 2)``.

    Parameters
    ----------
    vertices : ndarray of shape ``(n, 2)``
        Polygon vertices (x, y) [km], ``n >= 3``.

    Returns
    -------
    ndarray
        The vertices as float64.

    Raises
    ------
    ValueError
        For a wrong shape, fewer than 3 vertices, a clockwise or degenerate polygon, or a non-convex polygon.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 2:
        raise ValueError(f"vertices must have shape (n, 2), got {v.shape}")
    if v.shape[0] < 3:
        raise ValueError(f"a polygon needs at least 3 vertices, got {v.shape[0]}")
    if not np.all(np.isfinite(v)):
        raise ValueError("vertices must be finite")
    edges = np.roll(v, -1, axis=0) - v
    turn = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    area2 = float(np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1]))
    if area2 <= 0.0:
        raise ValueError("polygon must be counter-clockwise with positive area")
    if np.any(turn < 0.0):
        raise ValueError("polygon must be convex (a vertex turns clockwise)")
    return v


def polygon_area_centroid(vertices: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the shoelace area and centroid of a simple polygon.

    Parameters
    ----------
    vertices : ndarray of shape ``(n, 2)``
        Counter-clockwise vertices [km].

    Returns
    -------
    area : float
        Polygon area [km^2].
    centroid : ndarray of shape ``(2,)``
        Area centroid [km]. The vertices are shifted by their first vertex before the sums, so round-off scales
        with the polygon extent.
    """
    v = np.asarray(vertices, dtype=np.float64)
    ref = v[0]
    p = v - ref
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    area = 0.5 * float(cross.sum())
    if area == 0.0:
        return 0.0, ref.copy()
    cx = float(np.sum((p[:, 0] + q[:, 0]) * cross)) / (6.0 * area)
    cy = float(np.sum((p[:, 1] + q[:, 1]) * cross)) / (6.0 * area)
    return area, np.asarray([cx, cy]) + ref


def _clip_half_plane(
    poly: np.ndarray, count: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Clip every cell polygon (buffer ``(cell, B, 2)``, ``count`` valid vertices) to the left of edge a -> b."""
    n_cell, buf, _ = poly.shape
    e = b - a
    rows = np.arange(n_cell)[:, None]
    idx = np.arange(buf)[None, :]
    prev_idx = np.where(idx == 0, count[:, None] - 1, idx - 1)
    prev_idx = np.clip(prev_idx, 0, buf - 1)
    cur = poly
    prev = poly[rows, prev_idx]
    d_cur = e[0] * (cur[..., 1] - a[1]) - e[1] * (cur[..., 0] - a[0])
    d_prev = e[0] * (prev[..., 1] - a[1]) - e[1] * (prev[..., 0] - a[0])
    valid = idx < count[:, None]
    in_cur = d_cur >= 0.0
    in_prev = d_prev >= 0.0
    cross = valid & (in_cur != in_prev)
    denom = np.where(cross, d_prev - d_cur, 1.0)
    frac = d_prev / denom
    inter = prev + frac[..., None] * (cur - prev)
    cand = np.stack([inter, cur], axis=2).reshape(n_cell, 2 * buf, 2)
    keep = np.stack([cross, valid & in_cur], axis=2).reshape(n_cell, 2 * buf)
    order = np.argsort(~keep, axis=1, kind="stable")[:, :buf]
    new_poly = cand[rows, order]
    new_count = keep.sum(axis=1)
    return new_poly, new_count


def clip_cells_to_polygon(vertices: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cover a convex polygon with square cells of side ``h`` and clip each cell to it (E19).

    The cells are anchored at the bounding-box minimum, ``n_x = ceil(width / h)`` by ``n_y = ceil(height / h)``,
    ordered with ``x`` fastest. The loop runs over the polygon's edges only; every cell is clipped at once with a
    fixed vertex buffer of ``4 + n_vertex`` per cell.

    Parameters
    ----------
    vertices : ndarray of shape ``(n, 2)``
        Convex counter-clockwise polygon [km] (checked).
    h : float
        Cell side [km], positive.

    Returns
    -------
    areas : ndarray of shape ``(cell,)``
        Piece areas [km^2]; masked pieces carry exactly 0.
    centroids : ndarray of shape ``(cell, 2)``
        Shoelace centroids of the pieces [km]; masked cells carry the cell centre (finite).
    mask : ndarray of bool, shape ``(cell,)``
        True where the piece area exceeds ``16 u_mach h^2`` (pieces of zero or round-off area are masked).

    Raises
    ------
    ValueError
        For ``h <= 0`` or an invalid polygon.
    """
    if not (h > 0.0 and math.isfinite(h)):
        raise ValueError(f"h must be positive and finite, got {h}")
    v = check_convex_ccw(vertices)
    lo = v.min(axis=0)
    local = v - lo  # differences first
    extent = local.max(axis=0)
    n_x = max(1, math.ceil(float(extent[0]) / h))
    n_y = max(1, math.ceil(float(extent[1]) / h))
    n_cell = n_x * n_y
    ix = np.tile(np.arange(n_x), n_y).astype(np.float64)
    iy = np.repeat(np.arange(n_y), n_x).astype(np.float64)
    x_lo, y_lo = ix * h, iy * h
    buf = 4 + v.shape[0]
    poly = np.zeros((n_cell, buf, 2))
    poly[:, 0] = np.stack([x_lo, y_lo], axis=1)
    poly[:, 1] = np.stack([x_lo + h, y_lo], axis=1)
    poly[:, 2] = np.stack([x_lo + h, y_lo + h], axis=1)
    poly[:, 3] = np.stack([x_lo, y_lo + h], axis=1)
    count = np.full(n_cell, 4)
    for k in range(local.shape[0]):
        poly, count = _clip_half_plane(poly, count, local[k], local[(k + 1) % local.shape[0]])
    # pad invalid slots with vertex 0 so the cyclic shoelace sums only the closing edge once
    idx = np.arange(buf)[None, :]
    pad = idx >= count[:, None]
    first = poly[:, :1, :]
    poly = np.where(pad[..., None], first, poly)
    nxt = np.roll(poly, -1, axis=1)
    ref = first
    p, q = poly - ref, nxt - ref
    cross = p[..., 0] * q[..., 1] - q[..., 0] * p[..., 1]
    area = 0.5 * cross.sum(axis=1)
    mask = area > 16.0 * np.finfo(np.float64).eps * h * h
    safe = np.where(mask, area, 1.0)
    cx = np.sum((p[..., 0] + q[..., 0]) * cross, axis=1) / (6.0 * safe) + ref[:, 0, 0]
    cy = np.sum((p[..., 1] + q[..., 1]) * cross, axis=1) / (6.0 * safe) + ref[:, 0, 1]
    centre = np.stack([x_lo + 0.5 * h, y_lo + 0.5 * h], axis=1)
    centroids = np.where(mask[:, None], np.stack([cx, cy], axis=1), centre) + lo
    return np.where(mask, area, 0.0), centroids, mask
