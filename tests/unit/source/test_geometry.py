"""Unit tests of ``eqhazard.source.geometry`` (contract phase-04 E1, E2, E19) and the lazy ``eqhazard.source`` exports.

Reference key: none. Expected values are rebuilt in the test: SymPy exact trigonometry for the frame and corners,
exact rational areas and centroids for the polygon cases (hand-derived in comments). Polygon and plane parameters
are test design values.
"""

import subprocess
import sys
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from hypothesis import given
from hypothesis import strategies as st
from scipy.spatial import ConvexHull

from eqhazard.source import geometry as geo
from eqhazard.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def _exact(expr: sp.Expr) -> float:
    return float(expr.evalf(30))


# ---------------------------------------------------------------------------------------------------------
# E1: frame
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("strike", [0.0, 30.0, 90.0, 135.0, 270.0, 359.0])
@pytest.mark.parametrize("dip", [10.0, 30.0, 45.0, 90.0])
def test_frame_is_orthonormal_with_downward_dip(strike, dip):
    """(s, w) orthonormal, d_h a horizontal unit vector perpendicular to s, w pointing down (E1; n_ops 8)."""
    s, d_h, w = (np.asarray(v) for v in geo.plane_frame(jnp.asarray(strike), jnp.asarray(dip)))
    dt = jnp.asarray(strike).dtype
    for name, val, exp in (
        ("s.s", s @ s, 1.0),
        ("w.w", w @ w, 1.0),
        ("d_h.d_h", d_h @ d_h, 1.0),
        ("s.w", s @ w, 0.0),
        ("s.d_h", s @ d_h, 0.0),
        ("w.d_h - cos dip", w @ d_h - np.cos(np.deg2rad(dip)), 0.0),
    ):
        assert_roundoff(abs(val - exp), scale=1.0, n_ops=8, dtype=dt, label=f"frame {name} strike={strike} dip={dip}")
    assert w[2] > 0
    assert s[2] == 0.0
    assert d_h[2] == 0.0


def test_frame_hand_values_right_hand_dip_direction():
    """Strike 0 dips east, strike 90 dips south (dip direction 90 deg clockwise from strike); exact trig via SymPy."""
    s, d_h, w = geo.plane_frame(jnp.asarray(90.0), jnp.asarray(30.0))
    exp_s = np.asarray([1.0, 0.0, 0.0])
    exp_dh = np.asarray([0.0, -1.0, 0.0])
    exp_w = np.asarray([0.0, -_exact(sp.sqrt(3) / 2), _exact(sp.Rational(1, 2))])
    for got, exp, name in ((s, exp_s, "s"), (d_h, exp_dh, "d_h"), (w, exp_w, "w")):
        assert_array_roundoff(got, exp, n_ops=8, dtype=got.dtype, label=f"G2 frame {name}")
    s0, d0, _ = geo.plane_frame(jnp.asarray(0.0), jnp.asarray(90.0))
    assert_array_roundoff(s0, np.asarray([0.0, 1.0, 0.0]), n_ops=8, dtype=s0.dtype, label="strike 0 along north")
    assert_array_roundoff(d0, np.asarray([1.0, 0.0, 0.0]), n_ops=8, dtype=d0.dtype, label="strike 0 dips east")


def test_frame_broadcasts_and_keeps_dtype():
    """Batch shapes broadcast; float32 in gives float32 out."""
    strike = jnp.asarray([0.0, 90.0, 180.0], jnp.float32)
    s, d_h, w = geo.plane_frame(strike, jnp.asarray(45.0, jnp.float32))
    assert s.shape == d_h.shape == w.shape == (3, 3)
    assert s.dtype == jnp.float32


def test_frame_mutant_left_hand_dip_direction_fails():
    """A left-hand dip direction (d_h = (-cos, sin)) differs from the E1 hand value by O(1)."""
    _, d_h, _ = geo.plane_frame(jnp.asarray(90.0), jnp.asarray(30.0))
    wrong = np.asarray([0.0, 1.0, 0.0])
    with pytest.raises(ToleranceError):
        assert_array_roundoff(d_h, wrong, n_ops=8, dtype=d_h.dtype, label="mutant left-hand dip direction")


# ---------------------------------------------------------------------------------------------------------
# E2: site coordinates
# ---------------------------------------------------------------------------------------------------------
def test_site_coordinates_hand_cases():
    """Strike 90 (east): site (5, -2) from the origin has u = 5 along strike and t = 2 toward the dip (south)."""
    u, t = geo.site_coordinates(
        jnp.asarray(5.0), jnp.asarray(-2.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(90.0)
    )
    assert_roundoff(abs(float(u) - 5.0), scale=5.0, n_ops=8, dtype=u.dtype, label="u strike 90")
    assert_roundoff(abs(float(t) - 2.0), scale=5.0, n_ops=8, dtype=t.dtype, label="t strike 90")
    # origin shifted: differences are formed first
    u2, t2 = geo.site_coordinates(
        jnp.asarray(1005.0), jnp.asarray(498.0), jnp.asarray(1000.0), jnp.asarray(500.0), jnp.asarray(90.0)
    )
    assert_roundoff(abs(float(u2) - 5.0), scale=1000.0, n_ops=8, dtype=u2.dtype, label="u shifted origin")
    assert_roundoff(abs(float(t2) - 2.0), scale=1000.0, n_ops=8, dtype=t2.dtype, label="t shifted origin")


def test_site_coordinates_broadcast_sites_by_ruptures():
    """Sites (n, 1) against ruptures (1, m) broadcast to (n, m)."""
    x = jnp.asarray([[0.0], [3.0]])
    y = jnp.asarray([[1.0], [2.0]])
    x0 = jnp.asarray([[0.0, 1.0, 2.0]])
    u, t = geo.site_coordinates(x, y, x0, jnp.zeros((1, 3)), jnp.zeros((1, 3)))
    assert u.shape == t.shape == (2, 3)


@given(
    st.floats(0.0, 359.0),
    st.floats(-300.0, 300.0),
    st.floats(-300.0, 300.0),
)
def test_site_coordinates_preserve_distance(strike, dx, dy):
    """(u, t) is a rotation of (dx, dy): u^2 + t^2 = dx^2 + dy^2 to round-off (n_ops 8, scale the extent)."""
    u, t = geo.site_coordinates(
        jnp.asarray(dx), jnp.asarray(dy), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(strike)
    )
    extent = max(abs(dx), abs(dy), 1.0)
    got = float(np.hypot(float(u), float(t)))
    assert_roundoff(
        abs(got - float(np.hypot(dx, dy))), scale=extent, n_ops=8, dtype=u.dtype, label="rotation preserves norm"
    )


# ---------------------------------------------------------------------------------------------------------
# E1: corners
# ---------------------------------------------------------------------------------------------------------
def test_corners_hand_vertical_fault():
    """Strike 0, dip 90, L 20, W 10, Ztor 1 at P0 = (3, 4): corners in the declared order."""
    c = geo.rupture_corners(*(jnp.asarray(v) for v in (3.0, 4.0, 1.0, 0.0, 90.0, 20.0, 10.0)))
    expected = np.asarray([[3.0, 4.0, 1.0], [3.0, 24.0, 1.0], [3.0, 24.0, 11.0], [3.0, 4.0, 11.0]])
    assert c.shape == (4, 3)
    assert_array_roundoff(c, expected, n_ops=8, dtype=c.dtype, label="vertical fault corners")


def test_corners_hand_dipping_fault_exact_trig():
    """Strike 90, dip 30, L 10, W 8, Ztor 2: bottom edge sits W cos 30 south and W sin 30 deeper (SymPy exact)."""
    c = geo.rupture_corners(*(jnp.asarray(v) for v in (0.0, 0.0, 2.0, 90.0, 30.0, 10.0, 8.0)))
    dx = 8 * sp.sqrt(3) / 2
    expected = np.asarray(
        [
            [0.0, 0.0, 2.0],
            [10.0, 0.0, 2.0],
            [10.0, -_exact(dx), 2.0 + 4.0],
            [0.0, -_exact(dx), 2.0 + 4.0],
        ]
    )
    assert_array_roundoff(c, expected, n_ops=16, dtype=c.dtype, label="G2 corners")


def test_corners_batch_shape():
    """A batch of 5 ruptures gives shape (5, 4, 3)."""
    ones = jnp.ones(5)
    c = geo.rupture_corners(ones, ones, ones, 10.0 * ones, 45.0 * ones, 3.0 * ones, 2.0 * ones)
    assert c.shape == (5, 4, 3)


# ---------------------------------------------------------------------------------------------------------
# Polygons (E19)
# ---------------------------------------------------------------------------------------------------------
SQUARE = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
TRIANGLE = np.asarray([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]])  # area 8, centroid (4/3, 4/3)
RECT = np.asarray([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]])


def test_shoelace_hand_polygons():
    """Exact rational areas and centroids: unit square, right triangle, 4 x 3 rectangle."""
    for verts, area, cen, label in (
        (SQUARE, Fraction(1), (Fraction(1, 2), Fraction(1, 2)), "square"),
        (TRIANGLE, Fraction(8), (Fraction(4, 3), Fraction(4, 3)), "triangle"),
        (RECT, Fraction(12), (Fraction(2), Fraction(3, 2)), "rect"),
    ):
        a, c = geo.polygon_area_centroid(verts)
        assert_roundoff(abs(a - float(area)), scale=float(area), n_ops=8, dtype=np.float64, label=f"{label} area")
        assert_array_roundoff(
            c, np.asarray([float(cen[0]), float(cen[1])]), n_ops=8, dtype=np.float64, label=f"{label} centroid"
        )


def test_check_convex_ccw_accepts_and_rejects():
    """CCW convex passes; clockwise, non-convex (L shape), too few vertices and wrong shape raise ValueError."""
    out = geo.check_convex_ccw(TRIANGLE)
    assert out.dtype == np.float64
    assert out.shape == (3, 2)
    with pytest.raises(ValueError, match="counter-clockwise"):
        geo.check_convex_ccw(TRIANGLE[::-1])
    l_shape = np.asarray([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]])
    with pytest.raises(ValueError, match="convex"):
        geo.check_convex_ccw(l_shape)
    with pytest.raises(ValueError, match="at least 3"):
        geo.check_convex_ccw(TRIANGLE[:2])
    with pytest.raises(ValueError, match="shape"):
        geo.check_convex_ccw(np.ones((4, 3)))


def test_clip_rectangle_cells_hand():
    """4 x 3 rectangle, h = 1: 12 cells of area 1 with centroids at the cell centres, all unmasked."""
    areas, cen, mask = geo.clip_cells_to_polygon(RECT, 1.0)
    assert areas.shape == (12,)
    assert cen.shape == (12, 2)
    assert mask.shape == (12,)
    assert mask.all()
    assert_array_roundoff(areas, np.ones(12), n_ops=8, dtype=np.float64, label="rect cell areas")
    expected = np.asarray([[ix + 0.5, iy + 0.5] for iy in range(3) for ix in range(4)])
    assert_array_roundoff(cen, expected, n_ops=8, dtype=np.float64, label="rect cell centroids")


def test_clip_triangle_cells_hand():
    """Triangle (0,0),(4,0),(0,4), h = 1: 6 full cells (ix + iy <= 2), 4 half cells (ix + iy = 3), 6 masked cells."""
    areas, cen, mask = geo.clip_cells_to_polygon(TRIANGLE, 1.0)
    ix = np.tile(np.arange(4), 4)
    iy = np.repeat(np.arange(4), 4)
    s = ix + iy
    assert int(mask.sum()) == 10
    assert not mask[s >= 4].any()
    assert_array_roundoff(areas[s <= 2], np.ones(6), n_ops=8, dtype=np.float64, label="full cells")
    assert_array_roundoff(areas[s == 3], np.full(4, 0.5), n_ops=8, dtype=np.float64, label="half cells")
    assert_array_roundoff(areas[s >= 4], np.zeros(6), n_ops=8, dtype=np.float64, label="outside cells")
    assert_roundoff(abs(areas.sum() - 8.0), scale=8.0, n_ops=64, dtype=np.float64, label="triangle total area")
    # cell (ix=0, iy=3): piece (0,3),(1,3),(0,4), centroid (1/3, 10/3)
    k = int(np.flatnonzero((ix == 0) & (iy == 3))[0])
    assert_array_roundoff(cen[k], np.asarray([1 / 3, 10 / 3]), n_ops=16, dtype=np.float64, label="half cell centroid")
    assert np.all(np.isfinite(cen))


def test_clip_mutant_center_in_polygon_fails_area_conservation():
    """The centre-in-polygon variant does not conserve area on the triangle (defect 0.5 of 8), so it fails the check."""
    areas, _, mask = geo.clip_cells_to_polygon(TRIANGLE, 1.0)
    ix = np.tile(np.arange(4), 4)
    iy = np.repeat(np.arange(4), 4)
    inside = (ix + 0.5) + (iy + 0.5) <= 4.0
    wrong_total = float(inside.sum())  # whole-cell areas of the cells whose centre is inside
    with pytest.raises(ToleranceError):
        assert_roundoff(abs(wrong_total - 8.0), scale=8.0, n_ops=64, dtype=np.float64, label="mutant centre-in-polygon")
    assert_roundoff(abs(float(areas[mask].sum()) - 8.0), scale=8.0, n_ops=64, dtype=np.float64, label="clipped total")


@given(
    st.lists(st.tuples(st.floats(-20.0, 20.0), st.floats(-20.0, 20.0)), min_size=5, max_size=14, unique=True),
    st.sampled_from([2.0, 1.0, 0.5, 0.25]),
)
def test_clip_conserves_area_and_centroids_inside(points, h):
    """Random convex polygons: piece areas sum to the shoelace area (n_ops 8 per cell); centroids lie inside."""
    pts = np.asarray(points)
    try:
        hull = ConvexHull(pts)
    except Exception:  # degenerate (collinear) draw; not a case under test
        return
    verts = pts[hull.vertices]  # counter-clockwise in two dimensions
    a_poly, _ = geo.polygon_area_centroid(verts)
    if a_poly < 1.0:
        return
    verts = geo.check_convex_ccw(verts)
    areas, cen, mask = geo.clip_cells_to_polygon(verts, h)
    n_cells = areas.size
    assert_roundoff(
        abs(areas.sum() - a_poly),
        scale=a_poly,
        n_ops=8 * n_cells,
        dtype=np.float64,
        label=f"clip area h={h} cells={n_cells}",
    )
    # centroids of unmasked pieces are inside the polygon (cross products >= -round-off times extent)
    edges = np.roll(verts, -1, axis=0) - verts
    rel = cen[mask][:, None, :] - verts[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    extent = float(np.max(np.abs(verts))) + 1.0
    assert cross.min() >= -64 * np.finfo(np.float64).eps * extent * extent


# ---------------------------------------------------------------------------------------------------------
# Lazy exports of eqhazard.source
# ---------------------------------------------------------------------------------------------------------
_ACCESS = (
    "import eqhazard.source as S\nassert S.__all__\nfor n in S.__all__:\n    getattr(S, n)\nprint(len(S.__all__))\n"
)


@pytest.mark.parametrize("first", ["eqhazard.core.interfaces", "eqhazard.source"])
def test_source_exports_resolve_in_fresh_interpreters(first):
    """Importing core.interfaces or eqhazard.source first, then every exported name, exits 0 (lesson 4)."""
    code = f"import {first}\nimport eqhazard.core.interfaces, eqhazard.source\n" + _ACCESS
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_source_package_import_loads_no_submodule():
    """Importing the package loads no submodule (nothing eager)."""
    code = (
        "import sys, eqhazard.source\n"
        "bad = [m for m in sys.modules if m.startswith('eqhazard.source.')]\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_exported_names_are_owning_module_objects():
    """Every export is the object of the submodule that owns it, and ``dir`` lists it."""
    import importlib

    import eqhazard.source as S

    for name, module in S._EXPORTS.items():  # pyright: ignore[reportPrivateUsage]
        assert getattr(S, name) is getattr(importlib.import_module(f"eqhazard.source.{module}"), name)
        assert name in dir(S)
    assert set(S.__all__) == set(S._EXPORTS)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(AttributeError):
        S.no_such_name  # noqa: B018  # why: the attribute access is the test
