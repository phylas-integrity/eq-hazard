"""Verification of ``eqhazard.source.distances`` against exact geometry (criterion P04-C01).

Reference key ``kaklamanos2011``; contract phase-04 E2 to E9.

Laws checked: the closed forms E3 to E6 against hand geometries whose expected values are built here by SymPy with
exact trigonometry (Kaklamanos, Baise and Boore, Earthquake Spectra 27(4), 2011, distance definitions). Geometry
numbers are test design parameters, not published coefficients; expected values are derived, never typed.
"""

import dataclasses
import functools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from hypothesis import assume, given
from hypothesis import strategies as st

from eqhazard.core.interfaces import ModelEntry, ModelMetadata, RuptureContext, RuptureSet
from eqhazard.source import distances as D
from eqhazard.source.rupture import make_rupture_set, reverse_strike
from eqhazard.testing.invariants import CATALOG, DistanceCase
from eqhazard.testing.provenance import reference
from eqhazard.testing.strategies import planar_ruptures
from eqhazard.testing.tolerances import ToleranceError, assert_roundoff

pytestmark = pytest.mark.verification

METRICS = ("rrup", "rjb", "rx", "ry0")
N_OPS_HAND = 32  # about 10 operations on coordinates of size extent (E2) plus a square root, with margin


@dataclasses.dataclass(frozen=True)
class Plane:
    """A planar rupture of the hand cases (angles in degrees, lengths in km)."""

    x0: int
    y0: int
    ztor: int
    strike: int
    dip: int
    length: int
    width: int


def _sym_rad(deg: int) -> sp.Expr:
    return sp.pi * sp.Integer(deg) / 180


def sympy_distances(p: Plane, sx: sp.Expr, sy: sp.Expr) -> dict[str, sp.Expr]:
    """Evaluate E2 to E6 symbolically (exact ``sympy.sqrt`` and exact trigonometry of the angle in degrees)."""
    phi, delta = _sym_rad(p.strike), _sym_rad(p.dip)
    dx, dy = sx - p.x0, sy - p.y0
    u = dx * sp.sin(phi) + dy * sp.cos(phi)
    t = dx * sp.cos(phi) - dy * sp.sin(phi)
    ln, wd, z = sp.Integer(p.length), sp.Integer(p.width), sp.Integer(p.ztor)
    ry0 = sp.Max(0, -u, u - ln)
    dt = sp.Max(0, -t, t - wd * sp.cos(delta))
    b_s = t * sp.cos(delta) - z * sp.sin(delta)
    a_star = sp.Min(sp.Max(u, 0), ln)
    b_star = sp.Min(sp.Max(b_s, 0), wd)
    rrup2 = (u - a_star) ** 2 + (t - b_star * sp.cos(delta)) ** 2 + (z + b_star * sp.sin(delta)) ** 2
    return {
        "rrup": sp.sqrt(sp.simplify(rrup2)),
        "rjb": sp.sqrt(sp.simplify(ry0**2 + dt**2)),
        "rx": t,
        "ry0": ry0,
    }


def _extent(p: Plane, sx: float, sy: float) -> float:
    return float(max(np.hypot(sx - p.x0, sy - p.y0), p.length, p.width, p.ztor + p.width))


s3 = sp.sqrt(3)
G1 = Plane(0, 0, 0, 0, 90, 20, 10)
G2 = Plane(0, 0, 2, 90, 30, 10, 8)
G3 = Plane(0, 0, 5, 0, 90, 20, 10)
G4 = Plane(0, 0, 8, 0, 90, 0, 0)
_R45 = sp.pi / 4  # rotation of case G5 (45 deg, clockwise seen from above), exact


def _rotated(x: int, y: int) -> tuple[sp.Expr, sp.Expr]:
    """Rotate the point clockwise (seen from above) by 45 deg about the origin (E9 vii)."""
    return x * sp.cos(_R45) + y * sp.sin(_R45), -x * sp.sin(_R45) + y * sp.cos(_R45)


# (id, plane, site as exact expressions, expected (rrup, rjb, rx, ry0) as exact expressions: the hand-derived values
# of the contract section 4; the test also derives them from E3 to E6 by SymPy and requires the two to agree)
G2_CASES = [
    ((5, -2), (1 + s3, 0, 2, 0)),
    ((5, 3), (sp.sqrt(13), 3, -3, 0)),
    ((5, -12), (sp.sqrt((12 - 4 * s3) ** 2 + 36), 12 - 4 * s3, 12, 0)),
    ((13, -2), (sp.sqrt(9 + (1 + s3) ** 2), 3, 2, 3)),
]
CASES = (
    [
        (f"G1{k}", G1, (sp.Integer(x), sp.Integer(y)), exp)
        for k, ((x, y), exp) in enumerate([((5, 10), (5, 5, 5, 0)), ((-3, 24), (5, 5, -3, 4)), ((0, 10), (0, 0, 0, 0))])
    ]
    + [(f"G2{k}", G2, (sp.Integer(x), sp.Integer(y)), exp) for k, ((x, y), exp) in enumerate(G2_CASES)]
    + [("G3", G3, (sp.Integer(0), sp.Integer(10)), (5, 0, 0, 0))]
    + [("G4", G4, (sp.Integer(3), sp.Integer(4)), (sp.sqrt(89), 5, 3, 4))]
    + [(f"G5{k}", dataclasses.replace(G2, strike=135), _rotated(x, y), exp) for k, ((x, y), exp) in enumerate(G2_CASES)]
)


def _library(p: Plane, sx: float, sy: float, dtype) -> D.Distances:
    a = lambda v: jnp.asarray(v, dtype=dtype)  # noqa: E731
    return D.plane_distances(a(sx), a(sy), a(p.x0), a(p.y0), a(p.ztor), a(p.strike), a(p.dip), a(p.length), a(p.width))


@pytest.mark.parametrize(
    "dtype",
    [pytest.param("float64", id="float64"), pytest.param("float32", id="float32", marks=pytest.mark.float32)],
)
@pytest.mark.parametrize(("case", "plane", "site", "hand"), CASES, ids=[c[0] for c in CASES])
def test_hand_geometries_exact(case, plane, site, hand, dtype):
    """E3 to E6 against SymPy-exact hand geometries (G1 to G5, contract section 4, P04-C01).

    The SymPy evaluation of E3 to E6 must equal the hand-derived closed form to 30 digits (checks the test
    itself); the library, run in float64 and float32, must match it at round-off (n_ops 32, scale
    max(|expected|, extent)). Reference key: kaklamanos2011 (definitions).
    """
    sx, sy = site
    exact = sympy_distances(plane, sx, sy)
    got = _library(plane, float(sx.evalf(30)), float(sy.evalf(30)), dtype)
    extent = _extent(plane, float(sx.evalf(30)), float(sy.evalf(30)))
    for name, hand_value in zip(METRICS, hand, strict=True):
        exp = exact[name].evalf(30)
        assert abs(exp - sp.sympify(hand_value).evalf(30)) < sp.Integer(10) ** -25, f"{case} {name}: SymPy vs hand"
        lib = getattr(got, name)
        assert lib.dtype == jnp.dtype(dtype)
        assert_roundoff(
            abs(float(lib) - float(exp)),
            scale=max(abs(float(exp)), extent),
            n_ops=N_OPS_HAND,
            dtype=lib.dtype,
            label=f"{case} {name} {dtype}",
        )


# ---------------------------------------------------------------------------------------------------------------
# Independent enumeration (NumPy float64, written from the definitions, not from E6)

_f = functools.partial(st.floats, allow_nan=False, allow_infinity=False)


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    f = 0.0 if denom == 0.0 else min(1.0, max(0.0, float((p - a) @ ab) / denom))
    return float(np.linalg.norm(p - (a + f * ab)))


def enumerate_distances(rp: dict[str, float], length: float, x0: float, y0: float, sx: float, sy: float):
    """Return (rrup, rjb, rx, ry0) from corners, point-to-segment distances and a cross-product inside test."""
    phi, delta = np.deg2rad(rp["strike"]), np.deg2rad(rp["dip"])
    s = np.array([np.sin(phi), np.cos(phi), 0.0])
    d_h = np.array([np.cos(phi), -np.sin(phi), 0.0])
    w = np.cos(delta) * d_h + np.sin(delta) * np.array([0.0, 0.0, 1.0])
    n = np.cross(s, w)
    p0 = np.array([x0, y0, rp["ztor"]])
    corners = np.array([p0, p0 + length * s, p0 + length * s + rp["width"] * w, p0 + rp["width"] * w])
    site = np.array([sx, sy, 0.0])
    a_s, b_s = float((site - p0) @ s), float((site - p0) @ w)
    if 0.0 <= a_s <= length and 0.0 <= b_s <= rp["width"]:
        rrup = abs(float((site - p0) @ n))
    else:
        rrup = min(_seg_dist(site, corners[k], corners[(k + 1) % 4]) for k in range(4))
    quad = corners[:, :2]
    cross = [_cross2(quad[(k + 1) % 4] - quad[k], site[:2] - quad[k]) for k in range(4)]
    inside = all(c >= 0.0 for c in cross) or all(c <= 0.0 for c in cross)
    rjb = 0.0 if inside else min(_seg_dist(site[:2], quad[k], quad[(k + 1) % 4]) for k in range(4))
    u, t = float((site - p0) @ s), float((site - p0) @ d_h)
    return rrup, rjb, t, max(0.0, -u, u - length)


@given(
    rp=planar_ruptures(),
    length=_f(1.0, 200.0),
    p0=st.tuples(_f(-100.0, 100.0), _f(-100.0, 100.0)),
    site=st.tuples(_f(-300.0, 300.0), _f(-300.0, 300.0)),
)
def test_closed_form_matches_independent_enumeration(rp, length, p0, site):
    """E6 and E5 against corners plus point-to-segment minima (independent of the clamp proof), E3 and E4 as E2.

    Rrup and Rjb at n_ops 64 and Rx, Ry0 at n_ops 16, scale extent = max(|S - P0|, L, W, Ztor + W); measured
    defects over 20000 random cases are at most 5.5 u extent (contract A.1). Key: kaklamanos2011 (definitions).
    """
    x0, y0 = p0
    sx, sy = site
    got = D.plane_distances(
        jnp.asarray(sx), jnp.asarray(sy), jnp.asarray(x0), jnp.asarray(y0), jnp.asarray(rp["ztor"]),
        jnp.asarray(rp["strike"]), jnp.asarray(rp["dip"]), jnp.asarray(length), jnp.asarray(rp["width"]),
    )  # fmt: skip
    ref = enumerate_distances(rp, length, x0, y0, sx, sy)
    extent = max(float(np.hypot(sx - x0, sy - y0)), length, rp["width"], rp["ztor"] + rp["width"])
    for name, exp, n_ops in zip(METRICS, ref, (64, 64, 16, 16), strict=True):
        lib = getattr(got, name)
        assert_roundoff(abs(float(lib) - exp), scale=extent, n_ops=n_ops, dtype=lib.dtype, label=f"enumeration {name}")


# ---------------------------------------------------------------------------------------------------------------
# Ordering and symmetry invariants (E9)


def _dist(rp: dict[str, float], length: float, x0: float, y0: float, sx: float, sy: float, strike=None) -> D.Distances:
    f = jnp.asarray
    return D.plane_distances(
        f(sx), f(sy), f(x0), f(y0), f(rp["ztor"]), f(rp["strike"] if strike is None else strike),
        f(rp["dip"]), f(length), f(rp["width"]),
    )  # fmt: skip


def _excess(lhs: float, rhs: float) -> float:
    """Amount by which ``lhs <= rhs`` is violated (0 when it holds)."""
    return max(0.0, lhs - rhs)


@given(
    rp=planar_ruptures(),
    length=_f(1.0, 200.0),
    p0=st.tuples(_f(-100.0, 100.0), _f(-100.0, 100.0)),
    site=st.tuples(_f(-300.0, 300.0), _f(-300.0, 300.0)),
    shift=st.tuples(_f(-100.0, 100.0), _f(-100.0, 100.0)),
    theta=_f(0.0, 360.0, exclude_max=True),
)
def test_distance_ordering_invariants(rp, length, p0, site, shift, theta):
    """E9 (i), (ii), (iii), (v), (vi), (vii): ordering inequalities and trace-reversal, mirror and rigid symmetries.

    Each inequality excess and each equality defect goes through ``assert_roundoff`` with scale extent and n_ops 32
    (a few operations on coordinates of size extent and a square root). Key: kaklamanos2011 (definitions).
    """
    x0, y0 = p0
    sx, sy = site
    wd, dip, ztor = rp["width"], rp["dip"], rp["ztor"]
    d = _dist(rp, length, x0, y0, sx, sy)
    rrup, rjb, rx, ry0 = (float(getattr(d, m)) for m in METRICS)
    extent = max(float(np.hypot(sx - x0, sy - y0)), length, wd, ztor + wd)
    dt = d.rrup.dtype

    def chk(defect: float, label: str, scale: float = extent) -> None:
        assert_roundoff(defect, scale=scale, n_ops=32, dtype=dt, label=f"E9 {label}")

    chk(_excess(rjb, rrup), "(i) Rjb <= Rrup")
    chk(_excess(ztor, rrup), "(ii) Ztor <= Rrup")
    upper = float(np.sqrt(rjb**2 + (ztor + wd * np.sin(np.deg2rad(dip))) ** 2))
    chk(_excess(rrup, upper), "(ii) Rrup <= sqrt(Rjb^2 + (Ztor + W sin dip)^2)")
    chk(_excess(ry0, rjb), "(iii) Ry0 <= Rjb")

    # (v) trace reversal: P0' = P0 + L s, strike' = mod(strike + 180, 360)
    phi = np.deg2rad(rp["strike"])
    rev = _dist(
        rp, length, x0 + length * np.sin(phi), y0 + length * np.cos(phi), sx, sy, (rp["strike"] + 180.0) % 360.0
    )
    chk(abs(float(rev.rx) + rx), "(v) Rx' = -Rx")
    chk(abs(float(rev.ry0) - ry0), "(v) Ry0' = Ry0")

    # (vi) mirror symmetry: S' = S - 2 t d_h reflects the site across the trace line
    t = rx
    mx, my = sx - 2.0 * t * np.cos(phi), sy + 2.0 * t * np.sin(phi)
    mir = _dist(
        rp, length, x0 + length * np.sin(phi), y0 + length * np.cos(phi), mx, my, (rp["strike"] + 180.0) % 360.0
    )
    mscale = max(extent, float(np.hypot(mx - x0, my - y0)))
    for m in ("rrup", "rjb", "rx"):
        chk(abs(float(getattr(mir, m)) - float(getattr(d, m))), f"(vi) mirror {m}", mscale)

    # (vii) rigid motion: translation, and clockwise rotation by theta about the origin with strike + theta
    vx, vy = shift
    tr = _dist(rp, length, x0 + vx, y0 + vy, sx + vx, sy + vy)
    rot_scale = max(extent, abs(sx), abs(sy), abs(x0), abs(y0), abs(vx), abs(vy)) * 2.0
    th = np.deg2rad(theta)

    def rotate(x: float, y: float) -> tuple[float, float]:
        return x * np.cos(th) + y * np.sin(th), -x * np.sin(th) + y * np.cos(th)

    rx0, ry0_ = rotate(x0, y0)
    rsx, rsy = rotate(sx, sy)
    ro = _dist(rp, length, rx0, ry0_, rsx, rsy, rp["strike"] + theta)
    for m in METRICS:
        chk(abs(float(getattr(tr, m)) - float(getattr(d, m))), f"(vii) translation {m}", rot_scale)
        chk(abs(float(getattr(ro, m)) - float(getattr(d, m))), f"(vii) rotation {m}", rot_scale)


@given(
    rp=planar_ruptures(),
    length=_f(1.0, 200.0),
    p0=st.tuples(_f(-100.0, 100.0), _f(-100.0, 100.0)),
    f_u=_f(1 / 64, 63 / 64),
    f_t=_f(1 / 64, 63 / 64),
)
def test_rjb_exactly_zero_inside_projection(rp, length, p0, f_u, f_t):
    """E5: Rjb is bitwise 0 and Ry0 bitwise 0 for sites inside the surface projection (E9 iv).

    The site is P0 + u s + t d_h with u = L f_u, t = W cos(dip) f_t and fractions in [1/64, 63/64], so the margin
    (L/64, W cos(dip)/64) exceeds the round-off of E2. Examples whose cross-strike margin is below 128 u extent
    (dip within round-off of 90 deg, where the projection is a segment) are discarded by ``assume``; the vertical
    fault is covered by ``test_rjb_exactly_zero_on_vertical_trace``. Key: kaklamanos2011 (definitions).
    """
    x0, y0 = p0
    phi, delta = np.deg2rad(rp["strike"]), np.deg2rad(rp["dip"])
    u, t = length * f_u, rp["width"] * np.cos(delta) * f_t
    sx, sy = x0 + u * np.sin(phi) + t * np.cos(phi), y0 + u * np.cos(phi) - t * np.sin(phi)
    extent = max(float(np.hypot(sx - x0, sy - y0)), length, rp["width"], rp["ztor"] + rp["width"])
    assume(rp["width"] * np.cos(delta) / 64 > 128 * np.finfo(np.float64).eps * extent)
    d = _dist(rp, length, x0, y0, sx, sy)
    assert float(d.rjb) == 0.0
    assert float(d.ry0) == 0.0


def test_rjb_exactly_zero_on_vertical_trace():
    """E5 with dip 90: the projection is the segment t = 0; a site on it (strike 0, exact coordinates) gives 0."""
    rp = {"ztor": 3.0, "strike": 0.0, "dip": 90.0, "width": 12.0}
    d = _dist(rp, 40.0, 5.0, -7.0, 5.0, 11.0)
    assert float(d.rjb) == 0.0
    assert float(d.ry0) == 0.0
    assert float(d.rx) == 0.0


# ---------------------------------------------------------------------------------------------------------------
# Catalog invariant ``distance_ordering`` on the library's own geometry

_STRIKES = (0.0, 90.0, 180.0, 270.0)
_GRID = (-15.0, -5.0, 5.0, 15.0)  # 16 sites in a 40 km box; test design parameters
_MARGIN = 1 / 64  # km; sites closer than this to the projection edge are not counted as above the rupture


def _smoke_rset(dip: float) -> RuptureSet:
    """Return four ruptures (strikes 0, 90, 180, 270), length 20 km, width 15 km, Ztor 1 km, dip ``dip``."""
    n = len(_STRIKES)
    f = lambda v: jnp.full(n, v)  # noqa: E731
    return make_rupture_set(
        magnitude=f(6.5), rake=f(0.0), dip=f(dip), ztor=f(1.0), width=f(15.0), rate=f(0.01),
        mask=jnp.ones(n, bool), strike=jnp.asarray(_STRIKES), length=f(20.0), x0=f(0.0), y0=f(0.0),
    )  # fmt: skip


def _scenarios(rs: RuptureSet) -> RuptureContext:
    ctxs = [D.rupture_context(rs, jnp.asarray([x, y])) for x in _GRID for y in _GRID]
    return jax.tree.map(lambda *a: jnp.concatenate(a), *ctxs)


def _above(rs: RuptureSet) -> np.ndarray:
    """Return, independently in NumPy, whether each (site, rupture) scenario is inside the projection by a margin."""
    out = []
    for x in _GRID:
        for y in _GRID:
            for k in range(len(_STRIKES)):
                phi, delta = np.deg2rad(_STRIKES[k]), np.deg2rad(float(rs.dip[k]))
                u, t = x * np.sin(phi) + y * np.cos(phi), x * np.cos(phi) - y * np.sin(phi)
                tmax = float(rs.width[k]) * np.cos(delta)
                out.append(_MARGIN < u < float(rs.length[k]) - _MARGIN and _MARGIN < t < tmax - _MARGIN)
    return np.asarray(out)


@pytest.mark.parametrize("dip", [30.0, 45.0, 60.0, 90.0])
def test_catalog_distance_ordering_on_library_cases(dip):
    """CATALOG['distance_ordering'] (Rjb <= Rrup, Rjb = 0 above, Rx flips) on the library's geometry, dips 30 to 90.

    Strikes {0, 90, 180, 270}, L 20 km, 16 sites in a 40 km box with at least one |Rx| >= 10 km; the checker's
    n_ops 4 holds for these axis-aligned strikes (contract A.2). Key: kaklamanos2011 (definitions).
    """
    rs = _smoke_rset(dip)
    case = DistanceCase(_scenarios(rs), jnp.asarray(_above(rs)), _scenarios(reverse_strike(rs)))
    assert float(jnp.max(jnp.abs(case.rupture.rx))) >= 10.0
    if dip < 90.0:
        assert bool(case.above.any())  # not vacuous: some scenarios are above the rupture
    entry = ModelEntry(ModelMetadata(key=f"distances dip {dip:g}", name="distances"), factory=dict, smoke_case=dict)
    out = CATALOG["distance_ordering"](entry, case)
    assert out["max_rjb_above"] == 0.0
    assert out["max_rjb_excess"] == 0.0


# ---------------------------------------------------------------------------------------------------------------
# Mutants: wrong implementations must fail the same assertion on the hand cases


def _mutant(kind: str, p: Plane, sx: float, sy: float) -> dict[str, float]:
    """Return (rrup, rjb, rx, ry0) of a deliberately wrong implementation (NumPy float64)."""
    phi, delta = np.deg2rad(p.strike), np.deg2rad(p.dip)
    dx, dy = sx - p.x0, sy - p.y0
    u = dx * np.sin(phi) + dy * np.cos(phi)
    t = dx * np.cos(phi) - dy * np.sin(phi)
    if kind == "left_hand_dip":  # d_h = (-cos phi, sin phi): the dip direction on the left of the strike
        t = -t
    ln, wd, z = float(p.length), float(p.width), float(p.ztor)
    ry0 = max(0.0, -u, u - ln)
    dt = max(0.0, -t, t - wd * np.cos(delta))
    rjb = float(np.hypot(ry0, t)) if kind == "rjb_top_edge_only" else float(np.hypot(ry0, dt))
    b_s = t * np.cos(delta) - z * np.sin(delta)
    b_star = b_s if kind == "rrup_no_b_clamp" else min(max(b_s, 0.0), wd)
    a_star = min(max(u, 0.0), ln)
    rrup = float(np.sqrt((u - a_star) ** 2 + (t - b_star * np.cos(delta)) ** 2 + (z + b_star * np.sin(delta)) ** 2))
    return {"rrup": rrup, "rjb": rjb, "rx": float(t), "ry0": float(ry0)}


@pytest.mark.parametrize("kind", ["rjb_top_edge_only", "left_hand_dip", "rrup_no_b_clamp"])
def test_distance_mutants_fail(kind):
    """The hand-case assertion of ``test_hand_geometries_exact`` rejects each of three wrong implementations.

    Mutants: Rjb from the top edge only (ignores the surface projection width), a left-hand dip direction
    (Rx sign flipped) and Rrup without clamping the down-dip coordinate. The correct mutant-free path
    (``kind="none"``) passes the same loop, so the loop is not vacuous. Key: kaklamanos2011 (definitions).
    """

    def run(which: str) -> None:
        for case, plane, (sx, sy), _ in CASES:
            exact = sympy_distances(plane, sx, sy)
            fx, fy = float(sx.evalf(30)), float(sy.evalf(30))
            got = _mutant(which, plane, fx, fy)
            for name in METRICS:
                assert_roundoff(
                    abs(got[name] - float(exact[name].evalf(30))),
                    scale=max(abs(float(exact[name].evalf(30))), _extent(plane, fx, fy)),
                    n_ops=N_OPS_HAND,
                    dtype=np.float64,
                    label=f"mutant {which} {case} {name}",
                )

    run("none")
    with pytest.raises(ToleranceError):
        run(kind)


def test_rx_sign_convention_matches_source():
    """Rx is positive on the hanging-wall side and negative on the footwall side (Kaklamanos et al. 2011, p. 1224).

    Reference key ``kaklamanos2011.distance_conventions`` (VERIFIED, registered as a tabulated scalar 1.0, not
    derived as the contract proposed). The expected signs are parsed from ``ref.quote`` by regex, must equal
    ``ref.value``, and must equal the sign of the library Rx at the G2 hanging-wall site (5, -2) and the G2
    footwall site (5, 3).
    """
    ref = reference("kaklamanos2011.distance_conventions")
    pos = re.search(r"positive for sites on the hanging-wall side", ref.quote)
    neg = re.search(r"negative for sites on the footwall side", ref.quote)
    assert pos is not None
    assert neg is not None
    expected_hw, expected_fw = 1.0, -1.0  # sign of the quoted words "positive" and "negative"
    assert float(ref.value) == expected_hw
    hw = _library(G2, 5.0, -2.0, "float64")
    fw = _library(G2, 5.0, 3.0, "float64")
    assert float(np.sign(float(hw.rx))) == expected_hw
    assert float(np.sign(float(fw.rx))) == expected_fw
    # the hanging-wall site lies over the rupture (Rjb = 0), the footwall site does not: the sides are physical
    assert float(hw.rjb) == 0.0
    assert float(fw.rjb) > 0.0
    wrong = _mutant("left_hand_dip", G2, 5.0, -2.0)
    assert float(np.sign(wrong["rx"])) != expected_hw
