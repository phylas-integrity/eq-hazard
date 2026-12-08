"""Verification of the area-source discretization (criterion P04-C05; owner W5; no reference keys).

Law: the clipped-cell centroid rule of E19 integrates the hazard integrand of an area source with error O(h^2) (E20).
Quantity: the annual exceedance rate at one site for three IM levels,
``lambda_h(x) = sum over ruptures of rate P(ln Y > ln x | M, Rrup)`` with ``Rrup`` from ``rupture_distances`` and a
test-defined lognormal model (test design parameters, not a GMM): ``ln median = c0 + c1 M - c2 ln sqrt(Rrup^2 + c3^2)``,
``P = erfc((ln x - ln median) / (sigma sqrt 2)) / 2`` with ``scipy.special.erfc``.
Reference: the same integral by tensor Gauss-Legendre on the bilinear map of the polygon to the unit square, written in
NumPy here (never calling ``eqhazard``), checked against a finer rule.
Every parameter below is pinned by the contract (section 4, P04-C05); none is a published coefficient.
"""

import functools

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import erfc

from eqhazard.source.area import AreaSource
from eqhazard.source.distances import rupture_distances
from eqhazard.source.mfd import TruncatedGR
from eqhazard.testing.tolerances import ToleranceError, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.verification

# ---- pinned parameters (test design values) --------------------------------------------------------------------
B_VALUE, M_MIN, M_MAX, N_TOTAL, BIN_WIDTH = 1.0, 5.0, 7.4, 0.05, 0.8
M_BINS = np.array([5.4, 6.2, 7.0])  # three bins tiling [5.0, 7.4]
C0, C1, C2, C3, SIGMA = -0.5, 0.9, 1.3, 5.0, 0.65  # ln median = C0 + C1 M - C2 ln sqrt(R^2 + C3^2); sigma in ln units
LEVELS = (0.05, 0.2, 0.5)
SITE = np.array([-15.0, 10.0])
DEPTH = 8.0
POLYGONS = {
    "rectangle": ((0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)),
    "quadrilateral": ((0.0, 0.0), (38.0, 9.0), (31.0, 37.0), (-6.0, 25.0)),
}
H_COARSE, N_REFINE = 2.5, 5  # h = 2.5 / 2^k, k = 0 .. 4
HS = [H_COARSE / 2.0**k for k in range(N_REFINE)]


def _bin_rates() -> np.ndarray:
    """E12 rates rebuilt in the test with numpy.expm1 (independent of the library)."""
    beta = B_VALUE * np.log(10.0)

    def cdf(m):
        return np.expm1(-beta * (np.clip(m, M_MIN, M_MAX) - M_MIN)) / np.expm1(-beta * (M_MAX - M_MIN))

    return N_TOTAL * (cdf(M_BINS + BIN_WIDTH / 2) - cdf(M_BINS - BIN_WIDTH / 2))


def _exceed(level: float, m: np.ndarray, r_rup: np.ndarray) -> np.ndarray:
    """Test-defined lognormal exceedance probability at magnitude ``m`` and distance ``r_rup``."""
    ln_median = C0 + C1 * m - C2 * np.log(np.sqrt(r_rup**2 + C3**2))
    return erfc((np.log(level) - ln_median) / (SIGMA * np.sqrt(2.0))) / 2.0


def _polygon_area(v: np.ndarray) -> float:
    """Shoelace area of a polygon with integer coordinates (exact in float64)."""
    return 0.5 * float(np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1]))


def _reference(name: str, n: int) -> np.ndarray:
    """Tensor Gauss-Legendre ``n x n`` reference of lambda for the three levels (never calls eqhazard)."""
    v = np.asarray(POLYGONS[name])
    nodes, weights = np.polynomial.legendre.leggauss(n)
    s, t = np.meshgrid((nodes + 1) / 2, (nodes + 1) / 2, indexing="ij")
    w = np.outer(weights, weights) / 4
    # bilinear map of the unit square to the quadrilateral v0 v1 v2 v3
    xy = (
        ((1 - s) * (1 - t))[..., None] * v[0]
        + (s * (1 - t))[..., None] * v[1]
        + (s * t)[..., None] * v[2]
        + ((1 - s) * t)[..., None] * v[3]
    )
    dxy_ds = (-(1 - t))[..., None] * v[0] + (1 - t)[..., None] * v[1] + t[..., None] * v[2] - t[..., None] * v[3]
    dxy_dt = (-(1 - s))[..., None] * v[0] - s[..., None] * v[1] + s[..., None] * v[2] + (1 - s)[..., None] * v[3]
    jac = np.abs(dxy_ds[..., 0] * dxy_dt[..., 1] - dxy_ds[..., 1] * dxy_dt[..., 0])
    area = float(np.sum(w * jac))
    r = np.sqrt(np.sum((xy - SITE) ** 2, axis=-1) + DEPTH**2)
    rates = _bin_rates()
    out = []
    for level in LEVELS:
        g = sum(rates[i] * _exceed(level, M_BINS[i], r) for i in range(M_BINS.size))
        out.append(float(np.sum(w * jac * g)) / area)
    return np.asarray(out)


@functools.cache
def _lambda_ref(name: str) -> np.ndarray:
    """Return the reference lambda (96 x 96 nodes), checked against 128 x 128 at round-off."""
    fine, coarse = _reference(name, 128), _reference(name, 96)
    assert_roundoff(
        float(np.max(np.abs(fine - coarse))),
        scale=float(np.max(fine)),
        n_ops=64,
        dtype="float64",
        label=f"reference {name} 96 vs 128 nodes",
    )
    return coarse


def _source(name: str, h: float) -> AreaSource:
    mfd = TruncatedGR(
        jnp.asarray(B_VALUE), jnp.asarray(M_MIN), jnp.asarray(M_MAX), jnp.asarray(N_TOTAL), bin_width=BIN_WIDTH
    )
    return AreaSource.create(
        POLYGONS[name],
        h,
        jnp.asarray([DEPTH]),
        jnp.asarray([1.0]),
        mfd,
        jnp.asarray(M_BINS),
        jnp.asarray(0.0),
    )


def _hazard(src: AreaSource) -> np.ndarray:
    """lambda_h for the three levels from the source's ruptures and ``rupture_distances``."""
    rs = src.ruptures()
    r_rup = np.asarray(rupture_distances(rs, jnp.asarray(SITE[None, :])).rrup[0])
    m, rate = np.asarray(rs.magnitude), np.asarray(rs.rate)
    return np.asarray([float(np.sum(rate * _exceed(level, m, r_rup))) for level in LEVELS])


@functools.cache
def _errors(name: str) -> np.ndarray:
    """|lambda_h - lambda_ref| for h in HS, shape (level, 3)."""
    ref = _lambda_ref(name)
    return np.stack([np.abs(_hazard(_source(name, h)) - ref) for h in HS])


@pytest.mark.parametrize("level", range(len(LEVELS)))
@pytest.mark.parametrize("name", list(POLYGONS))
def test_area_hazard_converges_order_2(name, level):
    """E20: the centroid rule on clipped cells converges with observed order 2 (monotone) over 5 halvings of h."""
    ref = float(_lambda_ref(name)[level])
    assert_convergence_order(
        HS, _errors(name)[:, level], expected=2.0, reference_abs=ref, label=f"{name} x={LEVELS[level]}"
    )


@pytest.mark.parametrize("h", HS)
@pytest.mark.parametrize("name", list(POLYGONS))
def test_cell_areas_conserve_polygon_area(name, h):
    """E19: the clipped piece areas sum to the polygon area (exact integer shoelace in the test), n_ops 8 per cell."""
    src = _source(name, h)
    exact = _polygon_area(np.asarray(POLYGONS[name]))
    n_cells = int(src.cell_area.shape[0])
    assert_roundoff(
        abs(float(jnp.sum(src.cell_area)) - exact),
        scale=exact,
        n_ops=8 * n_cells,
        dtype="float64",
        label=f"{name} h={h} sum a_c vs A_P",
    )


@pytest.mark.parametrize("name", list(POLYGONS))
def test_total_rate_conserved(name):
    """E19: the rupture rates sum to the MFD total rate N for every h (the fractions a_c / A_P sum to 1)."""
    for h in HS:
        rs = _source(name, h).ruptures()
        n_cells = int(_source(name, h).cell_area.shape[0])
        assert_roundoff(
            abs(float(jnp.sum(rs.rate)) - N_TOTAL),
            scale=N_TOTAL,
            n_ops=8 * n_cells + 16,
            dtype="float64",
            label=f"{name} h={h} total rate",
        )


@pytest.mark.parametrize("name", list(POLYGONS))
def test_centroids_inside_polygon(name):
    """E19: every populated piece centroid lies inside the convex polygon (signed edge distances >= 0 to round-off)."""
    v = np.asarray(POLYGONS[name])
    edge = np.roll(v, -1, axis=0) - v
    length = np.hypot(edge[:, 0], edge[:, 1])
    for h in HS:
        src = _source(name, h)
        c = np.asarray(src.cell_centroid)[np.asarray(src.cell_mask)]
        d = (edge[:, 0] * (c[:, 1:2] - v[:, 1]) - edge[:, 1] * (c[:, 0:1] - v[:, 0])) / length  # (cell, edge), left > 0
        defect = max(0.0, -float(d.min()))
        assert_roundoff(defect, scale=float(np.max(np.abs(v))), n_ops=16, dtype="float64", label=f"{name} h={h} inside")


def _centre_in_polygon_variant(src: AreaSource, name: str) -> AreaSource:
    """Return the rejected mask rule: cell centres inside the polygon, area h^2 each (E20 discussion)."""
    v = np.asarray(POLYGONS[name])
    h = src.spacing
    lo = v.min(axis=0)
    n_x = int(np.ceil((v[:, 0].max() - lo[0]) / h))
    n_y = int(np.ceil((v[:, 1].max() - lo[1]) / h))
    ix, iy = np.tile(np.arange(n_x), n_y), np.repeat(np.arange(n_y), n_x)
    centre = np.stack([lo[0] + (ix + 0.5) * h, lo[1] + (iy + 0.5) * h], axis=1)
    edge = np.roll(v, -1, axis=0) - v
    d = edge[:, 0] * (centre[:, 1:2] - v[:, 1]) - edge[:, 1] * (centre[:, 0:1] - v[:, 0])
    inside = np.all(d >= 0.0, axis=1)
    assert inside.sum() < centre.shape[0]  # the polygon does not fill its bounding grid
    return eqx.tree_at(
        lambda s: (s.cell_area, s.cell_centroid, s.cell_mask),
        src,
        (jnp.asarray(np.where(inside, h * h, 0.0)), jnp.asarray(centre), jnp.asarray(inside)),
    )


def test_mask_variant_mutant_fails():
    """The centre-in-polygon variant commits O(h) area errors: at least one IM level fails the order assertion.

    Not all levels are required to fail (with other parameters a single level can pass); the contract pins that all
    three are non-monotone here, so the count of failures is logged by the failed assertions and must be at least 1.
    """
    name = "quadrilateral"
    ref = _lambda_ref(name)
    errs = np.stack([np.abs(_hazard(_centre_in_polygon_variant(_source(name, h), name)) - ref) for h in HS])
    failures = 0
    for level in range(len(LEVELS)):
        try:
            assert_convergence_order(
                HS,
                errs[:, level],
                expected=2.0,
                reference_abs=float(ref[level]),
                label=f"mask variant x={LEVELS[level]}",
            )
        except ToleranceError:
            failures += 1
    assert failures >= 1, "the centre-in-polygon variant passed the order-2 assertion at every level"
