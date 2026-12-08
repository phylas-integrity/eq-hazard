"""Unit tests of ``eqhazard.source.area`` (contract phase-04 section 2.6, equation E19; owner W5).

Reference key: none read. Every number is a test design parameter (explicit ``TruncatedGR``, hand polygons).
Laws checked: E19 rate per (cell, magnitude bin, depth) is ``r_i (a_c / A_P) w_k`` at the piece centroid with
``Ztor`` = depth; the polygon area is the sum of the piece areas; masked cells carry rate 0 and finite geometry;
non-convex or clockwise polygons raise; the derivative treats the cell geometry as constants (``stop_gradient``).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.source import area as A
from eqhazard.source.mfd import TruncatedGR
from eqhazard.testing.tolerances import (
    ToleranceError,
    assert_array_roundoff,
    assert_roundoff,
    assert_taylor_slopes,
)

pytestmark = pytest.mark.unit

B, M_MIN, M_MAX, N_TOT, BIN = 1.0, 5.0, 7.4, 0.05, 0.8  # test design parameters
M_BINS = np.array([5.4, 6.2, 7.0])
DEPTHS = np.array([5.0, 10.0])
WEIGHTS = np.array([0.25, 0.75])
RECT = ((0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0))  # area 8, spacing 1 gives 8 whole cells
TRI = ((0.0, 0.0), (4.0, 0.0), (0.0, 4.0))  # area 8; spacing 1: 6 whole, 4 half cells, 6 empty cells


def _gr() -> TruncatedGR:
    f = jnp.asarray
    return TruncatedGR(f(B), f(M_MIN), f(M_MAX), f(N_TOT), bin_width=BIN)


def _create(vertices=RECT, spacing: float = 1.0) -> A.AreaSource:
    f = jnp.asarray
    return A.AreaSource.create(vertices, spacing, f(DEPTHS), f(WEIGHTS), _gr(), f(M_BINS), f(0.0))


def _gr_rates_numpy() -> np.ndarray:
    """E12 rates rebuilt with numpy.expm1 (independent of the library)."""
    beta = B * np.log(10.0)
    x = M_MAX - M_MIN

    def cdf(m):
        return np.expm1(-beta * (np.clip(m, M_MIN, M_MAX) - M_MIN)) / np.expm1(-beta * x)

    return N_TOT * (cdf(M_BINS + BIN / 2) - cdf(M_BINS - BIN / 2))


def test_rectangle_cells_are_unit_squares_and_ruptures_sit_on_centroids():
    """E19 on a 4 x 2 rectangle, h = 1: 8 unit cells centred at half-integers; capacity cell x magnitude x depth."""
    src = _create()
    assert src.cell_area.shape == (8,)
    assert_array_roundoff(np.asarray(src.cell_area), np.ones(8), n_ops=8, dtype="float64", label="cell area")
    cx = np.tile(np.arange(4) + 0.5, 2)
    cy = np.repeat(np.arange(2) + 0.5, 4)
    assert_array_roundoff(
        np.asarray(src.cell_centroid), np.stack([cx, cy], axis=1), n_ops=8, dtype="float64", label="centroid"
    )
    rs = src.ruptures()
    n_m, n_d = M_BINS.size, DEPTHS.size
    assert rs.mask.shape == (8 * n_m * n_d,)
    np.testing.assert_array_equal(np.asarray(rs.x0), np.repeat(cx, n_m * n_d))
    np.testing.assert_array_equal(np.asarray(rs.y0), np.repeat(cy, n_m * n_d))
    np.testing.assert_array_equal(np.asarray(rs.magnitude), np.tile(np.repeat(M_BINS, n_d), 8))
    np.testing.assert_array_equal(np.asarray(rs.ztor), np.tile(DEPTHS, 8 * n_m))
    for name, val in (("length", 0.0), ("width", 0.0), ("strike", 0.0), ("dip", 90.0)):
        np.testing.assert_array_equal(np.asarray(getattr(rs, name)), np.full(rs.mask.shape, val), err_msg=name)


def test_rates_are_bin_rate_times_area_fraction_times_depth_weight_and_sum_to_n():
    """E19: rate = r_i (a_c / A_P) w_k with A_P = 8 (shoelace); the total over all slots equals N."""
    rs = _create(TRI).ruptures()
    src = _create(TRI)
    frac = np.asarray(src.cell_area) / 8.0
    expected = np.einsum("c,m,d->cmd", frac, _gr_rates_numpy(), WEIGHTS).ravel()
    assert_array_roundoff(np.asarray(rs.rate), expected, n_ops=8, dtype="float64", label="area rate")
    assert_roundoff(
        abs(float(jnp.sum(rs.rate)) - N_TOT), scale=N_TOT, n_ops=64, dtype="float64", label="area total rate = N"
    )


def test_triangle_masks_empty_cells_and_pads_with_finite_geometry():
    """The triangle at h = 1 has 10 populated cells; the 6 empty ones have rate exactly 0, mask False, finite fields."""
    src = _create(TRI)
    assert int(np.asarray(src.cell_mask).sum()) == 10
    assert_roundoff(
        abs(float(jnp.sum(src.cell_area)) - 8.0), scale=8.0, n_ops=16, dtype="float64", label="triangle area"
    )
    rs = src.ruptures()
    mask = np.asarray(rs.mask)
    assert int(mask.sum()) == 10 * M_BINS.size * DEPTHS.size
    assert np.all(np.asarray(rs.rate)[~mask] == 0.0)
    for leaf in jax.tree_util.tree_leaves(rs):
        assert np.all(np.isfinite(np.asarray(leaf, float)))


def test_invalid_polygons_raise():
    """Clockwise, non-convex and degenerate polygons raise ValueError; a bad spacing raises too."""
    with pytest.raises(ValueError, match="counter-clockwise"):
        _create(RECT[::-1])
    with pytest.raises(ValueError, match="convex"):
        _create(((0.0, 0.0), (4.0, 0.0), (1.0, 1.0), (0.0, 4.0)))
    with pytest.raises(ValueError, match="at least 3"):
        _create(((0.0, 0.0), (1.0, 1.0)))
    with pytest.raises(ValueError, match="positive"):
        _create(RECT, 0.0)


def test_constructor_rejects_cell_count_that_does_not_match_the_grid():
    """The cell arrays need n_x n_y entries for the polygon and spacing (E19 grid); 3 cells for a 4 x 2 grid raise."""
    src = _create()
    with pytest.raises(ValueError, match="cell count"):
        A.AreaSource(
            vertices=src.vertices,
            spacing=src.spacing,
            cell_area=src.cell_area[:3],
            cell_centroid=src.cell_centroid[:3],
            cell_mask=src.cell_mask[:3],
            depths=src.depths,
            depth_weights=src.depth_weights,
            mfd=src.mfd,
            m_bins=src.m_bins,
            rake=src.rake,
        )


def test_cell_geometry_is_constant_for_differentiation():
    """E19 cell arrays pass through stop_gradient: the derivative of the total rate in cell_area is exactly 0."""
    src = _create(TRI)

    def total(s):
        return jnp.sum(s.ruptures().rate)

    g = eqx.filter_grad(total)(src)
    assert float(jnp.max(jnp.abs(g.cell_area))) == 0.0
    assert float(jnp.max(jnp.abs(g.cell_centroid))) == 0.0
    assert float(g.mfd.total_rate) != 0.0


def test_area_ruptures_under_jit_equal_eager():
    """eqx.filter_jit of ruptures() equals the eager result field by field."""
    src = _create(TRI)
    eager, jitted = src.ruptures(), eqx.filter_jit(lambda s: s.ruptures())(src)
    for a, b in zip(jax.tree_util.tree_leaves(eager), jax.tree_util.tree_leaves(jitted), strict=True):
        assert_array_roundoff(np.asarray(a, float), np.asarray(b, float), n_ops=4, dtype="float64", label="jit eager")


def test_area_distances_use_the_piece_centroids():
    """With the distances of W2: Rjb is the epicentral distance to the centroid, Rrup adds the depth (E8 per cell)."""
    from eqhazard.source.distances import rupture_distances

    site = np.array([[-15.0, 10.0]])
    d = rupture_distances(_create().ruptures(), jnp.asarray(site))
    rs = _create().ruptures()
    epi = np.hypot(np.asarray(rs.x0) - site[0, 0], np.asarray(rs.y0) - site[0, 1])
    assert_array_roundoff(np.asarray(d.rjb[0]), epi, n_ops=8, dtype="float64", label="Rjb to centroid")
    assert_array_roundoff(
        np.asarray(d.rrup[0]), np.sqrt(epi**2 + np.asarray(rs.ztor) ** 2), n_ops=8, dtype="float64", label="Rrup"
    )


def test_area_source_is_registered_once_with_jvp_and_vjp():
    """The class registers in the commit that adds it: key 'source.area', family 'source', AD modes jvp and vjp."""
    entries = registry.select(family="source")
    assert [e.metadata.key for e in entries].count("source.area") == 1
    entry = next(e for e in entries if e.metadata.key == "source.area")
    assert entry.metadata.ad_modes == frozenset({"jvp", "vjp"})
    assert entry.metadata.non_smooth
    assert isinstance(entry.factory(), A.AreaSource)
    assert A.AreaSource.metadata is entry.metadata


# ---------------------------------------------------------------------------------------------------------
# AD (declared modes jvp and vjp): the polygon and cells are constants; depths, weight, N and b are differentiated
# ---------------------------------------------------------------------------------------------------------
AD_FIELDS = ("z0", "z1", "w0", "total_rate", "b_value")
AD_BASE = (5.0, 10.0, 0.25, N_TOT, B)  # test design values
AD_SCALE = (0.5, 0.5, 1.0 / 16, N_TOT / 2, 1.0 / 4)  # largest step h = scale 2^-7
AD_SITE = np.array([[-15.0, 10.0]])  # outside the polygon: no Rjb kink within the steps


def _ad_quantity(p):
    """Concatenate the 48 rates and the 48 Rrup values (1 site, 8 cells x 3 magnitudes x 2 depths)."""
    from eqhazard.source.distances import rupture_distances

    mfd = TruncatedGR(p[4], jnp.asarray(M_MIN), jnp.asarray(M_MAX), p[3], bin_width=BIN)
    src = A.AreaSource.create(
        RECT, 1.0, jnp.stack([p[0], p[1]]), jnp.stack([p[2], 1.0 - p[2]]), mfd, jnp.asarray(M_BINS), jnp.asarray(0.0)
    )
    rs = src.ruptures()
    return jnp.concatenate([rs.rate, rupture_distances(rs, jnp.asarray(AD_SITE)).rrup.ravel()])


def test_area_declares_exactly_jvp_and_vjp():
    """No scan and no implicit solve: only jvp and vjp are declared; non-smooth points are stated."""
    e = next(e for e in registry.select(family="source") if e.metadata.key == "source.area")
    assert e.metadata.ad_modes == frozenset({"jvp", "vjp"})
    assert e.metadata.non_smooth


@pytest.mark.parametrize("mode", ["jvp", "vjp"])
def test_area_taylor_slopes_in_every_differentiable_field(mode):
    """Taylor slopes 1 and 2 of rates and Rrup in depths, weight, total rate and b (scale = the value).

    ``h = scale 2^-(k + 7)``, ``k = 0 .. 4``; ``f'`` from forward mode or the reverse-mode Jacobian. A component
    exactly independent of a field has derivative 0, one exactly linear in it a remainder at round-off; the number of
    full Taylor tests is asserted.
    """
    p0 = jnp.asarray(AD_BASE)
    f = jax.jit(_ad_quantity)
    jac_rev = jax.jit(jax.jacrev(_ad_quantity))(p0)
    n_full = 0
    for i, name in enumerate(AD_FIELDS):
        e = jnp.zeros(len(AD_FIELDS)).at[i].set(1.0)
        f0, d_fwd = jax.jvp(_ad_quantity, (p0,), (e,))
        deriv = d_fwd if mode == "jvp" else jac_rev[:, i]
        hs = [AD_SCALE[i] * 2.0 ** -(k + 7) for k in range(5)]
        fh = np.stack([np.asarray(f(p0 + h * e)) for h in hs])
        for j in range(f0.shape[0]):
            r0 = np.abs(fh[:, j] - float(f0[j]))
            r1 = np.abs(fh[:, j] - float(f0[j]) - np.asarray(hs) * float(deriv[j]))
            label = f"area {mode} q[{j}] wrt {name}"
            if np.all(r0 == 0.0):
                assert float(deriv[j]) == 0.0, label
            elif float(np.max(r1)) <= 16 * np.finfo(np.float64).eps * abs(float(f0[j])):
                assert_roundoff(float(np.max(r1)), scale=abs(float(f0[j])), n_ops=16, dtype="float64", label=label)
            else:
                assert_taylor_slopes(hs, r0, r1, scale=abs(float(f0[j])), label=label)
                n_full += 1
    assert n_full >= 24  # the 48 Rrup values depend on the two depths; rates on b


def test_area_jvp_vjp_adjoint_consistency_and_wrong_adjoint_fails():
    """<J v, w> = <v, J^T w> at round-off (scale ||J v|| ||w|| + ||v|| ||J^T w||, n_ops 64); a 1 percent error fails."""
    p0 = jnp.asarray(AD_BASE)
    k1, k2 = jax.random.split(jax.random.key(9))
    out = _ad_quantity(p0)
    v, w = jax.random.normal(k1, p0.shape), jax.random.normal(k2, out.shape)
    _, jv = jax.jvp(_ad_quantity, (p0,), (v,))
    _, pull = jax.vjp(_ad_quantity, p0)
    (jtw,) = pull(w)
    scale = float(jnp.linalg.norm(jv) * jnp.linalg.norm(w) + jnp.linalg.norm(v) * jnp.linalg.norm(jtw))
    lhs, rhs = float(jnp.vdot(jv, w)), float(jnp.vdot(v, jtw))
    assert_roundoff(abs(lhs - rhs), scale=scale, n_ops=64, dtype="float64", label="area adjoint")
    with pytest.raises(ToleranceError):
        assert_roundoff(abs(lhs - 1.01 * rhs), scale=scale, n_ops=64, dtype="float64", label="area wrong adjoint")
