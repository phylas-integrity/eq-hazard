"""Unit tests of ``eqhazard.source.point`` (contract phase-04 section 2.6, equation E8; owner W5).

Reference key: none read. Every number is a test design parameter (the MFD is an explicit ``TruncatedGR``).
Laws checked: a point rupture has ``L = W = 0``, strike 0, dip 90 and ``Ztor`` equal to its depth (E8, R13); the rate of
slot ``(i, k)`` is ``r_i w_k`` with ``r_i`` the E12 incremental rate (recomputed here with ``numpy.expm1``).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.source import point as P
from eqhazard.source.mfd import TruncatedGR
from eqhazard.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.unit

B, M_MIN, M_MAX, N_TOT, BIN = 1.0, 5.0, 7.4, 0.05, 0.8  # test design parameters
M_BINS = np.array([5.4, 6.2, 7.0])  # three bins tiling [M_MIN, M_MAX]
DEPTHS = np.array([5.0, 10.0])
WEIGHTS = np.array([0.25, 0.75])  # exact binary fractions, sum 1


def _gr() -> TruncatedGR:
    f = jnp.asarray
    return TruncatedGR(f(B), f(M_MIN), f(M_MAX), f(N_TOT), bin_width=BIN)


def _source(*, rake: float = 0.0, depth_weights: np.ndarray = WEIGHTS, depths: np.ndarray = DEPTHS) -> P.PointSource:
    f = jnp.asarray
    return P.PointSource(
        x=f(3.0),
        y=f(-2.0),
        depths=f(depths),
        depth_weights=f(depth_weights),
        mfd=_gr(),
        m_bins=f(M_BINS),
        rake=f(rake),
    )


def _gr_rates_numpy() -> np.ndarray:
    """E12 rates rebuilt with numpy.expm1 (independent of the library): N [F(m + D/2) - F(m - D/2)]."""
    beta = B * np.log(10.0)
    x = M_MAX - M_MIN

    def cdf(m):
        return np.expm1(-beta * (np.clip(m, M_MIN, M_MAX) - M_MIN)) / np.expm1(-beta * x)

    return N_TOT * (cdf(M_BINS + BIN / 2) - cdf(M_BINS - BIN / 2))


def test_point_ruptures_are_point_ruptures_at_the_source_location():
    """E8: capacity magnitude x depth (magnitude-major), L = W = 0, strike 0, dip 90, Ztor = depth, P0 = (x, y)."""
    rs = _source().ruptures()
    n = M_BINS.size * DEPTHS.size
    assert rs.mask.shape == (n,)
    assert bool(np.all(np.asarray(rs.mask)))
    np.testing.assert_array_equal(np.asarray(rs.magnitude), np.repeat(M_BINS, DEPTHS.size))
    np.testing.assert_array_equal(np.asarray(rs.ztor), np.tile(DEPTHS, M_BINS.size))
    for name, val in (("length", 0.0), ("width", 0.0), ("strike", 0.0), ("dip", 90.0), ("rake", 0.0)):
        np.testing.assert_array_equal(np.asarray(getattr(rs, name)), np.full(n, val), err_msg=name)
    np.testing.assert_array_equal(np.asarray(rs.x0), np.full(n, 3.0))
    np.testing.assert_array_equal(np.asarray(rs.y0), np.full(n, -2.0))


def test_point_rates_are_bin_rate_times_depth_weight():
    """E8 and E12: rate(i, k) = r_i w_k, with r_i from numpy.expm1; the rates sum to N (bins tile the range)."""
    rs = _source().ruptures()
    expected = np.outer(_gr_rates_numpy(), WEIGHTS).ravel()
    assert_array_roundoff(np.asarray(rs.rate), expected, n_ops=8, dtype="float64", label="point rate r_i w_k")
    assert_roundoff(
        abs(float(jnp.sum(rs.rate)) - N_TOT), scale=N_TOT, n_ops=16, dtype="float64", label="point total rate = N"
    )


def test_point_rake_is_copied_to_every_rupture():
    """The rake field is the rake of every rupture."""
    rs = _source(rake=-90.0).ruptures()
    np.testing.assert_array_equal(np.asarray(rs.rake), np.full(6, -90.0))


def test_point_ruptures_under_jit_equal_eager():
    """eqx.filter_jit of ruptures() equals the eager result field by field."""
    import equinox as eqx

    src = _source()
    eager, jitted = src.ruptures(), eqx.filter_jit(lambda s: s.ruptures())(src)
    for a, b in zip(jax.tree_util.tree_leaves(eager), jax.tree_util.tree_leaves(jitted), strict=True):
        assert_array_roundoff(np.asarray(a, float), np.asarray(b, float), n_ops=4, dtype="float64", label="jit eager")


def test_point_source_is_registered_once():
    """The class registers in the commit that adds it: key 'source.point', family 'source', AD modes jvp and vjp."""
    entries = registry.select(family="source")
    keys = [e.metadata.key for e in entries]
    assert keys.count("source.point") == 1
    entry = next(e for e in entries if e.metadata.key == "source.point")
    assert entry.metadata.ad_modes == frozenset({"jvp", "vjp"})
    assert entry.metadata.non_smooth
    assert isinstance(entry.factory(), P.PointSource)
    assert P.PointSource.metadata is entry.metadata


def test_point_rejects_invalid_depth_weights_and_depths():
    """Construction checks: weights sum to 1 (a 2^-20 excess already fails), non-negative; depths >= 0; equal shapes."""
    _source(depth_weights=np.array([0.1, 0.2, 0.7]), depths=np.array([4.0, 8.0, 12.0]))  # sums to 1 at round-off: ok
    with pytest.raises(ValueError, match="sum to 1"):
        _source(depth_weights=WEIGHTS * (1.0 + 2.0**-20))
    with pytest.raises(ValueError, match="non-negative"):
        _source(depth_weights=np.array([1.25, -0.25]))
    with pytest.raises(ValueError, match="non-negative"):
        _source(depths=np.array([-1.0, 10.0]))
    with pytest.raises(ValueError, match="equal length"):  # the jaxtyping dim check fires first in the class
        P.check_depth_weights(jnp.asarray(DEPTHS), jnp.asarray([1.0]))


def test_point_traced_weights_that_do_not_sum_to_one_raise_under_jit():
    """Under jit the weight-sum check is an eqx.error_if (the same condition as the concrete ValueError)."""
    import equinox as eqx

    @eqx.filter_jit
    def total_rate(w):
        return jnp.sum(
            _source()
            .__class__(
                x=jnp.asarray(0.0),
                y=jnp.asarray(0.0),
                depths=jnp.asarray(DEPTHS),
                depth_weights=w,
                mfd=_gr(),
                m_bins=jnp.asarray(M_BINS),
                rake=jnp.asarray(0.0),
            )
            .ruptures()
            .rate
        )

    ok = float(total_rate(jnp.asarray(WEIGHTS)))
    assert_roundoff(abs(ok - N_TOT), scale=N_TOT, n_ops=16, dtype="float64", label="traced good weights")
    with pytest.raises(Exception, match="sum to 1"):
        total_rate(jnp.asarray(WEIGHTS * (1.0 + 2.0**-20)))


def test_point_ruptures_have_hypocentral_and_epicentral_distances():
    """E8 with the distances of W2: Rrup = sqrt(u^2 + t^2 + z^2), Rjb = sqrt(u^2 + t^2), Ry0 = |u|, Rx = t.

    Strike 0 gives u = north offset and t = east offset. The expected values are rebuilt from the offsets in the test.
    """
    from eqhazard.source.distances import rupture_distances

    sites = np.array([[3.0 + 6.0, -2.0 + 8.0], [3.0 - 5.0, -2.0 - 12.0]])  # offsets (east, north) (6, 8) and (-5, -12)
    d = rupture_distances(_source().ruptures(), jnp.asarray(sites))
    east, north = sites[:, 0] - 3.0, sites[:, 1] + 2.0
    z = np.tile(DEPTHS, M_BINS.size)
    epi = np.hypot(east, north)[:, None]
    hypo = np.sqrt(epi**2 + z[None, :] ** 2)
    assert_array_roundoff(np.asarray(d.rjb), np.broadcast_to(epi, d.rjb.shape), n_ops=8, dtype="float64", label="Rjb")
    assert_array_roundoff(np.asarray(d.rrup), hypo, n_ops=8, dtype="float64", label="Rrup")
    assert_array_roundoff(
        np.asarray(d.ry0), np.broadcast_to(np.abs(north)[:, None], d.ry0.shape), n_ops=8, dtype="float64", label="Ry0"
    )
    assert_array_roundoff(
        np.asarray(d.rx), np.broadcast_to(east[:, None], d.rx.shape), n_ops=8, dtype="float64", label="Rx"
    )


# ---------------------------------------------------------------------------------------------------------
# AD (declared modes jvp and vjp): Taylor slopes and adjoint consistency, scale stated per component
# ---------------------------------------------------------------------------------------------------------
AD_FIELDS = ("x", "y", "z0", "z1", "w0", "total_rate", "b_value")
AD_BASE = (3.0, -2.0, 5.0, 10.0, 0.25, N_TOT, B)  # test design values
AD_SCALE = (0.5, 0.5, 0.5, 0.5, 1.0 / 16, N_TOT / 2, 1.0 / 4)  # largest step h = scale 2^-7 per field
AD_SITES = np.array([[9.0, 6.0], [-2.0, -14.0]])  # off the epicentre: no Rjb kink within the steps (|offset| >= 10)


def _ad_quantity(p):
    """Concatenate the 6 rates and the 12 Rrup values (2 sites x 6 ruptures) of the source built from ``p``."""
    from eqhazard.source.distances import rupture_distances

    mfd = TruncatedGR(p[6], jnp.asarray(M_MIN), jnp.asarray(M_MAX), p[5], bin_width=BIN)
    src = P.PointSource(
        x=p[0],
        y=p[1],
        depths=jnp.stack([p[2], p[3]]),
        depth_weights=jnp.stack([p[4], 1.0 - p[4]]),
        mfd=mfd,
        m_bins=jnp.asarray(M_BINS),
        rake=jnp.asarray(0.0),
    )
    rs = src.ruptures()
    return jnp.concatenate([rs.rate, rupture_distances(rs, jnp.asarray(AD_SITES)).rrup.ravel()])


def test_point_declares_exactly_jvp_and_vjp():
    """No scan and no implicit solve: only jvp and vjp are declared (the other modes are not claimed)."""
    e = next(e for e in registry.select(family="source") if e.metadata.key == "source.point")
    assert e.metadata.ad_modes == frozenset({"jvp", "vjp"})
    assert e.metadata.non_smooth


@pytest.mark.parametrize("mode", ["jvp", "vjp"])
def test_point_taylor_slopes_in_every_field(mode):
    """Taylor slopes 1 and 2 of rates and Rrup in location, depths, weight, total rate and b (scale = the value).

    ``r0 = |f(p + h e) - f(p)|``, ``r1 = |f(p + h e) - f(p) - h f'(p)|`` with ``f'`` from forward mode or from the
    reverse-mode Jacobian; ``h = scale 2^-(k + 7)``, ``k = 0 .. 4``. A component exactly independent of a field must
    have derivative 0, one exactly linear in it a remainder at round-off; the number of full Taylor tests is asserted.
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
            label = f"point {mode} q[{j}] wrt {name}"
            if np.all(r0 == 0.0):
                assert float(deriv[j]) == 0.0, label
            elif float(np.max(r1)) <= 16 * np.finfo(np.float64).eps * abs(float(f0[j])):
                assert_roundoff(float(np.max(r1)), scale=abs(float(f0[j])), n_ops=16, dtype="float64", label=label)
            else:
                assert_taylor_slopes(hs, r0, r1, scale=abs(float(f0[j])), label=label)
                n_full += 1
    assert n_full >= 18  # 12 Rrup components in (x, y) at least, plus the depth, weight and b dependences


def test_point_jvp_vjp_adjoint_consistency_and_wrong_adjoint_fails():
    """<J v, w> = <v, J^T w> at round-off (scale ||J v|| ||w|| + ||v|| ||J^T w||, n_ops 64); a 1 percent error fails."""
    p0 = jnp.asarray(AD_BASE)
    k1, k2 = jax.random.split(jax.random.key(5))
    out = _ad_quantity(p0)
    v, w = jax.random.normal(k1, p0.shape), jax.random.normal(k2, out.shape)
    _, jv = jax.jvp(_ad_quantity, (p0,), (v,))
    _, pull = jax.vjp(_ad_quantity, p0)
    (jtw,) = pull(w)
    scale = float(jnp.linalg.norm(jv) * jnp.linalg.norm(w) + jnp.linalg.norm(v) * jnp.linalg.norm(jtw))
    lhs, rhs = float(jnp.vdot(jv, w)), float(jnp.vdot(v, jtw))
    assert_roundoff(abs(lhs - rhs), scale=scale, n_ops=64, dtype="float64", label="point adjoint")
    with pytest.raises(ToleranceError):
        assert_roundoff(abs(lhs - 1.01 * rhs), scale=scale, n_ops=64, dtype="float64", label="point wrong adjoint")
