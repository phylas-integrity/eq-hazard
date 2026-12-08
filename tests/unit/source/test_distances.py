"""Unit tests of ``eqhazard.source.distances`` (contract phase-04 section 2.3, E7).

Reference key: none (the Rx sign test that reads ``kaklamanos2011.distance_conventions`` is in
``tests/verification/source/test_distances.py``). Test numbers are design parameters.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.source import distances as D
from eqhazard.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def test_sqrt_safe_value_is_sqrt_and_zero_below():
    """E7: sqrt_safe(q) equals sqrt(q) for q > 0 and is exactly 0 for q <= 0; the value is exact."""
    q = jnp.array([4.0, 2.25, 1.0 / 64, 0.0, -1.0])
    got = np.asarray(D.sqrt_safe(q))
    exp = np.sqrt(np.maximum(np.asarray(q), 0.0))
    assert_array_roundoff(got, exp, n_ops=1, dtype=got.dtype, label="sqrt_safe value")
    assert got[3] == 0.0
    assert got[4] == 0.0


def test_sqrt_safe_gradient_finite_and_zero_at_zero():
    """E7: d sqrt_safe / dq = 1 / (2 sqrt q) for q > 0, and the declared subgradient 0 at and below 0."""
    q = jnp.array([4.0, 0.25, 0.0, -3.0])
    g = np.asarray(jax.vmap(jax.grad(D.sqrt_safe))(q))
    assert np.all(np.isfinite(g))
    assert g[2] == 0.0
    assert g[3] == 0.0
    exp = 1.0 / (2.0 * np.sqrt(np.asarray(q[:2])))
    assert_array_roundoff(g[:2], exp, n_ops=2, dtype=g.dtype, label="sqrt_safe gradient")


def test_sqrt_safe_mutant_plain_sqrt_gradient_is_not_finite():
    """The plain sqrt has an infinite gradient at 0; the same finiteness assertion fails for it (not vacuous)."""
    g = float(jax.grad(jnp.sqrt)(jnp.asarray(0.0)))
    with pytest.raises(AssertionError):
        assert np.isfinite(g)
    assert_roundoff(0.0, scale=1.0, n_ops=1, dtype=np.float64, label="sqrt_safe mutant guard")
    with pytest.raises(ToleranceError):
        assert_roundoff(1.0, scale=1.0, n_ops=1, dtype=np.float64, label="sqrt_safe mutant guard")


def _rset(mask=(True, True, True)):
    """Return a three-slot rupture set (test design parameters, one slot optionally padded)."""
    from eqhazard.source.rupture import make_rupture_set

    f = jnp.asarray
    return make_rupture_set(
        magnitude=f([6.5, 7.0, 7.5]),
        rake=f([0.0, 90.0, -90.0]),
        dip=f([90.0, 45.0, 30.0]),
        ztor=f([0.0, 2.0, 4.0]),
        width=f([10.0, 12.0, 20.0]),
        rate=f([0.01, 0.02, 0.005]),
        mask=f(mask, dtype=bool),
        strike=f([0.0, 120.0, 250.0]),
        length=f([30.0, 50.0, 80.0]),
        x0=f([0.0, 10.0, -20.0]),
        y0=f([0.0, -5.0, 15.0]),
    )


_SITES = jnp.array([[5.0, 12.0], [-30.0, 4.0], [40.0, -25.0], [0.0, 0.0]])


def test_rupture_distances_shape_and_elementwise_match_plane_distances():
    """``rupture_distances`` has shape (site, rupture) and entry (i, j) equals ``plane_distances`` of site i, slot j."""
    rs = _rset()
    d = D.rupture_distances(rs, _SITES)
    for m in ("rrup", "rjb", "rx", "ry0"):
        assert getattr(d, m).shape == (4, 3)
    for i in range(4):
        for j in range(3):
            one = D.plane_distances(
                _SITES[i, 0], _SITES[i, 1], rs.x0[j], rs.y0[j], rs.ztor[j], rs.strike[j], rs.dip[j], rs.length[j],
                rs.width[j],
            )  # fmt: skip
            for m in ("rrup", "rjb", "rx", "ry0"):
                got, exp = float(getattr(d, m)[i, j]), float(getattr(one, m))
                assert_roundoff(abs(got - exp), scale=max(abs(exp), 1.0), n_ops=1, dtype=np.float64, label=f"slot {m}")


def test_rupture_context_copies_rupture_fields_and_distances():
    """``rupture_context`` maps rupture slots to scenarios: parameters copied, distances those of the site."""
    rs = _rset()
    site = _SITES[0]
    ctx = D.rupture_context(rs, site)
    for name in ("magnitude", "rake", "dip", "ztor", "width"):
        assert np.array_equal(np.asarray(getattr(ctx, name)), np.asarray(getattr(rs, name)))
    d = D.rupture_distances(rs, site[None, :])
    for ctx_name, name in (("rrup", "rrup"), ("rjb", "rjb"), ("rx", "rx")):
        assert_array_roundoff(
            getattr(ctx, ctx_name), getattr(d, name)[0], n_ops=1, dtype=np.float64, label=f"context {ctx_name}"
        )
    assert ctx.rrup.shape == (3,)
    assert ctx.estimated == ()


def test_rupture_context_padded_slots_are_finite():
    """A padded slot (geometry copied from slot 0) gives finite distances and finite gradients (no NaN reaches AD)."""
    rs = _rset(mask=(True, False, False))
    ctx = D.rupture_context(rs, _SITES[1])
    for name in ("rrup", "rjb", "rx"):
        assert np.all(np.isfinite(np.asarray(getattr(ctx, name))))
    g = jax.grad(lambda s: jnp.sum(D.rupture_context(rs, s).rrup))(_SITES[1])
    assert np.all(np.isfinite(np.asarray(g)))


def test_rupture_distances_reversed_set_flips_rx():
    """E9 (v) through ``reverse_strike``: the reversed set has Rx' = -Rx and the same Ry0."""
    from eqhazard.source.rupture import reverse_strike

    rs = _rset()
    d, r = D.rupture_distances(rs, _SITES), D.rupture_distances(reverse_strike(rs), _SITES)
    assert_array_roundoff(r.rx, -np.asarray(d.rx), n_ops=32, dtype=np.float64, label="reversed rx")
    assert_array_roundoff(r.ry0, d.ry0, n_ops=32, dtype=np.float64, label="reversed ry0")
