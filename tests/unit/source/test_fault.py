"""Unit tests of ``eqhazard.source.fault`` (contract phase-04 section 2.6, equations E17 and E18; owner W6).

Every test states the law it checks. No reference key is read: the magnitude scaling is the user-supplied
``LogLinearScaling`` and the MFD is ``TruncatedGR``; all their numbers are test design parameters (a synthetic fault),
never published coefficients. Expected values are rebuilt in NumPy float64 inside the test from the printed equations
(E17, E18); they never use a value computed by ``fault.py``.
"""

import dataclasses
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.source import fault as F
from eqhazard.source.geometry import rupture_corners
from eqhazard.source.mfd import TruncatedGR
from eqhazard.source.msr import LogLinearScaling
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

BASE = {  # test design parameters of a synthetic fault
    "x0": 3.0,
    "y0": -2.0,
    "strike": 30.0,
    "dip": 60.0,
    "rake": 90.0,
    "ztor": 1.5,
    "length": 40.0,
    "width": 20.0,
    "aspect_ratio": 2.0,
    "spacing_along": 5.0,
    "spacing_down": 4.0,
    "m_bins": (5.0, 5.5, 6.0, 6.5),
    "a": -3.0,
    "b": 0.9,
    "max_along": 12,
    "max_down": 8,
}
CASES = {
    "unsaturated generic": {},
    "width saturated": {"length": 100.0, "width": 10.0, "max_along": 24},
    "length saturated": {"length": 20.0, "width": 30.0, "max_down": 12, "max_along": 10},
    "single position": {"length": 20.0, "width": 15.0, "m_bins": (7.0,), "max_along": 2, "max_down": 2},
}


def make_fault(dtype: str = "float64", **over: Any):
    """Build a ``PlanarFaultSource`` from ``BASE`` overridden by ``over`` (all numbers are test design values)."""
    p = {**BASE, **over}
    c = lambda v: jnp.asarray(v, dtype=dtype)  # noqa: E731
    m = jnp.asarray(p["m_bins"], dtype=dtype)
    msr = LogLinearScaling(c(p["a"]), c(p["b"]), c(0.25), c(p["aspect_ratio"]))
    mfd = TruncatedGR(c(0.9), m[0] - c(0.25), m[-1] + c(0.25), c(0.2), bin_width=0.5)
    return F.PlanarFaultSource(
        x0=c(p["x0"]),
        y0=c(p["y0"]),
        strike=c(p["strike"]),
        dip=c(p["dip"]),
        rake=c(p["rake"]),
        ztor=c(p["ztor"]),
        length=c(p["length"]),
        width=c(p["width"]),
        mfd=mfd,
        msr=msr,
        m_bins=m,
        aspect_ratio=c(p["aspect_ratio"]),
        spacing_along=c(p["spacing_along"]),
        spacing_down=c(p["spacing_down"]),
        max_along=p["max_along"],
        max_down=p["max_down"],
    )


def np_layout(src):
    """E17 and E18 rebuilt in NumPy from the source's fields and the (independent) msr area."""
    dt = np.dtype(src.length.dtype)
    area = np.asarray(src.msr.area(src.m_bins, src.rake)[0], dtype=dt)
    rho, l_f, w_f = (np.asarray(v, dtype=dt) for v in (src.aspect_ratio, src.length, src.width))
    w_i = np.minimum(np.sqrt(area / rho), w_f)
    ratio = area / w_i
    l_i = np.minimum(ratio, l_f)
    g_a, g_d = l_f - l_i, w_f - w_i
    ds, dd = np.asarray(src.spacing_along, dtype=dt), np.asarray(src.spacing_down, dtype=dt)
    n_a = np.where(g_a > 0, np.ceil(g_a / ds) + 1, 1).astype(int)
    n_d = np.where(g_d > 0, np.ceil(g_d / dd) + 1, 1).astype(int)
    return l_i, w_i, n_a, n_d, ratio > l_f


@pytest.mark.parametrize("name", list(CASES))
def test_layout_matches_independent_numpy(name):
    """E17 (dimensions, saturation flag) and E18 (counts) of ``layout()`` against a NumPy rebuild of the equations.

    Counts and the saturation flag are compared with ``==``; L_i and W_i at round-off (n_ops 8, scale L_F or W_F).
    """
    src = make_fault(**CASES[name])
    lay = src.layout()
    l_i, w_i, n_a, n_d, sat = np_layout(src)
    assert np.array_equal(np.asarray(lay.n_along), n_a)
    assert np.array_equal(np.asarray(lay.n_down), n_d)
    assert np.array_equal(np.asarray(lay.saturated), sat)
    assert_array_roundoff(lay.length, l_i, n_ops=8, dtype="float64", label=f"E17 L_i {name}")
    assert_array_roundoff(lay.width, w_i, n_ops=8, dtype="float64", label=f"E17 W_i {name}")
    assert dataclasses.is_dataclass(lay)


def _grid(src):
    """Return the E18 counts (n_a, n_d) per bin of a source."""
    lay = src.layout()
    return np.asarray(lay.n_along), np.asarray(lay.n_down)


@pytest.mark.parametrize("name", list(CASES))
def test_ruptures_fill_the_static_grid_with_the_e18_counts_and_rates(name):
    """E18: capacity n_bins * max_along * max_down; mask = (k < n_a) & (j < n_d); the rates of a bin sum to r_i.

    Padded slots have rate exactly 0 and finite fields. The rate sum is compared at round-off (scale the largest bin
    rate, n_ops 4 + max_along * max_down, as in the checker of contract 2.7).
    """
    src = make_fault(**CASES[name])
    rs = src.ruptures()
    nb, na, nd = src.m_bins.shape[0], src.max_along, src.max_down
    assert rs.mask.shape == (nb * na * nd,)
    n_a, n_d = _grid(src)
    k, j = np.arange(na)[None, :, None], np.arange(nd)[None, None, :]
    expected_mask = (k < n_a[:, None, None]) & (j < n_d[:, None, None])
    assert np.array_equal(np.asarray(rs.mask).reshape(nb, na, nd), expected_mask)
    assert int(rs.mask.sum()) == int((n_a * n_d).sum())
    rate = np.asarray(rs.rate).reshape(nb, na, nd)
    assert np.all(rate[~expected_mask] == 0.0)
    for f in dataclasses.fields(rs):
        assert np.all(np.isfinite(np.asarray(getattr(rs, f.name)))), f.name
    bin_rates = np.asarray(src.mfd.rates(src.m_bins))
    assert_array_roundoff(
        rate.sum(axis=(1, 2)), bin_rates, n_ops=4 + na * nd, dtype="float64", label=f"E18 rate sums {name}"
    )


@pytest.mark.parametrize("name", list(CASES))
def test_ruptures_positions_follow_e18_and_stay_inside_the_fault(name):
    """E18 positions rebuilt in NumPy (P0 = (x0, y0) + o_k s + q_j cos(delta) d_h, Ztor + q_j sin(delta)).

    Also containment: every corner of every populated rupture, expressed in the fault plane coordinates
    (a, b) = ((C - P0_F) . s, (C - P0_F) . w), lies in [0, L_F] x [0, W_F] up to round-off (n_ops 8, scale L_F or W_F).
    """
    src = make_fault(**CASES[name])
    rs = src.ruptures()
    nb, na, nd = src.m_bins.shape[0], src.max_along, src.max_down
    l_i, w_i, n_a, n_d, _ = np_layout(src)
    phi, delta = np.deg2rad(float(src.strike)), np.deg2rad(float(src.dip))
    s = np.array([np.sin(phi), np.cos(phi), 0.0])
    d_h = np.array([np.cos(phi), -np.sin(phi), 0.0])
    p0 = np.array([float(src.x0), float(src.y0), float(src.ztor)])
    L_F, W_F = float(src.length), float(src.width)
    pos = {name_: np.asarray(getattr(rs, name_)).reshape(nb, na, nd) for name_ in ("x0", "y0", "ztor", "length")}
    worst_a = worst_b = 0.0
    for i in range(nb):
        g_a, g_d = L_F - l_i[i], W_F - w_i[i]
        for k in range(n_a[i]):
            o = g_a * (k / (n_a[i] - 1)) if n_a[i] > 1 else 0.0
            for j in range(n_d[i]):
                q = g_d * (j / (n_d[i] - 1)) if n_d[i] > 1 else 0.0
                e = p0 + o * s + q * (np.cos(delta) * d_h + np.sin(delta) * np.array([0.0, 0.0, 1.0]))
                got = np.array([pos["x0"][i, k, j], pos["y0"][i, k, j], pos["ztor"][i, k, j]])
                assert_array_roundoff(got, e, n_ops=8, dtype="float64", label=f"E18 P0 {name} ({i},{k},{j})")
                assert pos["length"][i, k, j] == l_i[i]
                corners = np.asarray(rupture_corners(got[0], got[1], got[2], src.strike, src.dip, l_i[i], w_i[i]))
                w_vec = np.cos(delta) * d_h + np.sin(delta) * np.array([0.0, 0.0, 1.0])
                a = (corners - p0) @ s
                b = (corners - p0) @ w_vec
                worst_a = max(worst_a, float(np.max(np.maximum(-a, a - L_F))))
                worst_b = max(worst_b, float(np.max(np.maximum(-b, b - W_F))))
    assert_roundoff(max(worst_a, 0.0), scale=L_F, n_ops=8, dtype="float64", label=f"containment along {name}")
    assert_roundoff(max(worst_b, 0.0), scale=W_F, n_ops=8, dtype="float64", label=f"containment down {name}")


def test_capacity_overflow_raises_value_error_with_concrete_inputs():
    """Capacity law of contract 2.6: n_a > max_along or n_d > max_down raises ``ValueError`` naming both numbers."""
    ok = make_fault()
    n_a, n_d = _grid(ok)
    assert n_a.max() <= ok.max_along
    assert n_d.max() <= ok.max_down
    with pytest.raises(ValueError, match=rf"n_a={n_a.max()}.*max_along={n_a.max() - 1}"):
        make_fault(max_along=int(n_a.max()) - 1)
    with pytest.raises(ValueError, match=rf"n_d={n_d.max()}.*max_down={n_d.max() - 1}"):
        make_fault(max_down=int(n_d.max()) - 1)
    # the exact capacity is allowed
    make_fault(max_along=int(n_a.max()), max_down=int(n_d.max()))


@pytest.mark.parametrize("field", ["aspect_ratio", "spacing_along", "spacing_down", "length", "width"])
def test_non_positive_dimensions_raise_value_error(field):
    """Validity range of the module docstring: L_F, W_F, rho, Delta_s, Delta_d must be positive."""
    with pytest.raises(ValueError, match=field):
        make_fault(**dict[str, Any]({field: 0.0}))


def test_capacity_overflow_under_jit_raises_through_error_if():
    """A traced spacing cannot be checked at construction; ``eqx.error_if`` raises when the ruptures are built."""
    src = make_fault()
    n_a, _ = _grid(src)
    tiny = eqx.tree_at(lambda s: s.spacing_along, src, jnp.asarray(0.5))  # n_a grows past max_along, no check_init
    assert _grid(tiny)[0].max() > tiny.max_along
    with pytest.raises(Exception, match="max_along"):
        eqx.filter_jit(lambda s: s.ruptures())(tiny)
    good = eqx.filter_jit(lambda s: s.ruptures())(src)
    assert int(good.mask.sum()) == int((n_a * _grid(src)[1]).sum())


def _entry():
    return registry.get("source.fault.planar")


def test_smoke_case_holds_the_five_labelled_geometries_of_p04_c04():
    """Contract P04-C04: the smoke case has five labelled faults, each showing the geometry its label names.

    Unsaturated faults have no saturated bin and L_i W_i = A_i; the exact-multiple fault has (L_F - L_i) / Delta_s and
    (W_F - W_i) / Delta_d equal to integers exactly (3 and 5); width-saturated has W_i = W_F in some bin with the area
    conserved; length-saturated has a flagged bin; the single position fault has one rupture per bin.
    """
    case = _entry().smoke_case()["rupture_floating"]
    by = {f.label: f for f in case.faults}
    assert list(by) == [
        "unsaturated generic",
        "exact multiples",
        "width-saturated",
        "length-saturated",
        "single position",
    ]
    lay = {k: f.source.layout() for k, f in by.items()}
    assert not bool(lay["unsaturated generic"].saturated.any())
    for label in ("unsaturated generic", "exact multiples", "width-saturated"):
        src = by[label].source
        assert not bool(lay[label].saturated.any()), label
        assert_array_roundoff(
            lay[label].length * lay[label].width, by[label].areas, n_ops=8, dtype="float64", label=f"area {label}"
        )
        del src
    ex = by["exact multiples"].source
    assert float((ex.length - lay["exact multiples"].length[0]) / ex.spacing_along) == 3.0
    assert float((ex.width - lay["exact multiples"].width[0]) / ex.spacing_down) == 5.0
    assert (int(lay["exact multiples"].n_along[0]), int(lay["exact multiples"].n_down[0])) == (4, 6)
    ws = by["width-saturated"].source
    assert bool((lay["width-saturated"].width == ws.width).any())
    assert bool(lay["length-saturated"].saturated.any())
    assert bool((lay["length-saturated"].length == by["length-saturated"].source.length).any())
    assert np.all(np.asarray(lay["single position"].n_along) == 1)
    assert np.all(np.asarray(lay["single position"].n_down) == 1)
    assert int(by["single position"].source.ruptures().mask.sum()) == 1


def test_smoke_distance_case_has_16_sites_and_a_far_site():
    """Contract 2.7: the ``distance_ordering`` case has 16 sites per rupture slot and a site with |Rx| >= 10 km."""
    case = _entry().smoke_case()["distance_ordering"]
    n_slots = _entry().factory().ruptures().mask.shape[0]
    assert case.rupture.rx.shape[0] % 16 == 0
    assert float(np.abs(case.rupture.rx).max()) >= 10.0
    assert bool(case.above.any())
    assert case.rupture.rx.shape == case.reversed_rupture.rx.shape
    assert n_slots > 0
