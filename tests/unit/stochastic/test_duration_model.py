"""Unit tests of ``eqhazard.stochastic.duration_model`` (contract phase-08 E12; owner W4).

Reference key: none read. Every number is a test design parameter (chosen, deliberately not equal to a published
parameter set) or a structural integer. Every expected value is rebuilt here with NumPy from E12:
``T_gm = c_s / f_c + T_p(R)``, ``T_p`` the piecewise-linear function through the nodes with slope ``slope_last``
beyond the last node (``np.interp`` plus a slope term).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from eqhazard.stochastic._components import AbstractDuration
from eqhazard.stochastic.duration_model import BooreDuration
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

C_S = 0.7  # design source-duration factor
SLOPE = 0.043  # design path-duration slope [s/km]


def _expected(c_s, fc, r, nodes, d, slope):
    """E12 rebuilt with NumPy: source term plus np.interp inside the nodes plus linear continuation beyond."""
    r = np.asarray(r, float)
    path = np.interp(r, nodes, d) + slope * np.maximum(r - nodes[-1], 0.0)
    return c_s / fc + path


def _make(dtype, nodes=(0.0,), d=(0.0,), slope=SLOPE, c_s=C_S):
    return BooreDuration(
        c_s=jnp.asarray(c_s, dtype),
        r_nodes_km=jnp.asarray(nodes, dtype),
        d_nodes_s=jnp.asarray(d, dtype),
        slope_last=jnp.asarray(slope, dtype),
    )


def test_single_linear_term_is_source_plus_slope_times_distance():
    """E12 in the Table 4 form: one node at R = 0 with d = 0 gives ``T_gm = c_s / f_c + slope R`` exactly.

    Mutant that must fail: using ``c_s * f_c`` for the source term (the value at f_c = 2 Hz changes by a factor 4).
    """
    dur = _make(jnp.float64)
    for fc, r in [(2.0, 40.0), (0.25, 0.0), (5.0, 123.0)]:
        got = float(dur(jnp.asarray(fc), jnp.asarray(r)))
        want = C_S / fc + SLOPE * r
        assert_roundoff(got - want, scale=want, n_ops=4, dtype=jnp.float64, label=f"E12 single term fc={fc} R={r}")
    assert isinstance(dur, AbstractDuration)


NODES = (0.0, 10.0, 70.0, 130.0)  # design path-duration nodes [km]
DURS = (0.0, 2.5, 4.0, 3.2)  # design durations [s] (a decreasing last segment is allowed: only continuity is required)


def test_multi_node_path_duration_matches_np_interp_and_continues_with_slope_last():
    """E12: ``T_p`` is ``np.interp`` through the nodes, held at ``d_1`` below the first node, ``slope_last`` beyond.

    Distances cover every segment, both nodes' exact values (continuity), below the first node (R = -5 is outside
    the validity range and only checks the documented hold) and beyond the last node.
    Mutant that must fail: using ``slope_last`` inside the last segment, or dropping ``d_n`` in the continuation.
    """
    dur = _make(jnp.float64, NODES, DURS)
    r = np.array([0.0, 4.0, 10.0, 33.3, 70.0, 100.0, 130.0, 131.0, 400.0])
    fc = 1.7
    got = np.array([float(dur(jnp.asarray(fc), jnp.asarray(x))) for x in r])
    want = _expected(C_S, fc, r, np.array(NODES), np.array(DURS), SLOPE)
    assert_array_roundoff(got, want, n_ops=8, dtype=jnp.float64, label="E12 multi-node T_gm")
    below = float(dur.path_duration(jnp.asarray(-5.0)))
    assert_roundoff(below - DURS[0], scale=1.0, n_ops=2, dtype=jnp.float64, label="E12 hold below first node")
    eps = 1e-9
    left = float(dur.path_duration(jnp.asarray(NODES[1] - eps)))
    right = float(dur.path_duration(jnp.asarray(NODES[1] + eps)))
    # a continuous function changes only by (segment slopes) x (2 eps) across the node: compare with the rebuild
    jump_want = np.interp(NODES[1] + eps, NODES, DURS) - np.interp(NODES[1] - eps, NODES, DURS)
    assert_roundoff(
        (right - left) - jump_want, scale=DURS[1], n_ops=8, dtype=jnp.float64, label="E12 continuity at node 2"
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_is_preserved_and_value_matches_rebuild(dtype):
    """Library code is dtype-generic: the result keeps the field dtype and matches E12 at that dtype's round-off."""
    dur = _make(dtype, NODES, DURS)
    out = dur(jnp.asarray(1.3, dtype), jnp.asarray(85.0, dtype))
    assert out.dtype == dtype
    want = _expected(C_S, 1.3, 85.0, np.array(NODES), np.array(DURS), SLOPE)
    assert_roundoff(float(out) - float(want), scale=float(want), n_ops=8, dtype=dtype, label=f"E12 {np.dtype(dtype)}")


def test_jit_equals_eager_and_vmap_equals_loop():
    """``jit`` and ``vmap`` over distance reproduce the eager scalar calls at round-off (the module is a pytree)."""
    dur = _make(jnp.float64, NODES, DURS)
    r = jnp.asarray([0.0, 5.0, 40.0, 70.0, 200.0])
    fc = jnp.asarray(0.9)
    eager = jnp.stack([dur(fc, x) for x in r])
    jitted = jax.jit(lambda d, f, rr: jax.vmap(d, in_axes=(None, 0))(f, rr))(dur, fc, r)
    assert_array_roundoff(jitted, eager, n_ops=4, dtype=jnp.float64, label="E12 jit+vmap vs loop")
    batched = jax.vmap(lambda c: BooreDuration(c, dur.r_nodes_km, dur.d_nodes_s, dur.slope_last)(fc, r[2]))(
        jnp.asarray([0.2, 0.7, 1.4])
    )
    loop = jnp.stack(
        [
            BooreDuration(c, dur.r_nodes_km, dur.d_nodes_s, dur.slope_last)(fc, r[2])
            for c in jnp.asarray([0.2, 0.7, 1.4])
        ]
    )
    assert_array_roundoff(batched, loop, n_ops=4, dtype=jnp.float64, label="E12 vmap over c_s")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"nodes": (0.0, 5.0, 5.0), "d": (0.0, 1.0, 2.0)}, "strictly increasing"),
        ({"nodes": (10.0, 5.0), "d": (0.0, 1.0)}, "strictly increasing"),
        ({"nodes": (0.0, 5.0), "d": (0.0, 1.0, 2.0)}, "equal length"),
        ({"nodes": (), "d": ()}, "length >= 1"),
        ({"c_s": -0.1}, "non-negative"),
    ],
)
def test_invalid_configuration_raises(kwargs, match):
    """Contract validity range: unordered or empty nodes and a negative ``c_s`` raise ``ValueError``.

    Nodes of different lengths are refused earlier, by the jaxtyping dimension check (``TypeCheckError``, the shared
    ``node`` dimension), which is the stricter of the two guards; the in-class length check backs it up.
    """
    err = (ValueError, TypeCheckError) if match == "equal length" else ValueError
    with pytest.raises(err, match=match if err is ValueError else None):
        _make(jnp.float64, **kwargs)


def test_derivatives_match_the_closed_form_of_E12():
    """AD (``jvp`` and ``vjp``) in every field and in ``fc`` and ``R`` equals the derivative of E12 in closed form.

    On the last segment (R = 200 km): dT/dc_s = 1 / f_c; dT/df_c = -c_s / f_c^2; dT/dslope = R - R_n;
    dT/dR = slope_last; dT/dd_n = 1; dT/dR_n = -slope_last. On a middle segment (R = 40 km, between nodes 2 and 3):
    dT/dd_2 = 1 - w and dT/dd_3 = w with w = (R - R_2) / (R_3 - R_2). Mutant that must fail: dropping the
    ``jnp.maximum`` continuation (``dT/dslope`` becomes 0).
    """
    fc, r = 1.3, 200.0
    dur = _make(jnp.float64, NODES, DURS)

    def total(d, f, rr):
        return d(f, rr)

    g = jax.grad(total, argnums=(0, 1, 2))(dur, jnp.asarray(fc), jnp.asarray(r))
    n = len(NODES)
    checks = {
        "c_s": (float(g[0].c_s), 1.0 / fc),
        "slope_last": (float(g[0].slope_last), r - NODES[-1]),
        "d_last": (float(g[0].d_nodes_s[n - 1]), 1.0),
        "r_last": (float(g[0].r_nodes_km[n - 1]), -SLOPE),
        "fc": (float(g[1]), -C_S / fc**2),
        "R": (float(g[2]), SLOPE),
    }
    for name, (got, want) in checks.items():
        assert_roundoff(got - want, scale=max(abs(want), 1.0), n_ops=4, dtype=jnp.float64, label=f"E12 d/d{name}")
    r_mid = 40.0
    gm = jax.grad(total)(dur, jnp.asarray(fc), jnp.asarray(r_mid))
    w = (r_mid - NODES[1]) / (NODES[2] - NODES[1])
    assert_roundoff(float(gm.d_nodes_s[1]) - (1 - w), scale=1.0, n_ops=4, dtype=jnp.float64, label="E12 d/dd_2")
    assert_roundoff(float(gm.d_nodes_s[2]) - w, scale=1.0, n_ops=4, dtype=jnp.float64, label="E12 d/dd_3")
    tangent = jax.jvp(
        total,
        (dur, jnp.asarray(fc), jnp.asarray(r)),
        (jax.tree_util.tree_map(jnp.ones_like, dur), 0.0 * jnp.asarray(fc), 0.0 * jnp.asarray(r)),
    )[1]
    cot = sum(jnp.sum(x) for x in jax.tree_util.tree_leaves(g[0]))
    assert_roundoff(float(tangent - cot), scale=float(abs(cot)), n_ops=8, dtype=jnp.float64, label="E12 jvp equals vjp")
