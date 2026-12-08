"""Differentiability of ``eqhazard.source.distances`` (declared modes jvp and vjp; contract phase-04 section 2.3).

No ``check_grads`` tolerances are used. Laws checked, each with its scale stated:

* every declared mode is exercised, and ``AD_MODES`` is exactly ``{jvp, vjp}``: no loop, so nothing else holds;
* Taylor slopes (``assert_taylor_slopes``) of each metric (Rrup, Rjb, Rx, Ry0) in each of the nine float inputs
  (site x and y, P0 x and y, Ztor, strike, dip, length, width), steps ``h = p_scale 2^-(k + 7)``, ``k = 0 .. 4``, at
  a hanging-wall interior site, a site beyond the end and a site beyond the bottom edge, each at least
  ``20 h_max`` from every declared non-smooth point (asserted); scale = the metric value. A metric that is exactly
  constant in a parameter must have derivative 0, and one exactly linear must have a remainder at round-off;
* adjoint consistency ``<J v, w> = <v, J^T w>`` with scale ``||J v|| ||w|| + ||v|| ||J^T w||`` and n_ops 64; a 1
  percent wrong adjoint is shown to fail the same assertion;
* ``jax.grad(rjb)`` is finite and exactly 0 inside the surface projection; ``jax.grad(rrup)`` is finite at
  Rrup = 0 (E7 subgradient 0).

Reference key: none. Geometry numbers are test design parameters.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.source import distances as D
from eqhazard.testing.tolerances import ToleranceError, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

PARAMS = ("site_x", "site_y", "x0", "y0", "ztor", "strike", "dip", "length", "width")
METRICS = ("rrup", "rjb", "rx", "ry0")
# parameter scales (km or deg); h = p_scale 2^-(k + 7) is 1/128 .. 1/2048 of the scale
P_SCALE = dict(zip(PARAMS, (2.0, 2.0, 2.0, 2.0, 1.0, 8.0, 8.0, 2.0, 2.0), strict=True))
KS = range(5)
# Pairs that are neither constant nor linear in the parameter, by the structure of E2 to E6: interior site, Rrup in
# strike and dip and Rx in strike (Rrup = t sin(dip) + Ztor cos(dip) is linear in the site, P0 and Ztor; Rjb and Ry0
# are identically 0); the other two sites are measured counts (11 and 9), not derived.
MIN_TAYLOR = {"hanging_wall_interior": 3, "beyond_end": 11, "beyond_bottom_edge": 9}
BASE = {"x0": 0.0, "y0": 0.0, "ztor": 2.0, "strike": 90.0, "dip": 30.0, "length": 10.0, "width": 8.0}
SITES = {
    "hanging_wall_interior": (5.0, -2.0),
    "beyond_end": (13.0, -2.0),
    "beyond_bottom_edge": (5.0, -12.0),
}


def _vec(site: tuple[float, float]) -> jnp.ndarray:
    return jnp.asarray([site[0], site[1], *(BASE[k] for k in PARAMS[2:])])


def f(p: jnp.ndarray) -> jnp.ndarray:
    """Return (rrup, rjb, rx, ry0) as a vector of the nine inputs ``p``."""
    d = D.plane_distances(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8])
    return jnp.stack([d.rrup, d.rjb, d.rx, d.ry0])


F = jax.jit(f)
JVP = jax.jit(lambda p, v: jax.jvp(f, (p,), (v,)))


def _switches(p: np.ndarray) -> np.ndarray:
    """Return the quantities whose sign changes switch a branch of E4 to E6 (independent NumPy)."""
    sx, sy, x0, y0, z, phi, dip, ln, wd = p
    phi, dl = np.deg2rad(phi), np.deg2rad(dip)
    dx, dy = sx - x0, sy - y0
    u, t = dx * np.sin(phi) + dy * np.cos(phi), dx * np.cos(phi) - dy * np.sin(phi)
    b_s = t * np.cos(dl) - z * np.sin(dl)
    return np.array([u, ln - u, t, wd * np.cos(dl) - t, b_s, wd - b_s])


def _assert_margin(p0: np.ndarray, i: int, label: str) -> None:
    """Assert that moving parameter i by +-20 h_max crosses no non-smooth point (no switch quantity changes sign)."""
    h_max = P_SCALE[PARAMS[i]] * 2.0 ** -(0 + 7)
    base = np.sign(_switches(p0))
    for sgn in (-1.0, 1.0):
        q = p0.copy()
        q[i] += sgn * 20.0 * h_max
        assert np.array_equal(np.sign(_switches(q)), base), f"{label}: within 20 h_max of a non-smooth point"


def test_declared_modes_are_exactly_jvp_and_vjp():
    """``AD_MODES`` is {jvp, vjp} (there is no scan or implicit solve) and ``NON_SMOOTH`` names the kink sets."""
    assert frozenset({"jvp", "vjp"}) == D.AD_MODES
    assert len(D.NON_SMOOTH) >= 3
    assert all(isinstance(s, str) and s for s in D.NON_SMOOTH)


@pytest.mark.parametrize("mode", ["jvp", "vjp"])
@pytest.mark.parametrize("site", list(SITES))
def test_taylor_slopes_all_metrics_and_parameters(site, mode):
    """Taylor remainders of every metric in every parameter have slopes 1 and 2 (jvp), and vjp gives the same slope.

    ``r0 = |f(p + h e) - f(p)|`` and ``r1 = |f(p + h e) - f(p) - h f'(p)|`` with ``f'`` from forward mode (``jvp``)
    or from the rows of the reverse-mode Jacobian (``vjp``); scale = ``|f(p)|``. Pairs where the metric is
    constant in the parameter must have derivative exactly 0; pairs linear in the parameter must have ``r1`` at
    round-off (n_ops 16, scale extent). The count of pairs that get the full Taylor test is asserted so the test
    cannot silently degrade.
    """
    p0 = _vec(SITES[site])
    n_taylor = 0
    jac_rev = jax.jit(jax.jacrev(f))(p0)
    extent = float(max(np.hypot(*SITES[site]), BASE["length"], BASE["width"], BASE["ztor"] + BASE["width"]))
    for i, name in enumerate(PARAMS):
        _assert_margin(np.asarray(p0), i, f"{site} {name}")
        e = jnp.zeros(9).at[i].set(1.0)
        f0, deriv_fwd = JVP(p0, e)
        deriv = deriv_fwd if mode == "jvp" else jac_rev[:, i]
        hs = [P_SCALE[name] * 2.0 ** -(k + 7) for k in KS]
        fh = np.stack([np.asarray(F(p0 + h * e)) for h in hs])  # (k, metric)
        for j, metric in enumerate(METRICS):
            r0 = np.abs(fh[:, j] - float(f0[j]))
            r1 = np.abs(fh[:, j] - float(f0[j]) - np.asarray(hs) * float(deriv[j]))
            label = f"{site} {metric} wrt {name} {mode}"
            if np.all(r0 == 0.0):  # constant in this parameter: derivative 0 up to the cos(pi/2) residual
                assert_roundoff(float(deriv[j]), scale=1.0, n_ops=16, dtype=np.float64, label=label)
                continue
            if np.max(r1) <= 16 * np.finfo(np.float64).eps * extent:  # exactly linear in this parameter
                assert_roundoff(float(np.max(r1)), scale=extent, n_ops=16, dtype=np.float64, label=label)
                continue
            assert_taylor_slopes(hs, r0, r1, scale=abs(float(f0[j])), label=label)
            n_taylor += 1
    assert n_taylor >= MIN_TAYLOR[site], f"{site}: only {n_taylor} pairs received the full Taylor test"


@pytest.mark.parametrize("site", list(SITES))
def test_jvp_vjp_adjoint_consistency(site):
    """``<J v, w> = <v, J^T w>`` at round-off, and a 1 percent wrong adjoint fails the same assertion.

    Scale ``||J v|| ||w|| + ||v|| ||J^T w||``, n_ops 64 (nine inputs, four outputs, tens of operations per entry);
    ``v`` and ``w`` are drawn from an explicit ``jax.random`` key.
    """
    p0 = _vec(SITES[site])
    k1, k2 = jax.random.split(jax.random.key(7))
    v, w = jax.random.normal(k1, (9,)), jax.random.normal(k2, (4,))
    _, jv = jax.jvp(f, (p0,), (v,))
    _, pull = jax.vjp(f, p0)
    (jtw,) = pull(w)
    scale = float(jnp.linalg.norm(jv) * jnp.linalg.norm(w) + jnp.linalg.norm(v) * jnp.linalg.norm(jtw))
    defect = float(jnp.vdot(jv, w) - jnp.vdot(v, jtw))
    assert_roundoff(defect, scale=scale, n_ops=64, dtype=jv.dtype, label=f"adjoint {site}")
    wrong = float(jnp.vdot(jv, w) - jnp.vdot(v, 1.01 * jtw))
    with pytest.raises(ToleranceError):
        assert_roundoff(wrong, scale=scale, n_ops=64, dtype=jv.dtype, label=f"adjoint mutant {site}")


def test_rjb_gradient_inside_projection_is_exactly_zero():
    """Rjb = 0 inside the surface projection (E5) and its gradient in all nine inputs is finite and exactly 0."""
    p0 = _vec(SITES["hanging_wall_interior"])
    assert float(f(p0)[1]) == 0.0
    g = jax.grad(lambda p: f(p)[1])(p0)
    assert np.all(np.isfinite(np.asarray(g)))
    assert np.all(np.asarray(g) == 0.0)


def test_rrup_gradient_finite_at_zero_distance():
    """Rrup = 0 (Ztor = 0, site on a vertical rupture; G1) has a finite gradient: the E7 subgradient is 0."""
    p0 = jnp.asarray([0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 90.0, 20.0, 10.0])
    assert float(f(p0)[0]) == 0.0
    g = jax.grad(lambda p: f(p)[0])(p0)
    assert np.all(np.isfinite(np.asarray(g)))
    assert np.all(np.isfinite(np.asarray(jax.jacrev(f)(p0))))
