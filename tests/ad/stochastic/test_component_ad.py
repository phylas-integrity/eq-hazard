"""AD tier of the stochastic components: Taylor slopes and jvp/vjp adjoint over every declared array field.

Reference key: none read; every value is a test design value (the twin ``Design`` of
``tests/verification/stochastic/test_boore_synthesis.py``, ``c_B = 5e6`` a design constant, and RDK design values).

For every component class and every inexact array leaf of an instance, with a scalar functional
``J(h) = sum_i c_i out_i(module + h rel v)`` (``c_i`` random positive weights, ``v`` a random direction scaled to the
size of each leaf, ``rel`` the relative size of the largest step), the test checks
    (a) ``assert_taylor_slopes``: zeroth-order remainder slope 1 and first-order slope 2 with ``h = 1 / 2^j``,
        j = 0..4, ``J'(0)`` by ``jax.grad`` (reverse mode);
    (b) the forward and reverse derivatives agree: ``jvp`` equals ``grad`` at round-off, and the adjoint identity
        ``<jvp(v), w> = <v, vjp(w)>`` holds for the vector output (``assert_roundoff``, scale ``|a| + |b|``).
Points are away from the declared non-smooth points (hinges, Q transition frequencies, table nodes, window onset): the
query grids are placed at least ``4 rel`` (in ``ln``) from every kink, which each test asserts before differentiating.
``BoxcarWindow`` is piecewise constant (declared non-smooth): its derivative is exactly zero away from the edges.
The RDK mode ``vjp_implicit`` (E24 Newton solve, implicit adjoint) is checked by a Taylor test of the mean Arias
intensity in ``f_mid`` and ``D``, with ``jvp`` equal to the implicit reverse derivative.
"""

import importlib.util
import pathlib
import sys
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.stochastic._config import record_key
from eqhazard.stochastic.rdk import model as rdk
from eqhazard.stochastic.source_spectrum import TwoCornerSource
from eqhazard.stochastic.windows import BoxcarWindow
from eqhazard.testing.tolerances import assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

_TWIN = pathlib.Path(__file__).resolve().parents[2] / "verification" / "stochastic" / "test_boore_synthesis.py"
_spec = importlib.util.spec_from_file_location("_boore_twin_comp", _TWIN)
assert _spec is not None
assert _spec.loader is not None
twin = importlib.util.module_from_spec(_spec)
sys.modules["_boore_twin_comp"] = twin
_spec.loader.exec_module(twin)

DTYPE = "float64"
REL = 1.0e-2
HS = [REL / 2**j for j in range(5)]
DESIGN = twin.twin_design("brune")
PARAMS = twin.build_params(DESIGN)
TWO_CORNER = twin.build_params(twin.twin_design("two_corner")).source
NODES = np.asarray(DESIGN.amp_f)
F_MID = np.sqrt(NODES[:-1] * NODES[1:])[8:34]  # geometric mid-points between table nodes (>= 0.0884 in ln f from each)
F_Q = np.geomspace(0.1, 20.0, 37) * 1.08  # 0.05 in ln f from the Q transitions at 0.5 and 3 Hz
T_GRID = jnp.asarray(np.arange(0.0, 30.0, 0.02) + 0.0113)  # first sample after the onset t = 2 s is 0.0113 s later
T_GM = jnp.asarray(6.0)
R_POINTS = (25.0, 60.0)  # either side of the 40 km hinge, 0.47 and 0.41 in ln R away from it


def _scale(x: jax.Array) -> jax.Array:
    return jnp.where(jnp.abs(x) > 0, jnp.abs(x), 1.0)


def _direction(dyn, rng: np.random.Generator):
    leaves, treedef = jax.tree_util.tree_flatten(dyn)
    out = [jnp.asarray(rng.standard_normal(np.shape(x))) * _scale(x) for x in leaves]
    return jax.tree_util.tree_unflatten(treedef, out)


def _check(module, out_fn: Callable, rel: float, label: str) -> None:
    """Taylor slopes and the jvp / vjp checks of ``out_fn(module)`` (an array) in every inexact leaf of ``module``.

    The random direction is the first of seeds 0, 1, 2, ... whose directional derivative does not cancel
    (``|<jvp, c>| >= 0.2 <|jvp|, c>``), so that the zeroth-order remainder has slope 1 and is not accidentally flat.
    """
    dyn, static = eqx.partition(module, eqx.is_inexact_array)
    n_leaves = len(jax.tree_util.tree_leaves(dyn))

    def vec(d):
        return jnp.ravel(out_fn(eqx.combine(d, static)))

    y0 = vec(dyn)
    for seed in range(20):
        rng = np.random.default_rng(seed)
        v = _direction(dyn, rng)
        c = jnp.asarray(rng.uniform(0.5, 1.5, y0.shape))
        w = jnp.asarray(rng.standard_normal(y0.shape))
        _, jv = jax.jvp(vec, (dyn,), (v,))
        if abs(float(jnp.vdot(jv, c))) >= 0.2 * float(jnp.vdot(jnp.abs(jv), c)):
            break
    else:
        pytest.fail(f"{label}: no direction with a non-cancelling derivative in 20 seeds")

    def phi(h):
        moved = jax.tree_util.tree_map(lambda x, t: x + h * rel * t, dyn, v)
        return jnp.sum(c * vec(moved))

    j0, g = float(phi(0.0)), float(jax.grad(phi)(0.0))
    hs = [1.0 / 2**j for j in range(5)]
    vals = [float(phi(h)) for h in hs]
    r0 = [abs(x - j0) for x in vals]
    r1 = [abs(x - j0 - h * g) for x, h in zip(vals, hs, strict=True)]
    assert_taylor_slopes(hs, r0, r1, scale=abs(j0), label=f"Taylor {label} ({n_leaves} leaves, seed {seed})")
    _, pull = jax.vjp(vec, dyn)
    (vw,) = pull(w)
    lhs = float(jnp.vdot(jv, w))
    v_leaves, vw_leaves = jax.tree_util.tree_leaves(v), jax.tree_util.tree_leaves(vw)
    rhs = float(sum(jnp.vdot(a, b) for a, b in zip(v_leaves, vw_leaves, strict=True)))
    n_ops = 4 * y0.size
    assert_roundoff(lhs - rhs, scale=abs(lhs) + abs(rhs), n_ops=n_ops, dtype=DTYPE, label=f"adjoint {label}")
    fwd = rel * float(jnp.vdot(jv, c))  # forward-mode derivative of phi at 0
    assert_roundoff(fwd - g, scale=abs(fwd) + abs(g), n_ops=n_ops, dtype=DTYPE, label=f"jvp vs grad {label}")


def test_kinks_are_away_from_the_query_points():
    """Precondition of the Taylor tests: every query is at least ``4 rel`` in ln from a declared non-smooth point."""
    q = PARAMS.path.attenuation
    for ft in (float(q.f_t1), float(q.f_t2)):
        assert np.min(np.abs(np.log(F_Q) - np.log(ft))) > 4 * REL, f"Q transition {ft} Hz"
    assert np.min(np.abs(np.log(F_MID[:, None]) - np.log(NODES)[None, :])) > 4 * REL
    for r in R_POINTS:
        assert abs(np.log(r) - np.log(float(PARAMS.path.spreading.hinges_km[0]))) > 4 * REL
    on = float(PARAMS.window.t_start)
    assert np.min(np.abs(np.asarray(T_GRID) - on)) > 4 * 1.0e-3 * on  # window test uses rel 1e-3


@pytest.mark.parametrize("which", ["brune", "two_corner"])
def test_source_spectrum_ad(which):
    """``E_s(f)`` and the duration corner of ``BruneSource`` / ``TwoCornerSource`` in all their fields."""
    src = PARAMS.source if which == "brune" else TWO_CORNER
    assert isinstance(src, TwoCornerSource) == (which == "two_corner")
    f = jnp.asarray(F_Q)

    def out(s):
        return jnp.concatenate([jnp.log(s.displacement(f)), jnp.asarray(s.duration_corner())[None]])

    _check(src, out, REL, f"{which} source")


def test_spreading_ad():
    """Eq (9) ``Z(R)`` in the hinges, exponents and ``R0``."""
    _check(PARAMS.path.spreading, lambda s: jnp.log(jnp.stack([s(jnp.asarray(r)) for r in R_POINTS])), REL, "spreading")


def test_three_segment_q_ad():
    """Fig. 7 ``Q(f)`` in all nine fields (both lines, the transition frequencies, ``c_Q``)."""
    _check(PARAMS.path.attenuation, lambda q: jnp.log(q.q(jnp.asarray(F_Q))), REL, "three-segment Q")


def test_boore_path_ad():
    """``P(f, R) = Z(R) exp(-pi f R / (Q c_Q))`` through the composed path module."""
    f = jnp.asarray(F_Q)
    _check(PARAMS.path, lambda p: jnp.log(jnp.stack([p(f, jnp.asarray(r)) for r in R_POINTS])), REL, "BoorePath")


def test_tabulated_amplification_ad():
    """Log-log interpolated amplification in the table nodes and values."""
    _check(PARAMS.site.amplification, lambda a: jnp.log(a(jnp.asarray(F_MID))), REL, "tabulated amplification")


def test_diminution_site_ad():
    """``G(f) = Amp(f) D_fmax exp(-pi kappa0 f)`` in the table, ``kappa0`` and ``f_max``."""
    _check(PARAMS.site, lambda s: jnp.log(s(jnp.asarray(F_MID))), REL, "DiminutionSite")


def test_boore_duration_ad():
    """``T_gm = c_s / f_c + T_p(R)`` in ``c_s``, the path nodes and the last slope, for ``f_c`` and ``R`` points."""
    fc = jnp.asarray(0.44)
    _check(PARAMS.duration, lambda d: jnp.stack([d(fc, jnp.asarray(r)) for r in R_POINTS]), REL, "BooreDuration")


def test_saragoni_hart_window_ad():
    """Saragoni-Hart ``w(t; T_gm)`` in all four fields (step 1e-3 relative: onset margin)."""
    _check(PARAMS.window, lambda w: w(T_GRID, T_GM), 1.0e-3, "SaragoniHart window")


def test_boxcar_window_is_piecewise_constant_with_zero_derivative():
    """Declared non-smooth: the box window is constant in ``f_Tgm`` and ``t_start`` away from its edges."""
    box = BoxcarWindow(jnp.asarray(0.5), jnp.asarray(2.0))
    dyn, static = eqx.partition(box, eqx.is_inexact_array)

    def out(d):
        return eqx.combine(d, static)(T_GRID, T_GM)

    v = jax.tree_util.tree_map(jnp.ones_like, dyn)
    _, jv = jax.jvp(out, (dyn,), (v,))
    assert float(jnp.max(jnp.abs(jv))) == 0.0
    shifted = jax.tree_util.tree_map(lambda x: x * (1.0 + 1.0e-3), dyn)  # edges move by about 1e-3 s, between samples
    np.testing.assert_array_equal(np.asarray(out(shifted)), np.asarray(out(dyn)))


# ---------------------------------------------------------------------------------------------------------
# RDK: vjp_implicit through the E24 Newton solve
# ---------------------------------------------------------------------------------------------------------
RDK_FRACTIONS = (0.1, 0.5, 0.9)  # test design fractions, not the published ones
RDK_DT = 0.05
RDK_CAP = 256
RDK_VALUES = {"arias": 0.4, "d595": 2.0, "t_mid": 2.0, "t0": 0.0, "f_mid": 3.0, "f_slope": -0.1, "zeta_f": 0.3}
RDK_BASE = jax.random.key(20081212)
RDK_KEYS = jax.vmap(lambda r: record_key(RDK_BASE, r, 0))(jnp.arange(16))


def _rdk_params(**over: jax.Array) -> rdk.RDKParams:
    return rdk.RDKParams(**{k: over.get(k, jnp.asarray(v)) for k, v in RDK_VALUES.items()})


def _mean_energy(p: rdk.RDKParams) -> jax.Array:
    x = rdk.synthesize(p, RDK_FRACTIONS, RDK_KEYS, capacity=RDK_CAP, dt=RDK_DT, max_lag=None)
    return jnp.mean(RDK_DT * jnp.sum(x**2, axis=1))  # proportional to the mean Arias intensity


@pytest.mark.parametrize("field", ["f_mid", "d595"])
def test_rdk_mean_arias_taylor_vjp_implicit(field):
    """Taylor slopes of ``mean_r I_a`` in ``f_mid`` and ``D`` (reverse mode, implicit adjoint of the E24 solve)."""
    theta = jnp.asarray(RDK_VALUES[field])

    def fn(th):
        return _mean_energy(_rdk_params(**{field: th}))

    j0 = float(fn(theta))
    g = float(jax.grad(fn)(theta))
    hs = [REL * float(theta) / 2**j for j in range(5)]
    vals = [float(fn(theta + h)) for h in hs]
    r0 = [abs(x - j0) for x in vals]
    r1 = [abs(x - j0 - h * g) for x, h in zip(vals, hs, strict=True)]
    assert_taylor_slopes(hs, r0, r1, scale=abs(j0), label=f"Taylor RDK mean I_a in {field}")
    gf = float(jax.jvp(fn, (theta,), (jnp.ones_like(theta),))[1])
    assert_roundoff(gf - g, scale=abs(g), n_ops=4 * RDK_CAP, dtype=DTYPE, label=f"RDK jvp vs implicit vjp in {field}")


def test_rdk_adjoint_identity_over_all_fields():
    """Taylor and adjoint checks of the per-record energies ``dt sum x^2`` in all seven ``RDKParams`` fields."""

    def energies(q):
        x = rdk.synthesize(q, RDK_FRACTIONS, RDK_KEYS[:4], capacity=RDK_CAP, dt=RDK_DT, max_lag=None)
        return RDK_DT * jnp.sum(x**2, axis=1)

    _check(_rdk_params(), energies, 1.0e-3, "RDK synthesis energies")
