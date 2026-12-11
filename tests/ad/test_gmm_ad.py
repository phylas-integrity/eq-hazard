"""Differentiability of the ground-motion models and the BJ08 correlation (contract phase-03 5.7, P03-C07).

Parametrized over ``registry.select(family="gmm", ad_mode="vjp")``. Per model, the objective is
``J(x) = sum_{s,p} w_{s,p} mean_ln(x)`` with fixed seeded weights, the inputs are ``x = (magnitude, s, Vs30)`` where
``s`` is the site offset perpendicular to the strike; Rrup, Rjb, Rx and Ry0 are all functions of ``s`` through the
planar geometry of ``tests/validation/gmm/_geometry.py`` (R9), so BSSA14, which reads Rjb only, has a non-zero
derivative along the path.

Laws checked (each with its scale stated in the assertion):

* Taylor slopes of ``J`` along ``e_M``, ``e_path``, ``e_Vs30`` and one seeded combination, at two base points per
  model inside the validity (a vertical strike-slip fault with a footwall site; a 45 degree reverse fault with a
  site beyond the down-dip edge of the surface projection, so Rjb > 0), steps ``h_k = h_0 / 2^k``, ``k = 0 .. 4``,
  ``h_0 = 0.25 min |kinks| / |dk/dh|``: the distance to every declared non-smooth point (``kinks()``) along the
  step, the tangent of each kink distance taken by ``jax.jvp`` (this equals the contract's ``0.25 min|kinks|/|dx|``
  when the kink is an input minus a constant), capped by the distance to the geometry switches of the test geometry;
  scale ``|J0|``;
* adjoint consistency ``<J dx, y> = <dx, J^T y>`` for ``mean_ln_derivative`` in each of the three ``wrt`` inputs, at
  ``n_ops = 16 n_terms n_period`` and scale ``|J dx| |y| + |dx| |J^T y|``;
* undeclared modes raise, a tangent in ``im.periods`` raises for jvp and vjp, ``wrt="period"`` raises;
* ``kinks()`` names the Rjb = 0 and Rx = 0 points for the models that use them, and ``h_0 |dx|`` is at most a
  quarter of the distance to each (gap 13); Rjb stays strictly positive along every step;
* the BJ08 correlation: Taylor slopes of ``rho`` in ``t1`` and ``t2`` at points in each case of eq. 6, away from the
  kinks of ``BakerJayaram2008.kinks``, including one with ``T_max`` between the exp-overflow point of the ``C2``
  logistic and the ``sqrt`` kink (where the naive gradient is NaN) to prove the guard.

Reference keys: none read (the models are differentiated, not compared with printed values). Geometry sizes, base
magnitudes and Vs30 are test design choices.
"""

import dataclasses
import functools
import importlib.util
import pathlib
import sys
from typing import Any, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.core.interfaces import ADMode, IMSpec, RuptureContext, SiteContext
from eqhazard.gmm.base import mean_ln_derivative
from eqhazard.testing.tolerances import (
    ORDER_SLACK,
    assert_roundoff,
    assert_taylor_slopes,
    observed_order,
    roundoff_atol,
)

pytestmark = pytest.mark.ad

_GEOMETRY_PATH = pathlib.Path(__file__).resolve().parents[1] / "validation" / "gmm" / "_geometry.py"
_SPEC = importlib.util.spec_from_file_location("gmm_test_geometry", _GEOMETRY_PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
geometry = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = geometry
_SPEC.loader.exec_module(geometry)

ENTRIES = registry.select(family="gmm", ad_mode="vjp")
KEYS = tuple(e.metadata.key for e in ENTRIES)
PERIODS = (0.0, 0.2, 0.37, 1.0, 3.0)
N_SCEN = 2
STEPS = range(5)
DIRECTIONS = ("magnitude", "path", "vs30", "combination")
# magnitude candidates, one is chosen per model and base point as the farthest from its magnitude kinks
M_CANDIDATES = (5.9, 6.1, 6.3, 6.45, 6.6, 7.0, 7.2, 7.4, 7.6, 7.8)
# Vs30 pairs [m/s]: the first is the working default, the others are tried for the model whose hinges it hits
VS30_CANDIDATES = (
    (330.0, 480.0),
    (260.0, 390.0),
    (520.0, 700.0),
    (240.0, 610.0),
    (350.0, 900.0),
    (600.0, 800.0),
    (500.0, 1000.0),
)
# per base point: (name, dip, rake, plane, site offsets x [km])
BASES = {
    "strike_slip_footwall": (90.0, 0.0, geometry.Plane(90.0, 1.0, 12.0, 40.0), (-15.0, -30.0)),
    "reverse_beyond_down_dip_edge": (45.0, 90.0, geometry.Plane(45.0, 1.0, 12.0, 40.0), (20.0, 35.0)),
}
# kink names that locate Rjb = 0 and Rx = 0 for each model that uses them (gap 13)
GEOMETRY_KINKS = {
    "gmm.ngaw2.ask14": ("rx_hw_flag",),
    "gmm.ngaw2.bssa14": ("rjb_zero",),
    "gmm.ngaw2.cb14": ("Rx",),
    "gmm.ngaw2.cy14": ("Rx",),
    "gmm.ngaw2.i14": (),
}


def _entry(key: str) -> Any:
    return next(e for e in ENTRIES if e.metadata.key == key)


def _theta(m: float, base: str, vs30: tuple[float, ...]) -> jnp.ndarray:
    """Return ``x = (magnitude, s, Vs30)``, each of shape ``(scenario,)``, stacked as ``(3, scenario)``."""
    return jnp.stack([jnp.full(N_SCEN, m), jnp.asarray(BASES[base][3]), jnp.asarray(vs30)])


def _inputs(theta: jnp.ndarray, base: str) -> tuple[RuptureContext, SiteContext, IMSpec]:
    dip, rake, plane, _ = BASES[base]
    d = geometry.distances(plane, theta[1])
    ones = jnp.ones(N_SCEN)
    rupture = RuptureContext(
        magnitude=theta[0],
        rake=rake * ones,
        dip=dip * ones,
        ztor=plane.ztor * ones,
        width=plane.width * ones,
        rjb=d["rjb"],
        rrup=d["rrup"],
        rx=d["rx"],
        ry0=d["ry0"],
    )
    site = SiteContext(vs30=theta[2], vs30_measured=jnp.ones(N_SCEN, dtype=bool))
    return rupture, site, IMSpec(periods=jnp.asarray(PERIODS), damping=jnp.asarray(0.05))


def _path_tangent(theta: jnp.ndarray, base: str) -> dict[str, jnp.ndarray]:
    """Return the tangent of every distance field for ``ds = 1`` (jvp of the geometry, exact)."""
    plane = BASES[base][2]
    fields = jax.jvp(lambda s: geometry.distances(plane, s), (theta[1],), (jnp.ones(N_SCEN),))[1]
    return {k: fields[k] for k in ("rjb", "rrup", "rx", "ry0")}


def _weights() -> jnp.ndarray:
    return jnp.asarray(np.random.default_rng(20240611).uniform(0.5, 1.5, (N_SCEN, len(PERIODS))))


class _Setup:
    """Jitted objective, kinks and derivatives of one model at one base point."""

    def __init__(self, key: str, base: str, m: float, vs30: tuple[float, ...]) -> None:
        self.key, self.base, self.m, self.vs30 = key, base, m, vs30
        self.model = _entry(key).factory()
        self.theta0 = _theta(m, base, vs30)
        self.w = _weights()

        def mean_ln(theta: jnp.ndarray) -> jnp.ndarray:
            r, s, im = _inputs(theta, base)
            return self.model.predict(r, s, im).mean_ln

        def kinks(theta: jnp.ndarray) -> dict[str, jnp.ndarray]:
            r, s, im = _inputs(theta, base)
            return self.model.kinks(r, s, im)

        self.mean_ln = jax.jit(mean_ln)
        self.kinks = jax.jit(kinks)
        self.J = jax.jit(lambda theta: jnp.sum(self.w * mean_ln(theta)))
        self.dJ = jax.jit(lambda theta, v: jax.jvp(self.J, (theta,), (v,))[1])
        self.dkinks = jax.jit(lambda theta, v: jax.jvp(kinks, (theta,), (v,)))

    def direction(self, name: str) -> jnp.ndarray:
        """Return the tangent ``dx`` (3, scenario): unit steps of 1 magnitude unit, 1 km and 10 m/s, or a seeded mix."""
        scale = jnp.asarray([1.0, 1.0, 10.0])[:, None] * jnp.ones((3, N_SCEN))
        if name == "combination":
            rng = np.random.default_rng(7)
            return scale * jnp.asarray(rng.uniform(0.3, 1.0, (3, 1)) * rng.choice([-1.0, 1.0], (3, 1)))
        mask = jnp.zeros((3, 1)).at[("magnitude", "path", "vs30").index(name)].set(1.0)
        return scale * mask

    def kink_h0(self, v: jnp.ndarray) -> float:
        """Return ``0.25 min |k_j| / |dk_j/dh|`` over every kink with a non-zero tangent along ``v``."""
        k, dk = self.dkinks(self.theta0, v)
        best = np.inf
        for name in k:
            a, b = np.abs(np.asarray(k[name])), np.abs(np.asarray(dk[name]))
            live = np.isfinite(a) & (b > 0)
            if live.any():
                best = min(best, float(np.min(a[live] / b[live])))
        return 0.25 * best

    def geometry_h0(self, v: jnp.ndarray) -> float:
        """Return the largest ``h`` keeping ``s`` a quarter of the way to any switch of the test geometry."""
        dip, _, plane, offsets = BASES[self.base]
        cos_d, sin_d = np.cos(np.deg2rad(dip)), np.sin(np.deg2rad(dip))
        x = np.asarray(offsets)
        margins = [np.abs(x)]  # Rx = 0
        x_max = plane.width * cos_d
        margins.append(np.abs(x - x_max))  # Rjb = 0 edge of the surface projection
        if abs(cos_d) > 1e-9:
            a_raw = x * cos_d - plane.ztor * sin_d  # closest point switches when it reaches 0 or W
            margins.extend([np.abs(a_raw) / abs(cos_d), np.abs(a_raw - plane.width) / abs(cos_d)])
        ds = float(np.max(np.abs(np.asarray(v[1]))))
        return np.inf if ds == 0 else 0.25 * float(np.min(np.stack(margins))) / ds

    def validity_h0(self, v: jnp.ndarray) -> float:
        """Return the largest ``h`` keeping every step a quarter of the way to any finite validity bound."""
        r, site, _ = _inputs(self.theta0, self.base)
        tangents = _path_tangent(self.theta0, self.base)
        fields = {
            "magnitude": (r.magnitude, v[0]),
            "vs30": (site.vs30, v[2]),
            "rrup": (r.rrup, tangents["rrup"] * v[1]),
            "rjb": (r.rjb, tangents["rjb"] * v[1]),
        }
        best = np.inf
        for item in self.model.metadata.validity:
            if item.name not in fields:
                continue
            x, dx = np.asarray(fields[item.name][0]), np.abs(np.asarray(fields[item.name][1]))
            for bound in (item.lo, item.hi):
                if np.isfinite(bound):
                    live = dx > 0
                    if live.any():
                        best = min(best, float(np.min(np.abs(bound - x)[live] / dx[live])))
        return 0.25 * best

    def h0(self, name: str) -> float:
        v = self.direction(name)
        return min(self.kink_h0(v), self.geometry_h0(v), self.validity_h0(v))


@functools.cache
def _setup(key: str, base: str) -> _Setup:
    """Return the setup at the magnitude, then the Vs30 pair, with the largest ``h_0`` (candidates: test design)."""
    model = _entry(key).factory()
    lo = max(r.lo for r in model.metadata.validity if r.name == "magnitude")
    hi = min(r.hi for r in model.metadata.validity if r.name == "magnitude")
    vlo = max((r.lo for r in model.metadata.validity if r.name == "vs30"), default=-np.inf)
    vhi = min((r.hi for r in model.metadata.validity if r.name == "vs30"), default=np.inf)
    vs_ok = [c for c in VS30_CANDIDATES if all(vlo < x < vhi for x in c)]
    best_m = max(
        (m for m in M_CANDIDATES if lo < m < hi),
        key=lambda m: _Setup(key, base, m, vs_ok[0]).h0("magnitude"),
    )
    best_v = max(vs_ok, key=lambda v: _Setup(key, base, best_m, v).h0("vs30"))
    return _Setup(key, base, best_m, best_v)


def _check_base_inside_validity(s: _Setup, h_max: float, v: jnp.ndarray) -> None:
    for r in s.model.metadata.validity:
        r_in, s_in, _ = _inputs(s.theta0 + h_max * v, s.base)
        field = {"magnitude": r_in.magnitude, "rrup": r_in.rrup, "rjb": r_in.rjb, "vs30": s_in.vs30}.get(r.name)
        if field is not None:
            assert bool(jnp.all((field >= r.lo) & (field <= r.hi))), f"{s.key}: {r.name} leaves its validity"


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("base", tuple(BASES))
@pytest.mark.parametrize("key", KEYS)
def test_gmm_taylor_slopes(key, base, direction):
    """Taylor slopes 1 and 2 of ``J`` along each direction; ``h_0`` is a quarter of the distance to every kink.

    Law: for ``J`` twice differentiable on the segment, ``|J(x + h v) - J(x)| = O(h)`` and ``|J(x + h v) - J(x) -
    h dJ(v)| = O(h^2)`` (``assert_taylor_slopes``, scale ``|J0|``). Also: Rjb stays strictly positive along every step.
    """
    s = _setup(key, base)
    v = s.direction(direction)
    h0 = s.h0(direction)
    assert np.isfinite(h0)
    assert h0 > 0
    hs = [h0 / 2**k for k in STEPS]
    _check_base_inside_validity(s, h0, v)
    rjb_along = np.stack([np.asarray(_inputs(s.theta0 + h * v, base)[0].rjb) for h in hs])
    assert float(rjb_along.min()) > 0.0
    j0 = float(s.J(s.theta0))
    dj = float(s.dJ(s.theta0, v))
    r0 = [abs(float(s.J(s.theta0 + h * v)) - j0) for h in hs]
    r1 = [abs(float(s.J(s.theta0 + h * v)) - j0 - h * dj) for h in hs]
    assert abs(dj) > 0, f"{key}/{base}/{direction}: derivative is zero, the Taylor test would be vacuous"
    assert_taylor_slopes(hs, r0, r1, scale=abs(j0), dtype="float64", label=f"{key} {base} {direction} (M={s.m})")


@pytest.mark.parametrize("base", tuple(BASES))
@pytest.mark.parametrize("key", KEYS)
def test_gmm_kinks_name_the_geometry_points(key, base):
    """``kinks()`` includes Rjb = 0 and Rx = 0 for models using them, with the right signed distance (gap 13).

    The kink distance is ``Rx - 0`` (resp. ``Rjb - 0``) up to the sign convention of the module, so its magnitude
    equals the input at ``assert_roundoff(n_ops=8)``; ``h_0 |dx|`` is at most a quarter of it.
    """
    s = _setup(key, base)
    r = _inputs(s.theta0, base)[0]
    k = s.kinks(s.theta0)
    for name in GEOMETRY_KINKS[key]:
        assert name in k, f"{key}: kinks() lacks {name}; has {sorted(k)}"
        want = np.asarray(r.rjb if name == "rjb_zero" else r.rx)
        got = np.abs(np.asarray(k[name]))
        for p in range(got.shape[1]):
            assert_roundoff(
                float(np.max(np.abs(got[:, p] - np.abs(want)))),
                scale=float(np.max(np.abs(want))),
                n_ops=8,
                dtype="float64",
                label=f"{key} {name} distance",
            )
        h0 = s.h0("path")
        ds = float(np.max(np.abs(np.asarray(s.direction("path")[1]))))
        assert h0 * ds <= 0.25 * float(np.min(got)) * (1 + 1e-12)


@pytest.mark.parametrize("wrt", ["magnitude", "rrup_path", "vs30"])
@pytest.mark.parametrize("base", tuple(BASES))
@pytest.mark.parametrize("key", KEYS)
def test_gmm_adjoint_consistency(key, base, wrt):
    """``<J dx, y> = <dx, J^T y>`` for ``mean_ln_derivative`` jvp and vjp (scale ``|J dx| |y| + |dx| |J^T y|``)."""
    s = _setup(key, base)
    rupture, site, im = _inputs(s.theta0, base)
    n_ops = 16 * len(s.model.TERM_ORDER) * len(PERIODS)
    rng = np.random.default_rng(11)
    y = jnp.asarray(rng.normal(size=(N_SCEN, len(PERIODS))))
    if wrt == "rrup_path":
        dx: Any = _path_tangent(s.theta0, base)
    else:
        dx = jnp.asarray(rng.uniform(0.5, 1.5, N_SCEN))
    jdx = mean_ln_derivative(s.model, rupture, site, im, mode="jvp", wrt=wrt, direction=dx)
    jty = mean_ln_derivative(s.model, rupture, site, im, mode="vjp", wrt=wrt, direction=y)
    lhs = float(jnp.sum(jdx * y))
    if wrt == "rrup_path":
        assert set(jty) == set(dx)
        rhs = float(sum(jnp.sum(dx[f] * jty[f]) for f in dx))
        nx_jty = float(
            np.sqrt(sum(float(jnp.sum(dx[f] ** 2)) for f in dx)) * np.sqrt(sum(float(jnp.sum(jty[f] ** 2)) for f in dx))
        )
    else:
        rhs = float(jnp.sum(dx * jty))
        nx_jty = float(jnp.linalg.norm(dx) * jnp.linalg.norm(jty))
    scale = float(jnp.linalg.norm(jdx) * jnp.linalg.norm(y)) + nx_jty
    assert abs(lhs) > 0, f"{key}/{wrt}: both sides zero, the adjoint test would be vacuous"
    assert_roundoff(lhs - rhs, scale=scale, n_ops=n_ops, dtype="float64", label=f"{key} {base} adjoint wrt {wrt}")


@pytest.mark.parametrize("key", KEYS)
def test_gmm_undeclared_modes_and_period_tangents_raise(key):
    """Undeclared AD modes raise, a tangent in the periods raises for jvp and vjp, ``wrt="period"`` raises (R4, R5)."""
    s = _setup(key, "reverse_beyond_down_dip_edge")
    rupture, site, im = _inputs(s.theta0, "reverse_beyond_down_dip_edge")
    declared = s.model.metadata.ad_modes
    assert declared == {"jvp", "vjp"}
    dx = jnp.ones(N_SCEN)
    for mode in set(get_args(ADMode)) - declared:
        with pytest.raises(ValueError, match="AD mode"):
            mean_ln_derivative(s.model, rupture, site, im, mode=mode, wrt="magnitude", direction=dx)
    with pytest.raises(ValueError, match="wrt"):
        mean_ln_derivative(s.model, rupture, site, im, mode="jvp", wrt="period", direction=dx)

    def f(t: jnp.ndarray) -> jnp.ndarray:
        return s.model.predict(rupture, site, dataclasses.replace(im, periods=t)).mean_ln

    t0 = jnp.asarray(PERIODS)
    with pytest.raises(ValueError, match="period is not differentiable"):
        jax.jvp(f, (t0,), (jnp.ones_like(t0),))
    with pytest.raises(ValueError, match="period is not differentiable"):
        jax.vjp(f, t0)[1](jnp.ones((N_SCEN, len(PERIODS))))


# ----------------------------------------------------------------------------------------------------------
# Baker and Jayaram (2008) correlation, contract 5.7 (b)
# ----------------------------------------------------------------------------------------------------------
# (t1, t2) base points, test design: one inside each region of eq. 6 and one with T_max between the exp-overflow
# point of the C2 logistic and the sqrt kink of S14 (iv); the test asserts the second property from the constants.
BJ08_POINTS = {
    "case_c2": (0.05, 0.08),
    "case_c1": (0.5, 2.0),
    "case_min_c2_c4": (0.05, 0.15),
    "case_c4": (0.05, 1.0),
    "tmax_between_overflow_and_sqrt_kink": (0.05, 7.5),
}


# Extra step factor (test design): rho oscillates on the scale 0.109 / pi s (the cosine of eq. 5) which is shorter than
# the distance to the nearest kink, so the first step is a further eighth of the contract's quarter-distance rule.
BJ08_STEP = 0.125
# (point, direction) pairs where rho is exactly linear: C2 (Tmax < 0.109) is linear in Tmin = t1 at fixed Tmax
BJ08_LINEAR = {("case_c2", "t1")}


@pytest.mark.parametrize("direction", ["t1", "t2", "both"])
@pytest.mark.parametrize("point", tuple(BJ08_POINTS))
def test_bj08_taylor_slopes_away_from_kinks(point, direction):
    """Taylor slopes of ``rho(t1, t2)`` in ``t1``, ``t2`` and jointly, away from every kink of the model."""
    from eqhazard.gmm.correlation.bj08 import BakerJayaram2008

    model = BakerJayaram2008.from_registry()
    t = jnp.asarray(BJ08_POINTS[point])
    v = {"t1": jnp.asarray([1.0, 0.0]), "t2": jnp.asarray([0.0, 1.0]), "both": jnp.asarray([0.7, 1.0])}[direction]

    def rho(x: jnp.ndarray) -> jnp.ndarray:
        return model.rho(x[0], x[1])

    k, dk = jax.jvp(lambda x: model.kinks(x[0], x[1]), (t,), (v,))
    best = np.inf
    for name in k:
        a, b = abs(float(k[name])), abs(float(dk[name]))
        if np.isfinite(a) and b > 0:
            best = min(best, a / b)
    h0 = BJ08_STEP * 0.25 * best
    assert np.isfinite(h0)
    assert h0 > 0
    hs = [h0 / 2**j for j in STEPS]
    g = jax.grad(rho)(t)
    assert bool(jnp.all(jnp.isfinite(g))), f"{point}: gradient is not finite: {g}"
    d = float(g @ v)
    r0 = rho(t)
    assert abs(d) > 0, f"{point}/{direction}: zero derivative"
    e0 = [abs(float(rho(t + h * v) - r0)) for h in hs]
    e1 = [abs(float(rho(t + h * v) - r0 - h * d)) for h in hs]
    floor = 100 * roundoff_atol(1, abs(float(r0)), "float64")
    if (point, direction) in BJ08_LINEAR:
        # rho = C2 is exactly linear in Tmin (eq. 6, case Tmax < 0.109): the remainder is round-off, slope 1 for r0
        assert max(e1) <= floor, (e1, floor)
        assert abs(observed_order(hs, e0)[0] - 1) <= ORDER_SLACK
        return
    assert max(e1) > floor, f"{point}/{direction}: remainder at round-off but the pair is not declared linear"
    assert_taylor_slopes(hs, e0, e1, scale=abs(float(r0)), dtype="float64", label=f"bj08 {point} {direction}")


def test_bj08_point_between_overflow_and_sqrt_kink_is_where_the_naive_gradient_fails():
    """The T_max = 7.5 point lies between the exp-overflow point of C2 and the sqrt kink (from the constants).

    ``C2`` contains ``exp(c2_logistic_rate Tmax + c2_logistic_offset)``; it overflows float64 where the argument
    exceeds ``ln(max float64)``. The sqrt kink is at ``Tmax = c1_tmin_floor exp(-(c1_pi_numerator / c1_pi_divisor) /
    c1_ln_coef)`` (S14 (iv)). The model gradient there is finite: the guard S6(d) holds.
    """
    from eqhazard.gmm.base import load_constants
    from eqhazard.gmm.correlation import bj08

    c = load_constants(bj08.REFERENCE_KEYS[0], bj08.CONSTANTS)
    overflow = (np.log(np.finfo(np.float64).max) - c["c2_logistic_offset"]) / c["c2_logistic_rate"]
    sqrt_at = c["c1_tmin_floor"] * np.exp(-(c["c1_pi_numerator"] / c["c1_pi_divisor"]) / c["c1_ln_coef"])
    tmax = BJ08_POINTS["tmax_between_overflow_and_sqrt_kink"][1]
    assert overflow < tmax < sqrt_at, (overflow, tmax, sqrt_at)
    t = jnp.asarray(BJ08_POINTS["tmax_between_overflow_and_sqrt_kink"])
    model = bj08.BakerJayaram2008.from_registry()
    assert bool(jnp.all(jnp.isfinite(jax.grad(lambda x: model.rho(x[0], x[1]))(t))))
