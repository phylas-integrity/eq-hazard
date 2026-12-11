"""Unit tests of ``eqhazard.stochastic.path`` (contract phase-08 E8, E9, E11 path factor; owner W2).

Reference key: none read. Every number is a test design parameter (hinges, exponents, Q lines, frequencies,
distances), deliberately not a published parameter set, or a structural integer. Every expected quantity is rebuilt
here with plain Python or NumPy from the cited paper equation (Boore 2003, eqs 8 and 9, Fig. 7), never from the
library, and compared at round-off through ``eqhazard.testing.tolerances``.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from eqhazard.stochastic import path as P
from eqhazard.stochastic._components import AbstractPath
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.unit

R0 = 1.5  # reference distance R0 [km], test design parameter
HINGES = (30.0, 90.0, 200.0)  # R_1 < R_2 < R_3 [km], test design parameters
EXPONENTS = (0.4, 1.3, 0.0)  # p_1, p_2, p_3, test design parameters


def _z_eq9(r: float, r0: float, hinges: tuple[float, ...], exps: tuple[float, ...]) -> float:
    """Boore (2003) eq (9) written as its recursion: Z = R0 / R for R <= R_1, Z(R_j) (R_j / R)^p_j on [R_j, R_j+1]."""
    if not hinges or r <= hinges[0]:
        return r0 / r
    z_hinge = r0 / hinges[0]  # Z(R_1)
    for j, (rj, pj) in enumerate(zip(hinges, exps, strict=True)):
        upper = hinges[j + 1] if j + 1 < len(hinges) else math.inf
        if r <= upper:
            return z_hinge * (rj / r) ** pj
        z_hinge = z_hinge * (rj / upper) ** pj  # Z(R_j+1) by the same segment
    raise AssertionError("unreachable")


def _spreading(r0: float = R0, hinges=HINGES, exps=EXPONENTS, dtype=jnp.float64) -> P.PiecewiseSpreading:
    return P.PiecewiseSpreading(
        hinges_km=jnp.asarray(hinges, dtype),
        exponents=jnp.asarray(exps, dtype),
        r_ref_km=jnp.asarray(r0, dtype),
    )


R_GRID = (1.5, 7.0, 29.0, 30.0, 31.0, 60.0, 89.0, 90.0, 120.0, 199.0, 200.0, 350.0, 1200.0)


def test_spreading_without_hinges_is_r0_over_r():
    """E8, n = 0: the single line of eq (9), Z = R0 / R, for every R (hinge-free spreading)."""
    z = P.PiecewiseSpreading(jnp.zeros((0,)), jnp.zeros((0,)), jnp.asarray(R0))
    for r in (R0, 4.0, 77.0, 1500.0):
        got = float(z(jnp.asarray(r)))
        assert_roundoff(got - R0 / r, scale=R0 / r, n_ops=4, dtype="float64", label=f"E8 n=0 R={r}")


def test_spreading_matches_the_eq9_recursion_over_every_segment_and_at_the_hinges():
    """E8: three hinges, four segments; values at, below and above each hinge equal the eq (9) recursion."""
    z = _spreading()
    got = np.array([float(z(jnp.asarray(r))) for r in R_GRID])
    expected = np.array([_z_eq9(r, R0, HINGES, EXPONENTS) for r in R_GRID])
    assert_array_roundoff(got, expected, n_ops=24, dtype="float64", label="E8 Z(R) vs eq (9) recursion, 13 distances")
    # the first segment is exactly R0 / R (exponent 1 is fixed by the paper): Z(R_1) = R0 / R_1
    assert_roundoff(
        float(z(jnp.asarray(HINGES[0]))) - R0 / HINGES[0],
        scale=R0 / HINGES[0],
        n_ops=6,
        dtype="float64",
        label="Z(R_1)",
    )


def test_spreading_is_continuous_at_every_hinge():
    """E8: eq (9) is "a piecewise continuous series of straight lines": the one-sided limits at R_j agree."""
    z = _spreading()
    for rj in HINGES:
        eps = 1.0e-9 * rj
        lo, hi = float(z(jnp.asarray(rj - eps))), float(z(jnp.asarray(rj + eps)))
        slope_scale = max(EXPONENTS) * lo / rj  # |dZ/dR| <= p Z / R on either side
        # the two evaluations differ by at most |dZ/dR| * 2 eps (a first-order bound), plus round-off
        assert abs(hi - lo) <= 2.0 * eps * slope_scale * 1.0001 + 1e-15 * lo, f"jump at hinge {rj}: {hi - lo:.3e}"
        assert_roundoff(
            float(z(jnp.asarray(rj))) - _z_eq9(rj, R0, HINGES, EXPONENTS),
            scale=lo,
            n_ops=24,
            dtype="float64",
            label=f"E8 Z at hinge {rj}",
        )


def test_spreading_mutant_exponent_on_wrong_side_of_the_hinge_fails():
    """Lesson 1 mutant: ignoring the hinge (Z = R0 / R beyond R_1) moves Z far above round-off; the test sees it."""
    z = _spreading()
    r = 60.0  # between R_1 = 30 and R_2 = 90: p_1 applies, R0 / R is wrong
    wrong = R0 / r  # mutant: ignores the hinge
    got = float(z(jnp.asarray(r)))
    assert abs(got - wrong) > 1.0e-3 * got  # the planted defect is orders above round-off, hence detected
    assert_roundoff(got - _z_eq9(r, R0, HINGES, EXPONENTS), scale=got, n_ops=24, dtype="float64", label="E8 segment 1")


def test_spreading_vectorizes_jits_and_keeps_dtype():
    """Jit and eager agree, vmap over R equals the scalar loop, float32 stays float32."""
    z = _spreading()
    r = jnp.asarray(R_GRID)
    eager = jnp.stack([z(x) for x in r])
    assert_array_roundoff(jax.jit(jax.vmap(z))(r), eager, n_ops=24, dtype="float64", label="vmap+jit vs eager")
    z32 = _spreading(dtype=jnp.float32)
    out = z32(jnp.asarray(55.0, jnp.float32))
    assert out.dtype == jnp.float32
    assert out.shape == ()


@pytest.mark.parametrize(
    ("hinges", "exps", "msg"),
    [
        ((90.0, 30.0), (0.4, 1.0), "increasing"),
        ((30.0, 30.0), (0.4, 1.0), "increasing"),
        ((-1.0, 90.0), (0.4, 1.0), "positive"),
    ],
)
def test_spreading_rejects_invalid_static_configuration(hinges, exps, msg):
    """Invalid hinges (not strictly increasing, not positive) or a count mismatch raise ValueError."""
    with pytest.raises(ValueError, match=msg):
        _spreading(hinges=hinges, exps=exps)


def test_spreading_rejects_a_hinge_exponent_count_mismatch():
    """One exponent per hinge: with the jaxtyping hook active the shared ``segment`` axis rejects a mismatch first."""
    with pytest.raises((ValueError, TypeCheckError)):
        _spreading(hinges=(30.0, 90.0), exps=(0.4,))


def test_spreading_gradients_match_the_closed_forms():
    """AD (vjp and jvp): inside segment j, dZ/dR = -p_j Z / R and dZ/dp_j = Z ln(R_j / R); Taylor slopes 1 and 2."""
    z = _spreading()
    r = 60.0  # segment 1 (between R_1 and R_2), away from the declared kinks
    zv = _z_eq9(r, R0, HINGES, EXPONENTS)
    d_r = float(jax.grad(z)(jnp.asarray(r)))
    assert_roundoff(d_r + EXPONENTS[0] * zv / r, scale=EXPONENTS[0] * zv / r, n_ops=24, dtype="float64", label="dZ/dR")
    g = jax.grad(lambda p: P.PiecewiseSpreading(z.hinges_km, p, z.r_ref_km)(jnp.asarray(r)))(z.exponents)
    expected_p = np.array([zv * math.log(HINGES[0] / r), 0.0, 0.0])
    assert_array_roundoff(np.asarray(g), expected_p, n_ops=24, dtype="float64", label="dZ/dp (vjp)")
    jv = jax.jvp(z, (jnp.asarray(r),), (jnp.asarray(1.0),))[1]
    assert_roundoff(float(jv) - d_r, scale=abs(d_r), n_ops=8, dtype="float64", label="jvp vs vjp")
    d_ref = float(jax.grad(lambda a: P.PiecewiseSpreading(z.hinges_km, z.exponents, a)(jnp.asarray(r)))(z.r_ref_km))
    assert_roundoff(d_ref - zv / R0, scale=zv / R0, n_ops=24, dtype="float64", label="dZ/dR0")
    hs = [1.0e-2 / 2**k for k in range(6)]
    f0 = float(z(jnp.asarray(r)))
    r0s = [abs(float(z(jnp.asarray(r + h))) - f0) for h in hs]
    r1s = [abs(float(z(jnp.asarray(r + h))) - f0 - h * d_r) for h in hs]
    assert_taylor_slopes(hs, r0s, r1s, scale=zv, label="Taylor Z(R) in R")


# Q of Fig. 7: low line, middle line, high line (test design parameters; every segment lies inside 0.05 to 30 Hz)
Q_LOW = {"q1": 150.0, "s1": 0.2, "f_r1": 1.0}
Q_HIGH = {"q2": 220.0, "s2": 0.6, "f_r2": 1.0}
F_T1, F_T2 = 0.5, 3.0
C_Q = 3200.0  # m/s, test design parameter


def _q3(dtype=jnp.float64, **over) -> P.ThreeSegmentQ:
    kw = {**Q_LOW, **Q_HIGH, "f_t1": F_T1, "f_t2": F_T2, "c_q": C_Q, **over}
    return P.ThreeSegmentQ(**{k: jnp.asarray(v, dtype) for k, v in kw.items()})


def _q_fig7(f: float, q1=150.0, s1=0.2, fr1=1.0, q2=220.0, s2=0.6, fr2=1.0, ft1=F_T1, ft2=F_T2) -> float:
    """Fig. 7 rebuilt: outer lines Q = q (f / f_r)^s, the middle line joins them straight in (log f, log Q)."""
    low = lambda x: q1 * (x / fr1) ** s1  # noqa: E731 (test-local one-liner of the figure)
    high = lambda x: q2 * (x / fr2) ** s2  # noqa: E731
    if f <= ft1:
        return low(f)
    if f >= ft2:
        return high(f)
    frac = math.log(f / ft1) / math.log(ft2 / ft1)
    return math.exp(math.log(low(ft1)) + frac * (math.log(high(ft2)) - math.log(low(ft1))))


F_GRID = (0.05, 0.2, 0.5, 0.51, 0.8, 1.7, 2.9, 3.0, 3.1, 8.0, 30.0)


def test_q_matches_the_three_lines_of_fig7():
    """E9: low line below f_t1, high line above f_t2, log-log straight middle line between; round-off agreement."""
    q = _q3()
    got = np.asarray(q.q(jnp.asarray(F_GRID)))
    expected = np.array([_q_fig7(f) for f in F_GRID])
    assert got.shape == (len(F_GRID),)
    assert_array_roundoff(got, expected, n_ops=24, dtype="float64", label="E9 Q(f) vs Fig. 7 rebuild, 11 frequencies")


def test_q_is_continuous_at_both_transition_frequencies_and_not_linear_in_f_in_the_middle():
    """E9: the middle line meets both outer lines (continuity); a mutant joining them linearly in f is detected."""
    q = _q3()
    for ft in (F_T1, F_T2):
        eps = 1.0e-9 * ft
        lo, hi = (float(q.q(jnp.asarray([ft + s * eps]))[0]) for s in (-1.0, 1.0))
        assert abs(hi - lo) <= 1.0e-6 * lo, f"Q jumps at f_t = {ft}: {hi - lo:.3e}"
    f = 1.2
    q1, q2 = _q_fig7(F_T1), _q_fig7(F_T2)
    linear_mutant = q1 + (q2 - q1) * (f - F_T1) / (F_T2 - F_T1)  # straight in (f, Q) instead of (log f, log Q)
    got = float(q.q(jnp.asarray([f]))[0])
    assert abs(got - linear_mutant) > 1.0e-3 * got  # the mutant differs by far more than round-off
    assert_roundoff(got - _q_fig7(f), scale=got, n_ops=24, dtype="float64", label="E9 middle line at 1.2 Hz")


def test_q_at_zero_frequency_is_finite_and_positive():
    """E9: f = 0 uses the low line at a positive frequency (no log of 0); gradients there are finite."""
    q = _q3()
    q0 = float(q.q(jnp.zeros((1,)))[0])
    assert np.isfinite(q0)
    assert q0 > 0.0
    g = jax.grad(lambda a: _q3(q1=a).q(jnp.zeros((1,)))[0])(jnp.asarray(150.0))
    assert np.isfinite(float(g))


@pytest.mark.parametrize("eta", [0.0, 0.45, 0.9])
def test_power_law_q_is_the_single_power_law_everywhere(eta):
    """E9: ``power_law_q(q0, eta, c_q)`` gives Q = q0 f^eta for f below, between and above any transition."""
    q0 = 170.0  # test design parameter
    q = P.power_law_q(jnp.asarray(q0), jnp.asarray(eta), jnp.asarray(C_Q))
    f = np.array([0.02, 0.4, 1.0, 1.7, 9.0, 40.0])
    expected = q0 * f**eta
    assert_array_roundoff(
        np.asarray(q.q(jnp.asarray(f))), expected, n_ops=24, dtype="float64", label=f"E9 power law eta={eta}"
    )
    assert float(q.c_q) == C_Q


@pytest.mark.parametrize(
    "over",
    [{"f_t1": 4.0, "f_t2": 3.0}, {"q1": -1.0}, {"f_r2": 0.0}, {"c_q": 0.0}],
)
def test_q_rejects_invalid_static_configuration(over):
    """Invalid transition order (f_t1 > f_t2) or non-positive q, f_r, f_t, c_Q raise ValueError."""
    with pytest.raises(ValueError, match=r"positive|f_t1"):
        _q3(**over)


def test_q_with_coincident_transitions_has_no_nan_values_or_gradients():
    """E9: f_t1 = f_t2 (empty middle line) is allowed; the safe division keeps values and gradients finite."""
    q = _q3(f_t1=1.0, f_t2=1.0)
    f = jnp.asarray([0.4, 1.0, 2.5])
    assert np.all(np.isfinite(np.asarray(q.q(f))))
    g = jax.grad(lambda a: jnp.sum(_q3(f_t1=a, f_t2=a).q(f)))(jnp.asarray(1.0))
    assert np.isfinite(float(g))


def test_q_gradients_match_closed_forms_and_pass_the_adjoint_and_taylor_tests():
    """AD: dQ/dq1 = Q / q1 and dQ/ds1 = Q ln(f / f_r1) on the low line; jvp and vjp agree; Taylor slopes 1 and 2."""
    f = jnp.asarray([0.2])
    qv = _q_fig7(0.2)
    d_q1 = float(jax.grad(lambda a: _q3(q1=a).q(f)[0])(jnp.asarray(150.0)))
    d_s1 = float(jax.grad(lambda a: _q3(s1=a).q(f)[0])(jnp.asarray(0.2)))
    assert_roundoff(d_q1 - qv / 150.0, scale=qv / 150.0, n_ops=24, dtype="float64", label="dQ/dq1")
    assert_roundoff(d_s1 - qv * math.log(0.2), scale=abs(qv * math.log(0.2)), n_ops=24, dtype="float64", label="dQ/ds1")
    # middle segment (1.2 Hz): vjp versus jvp over the full parameter vector (dot-product adjoint test)
    fm = jnp.asarray([1.2, 1.9])
    names = ("q1", "s1", "q2", "s2", "f_t1", "f_t2")
    x0 = jnp.asarray([150.0, 0.2, 220.0, 0.6, F_T1, F_T2])

    def fun(x):
        return _q3(**dict(zip(names, x, strict=True))).q(fm)

    dx = jnp.asarray([1.0, -0.3, 0.7, 0.2, 0.05, -0.1])
    w = jnp.asarray([0.6, -1.1])
    jv = jax.jvp(fun, (x0,), (dx,))[1]
    vj = jax.vjp(fun, x0)[1](w)[0]
    assert_roundoff(
        float(jnp.vdot(w, jv) - jnp.vdot(vj, dx)),
        scale=float(jnp.abs(jnp.vdot(w, jv))),
        n_ops=64,
        dtype="float64",
        label="adjoint <w, J dx> = <J^T w, dx>",
    )
    hs = [1.0e-2 / 2**k for k in range(6)]
    f0 = fun(x0)
    r0s = [float(jnp.linalg.norm(fun(x0 + h * dx) - f0)) for h in hs]
    r1s = [float(jnp.linalg.norm(fun(x0 + h * dx) - f0 - h * jv)) for h in hs]
    assert_taylor_slopes(hs, r0s, r1s, scale=float(jnp.linalg.norm(f0)), label="Taylor Q(f; params), middle segment")


def _boore_path(dtype=jnp.float64) -> P.BoorePath:
    return P.BoorePath(spreading=_spreading(dtype=dtype), attenuation=_q3(dtype=dtype))


def _p_eq8(f: float, r_km: float) -> float:
    """Eq (8) rebuilt in SI: P = Z(R) exp[-pi f R / (Q(f) c_Q)] with R in metres (R / c_Q is a time)."""
    z = _z_eq9(r_km, R0, HINGES, EXPONENTS)
    return z * math.exp(-math.pi * f * (r_km * 1000.0) / (_q_fig7(f) * C_Q))


def test_boore_path_is_an_abstract_path_and_matches_eq8_in_si():
    """E8 x E9: ``BoorePath`` is an ``AbstractPath`` and equals eq (8) with R converted to metres."""
    path = _boore_path()
    assert isinstance(path, AbstractPath)
    f = np.array(F_GRID)
    for r in (12.0, 60.0, 250.0):
        got = np.asarray(path(jnp.asarray(f), jnp.asarray(r)))
        expected = np.array([_p_eq8(x, r) for x in f])
        assert got.shape == f.shape
        assert_array_roundoff(got, expected, n_ops=48, dtype="float64", label=f"E8 x E9 path factor, R = {r} km")


def test_boore_path_unit_mutant_and_zero_frequency():
    """Lesson 1 mutant: R left in km inside eq (8) changes the attenuation by exp(0.999 x) (detected); P(f = 0) = Z."""
    path = _boore_path()
    r, f = 250.0, 8.0
    got = float(path(jnp.asarray([f]), jnp.asarray(r))[0])
    z = _z_eq9(r, R0, HINGES, EXPONENTS)
    km_mutant = z * math.exp(-math.pi * f * r / (_q_fig7(f) * C_Q))
    assert abs(got - km_mutant) > 1.0e-2 * got  # the planted unit defect is a 1 % or larger error here
    assert_roundoff(got - _p_eq8(f, r), scale=got, n_ops=48, dtype="float64", label="E8 x E9 SI units, 250 km, 8 Hz")
    p0 = float(path(jnp.zeros((1,)), jnp.asarray(r))[0])
    assert_roundoff(p0 - z, scale=z, n_ops=24, dtype="float64", label="P(R, f = 0) = Z(R)")


def test_boore_path_decays_with_distance_and_frequency_and_stays_below_spreading():
    """Invariant: 0 < P <= Z; P decreases with f at fixed R and with R at fixed f (positive Q, c_Q)."""
    path = _boore_path()
    f = jnp.asarray([0.1, 0.5, 2.0, 10.0, 25.0])
    p = np.asarray(path(f, jnp.asarray(180.0)))
    z = float(_spreading()(jnp.asarray(180.0)))
    assert np.all(p > 0.0)
    assert np.all(p <= z)
    assert np.all(np.diff(p) < 0.0)
    near, far = np.asarray(path(f, jnp.asarray(40.0))), np.asarray(path(f, jnp.asarray(400.0)))
    assert np.all(far < near)


def test_boore_path_jit_vmap_dtype_and_gradients():
    """Jit and vmap over R agree with eager; float32 in gives float32; d ln P / d R = d ln Z / dR - pi f / (Q c_Q)."""
    path = _boore_path()
    f = jnp.asarray([0.3, 1.0, 5.0])
    rs = jnp.asarray([20.0, 60.0, 150.0])
    batched = jax.jit(jax.vmap(path, in_axes=(None, 0)))(f, rs)
    eager = jnp.stack([path(f, r) for r in rs])
    assert_array_roundoff(batched, eager, n_ops=48, dtype="float64", label="jit+vmap vs eager over R")
    assert _boore_path(jnp.float32)(f.astype(jnp.float32), jnp.asarray(60.0, jnp.float32)).dtype == jnp.float32
    r = 60.0  # segment 1 of the spreading, away from the hinges
    grad = np.asarray(jax.jacfwd(path, argnums=1)(f, jnp.asarray(r)))
    p = np.array([_p_eq8(x, r) for x in np.asarray(f)])
    q = np.array([_q_fig7(x) for x in np.asarray(f)])
    expected = p * (-EXPONENTS[0] / r - math.pi * np.asarray(f) * 1000.0 / (q * C_Q))
    assert_array_roundoff(grad, expected, n_ops=64, dtype="float64", label="dP/dR (jvp)")
    gv = np.asarray(jax.jacrev(path, argnums=1)(f, jnp.asarray(r)))
    assert_array_roundoff(gv, grad, n_ops=64, dtype="float64", label="dP/dR vjp vs jvp")
    gq = jax.grad(lambda a: jnp.sum(P.BoorePath(path.spreading, _q3(q1=a)).__call__(f, jnp.asarray(r))))(
        jnp.asarray(150.0)
    )
    assert np.isfinite(float(gq))
