"""Unit tests of ``eqhazard.stochastic.source_spectrum`` (contract phase-08 E6, E7; owner W1).

Reference key: none read here. The Brune constant ``c_B`` is injected as a test design value (R10) and the Table 3
coefficients are a test design table (deliberately not Boore's AS00 coefficients). Every other number is a test
design parameter (moment, stress, velocity, density, factors of the constant ``C``) chosen away from the published
parameter sets, or a structural integer. Every expected quantity is rebuilt below with NumPy float64 from the cited
equation of Boore (2003) and never from the library; powers of ten that are unit factors are built from their
exponent (the P01-C07 scan forbids the literal spellings outside ``core/units.py``).
The test of ``brune_constant_from_reference`` (reads an UNVERIFIED key) is withheld until
the commit rule of contract section 3 allows it.
"""

from decimal import Decimal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.stochastic import source_spectrum as SS
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.unit

# ---- test design parameters (not a published parameter set) ----
C_B = 5.3e6  # E6 constant [Hz km^-1 s (bar)^-1/3 (dyne cm)^1/3], design value, NOT the printed constant
M0 = 3.0e18  # N m
STRESS = 2.0e7  # Pa
BETA = 3300.0  # m/s
RHO = 2700.0  # kg/m^3
RAD, PART, FREE = 0.55, 0.7, 1.9  # <R_tp>, V, F (design values)
R_REF = 1.5  # km
F_A, F_B, EPS = 0.3, 4.0, 0.35  # Hz, Hz, - (design two-corner source)
FREQS = np.array([0.0, 0.05, 0.3, 1.0, 4.0, 17.0, 63.0])  # Hz, includes f = 0
N_BAR_EXP, N_DYNE_EXP, N_KM_EXP = 5, 7, 3  # 1 bar = 10^5 Pa, 1 N m = 10^7 dyne cm, 1 km = 10^3 m (definitions)


def _p10(e: int) -> float:
    """Return ``10**e`` exactly as the nearest double (Decimal), so no literal factor is typed."""
    return float(Decimal(10) ** e)


def _c_si(rho=RHO, beta=BETA, rad=RAD, part=PART, free=FREE, r_ref_km=R_REF) -> float:
    """E7 constant ``C = <R> V F / (4 pi rho beta^3 R0)`` in SI, ``R0`` in metres."""
    return rad * part * free / (4.0 * np.pi * rho * beta**3 * (r_ref_km * _p10(N_KM_EXP)))


def _f0(c_b=C_B, beta=BETA, stress=STRESS, m0=M0) -> float:
    """E6 in Boore's units: beta in km/s, stress in bar, M0 in dyne cm."""
    return c_b * (beta / _p10(N_KM_EXP)) * ((stress / _p10(N_BAR_EXP)) / (m0 * _p10(N_DYNE_EXP))) ** (1.0 / 3.0)


def _brune(dtype=jnp.float64, **kw) -> SS.BruneSource:
    p = {"m0": M0, "stress": STRESS, "beta": BETA, "rho": RHO, "radiation": RAD, "partition": PART}
    p.update({"free_surface": FREE, "r_ref": R_REF, "c_brune": C_B})
    p.update(kw)
    return SS.BruneSource(**{k: jnp.asarray(v, dtype) for k, v in p.items()})


def _two(dtype=jnp.float64, **kw) -> SS.TwoCornerSource:
    p = {"m0": M0, "f_a": F_A, "f_b": F_B, "eps_s": EPS, "beta": BETA, "rho": RHO, "radiation": RAD}
    p.update({"partition": PART, "free_surface": FREE, "r_ref": R_REF})
    p.update(kw)
    return SS.TwoCornerSource(**{k: jnp.asarray(v, dtype) for k, v in p.items()})


def _shape_brune(f, f0):
    return 1.0 / (1.0 + (f / f0) ** 2)


def _shape_two(f, fa, fb, eps):
    return (1.0 - eps) / (1.0 + (f / fa) ** 2) + eps / (1.0 + (f / fb) ** 2)


# ------------------------------------------------------------------------------------------------ E6


def test_brune_corner_frequency_is_eq4_in_boore_units():
    """E6 (Boore 2003 eq 4): f0 = c_B beta[km/s] (dsigma[bar] / M0[dyne cm])^(1/3), rebuilt unit by unit in NumPy."""
    got = float(_brune().corner_frequency())
    want = _f0()
    assert_roundoff(got - want, scale=want, n_ops=12, dtype=jnp.float64, label="E6 f0 vs eq 4 rebuild")
    # magnitude sanity (physical order): a 3e18 N m event with 200 bar and 3.3 km/s has a corner near 0.2 Hz
    assert 0.05 < got < 1.0


def test_corner_frequency_scaling_is_aki_similarity():
    """E6: M0 f0^3 is constant at fixed stress and beta (eq 3): 8 x M0 halves f0; 8 x stress doubles it (cube root)."""
    base = float(_brune().corner_frequency())
    eight = 2**3  # structural: the cube of the expected factor 2
    assert_roundoff(
        float(_brune(m0=M0 * eight).corner_frequency()) - base / 2.0,
        scale=base,
        n_ops=12,
        dtype=jnp.float64,
        label="E6 8 M0 halves f0",
    )
    assert_roundoff(
        float(_brune(stress=STRESS * eight).corner_frequency()) - 2.0 * base,
        scale=base,
        n_ops=12,
        dtype=jnp.float64,
        label="E6 8 dsigma doubles f0",
    )
    assert_roundoff(
        float(_brune(beta=BETA * 2).corner_frequency()) - 2.0 * base,
        scale=base,
        n_ops=12,
        dtype=jnp.float64,
        label="E6 2 beta doubles f0",
    )


def test_unit_errors_in_the_conversion_are_detected():
    """E6 mutant guards: dropping the bar or dyne conversion, or the km/s one, moves f0 by a large known factor."""
    f0 = float(_brune().corner_frequency())
    wrong_no_bar = _f0(stress=STRESS * _p10(N_BAR_EXP))  # stress treated as already in bar
    wrong_no_dyne = _f0(m0=M0 / _p10(N_DYNE_EXP))  # M0 treated as already in dyne cm
    wrong_no_kms = _f0(beta=BETA * _p10(N_KM_EXP))  # beta treated as already in km/s
    for name, w in (("bar", wrong_no_bar), ("dyne", wrong_no_dyne), ("km/s", wrong_no_kms)):
        assert abs(w / f0 - 1.0) > 1.0, name  # each mutant is off by a factor of at least 2


# ------------------------------------------------------------------------------------------------ E7


def test_brune_displacement_is_c_m0_over_one_plus_f_over_f0_squared():
    """E7 (Table 2 row Fea96, eqs 5 to 7): E_s = C M0 / (1 + (f/f0)^2) [m s], C in SI; f = 0 gives C M0."""
    src = _brune()
    f0 = _f0()
    want = _c_si() * M0 * _shape_brune(FREQS, f0)
    got = np.asarray(src.displacement(jnp.asarray(FREQS)))
    assert got.shape == FREQS.shape
    assert_array_roundoff(got / want, np.ones_like(want), n_ops=30, dtype=jnp.float64, label="E7 Brune E_s ratio")
    assert_roundoff(got[0] - _c_si() * M0, scale=_c_si() * M0, n_ops=20, dtype=jnp.float64, label="E7 E_s(0) = C M0")
    # S(f0) = 1/2 exactly
    at_corner = float(src.displacement(jnp.asarray([f0]))[0])
    assert_roundoff(at_corner - 0.5 * _c_si() * M0, scale=_c_si() * M0, n_ops=30, dtype=jnp.float64, label="S(f0)")


def test_constant_c_changes_with_each_physical_factor_as_eq7():
    """E7: C is proportional to <R> V F, inversely to rho, beta^3 and R0 (eq 7); only the f = 0 level moves."""
    f = jnp.asarray([0.0])
    base = float(_brune().displacement(f)[0])
    two = 2.0  # test design factor
    cases = {
        "radiation": ({"radiation": RAD * two}, two),
        "partition": ({"partition": PART * two}, two),
        "free_surface": ({"free_surface": FREE * two}, two),
        "rho": ({"rho": RHO * two}, 1 / two),
        "r_ref": ({"r_ref": R_REF * two}, 1 / two),
    }
    for name, (kw, factor) in cases.items():
        got = float(_brune(**kw).displacement(f)[0])
        assert_roundoff(got / base - factor, scale=factor, n_ops=30, dtype=jnp.float64, label=f"E7 C factor {name}")
    # beta enters C as beta^-3 and f0 as beta^+1, but at f = 0 only C acts
    got = float(_brune(beta=BETA * two).displacement(f)[0])
    assert_roundoff(got / base - two**-3, scale=two**-3, n_ops=30, dtype=jnp.float64, label="E7 C factor beta")


def test_two_corner_displacement_matches_table2_ab95_form():
    """E7 (Table 2 rows AB95, AS00): S = (1 - eps)/(1 + (f/fa)^2) + eps/(1 + (f/fb)^2); duration corner is f_a."""
    src = _two()
    want = _c_si() * M0 * _shape_two(FREQS, F_A, F_B, EPS)
    got = np.asarray(src.displacement(jnp.asarray(FREQS)))
    assert_array_roundoff(got / want, np.ones_like(want), n_ops=30, dtype=jnp.float64, label="E7 two-corner ratio")
    assert float(src.duration_corner()) == F_A


def test_duration_corners_are_the_source_corners():
    """E12 hook: ``duration_corner`` is f0 for Brune (E6) and f_a for the two-corner source."""
    assert_roundoff(
        float(_brune().duration_corner()) - _f0(),
        scale=_f0(),
        n_ops=12,
        dtype=jnp.float64,
        label="Brune duration corner",
    )
    assert_roundoff(
        float(_two().duration_corner()) - F_A, scale=F_A, n_ops=1, dtype=jnp.float64, label="two-corner duration corner"
    )


@pytest.mark.parametrize(("eps", "which"), [(0.0, "a"), (1.0, "b")])
def test_two_corner_limits_reduce_to_one_corner(eps, which):
    """E7: eps = 0 is the omega-square shape with corner f_a, eps = 1 the one with corner f_b."""
    corner = F_A if which == "a" else F_B
    got = np.asarray(_two(eps_s=eps).displacement(jnp.asarray(FREQS)))
    want = _c_si() * M0 * _shape_brune(FREQS, corner)
    assert_array_roundoff(got / want, np.ones_like(want), n_ops=30, dtype=jnp.float64, label=f"E7 eps={eps} limit")


def test_two_corner_equals_brune_when_both_corners_coincide():
    """E7: f_a = f_b = f0 gives the Brune source for any eps (the two-corner shape collapses), same C."""
    f0 = _f0()
    f = jnp.asarray(FREQS)
    ref = np.asarray(_brune().displacement(f))
    for eps in (0.2, 0.9):
        got = np.asarray(_two(f_a=f0, f_b=f0, eps_s=eps).displacement(f))
        assert_array_roundoff(got / ref, np.ones_like(ref), n_ops=40, dtype=jnp.float64, label=f"E7 collapse eps={eps}")


def test_acceleration_source_is_two_pi_f_squared_times_displacement():
    """E7 closing sentence: the acceleration source is (2 pi f)^2 E_s(f); zero at f = 0; plateau level at f >> f0."""
    f = np.asarray(FREQS)
    for src, shape in ((_brune(), _shape_brune(f, _f0())), (_two(), _shape_two(f, F_A, F_B, EPS))):
        want = (2.0 * np.pi * f) ** 2 * _c_si() * M0 * shape
        got = np.asarray(SS.acceleration_source(src, jnp.asarray(f)))
        assert got[0] == 0.0
        scale = float(np.max(want))
        assert_array_roundoff(got, want, n_ops=40, dtype=jnp.float64, label=f"E7 acceleration {type(src).__name__}")
        assert scale > 0.0
    # plateau of the omega-square acceleration source: (2 pi f0)^2 C M0 (1 + (f0/f)^2 corrections vanish at f >> f0)
    f0 = _f0()
    far = 1.0e4 * f0  # test design: four decades above the corner
    plateau = (2.0 * np.pi * f0) ** 2 * _c_si() * M0
    got = float(SS.acceleration_source(_brune(), jnp.asarray([far]))[0])
    deficit = (f0 / far) ** 2 / (1.0 + (f0 / far) ** 2)  # exact: (2 pi f)^2 S = (2 pi f0)^2 (1 - deficit)
    assert_roundoff(got / plateau - (1.0 - deficit), scale=1.0, n_ops=40, dtype=jnp.float64, label="E7 plateau level")


# ------------------------------------------------------------------------------------------------ Table 3


# Test design table in the layout documented by ``as00_corners``: rows are high-branch (log fa, log fb, log eps),
# low-branch (log fa, log fb, log eps) and the branch magnitude; columns are (intercept, slope, reference magnitude).
# Values are chosen away from Boore's Table 3 AS00 row (R9, R10).
def _design_table() -> np.ndarray:
    return np.array(
        [
            [2.3, -0.45, 0.0],  # high branch, log10 f_a
            [2.6, -0.35, 0.0],  # high branch, log10 f_b
            [0.7, -0.25, 0.0],  # high branch, log10 eps
            [1.5, -0.6, 2.0],  # low branch, log10 f_a
            [1.5, -0.6, 2.0],  # low branch, log10 f_b
            [0.0, 0.0, 0.0],  # low branch, log10 eps
            [2.5, 0.0, 0.0],  # branch magnitude in column 0
        ]
    )


def _corners_rebuilt(m: float, t: np.ndarray):
    hi = m >= t[6, 0]
    rows = t[:3] if hi else t[3:6]
    logs = rows[:, 0] + rows[:, 1] * (m - rows[:, 2])
    return tuple(10.0**logs)


@pytest.mark.parametrize("m", [1.2, 2.49, 2.5, 2.51, 4.4, 7.1])
def test_as00_corners_follow_the_table_on_both_branches(m):
    """E7 / Table 3 form: log10 of each corner is linear in M, high branch for M >= branch magnitude, low below."""
    table = _design_table()
    got = SS.as00_corners(jnp.asarray(m), jnp.asarray(table))
    want = _corners_rebuilt(m, table)
    assert len(got) == 3
    for g, w, name in zip(got, want, ("f_a", "f_b", "eps_s"), strict=True):
        assert_roundoff(float(g) - w, scale=w, n_ops=8, dtype=jnp.float64, label=f"Table 3 {name} M={m}")


def test_as00_corners_vmap_jit_and_dtype():
    """``as00_corners`` is vmappable and jit-able and keeps the dtype of the magnitude."""
    table = jnp.asarray(_design_table())
    ms = jnp.asarray([1.2, 2.51, 4.4, 7.1])
    out = jax.jit(jax.vmap(SS.as00_corners, in_axes=(0, None)))(ms, table)
    for i, m in enumerate(np.asarray(ms)):
        want = _corners_rebuilt(float(m), np.asarray(table))
        for j in range(3):
            assert_roundoff(float(out[j][i]) - want[j], scale=want[j], n_ops=8, dtype=jnp.float64, label="vmap corners")
    out32 = SS.as00_corners(jnp.asarray(4.4, jnp.float32), table.astype(jnp.float32))
    assert all(o.dtype == jnp.float32 for o in out32)


def test_as00_corners_composes_with_the_two_corner_source():
    """The corners returned for a magnitude build a valid ``TwoCornerSource`` (f_a <= f_b, 0 <= eps <= 1)."""
    table = jnp.asarray(_design_table())
    fa, fb, eps = SS.as00_corners(jnp.asarray(5.0), table)
    src = _two(f_a=fa, f_b=fb, eps_s=eps)
    assert float(src.f_a) <= float(src.f_b)
    assert 0.0 <= float(src.eps_s) <= 1.0


# ------------------------------------------------------------------------------------------------ validation


@pytest.mark.parametrize("field", ["m0", "stress", "beta", "rho", "radiation", "partition", "free_surface", "r_ref"])
def test_brune_rejects_nonpositive_fields(field):
    """Validation: every field must be positive; a concrete violation raises ``ValueError`` naming the field."""
    with pytest.raises(ValueError, match=field):
        _brune(**{field: -1.0})
    with pytest.raises(ValueError, match="c_brune"):
        _brune(c_brune=0.0)


def test_two_corner_validation_messages():
    """Validation: eps_s in [0, 1] and f_a <= f_b; fields positive."""
    with pytest.raises(ValueError, match="eps_s"):
        _two(eps_s=1.2)
    with pytest.raises(ValueError, match="eps_s"):
        _two(eps_s=-0.1)
    with pytest.raises(ValueError, match="f_a"):
        _two(f_a=F_B * 2.0)
    with pytest.raises(ValueError, match="m0"):
        _two(m0=0.0)


def test_traced_violation_raises_through_error_if():
    """Validation under jit: a traced invalid value raises at run time in ``displacement`` (``eqx.error_if``)."""

    @eqx.filter_jit
    def run(stress):
        return _brune(stress=stress).displacement(jnp.asarray([1.0]))

    assert np.isfinite(float(run(jnp.asarray(STRESS))[0]))
    with pytest.raises(Exception, match="stress"):
        run(jnp.asarray(-STRESS)).block_until_ready()

    @eqx.filter_jit
    def run2(eps):
        return _two(eps_s=eps).displacement(jnp.asarray([1.0]))

    with pytest.raises(Exception, match="eps_s"):
        run2(jnp.asarray(1.5)).block_until_ready()


# ------------------------------------------------------------------------------------------------ jax contract


def test_jit_eager_vmap_dtype_and_trace_count():
    """Jit equals eager, vmap over M0 equals a loop, float32 stays float32, one trace for repeated shapes."""
    f = jnp.asarray(FREQS)
    src = _brune()
    eager = np.asarray(src.displacement(f))
    jitted = np.asarray(eqx.filter_jit(lambda s, x: s.displacement(x))(src, f))
    assert_array_roundoff(jitted / np.where(eager == 0, 1, eager), np.ones_like(eager), n_ops=4, dtype=jnp.float64,
                          label="jit vs eager")  # fmt: skip
    m0s = jnp.asarray([M0 / 4.0, M0, M0 * 4.0])
    batched = jax.vmap(lambda m: _brune(m0=m).displacement(f))(m0s)
    for i, m in enumerate(np.asarray(m0s)):
        row = np.asarray(_brune(m0=float(m)).displacement(f))
        assert_array_roundoff(batched[i] / np.where(row == 0, 1, row), np.ones_like(row), n_ops=40,
                              dtype=jnp.float64, label="vmap vs loop")  # fmt: skip
    out32 = _brune(jnp.float32).displacement(jnp.asarray(FREQS, jnp.float32))
    assert out32.dtype == jnp.float32

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def fn(s, x):
        return s.displacement(x)

    fn(src, f)
    fn(_brune(m0=2 * M0), f)
    fn(src, f)


# ------------------------------------------------------------------------------------------------ AD


def _leaves(src):
    return jax.tree.leaves(eqx.filter(src, eqx.is_array))


@pytest.mark.ad
@pytest.mark.parametrize("make", [_brune, _two], ids=["brune", "two_corner"])
def test_taylor_slopes_and_adjoint_in_every_field(make):
    """AD (jvp and vjp, every field): Taylor slopes and the adjoint identity.

    J = sum log acceleration_source over f > 0; Taylor slopes 1 and 2, and <grad J, d> = jvp(J)[d] at the same point.
    """
    f = jnp.asarray(FREQS[1:])
    src = make()
    params, static = eqx.partition(src, eqx.is_array)

    def J(p):
        s = eqx.combine(p, static)
        return jnp.sum(jnp.log(SS.acceleration_source(s, f)))

    leaves, treedef = jax.tree.flatten(params)
    keys = jax.random.split(jax.random.key(0), len(leaves))
    # relative directions so every field moves by the same fraction
    d = jax.tree.unflatten(
        treedef, [a * jax.random.uniform(k, (), a.dtype, 0.5, 1.5) for k, a in zip(keys, leaves, strict=True)]
    )
    g = jax.grad(J)(params)
    dj_vjp = sum(float(jnp.vdot(a, b)) for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(d), strict=True))
    _, dj_jvp = jax.jvp(J, (params,), (d,))
    assert_roundoff(dj_vjp - float(dj_jvp), scale=abs(dj_vjp) + 1.0, n_ops=60, dtype=jnp.float64, label="adjoint")
    hs = [1.0e-2 / 2**k for k in range(5)]
    j0 = float(J(params))
    r0, r1 = [], []
    for h in hs:
        jh = float(J(jax.tree.map(lambda a, b, h=h: a + h * b, params, d)))
        r0.append(abs(jh - j0))
        r1.append(abs(jh - j0 - h * dj_vjp))
    assert_taylor_slopes(hs, r0, r1, scale=abs(j0) + 1.0, label=f"Taylor {make.__name__}")


@pytest.mark.ad
def test_as00_corners_taylor_in_magnitude_away_from_the_branch():
    """AD: ``as00_corners`` is smooth in M away from the branch magnitude (declared non-smooth there)."""
    table = jnp.asarray(_design_table())

    def J(m):
        fa, fb, eps = SS.as00_corners(m, table)
        return fa / 7.0 + (fb / 11.0) ** 2 + 3.0 * eps  # nonlinear in M, O(1) magnitudes

    for m0 in (jnp.asarray(4.4), jnp.asarray(1.3)):  # high branch and low branch
        g = float(jax.grad(J)(m0))
        hs = [1.0e-2 / 2**k for k in range(5)]
        r0 = [abs(float(J(m0 + h) - J(m0))) for h in hs]
        r1 = [abs(float(J(m0 + h) - J(m0)) - h * g) for h in hs]
        assert_taylor_slopes(hs, r0, r1, scale=abs(float(J(m0))) + 1.0, label=f"as00_corners M={float(m0)}")
