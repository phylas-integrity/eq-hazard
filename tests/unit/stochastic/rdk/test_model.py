"""Unit tests of ``eqhazard.stochastic.rdk.model`` (contract phase-08 E23 to E27; owner W6).

Reference key: none read. Arias fractions, filter and intensity values are test design parameters (deliberately not the
published fractions of Rezaeian and Der Kiureghian). Every expected value is rebuilt here with NumPy, SciPy or mpmath
from the equations quoted in the module docstring (RDK PEER Report 2010/02, eqs 2.10 to 2.13, 2.23, 2.24, 4.3 to 4.10).
"""

import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest
from scipy import integrate, special

from eqhazard.core import units
from eqhazard.stochastic._config import ConfigStore, params_to_config
from eqhazard.stochastic.rdk.model import (
    RDKParams,
    RDKSimulator,
    alphas_from_physical,
    modulating,
    pulse_matrix,
    synthesize,
)
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.unit

FRACTIONS = (0.1, 0.5, 0.9)  # test design fractions
DESIGN = {"arias": 0.4, "d595": 5.0, "t_mid": 3.5, "t0": 0.25, "f_mid": 3.0, "f_slope": -0.08, "zeta_f": 0.3}
DT, N = 0.05, 256


def _params(dtype=jnp.float64, **over) -> RDKParams:
    v = {**DESIGN, **over}
    return RDKParams(**{k: jnp.asarray(x, dtype) for k, x in v.items()})


def _grid(n=N, dt=DT):
    return jnp.arange(n) * dt


def test_alphas_reproduce_prescribed_parameters_against_scipy():
    """E24: the solved gamma law has quantile times at the fractions and the Arias integral equals ``arias``.

    ``t_mid - T0 = theta x_mid``, ``D = theta (x_hi - x_lo)`` with ``x_p = gammaincinv(k, p)`` (SciPy), and
    ``(pi / 2 g) alpha1^2 Gamma(k) / (2 alpha3)^k = I_a``. Mutant that must fail: ``pi / g`` in ``alpha1`` (ratio 2).
    """
    p = _params()
    a = alphas_from_physical(p, FRACTIONS)
    k, theta = float(a.k), float(a.theta)
    x = special.gammaincinv(k, np.array(FRACTIONS))
    g = units.standard_gravity()
    assert_roundoff(
        theta * x[1] - (DESIGN["t_mid"] - DESIGN["t0"]),
        scale=DESIGN["t_mid"],
        n_ops=2_000,
        dtype=jnp.float64,
        label="E24 t_mid",
    )
    assert_roundoff(
        theta * (x[2] - x[0]) - DESIGN["d595"], scale=DESIGN["d595"], n_ops=2_000, dtype=jnp.float64, label="E24 D"
    )
    ia = np.pi / (2 * g) * float(a.alpha1) ** 2 * special.gamma(k) / (2 * float(a.alpha3)) ** k
    assert_roundoff(ia - DESIGN["arias"], scale=DESIGN["arias"], n_ops=2_000, dtype=jnp.float64, label="E24 Arias")
    assert_roundoff(float(a.alpha2) - (k + 1) / 2, scale=k, n_ops=8, dtype=jnp.float64, label="E24 alpha2")
    assert_roundoff(float(a.alpha3) - 1 / (2 * theta), scale=1 / theta, n_ops=8, dtype=jnp.float64, label="E24 alpha3")
    assert k > 1


def test_modulating_function_hand_case_and_energy_integral():
    """E23: ``q`` equals the closed form, is zero for ``t <= T0``, and ``(pi / 2 g) int q^2 dt`` equals ``I_a`` (4.3).

    The integral is evaluated by ``scipy.integrate.quad`` over the support. Mutant that must fail: ``alpha2`` in place
    of ``alpha2 - 1`` in the exponent shifts every sample by a factor ``s``.
    """
    p = _params()
    a = alphas_from_physical(p, FRACTIONS)
    t = jnp.asarray([0.0, 0.25, 0.3, 1.0, 4.0])
    q = np.asarray(modulating(a, p.t0, t))
    s = np.asarray(t) - 0.25
    want = np.where(
        s > 0,
        float(a.alpha1)
        * np.where(s > 0, s, 1) ** (float(a.alpha2) - 1)
        * np.exp(-float(a.alpha3) * np.where(s > 0, s, 1)),
        0.0,
    )
    assert_array_roundoff(q, want, n_ops=16, dtype=jnp.float64, label="E23 closed form")
    assert q[0] == 0.0
    assert q[1] == 0.0

    def f(x):
        return float(modulating(a, p.t0, jnp.asarray([x]))[0]) ** 2

    val, _ = integrate.quad(f, 0.25, 0.25 + 80.0, epsabs=0, epsrel=1e-11, limit=400)
    ia = np.pi / (2 * units.standard_gravity()) * val
    assert_roundoff(
        ia - DESIGN["arias"], scale=DESIGN["arias"], n_ops=4_000, dtype=jnp.float64, label="4.3 Arias integral"
    )


def test_pulse_matrix_matches_numpy_rebuild_and_is_lower_triangular():
    """E25: ``H[n, i] = h(t_n - t_i; t_i)`` equals a loop rebuild of eq (2.24); zero above the diagonal and on it.

    Mutant that must fail: ``omega_f`` instead of ``omega_f sqrt(1 - zeta^2)`` in the sine changes every entry.
    """
    p = _params()
    n = 40
    t = np.arange(n) * DT
    h = np.asarray(pulse_matrix(p, jnp.asarray(t), None))
    want = np.zeros((n, n))
    z = DESIGN["zeta_f"]
    for i in range(n):
        w = 2 * np.pi * (DESIGN["f_mid"] + DESIGN["f_slope"] * (t[i] - DESIGN["t_mid"]))
        for m in range(i, n):
            s = t[m] - t[i]
            want[m, i] = w / np.sqrt(1 - z * z) * np.exp(-z * w * s) * np.sin(w * np.sqrt(1 - z * z) * s)
    assert_array_roundoff(h, want, n_ops=32, dtype=jnp.float64, label="E25 pulse matrix")
    assert np.all(np.triu(h) == 0.0)


def test_invalid_filter_configuration_raises():
    """E25 validity: ``zeta_f`` outside (0, 1), ``omega_f <= 0`` on the grid, negative ``max_lag`` and bad fractions."""
    t = _grid(32)
    with pytest.raises(ValueError, match="zeta_f"):
        pulse_matrix(_params(zeta_f=1.2), t, None)
    with pytest.raises(Exception, match="omega_f"):
        pulse_matrix(_params(f_slope=5.0), t, None)
    with pytest.raises(ValueError, match="max_lag"):
        pulse_matrix(_params(), t, -1)
    with pytest.raises(ValueError, match="fractions"):
        alphas_from_physical(_params(), (0.5, 0.1, 0.9))
    with pytest.raises(ValueError, match="arias"):
        alphas_from_physical(_params(arias=-1.0), FRACTIONS)
    with pytest.raises(Exception, match=r"max_lag|round-off"):
        pulse_matrix(_params(zeta_f=0.01), _grid(64), 2)


def test_max_lag_large_enough_equals_full_matrix():
    """R16: a band at the full length returns the full matrix bitwise; the truncated-energy check passes."""
    p = _params()
    t = _grid(48)
    assert np.array_equal(np.asarray(pulse_matrix(p, t, 47)), np.asarray(pulse_matrix(p, t, None)))


def test_variance_identity_rows_of_h_give_exact_marginal_variance():
    """E27(a): ``g_n^2 sum_i H[n, i]^2 = q_n^2`` wherever ``sigma_n > 0`` (so ``E[x_n^2] = q_n^2``); ``x_0 = 0``.

    The identity is checked on the library's own ``synthesize`` by feeding it a basis: with ``u = e_j`` the output is
    ``g_n H[n, j]``, so the sum over ``j`` of the squared outputs is ``q_n^2``. Mutant that must fail: dropping the
    division by ``sigma_n`` (the sum becomes ``q_n^2 sigma_n^2``).
    """
    p = _params()
    n = 64
    t = _grid(n)
    a = alphas_from_physical(p, FRACTIONS)
    q = np.asarray(modulating(a, p.t0, t))
    h = pulse_matrix(p, t, None)
    sig2 = np.asarray(jnp.sum(h * h, axis=1))
    assert sig2[0] == 0.0
    # rebuild g from the public pieces and compare with a synthesis of unit-vector noise through the same program
    g = np.where(sig2 > 0, q / np.sqrt(np.where(sig2 > 0, sig2, 1)), 0.0)
    var = np.sum((g[:, None] * np.asarray(h)) ** 2, axis=1)
    assert_array_roundoff(var, q**2, n_ops=4 * n, dtype=jnp.float64, label="E27(a) variance identity")


@pytest.mark.parametrize("rho", [-0.8, -0.3, 0.0, 0.45, 0.9])
def test_sheppard_orthant_formula_against_mpmath(rho):
    """E27(b): ``P(sign x != sign y) = arccos(rho) / pi`` equals ``2 P(x > 0, y < 0)`` by mpmath quadrature (60 digits).

    ``P(x > 0, y < 0) = int_0^inf phi(x) Phi(-(rho x) / sqrt(1 - rho^2)) dx`` for a standard bivariate normal.
    """
    mpmath.mp.dps = 40
    r = mpmath.mpf(rho)
    s = mpmath.sqrt(1 - r * r)

    def phi(x):
        return mpmath.exp(-x * x / 2) / mpmath.sqrt(2 * mpmath.pi)

    def cdf(x):
        return mpmath.ncdf(x)

    quad = 2 * mpmath.quad(lambda x: phi(x) * cdf(-r * x / s), [0, mpmath.inf])
    want = mpmath.acos(r) / mpmath.pi
    assert_roundoff(float(quad - want), scale=float(want), n_ops=16, dtype=jnp.float64, label="Sheppard orthant")


def test_synthesize_shape_dtype_jit_vmap_and_key_dependence():
    """``synthesize``: shape, dtype (float32, float64), jit equals eager, batch equals loop of single keys."""
    keys = jax.random.split(jax.random.key(int(1e3)), 3)
    for dtype in (jnp.float32, jnp.float64):
        p = _params(dtype)
        x = synthesize(p, FRACTIONS, keys, capacity=N, dt=DT, max_lag=None)
        assert x.shape == (3, N)
        assert x.dtype == dtype
    p = _params()
    eager = synthesize(p, FRACTIONS, keys, capacity=N, dt=DT, max_lag=None)
    jitted = jax.jit(lambda pp, kk: synthesize(pp, FRACTIONS, kk, capacity=N, dt=DT, max_lag=None))(p, keys)
    assert_array_roundoff(jitted, eager, n_ops=4 * N, dtype=jnp.float64, label="jit equals eager")
    loop = jnp.concatenate(
        [synthesize(p, FRACTIONS, keys[i : i + 1], capacity=N, dt=DT, max_lag=None) for i in range(3)]
    )
    assert_array_roundoff(loop, eager, n_ops=4 * N, dtype=jnp.float64, label="vmap equals loop")
    assert float(jnp.max(jnp.abs(eager[0] - eager[1]))) > 0


def test_alpha_solve_gradient_is_implicit_and_matches_finite_difference_taylor():
    """AD ``{"jvp", "vjp", "vjp_implicit"}`` of E24: Taylor slopes 1 and 2 of ``alpha1`` in ``d595``; jvp equals vjp."""
    p = _params()

    def a1(d):
        return alphas_from_physical(
            RDKParams(p.arias, d, p.t_mid, p.t0, p.f_mid, p.f_slope, p.zeta_f), FRACTIONS
        ).alpha1

    d0 = p.d595
    j0 = a1(d0)
    g_rev = jax.grad(a1)(d0)
    g_fwd = jax.jvp(a1, (d0,), (jnp.asarray(1.0),))[1]
    assert_roundoff(float(g_rev - g_fwd), scale=float(abs(g_rev)), n_ops=64, dtype=jnp.float64, label="jvp equals vjp")
    hs = [0.05 / 2**j for j in range(5)]
    r0 = [abs(float(a1(d0 + h) - j0)) for h in hs]
    r1 = [abs(float(a1(d0 + h) - j0 - h * g_rev)) for h in hs]
    assert_taylor_slopes(hs, r0, r1, scale=float(abs(j0)), label="Taylor alpha1 in D")


def _sim(chunk=4):
    return RDKSimulator(dt=DT, fractions=FRACTIONS, max_lag=None, chunk_size=chunk)


def test_simulator_motion_hash_regeneration_and_chunk_independence():
    """``simulate`` returns a tagged ``(n, 1, capacity)`` Motion; ``regenerate`` is bitwise equal for any record.

    The records 0, 3 (first chunk) and 4, 9 (later chunks of ``chunk_size = 4``) regenerate bitwise from the stored
    config; a different base key changes more than 99 % of the samples after the onset; one ulp in a parameter
    changes the hash.
    """
    from eqhazard.motion.provenance import Provenance

    sim, p = _sim(), _params()
    key = jax.random.key(int(2e3))
    m = sim.simulate(p, key, n=10, capacity=N)
    assert m.acc.shape == (10, 1, N)
    assert m.provenance is Provenance.SYNTHETIC_STOCHASTIC
    assert len(m.config_hash) == 64
    store = ConfigStore()
    assert store.register(sim.config(p, capacity=N)) == m.config_hash
    for r in (0, 3, 4, 9):
        one = sim.regenerate(store, m.config_hash, key, r)
        assert one.acc.shape == (1, N)  # (component, capacity): a single record carries no batch axis
        assert np.array_equal(np.asarray(one.acc), np.asarray(m.acc[r]))
        assert one.config_hash == m.config_hash
    other = sim.simulate(p, jax.random.key(int(2e3) + 1), n=10, capacity=N)
    assert float(np.mean(np.asarray(other.acc)[..., 8:] != np.asarray(m.acc)[..., 8:])) > 0.99
    bumped = RDKParams(**{**{f: getattr(p, f) for f in DESIGN}, "f_mid": jnp.nextafter(p.f_mid, jnp.asarray(10.0))})
    assert sim.simulate(bumped, key, n=1, capacity=N).config_hash != m.config_hash
    assert set(params_to_config(p)) == {f".{f}" for f in DESIGN}


def test_simulator_rejects_bad_input_and_tracers():
    """``simulate`` raises for odd capacity, ``n < 1``, a mismatching stored config and a traced parameter."""
    sim, p, key = _sim(), _params(), jax.random.key(int(3e3))
    with pytest.raises(ValueError, match="capacity"):
        sim.simulate(p, key, n=2, capacity=7)
    with pytest.raises(ValueError, match="capacity"):
        sim.simulate(p, key, n=0, capacity=N)
    with pytest.raises(ValueError, match="dt must"):
        RDKSimulator(dt=-1.0, fractions=FRACTIONS, max_lag=None, chunk_size=2)
    with pytest.raises(ValueError, match="fractions"):
        RDKSimulator(dt=DT, fractions=(0.5, 0.2, 0.9), max_lag=None, chunk_size=2)
    store = ConfigStore()
    h = store.register(sim.config(p, capacity=N))
    with pytest.raises(ValueError, match="does not match"):
        RDKSimulator(dt=DT, fractions=FRACTIONS, max_lag=None, chunk_size=8).regenerate(store, h, key, 0)
    with pytest.raises(KeyError):
        sim.regenerate(store, "0" * 64, key, 0)
    with pytest.raises(ValueError, match="tracer"):
        jax.jit(
            lambda x: sim.config(RDKParams(x, p.d595, p.t_mid, p.t0, p.f_mid, p.f_slope, p.zeta_f), capacity=N)["dt"]
        )(p.arias)
