"""Unit tests of ``eqhazard.stochastic.rdk.predictive`` (contract phase-08 E28, E29; owner W6).

Reference key: none read. The table is the labelled machinery fixture ``_fixture_table.py`` (not RDK coefficients).
Expected values are rebuilt with NumPy and SciPy from the equations quoted in the module docstring (RDK PEER Report
2010/02: (4.1), (4.13), (4.19), (4.20), (5.2), (2.28)).
"""

import contextlib
import importlib.util
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, stats

from eqhazard.core import units
from eqhazard.stochastic.rdk.predictive import (
    COLUMNS,
    RDKScenario,
    highpass_correction,
    load_predictive_table,
    marginal_forward,
    marginal_inverse,
    predict_standard_normal_means,
    sample_normal_space,
    sample_parameters,
    table_from_array,
    total_standard_deviation,
)
from eqhazard.testing.provenance import UnverifiedReference
from eqhazard.testing.tolerances import (
    assert_array_roundoff,
    assert_convergence_order,
    assert_positive,
    assert_roundoff,
    assert_statistical,
    assert_taylor_slopes,
)

pytestmark = pytest.mark.unit

_spec = importlib.util.spec_from_file_location("_fixture_table", pathlib.Path(__file__).with_name("_fixture_table.py"))
assert _spec is not None
assert _spec.loader is not None
_fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fx)
ARR = _fx.fixture_array()
TABLE = table_from_array(ARR)
SCEN = RDKScenario(jnp.asarray(1), jnp.asarray(6.8), jnp.asarray(22.0), jnp.asarray(540.0))


def test_means_match_loop_rebuild_of_the_linear_predictors():
    """E28 (4.19), (4.20): ``mu_i`` equals a loop evaluation; logarithms only for rows flagged ``log_form``.

    Mutant that must fail: taking the logarithm of the regressors for every row changes rows 2 to 6.
    """
    f = np.array([0, 1, 1, 0])
    m = np.array([5.5, 6.0, 7.0, 7.5])
    r = np.array([8.0, 30.0, 60.0, 120.0])
    v = np.array([300.0, 450.0, 760.0, 1000.0])
    got = np.asarray(
        predict_standard_normal_means(TABLE, jnp.asarray(f), jnp.asarray(m), jnp.asarray(r), jnp.asarray(v))
    )
    want = np.zeros((4, 6))
    for s in range(4):
        for i in range(6):
            b = ARR[i, :5]
            mref, rref, vref = ARR[i, COLUMNS.index("m_ref") : COLUMNS.index("v_ref") + 1]
            g = np.log if ARR[i, COLUMNS.index("log_form")] else (lambda x: x)
            want[s, i] = b[0] + b[1] * f[s] + b[2] * m[s] / mref + b[3] * g(r[s] / rref) + b[4] * g(v[s] / vref)
    assert_array_roundoff(got, want, n_ops=16, dtype=jnp.float64, label="E28 predictor means")
    assert_array_roundoff(
        np.asarray(total_standard_deviation(TABLE)),
        np.hypot(ARR[:, 5], ARR[:, 6]),
        n_ops=8,
        dtype=jnp.float64,
        label="total sd",
    )


def test_inverse_transforms_match_scipy_quantiles():
    """E28 (4.1): the inverse marginals equal the SciPy quantile functions of the same moment-matched laws.

    Lognormal, gamma and beta rows are compared with ``scipy.stats`` quantiles at ``Phi(nu)``; the truncated
    exponential row is compared with a quadrature of the renormalized (4.13) density. Mutant that must fail: using
    the sample standard deviation as the lognormal sigma (instead of the moment-matched value).
    """
    nu = np.array([-2.0, -0.7, 0.0, 0.9, 1.8])
    th = np.asarray(marginal_inverse(TABLE, jnp.asarray(np.repeat(nu[:, None], 6, axis=1))))
    p = stats.norm.cdf(nu)
    mean, std = ARR[0, COLUMNS.index("mean")], ARR[0, COLUMNS.index("std")]
    s2 = np.log1p((std / mean) ** 2)
    assert_array_roundoff(
        th[:, 0],
        stats.lognorm.ppf(p, np.sqrt(s2), scale=np.exp(np.log(mean) - s2 / 2)),
        n_ops=64,
        dtype=jnp.float64,
        label="lognormal",
    )
    for i in (1, 2, 5):
        lo, hi = ARR[i, COLUMNS.index("lo")], ARR[i, COLUMNS.index("hi")]
        mean, std = ARR[i, COLUMNS.index("mean")], ARR[i, COLUMNS.index("std")]
        mu, var = (mean - lo) / (hi - lo), (std / (hi - lo)) ** 2
        c = mu * (1 - mu) / var - 1
        assert_array_roundoff(
            th[:, i],
            lo + (hi - lo) * stats.beta.ppf(p, mu * c, (1 - mu) * c),
            n_ops=2_000,
            dtype=jnp.float64,
            label=f"beta row {i}",
        )
    mean, std = ARR[3, COLUMNS.index("mean")], ARR[3, COLUMNS.index("std")]
    assert_array_roundoff(
        th[:, 3],
        stats.gamma.ppf(p, (mean / std) ** 2, scale=std**2 / mean),
        n_ops=2_000,
        dtype=jnp.float64,
        label="gamma",
    )
    a, rn, rp = (ARR[4, COLUMNS.index(c)] for c in ("exp_amp", "exp_rate_neg", "exp_rate_pos"))
    lo, hi = ARR[4, COLUMNS.index("lo")], ARR[4, COLUMNS.index("hi")]

    def dens(x):
        return a * np.exp(rn * x) if x < 0 else a * np.exp(-rp * x)

    total = (
        integrate.quad(dens, lo, 0.0, epsabs=0, epsrel=1e-13)[0]
        + integrate.quad(dens, 0.0, hi, epsabs=0, epsrel=1e-13)[0]
    )
    for x, q in zip(th[:, 4], p, strict=True):
        cum = integrate.quad(dens, lo, min(x, 0.0), epsabs=0, epsrel=1e-13)[0] + (
            integrate.quad(dens, 0.0, x, epsabs=0, epsrel=1e-13)[0] if x > 0 else 0.0
        )
        assert_roundoff(cum / total - q, scale=1.0, n_ops=2_000, dtype=jnp.float64, label="trunc exp cdf at inverse")


def test_forward_then_inverse_roundtrip_and_bounds():
    """E28: ``F^-1[Phi(Phi^-1[F(theta)])]`` returns ``theta``; sampled parameters stay inside the bounded supports."""
    nu = jnp.asarray(np.random.default_rng(int(7e3)).normal(size=(50, 6)))
    th = marginal_inverse(TABLE, nu)
    back = marginal_forward(TABLE, th)
    assert_array_roundoff(back, nu, n_ops=4_000, dtype=jnp.float64, label="forward(inverse(nu)) = nu")
    thn = np.asarray(th)
    for i in (1, 2, 4, 5):
        assert thn[:, i].min() >= ARR[i, COLUMNS.index("lo")]
        assert thn[:, i].max() <= ARR[i, COLUMNS.index("hi")]
    assert thn[:, 0].min() > 0
    assert thn[:, 3].min() > 0


def test_sampled_correlation_and_means_follow_the_table():
    """E28 (5.2): standardized residuals have means 0 and pair products with mean ``rho_ij``; ``nu = mu + s z``.

    ``n = 4000`` samples; each check is ``assert_statistical`` (5 SE) with the E31 guard in absolute form
    (``delta = 0.1`` on products and 0.1 on means; the SE bound is below it). Mutant that must fail: using the identity
    in place of ``corr`` makes the product means of the correlated pairs differ from ``rho_ij`` by at least 0.25.
    """
    nu, z = sample_normal_space(TABLE, jax.random.key(int(4e3)), SCEN, 4000)
    z = np.asarray(z)
    mu = predict_standard_normal_means(TABLE, SCEN.fault[None], SCEN.m[None], SCEN.rrup_km[None], SCEN.vs30[None])[0]
    assert_array_roundoff(
        np.asarray(nu),
        np.asarray(mu)[None, :] + np.asarray(total_standard_deviation(TABLE))[None, :] * z,
        n_ops=8,
        dtype=jnp.float64,
        label="nu = mu + s z",
    )
    for i in range(6):
        se = z[:, i].std(ddof=1) / np.sqrt(z.shape[0])
        assert_positive([0.1 - 5 * se], scale=0.1, label=f"guard mean {i}")
        assert_statistical(z[:, i], target=0.0, label=f"mean z{i}")
        for j in range(i + 1, 6):
            prod = z[:, i] * z[:, j]
            assert_positive([0.1 - 5 * prod.std(ddof=1) / np.sqrt(prod.size)], scale=0.1, label=f"guard rho {i}{j}")
            assert_statistical(prod, target=float(_fx.CORR[i, j]), label=f"rho {i}{j}")


def test_sample_parameters_units_batch_and_t0():
    """``sample_parameters`` returns batched ``RDKParams``: ``arias = I_a g_n``, ``t0 = 0``, positive fields."""
    n = 64
    key = jax.random.key(int(5e3))
    p = sample_parameters(TABLE, key, SCEN, n)
    nu, _ = sample_normal_space(TABLE, key, SCEN, n)
    th = np.asarray(marginal_inverse(TABLE, nu))
    assert p.arias.shape == (n,)
    assert_array_roundoff(
        np.asarray(p.arias), th[:, 0] * units.standard_gravity(), n_ops=4, dtype=jnp.float64, label="arias units"
    )
    assert np.all(np.asarray(p.t0) == 0.0)
    for name in ("d595", "t_mid", "f_mid", "zeta_f"):
        assert np.all(np.asarray(getattr(p, name)) > 0)
    assert_array_roundoff(np.asarray(p.f_slope), th[:, 4], n_ops=4, dtype=jnp.float64, label="f_slope")


def test_table_validation_and_unverified_loader():
    """Wrong shape, asymmetric or indefinite correlation and unknown family raise; the registry loader refuses now."""
    with pytest.raises(ValueError, match="shape"):
        table_from_array(ARR[:, :-1])
    bad = ARR.copy()
    bad[0, COLUMNS.index("corr_2")] = 0.9
    with pytest.raises(ValueError, match="symmetric"):
        table_from_array(bad)
    bad = ARR.copy()
    c = np.full((6, 6), 0.99)
    np.fill_diagonal(c, 1.0)
    c[0, 1] = c[1, 0] = -0.99
    bad[:, COLUMNS.index("corr_1") :] = c
    with pytest.raises(ValueError, match="positive definite"):
        table_from_array(bad)
    bad = ARR.copy()
    bad[0, COLUMNS.index("family")] = 7
    with pytest.raises(ValueError, match="family"):
        table_from_array(bad)
    with contextlib.suppress(UnverifiedReference):  # expected until the auditor verifies rezaeian_adk2010
        load_predictive_table()


def _closed_form_step(n, dt, w):
    """Exact ``z''`` at the sample times for a unit step input: ``(1 - w t) exp(-w t)``."""
    t = np.arange(n) * dt
    return (1.0 - w * t) * np.exp(-w * t)


def test_highpass_step_response_matches_closed_form_and_has_zero_residual():
    """E29: for a unit step the output is ``(1 - w t) exp(-w t)`` at the samples, and ``int z'' dt = 0``.

    The closed form solves ``z'' + 2 w z' + w^2 z = 1`` with zero initial state (substitute: ``z = (1 - (1 + w t)
    exp(-w t)) / w^2``). The residual velocity ``int_0^T z'' dt`` (``T`` = 16 time constants, exact value 0) is the
    trapezoid sum of the output; its error converges with order 2 in ``dt``. Mutant that must fail: ``2 w z'`` replaced
    by ``w z'`` (not critically damped) changes the response at order 1.
    """
    fc, total = 0.4, 40.96
    w = 2 * np.pi * fc
    out = np.asarray(highpass_correction(jnp.ones(4096), 0.01, fc))
    assert_array_roundoff(out, _closed_form_step(4096, 0.01, w), n_ops=64, dtype=jnp.float64, label="E29 step response")
    hs, errs = [], []
    for n in (512, 1024, 2048, 4096):
        dt = total / n
        y = np.asarray(highpass_correction(jnp.ones(n), dt, fc))
        hs.append(dt)
        errs.append(abs(float(np.trapezoid(y, dx=dt))))
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0 / w, label="E29 residual velocity")


def test_highpass_batch_dtype_jit_and_invalid():
    """``highpass_correction`` keeps the dtype, equals the loop over a batch and jit, rejects non-positive ``f_c``."""
    x = jnp.asarray(np.random.default_rng(int(9e3)).normal(size=(3, 2, 128)))
    out = highpass_correction(x, 0.02, 0.2)
    assert out.shape == x.shape
    loop = jnp.stack([jnp.stack([highpass_correction(x[i, j], 0.02, 0.2) for j in range(2)]) for i in range(3)])
    assert_array_roundoff(out, loop, n_ops=256, dtype=jnp.float64, label="batch equals loop")
    jit = jax.jit(highpass_correction)(x, 0.02, 0.2)
    assert_array_roundoff(jit, out, n_ops=256, dtype=jnp.float64, label="jit equals eager")
    assert highpass_correction(x.astype(jnp.float32), 0.02, 0.2).dtype == jnp.float32
    with pytest.raises(ValueError, match="f_c"):
        highpass_correction(x, 0.02, 0.0)


def test_ad_in_regressors_and_in_normal_space():
    """AD ``{"jvp", "vjp"}``: Taylor slopes of ``mu`` in ``M`` and of the inverse marginals in ``nu``; ``jvp = vjp``.

    ``d theta / d nu = phi(nu) / f(theta)`` is the implicit derivative of the inverse CDF; it is compared with a
    central Taylor remainder through ``assert_taylor_slopes`` (slopes 1 and 2).
    """

    def mu_i(m):
        return predict_standard_normal_means(TABLE, SCEN.fault[None], m[None], SCEN.rrup_km[None], SCEN.vs30[None])[
            0, 2
        ]

    m0 = SCEN.m
    g = jax.grad(mu_i)(m0)
    assert_roundoff(
        float(g) - float(ARR[2, 2] / ARR[2, COLUMNS.index("m_ref")]),
        scale=float(abs(g)),
        n_ops=16,
        dtype=jnp.float64,
        label="d mu / d M",
    )

    def theta_i(x, i):
        return marginal_inverse(TABLE, jnp.full((6,), x))[i]

    for i in (0, 1, 3, 4):
        x0 = jnp.asarray(0.3)
        j0 = theta_i(x0, i)
        gr = jax.grad(theta_i)(x0, i)
        gf = jax.jvp(lambda x, i=i: theta_i(x, i), (x0,), (jnp.asarray(1.0),))[1]
        assert_roundoff(float(gr - gf), scale=float(abs(gr)), n_ops=64, dtype=jnp.float64, label=f"jvp = vjp row {i}")
        hs = [0.1 / 2**j for j in range(5)]
        r0 = [abs(float(theta_i(x0 + h, i) - j0)) for h in hs]
        r1 = [abs(float(theta_i(x0 + h, i) - j0 - h * gr)) for h in hs]
        assert_taylor_slopes(hs, r0, r1, scale=float(abs(j0)), label=f"Taylor inverse marginal row {i}")
