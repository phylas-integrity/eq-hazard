# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Rezaeian and Der Kiureghian (2010) predictive equations for the model parameters, and the high-pass correction.

Governing equations (contract phase-08 E28 and E29)
    E28: for fault type ``F``, magnitude ``M``, rupture distance ``R`` [km] and ``V_s30`` [m/s] the six model
    parameters ``theta = (I_a, D_5-95, t_mid, omega_mid / 2 pi, omega' / 2 pi, zeta_f)`` map to normal space by their
    marginal CDFs, ``nu_i = Phi^-1[F_i(theta_i)]`` (4.1); ``nu_i = mu_i + eta_i + eps_i`` with the linear predictors
    (4.19) and (4.20), total standard deviation ``sqrt(tau_i^2 + sigma_i^2)`` and the correlation of Table 4.9
    between the total error terms; simulation draws ``nu`` jointly normal and applies ``F_i^-1[Phi(nu_i)]`` (5.2, 5.3).
    E29 (eq 2.28): the corrected acceleration ``z''`` solves ``z'' + 2 w_c z' + w_c^2 z = x^`` (critically damped
    second-order oscillator, ``w_c = 2 pi f_c``) and is returned as ``z''(t)``.
Source reading (mandatory step 0, lesson 6; Rezaeian, S. and Der Kiureghian, A., PEER Report 2010/02, the open report
of EESD 39(10), 2010, rendered PDF pages 87 to 89 (chapter 4 methodology, eqs 4.1, 4.2), 96 to 103 (4.5 and 4.6),
110 and 111 (Tables 4.3 to 4.9), 125 to 128 (chapter 5.2, 5.3), 49 and 50 (eq 2.28))
    (4.1) "nu_i = Phi^-1[F_i(theta_i)], i = 1, ..., n, where Phi^-1[.] denotes the inverse of the standard normal
    cumulative distribution function". (4.2) "nu_i = mu_i(Earthquake, Site, beta_i) + epsilon_i".
    Table 4.4 (p. 94): I_a (s.g.) Lognormal bounds (0, inf); D_5-95 (s) Beta [5, 45]; t_mid (s) Beta [0.5, 40];
    omega_mid / 2 pi (Hz) Gamma (0, inf); omega' / 2 pi (Hz/s) Two-sided Truncated Exponential [-2, 0.5];
    zeta_f (ratio) Beta [0.02, 1]. Footnote 8: "Means and standard deviations of these distributions are according
    to columns 4 and 5 of Table 4.3" (sample mean and sample standard deviation).
    (4.13) "f(omega'/2pi) = 4.85 exp(6.77 omega'/2pi) for -2 < omega'/2pi < 0; 4.85 exp(-17.10 omega'/2pi) for
    0 < omega'/2pi < 0.5; 0 otherwise" (the printed constants integrate to 0.99997: the density is renormalized).
    (4.19) "nu_1 = beta_10 + beta_11 (F) + beta_12 (M / 7.0) + beta_13 (ln R / 25 km) + beta_14 (ln V / 750 m/s) +
    eta_1 + epsilon_1" and (4.20) "nu_i = beta_i0 + beta_i1 (F) + beta_i2 (M / 7.0) + beta_i3 (R / 25 km) + beta_i4
    (V / 750 m/s) + eta_i + epsilon_i, i = 2, ... 6"; Table 4.5 lists beta_i0 .. beta_i4, tau_i and sigma_i;
    "For strike-slip type of faulting, F = 0 ... for reverse type of faulting, F = 1". Table 4.9 is the "sample
    correlation coefficients between the transformed model parameters (estimated as the correlation coefficients
    between the total error terms)". Section 5.3: "nu_i follows a normal distribution with mean mu_i ... and a
    standard deviation equal to the standard deviation of the total error (i.e. sqrt(tau_i^2 + sigma_i^2))"; the
    simulated realizations of nu are transformed "by using the inverse of (4.1) and the assigned marginal
    distributions in Table 4.4". Eq (5.2) ``x = M_X + L^T y`` (Cholesky). Eq (2.28) as above.
    Agreement with E28 and E29: identical; the contract's "between-event and within-event split" is not needed to
    simulate (only the total standard deviation and the Table 4.9 correlation enter). Numbers are never typed here:
    the table schema below is filled from the registry leaf ``rezaeian_adk2010`` once verified; unit tests use a
    labelled machinery fixture.
Table schema (``COLUMNS``; one row per parameter in the order ``I_a, D, t_mid, f_mid, f', zeta_f``)
    ``beta0 .. beta4`` (Table 4.5), ``tau``, ``sigma`` (Table 4.5), ``family`` (0 lognormal, 1 beta, 2 gamma,
    3 two-sided truncated exponential), ``lo``, ``hi`` (Table 4.4 bounds; ``hi`` is ignored for the unbounded
    families), ``mean``, ``std`` (Table 4.3 columns 4 and 5; unused by family 3), ``exp_rate_neg``, ``exp_rate_pos``,
    ``exp_amp`` (eq 4.13: 6.77, 17.10, 4.85; zero for the other families), ``m_ref``, ``r_ref_km``, ``v_ref``
    (the normalizers 7.0, 25 km and 750 m/s of (4.19), (4.20)), ``log_form`` (1 where (4.19) applies, else 0), and
    ``corr_1 .. corr_6`` (row i of Table 4.9, full symmetric matrix). ``I_a`` is in s.g. (seconds times g), so the
    Arias intensity in m/s is ``I_a g_n``.
Design accuracy
    Closed-form evaluations plus beta and gamma quantile inversion by 100 bisection steps and one Newton polish
    (round-off level for moderate probabilities; ``nu`` beyond about +/- 8 is clipped to the representable range).
AD modes and non-smooth points
    ``{"jvp", "vjp"}`` in the regressors ``M, R, V`` and in ``nu`` (the inverse CDF carries the implicit derivative
    ``dtheta / dnu = phi(nu) / f(theta)``); not differentiable in the table (``betainc`` has no derivative in its
    shape arguments). Non-smooth: the truncated exponential at ``omega' = 0`` (density kink) and the bounds of every
    bounded marginal (the inverse CDF is clipped at the bound for ``|nu|`` beyond the representable range);
    ``highpass_correction`` is smooth.
Invariants
    ``corr`` symmetric with unit diagonal; marginal forward and inverse transforms are mutually inverse.
Provenance behaviour
    Not applicable (parameters and arrays only).
Validity range
    The quoted dataset: shallow crustal stiff soil sites (report chapter 4); applicability limits are the paper's, not
    enforced here. ``fault`` in {0, 1}; ``rrup_km, vs30 > 0``; ``f_c > 0`` for the high-pass filter.
Known limitations
    The report's eq (5.6) limit on the filter frequency is not implemented (see ``model.py``). The correlation matrix
    must be positive definite (checked at construction when concrete).
"""

import math
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.scipy.special import betainc, betaln, gammainc, gammaln, ndtr, ndtri, xlogy
from jaxtyping import Array, Float, Int

from eqhazard.core import units
from eqhazard.core.interfaces import PRNGKey, ScalarF
from eqhazard.stochastic.rdk.model import RDKParams

__all__ = [
    "COLUMNS",
    "RDKPredictiveTable",
    "RDKScenario",
    "highpass_correction",
    "load_predictive_table",
    "marginal_forward",
    "marginal_inverse",
    "predict_standard_normal_means",
    "sample_normal_space",
    "sample_parameters",
    "table_from_array",
    "total_standard_deviation",
]

N_PARAM = 6
FAMILY_LOGNORMAL, FAMILY_BETA, FAMILY_GAMMA, FAMILY_TRUNC_EXP = 0, 1, 2, 3
COLUMNS: tuple[str, ...] = (
    "beta0",
    "beta1",
    "beta2",
    "beta3",
    "beta4",
    "tau",
    "sigma",
    "family",
    "lo",
    "hi",
    "mean",
    "std",
    "exp_rate_neg",
    "exp_rate_pos",
    "exp_amp",
    "m_ref",
    "r_ref_km",
    "v_ref",
    "log_form",
    "corr_1",
    "corr_2",
    "corr_3",
    "corr_4",
    "corr_5",
    "corr_6",
)
_BISECT = 100
_P_CLIP = 4.0 * float(np.finfo(np.float64).eps)


class RDKPredictiveTable(eqx.Module):
    """Final. Regression, marginal and correlation tables of the RDK 2010 predictive equations (see ``COLUMNS``).

    Parameters
    ----------
    beta : Array of shape ``(6, 5)``
        ``beta_i0 .. beta_i4`` of (4.19), (4.20).
    tau, sigma : Array of shape ``(6,)``
        Inter-event and intra-event standard deviations.
    corr : Array of shape ``(6, 6)``
        Correlation of the total error terms (Table 4.9).
    lo, hi, mean, std : Array of shape ``(6,)``
        Bounds and moments of the marginal distributions (Tables 4.3, 4.4).
    exp_rate_neg, exp_rate_pos, exp_amp : Array of shape ``(6,)``
        Constants of the truncated exponential (4.13); unused for other families.
    norms : Array of shape ``(6, 3)``
        ``(M_ref, R_ref [km], V_ref [m/s])`` normalizers of (4.19), (4.20).
    family : tuple of int
        Static marginal family codes (0 lognormal, 1 beta, 2 gamma, 3 two-sided truncated exponential).
    log_form : tuple of bool
        Static: ``True`` where the regressors ``R`` and ``V`` enter through their logarithm.
    """

    beta: Float[Array, "param 5"]
    tau: Float[Array, " param"]
    sigma: Float[Array, " param"]
    corr: Float[Array, "param param"]
    lo: Float[Array, " param"]
    hi: Float[Array, " param"]
    mean: Float[Array, " param"]
    std: Float[Array, " param"]
    exp_rate_neg: Float[Array, " param"]
    exp_rate_pos: Float[Array, " param"]
    exp_amp: Float[Array, " param"]
    norms: Float[Array, "param 3"]
    family: tuple[int, ...] = eqx.field(static=True)
    log_form: tuple[bool, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate shapes, families and (when concrete) the correlation matrix."""
        if self.beta.shape != (N_PARAM, 5) or len(self.family) != N_PARAM or len(self.log_form) != N_PARAM:
            raise ValueError("the table needs six parameter rows with five regression coefficients each")
        if any(f not in (0, 1, 2, 3) for f in self.family):
            raise ValueError(f"unknown marginal family code in {self.family}")
        if isinstance(self.corr, Tracer):
            return
        c = np.asarray(self.corr, float)
        if c.shape != (N_PARAM, N_PARAM) or not np.allclose(c, c.T, atol=1e-12) or not np.allclose(np.diag(c), 1.0):
            raise ValueError("corr must be a symmetric 6 x 6 matrix with unit diagonal")
        if np.linalg.eigvalsh(c).min() <= 0.0:
            raise ValueError("corr must be positive definite")


class RDKScenario(eqx.Module):
    """Final. One scenario: fault type (0 strike-slip, 1 reverse), magnitude, ``R_rup`` [km] and ``V_s30`` [m/s]."""

    fault: Int[Array, ""]
    m: Float[Array, ""]
    rrup_km: Float[Array, ""]
    vs30: Float[Array, ""]


def table_from_array(data: Any) -> RDKPredictiveTable:
    """Build a table from a ``(6, len(COLUMNS))`` numeric array in the order of ``COLUMNS``.

    Parameters
    ----------
    data : array-like of shape ``(6, 25)``
        Rows are the parameters ``I_a, D, t_mid, f_mid, f', zeta_f``.

    Returns
    -------
    RDKPredictiveTable
        The table (family and ``log_form`` columns become static tuples).

    Raises
    ------
    ValueError
        For a wrong shape or a row that fails the table checks.
    """
    a = np.atleast_2d(np.asarray(data, float))
    if a.shape != (N_PARAM, len(COLUMNS)):
        raise ValueError(f"predictive table must have shape {(N_PARAM, len(COLUMNS))}, got {a.shape}")
    col = {name: a[:, i] for i, name in enumerate(COLUMNS)}
    j = jnp.asarray
    return RDKPredictiveTable(
        beta=j(a[:, :5]),
        tau=j(col["tau"]),
        sigma=j(col["sigma"]),
        corr=j(a[:, COLUMNS.index("corr_1") :]),
        lo=j(col["lo"]),
        hi=j(col["hi"]),
        mean=j(col["mean"]),
        std=j(col["std"]),
        exp_rate_neg=j(col["exp_rate_neg"]),
        exp_rate_pos=j(col["exp_rate_pos"]),
        exp_amp=j(col["exp_amp"]),
        norms=j(a[:, COLUMNS.index("m_ref") : COLUMNS.index("v_ref") + 1]),
        family=tuple(int(v) for v in col["family"]),
        log_form=tuple(bool(v) for v in col["log_form"]),
    )


def load_predictive_table(key: str = "rezaeian_adk2010") -> RDKPredictiveTable:
    """Load the verified registry leaf as an ``RDKPredictiveTable`` (schema: ``COLUMNS``, one row per parameter).

    Raises
    ------
    eqhazard.testing.provenance.UnverifiedReference
        While the leaf is not VERIFIED.
    ValueError
        If the stored table does not have the schema shape.
    """
    from eqhazard.testing.provenance import reference  # lazy: library modules never import testing at load

    return table_from_array(reference(key).value)


def predict_standard_normal_means(
    table: RDKPredictiveTable,
    fault: Int[Array, " scenario"],
    m: Float[Array, " scenario"],
    rrup_km: Float[Array, " scenario"],
    vs30: Float[Array, " scenario"],
) -> Float[Array, "scenario param"]:
    """Return the normal-space means ``mu_i`` of (4.19) and (4.20) for each scenario (E28).

    Parameters
    ----------
    table : RDKPredictiveTable
        Regression table.
    fault : Array of shape ``(scenario,)``
        Fault type ``F`` (0 strike-slip, 1 reverse).
    m, rrup_km, vs30 : Array of shape ``(scenario,)``
        Moment magnitude, rupture distance [km], ``V_s30`` [m/s] (positive distances and velocities).

    Returns
    -------
    Array of shape ``(scenario, 6)``
        ``beta_i0 + beta_i1 F + beta_i2 M / M_ref + beta_i3 g(R / R_ref) + beta_i4 g(V / V_ref)`` with ``g`` the
        logarithm for rows with ``log_form`` and the identity otherwise.
    """
    f = jnp.asarray(fault, table.beta.dtype)[:, None]
    mm = jnp.asarray(m)[:, None] / table.norms[:, 0][None, :]
    r = jnp.asarray(rrup_km)[:, None] / table.norms[:, 1][None, :]
    v = jnp.asarray(vs30)[:, None] / table.norms[:, 2][None, :]
    logf = jnp.asarray(table.log_form)[None, :]
    r = jnp.where(logf, jnp.log(r), r)
    v = jnp.where(logf, jnp.log(v), v)
    b = table.beta
    return b[:, 0] + b[:, 1] * f + b[:, 2] * mm + b[:, 3] * r + b[:, 4] * v


def total_standard_deviation(table: RDKPredictiveTable) -> Float[Array, " param"]:
    """Return ``sqrt(tau_i^2 + sigma_i^2)``, the standard deviation of the total error of each ``nu_i``."""
    return jnp.sqrt(table.tau**2 + table.sigma**2)


# ---------------------------------------------------------------------------------------------------------
# Marginal distributions (Table 4.4) and their transforms (4.1)
# ---------------------------------------------------------------------------------------------------------
def _lognormal(mean: Array, std: Array) -> tuple[Array, Array]:
    s2 = jnp.log1p((std / mean) ** 2)
    return jnp.log(mean) - 0.5 * s2, jnp.sqrt(s2)


def _beta_shapes(lo: Array, hi: Array, mean: Array, std: Array) -> tuple[Array, Array]:
    mu = (mean - lo) / (hi - lo)
    var = (std / (hi - lo)) ** 2
    c = mu * (1.0 - mu) / var - 1.0
    return mu * c, (1.0 - mu) * c


def _gamma_shape_scale(mean: Array, std: Array) -> tuple[Array, Array]:
    return (mean / std) ** 2, std**2 / mean


def _te(table: RDKPredictiveTable, i: int) -> tuple[Array, Array, Array, Array, Array]:
    """Return ``(A, rate_neg, rate_pos, M_neg, M)``: the raw masses of the printed (4.13) densities and their total."""
    a, ln_, lp = table.exp_amp[i], table.exp_rate_neg[i], table.exp_rate_pos[i]
    m_neg = a / ln_ * (1.0 - jnp.exp(ln_ * table.lo[i]))
    m_pos = a / lp * (1.0 - jnp.exp(-lp * table.hi[i]))
    return a, ln_, lp, m_neg, m_neg + m_pos


def _cdf(table: RDKPredictiveTable, i: int, x: Array) -> Array:
    fam = table.family[i]
    lo, hi, mean, std = table.lo[i], table.hi[i], table.mean[i], table.std[i]
    if fam == FAMILY_LOGNORMAL:
        mu, s = _lognormal(mean, std)
        return ndtr((jnp.log(x) - mu) / s)
    if fam == FAMILY_BETA:
        a, b = _beta_shapes(lo, hi, mean, std)
        return betainc(a, b, (x - lo) / (hi - lo))
    if fam == FAMILY_GAMMA:
        k, th = _gamma_shape_scale(mean, std)
        return gammainc(k, x / th)
    a, ln_, lp, m_neg, tot = _te(table, i)
    neg = a / ln_ * (jnp.exp(ln_ * jnp.minimum(x, 0.0)) - jnp.exp(ln_ * lo)) / tot
    pos = (m_neg + a / lp * (1.0 - jnp.exp(-lp * jnp.maximum(x, 0.0)))) / tot
    return jnp.where(x < 0.0, neg, pos)


def _pdf(table: RDKPredictiveTable, i: int, x: Array) -> Array:
    fam = table.family[i]
    lo, hi, mean, std = table.lo[i], table.hi[i], table.mean[i], table.std[i]
    if fam == FAMILY_LOGNORMAL:
        mu, s = _lognormal(mean, std)
        z = (jnp.log(x) - mu) / s
        return jnp.exp(-0.5 * z * z) / (x * s * math.sqrt(2.0 * math.pi))
    if fam == FAMILY_BETA:
        a, b = _beta_shapes(lo, hi, mean, std)
        y = (x - lo) / (hi - lo)
        return jnp.exp(xlogy(a - 1.0, y) + xlogy(b - 1.0, 1.0 - y) - betaln(a, b)) / (hi - lo)
    if fam == FAMILY_GAMMA:
        k, th = _gamma_shape_scale(mean, std)
        return jnp.exp(xlogy(k - 1.0, x / th) - x / th - gammaln(k)) / th
    a, ln_, lp, _, tot = _te(table, i)
    return jnp.where(x < 0.0, a * jnp.exp(ln_ * x), a * jnp.exp(-lp * x)) / tot


def _support(table: RDKPredictiveTable, i: int) -> tuple[Array, Array]:
    """Return a finite bracket of the support for bisection."""
    fam = table.family[i]
    if fam in (FAMILY_BETA, FAMILY_TRUNC_EXP):
        return table.lo[i], table.hi[i]
    if fam == FAMILY_GAMMA:
        k, th = _gamma_shape_scale(table.mean[i], table.std[i])
        return jnp.zeros_like(k), th * (k + 60.0 * jnp.sqrt(k) + 60.0)
    mu, s = _lognormal(table.mean[i], table.std[i])
    return jnp.exp(mu - 12.0 * s), jnp.exp(mu + 12.0 * s)


def _invert(cdf: Callable[[Array], Array], pdf: Callable[[Array], Array], p: Array, lo: Array, hi: Array) -> Array:
    """Return ``x`` with ``cdf(x) = p`` by bisection and a Newton polish; ``dx / dp = 1 / pdf`` (implicit)."""
    a0 = jnp.broadcast_to(lo, p.shape)
    b0 = jnp.broadcast_to(hi, p.shape)

    def body(carry: tuple[Array, Array], _: None) -> tuple[tuple[Array, Array], None]:
        a, b = carry
        m = 0.5 * (a + b)
        up = cdf(m) < p
        return (jnp.where(up, m, a), jnp.where(up, b, m)), None

    (a, b), _ = jax.lax.scan(body, (a0, b0), None, length=_BISECT)
    x0 = jax.lax.stop_gradient(0.5 * (a + b))
    d = pdf(x0)
    ok = d > 0.0
    step = (cdf(x0) - p) / jnp.where(ok, d, 1.0)
    return x0 - jnp.where(ok, step, 0.0)


def _clip_p(p: Array) -> Array:
    return jnp.clip(p, _P_CLIP, 1.0 - _P_CLIP)


def marginal_inverse(table: RDKPredictiveTable, nu: Float[Array, "*batch param"]) -> Float[Array, "*batch param"]:
    """Return ``theta_i = F_i^-1[Phi(nu_i)]`` (inverse of 4.1) for each parameter column.

    Parameters
    ----------
    table : RDKPredictiveTable
        Marginal definitions.
    nu : Array of shape ``(*batch, 6)``
        Normal-space values.

    Returns
    -------
    Array of shape ``(*batch, 6)``
        Physical parameters (``I_a`` in s.g.).
    """
    cols = []
    for i in range(N_PARAM):
        p = _clip_p(ndtr(nu[..., i]))
        fam = table.family[i]
        if fam == FAMILY_TRUNC_EXP:
            a, ln_, lp, m_neg, tot = _te(table, i)
            raw = p * tot
            neg = jnp.log(raw * ln_ / a + jnp.exp(ln_ * table.lo[i])) / ln_
            pos = -jnp.log(1.0 - (raw - m_neg) * lp / a) / lp
            cols.append(jnp.where(raw <= m_neg, neg, pos))
        elif fam == FAMILY_LOGNORMAL:
            mu, s = _lognormal(table.mean[i], table.std[i])
            cols.append(jnp.exp(mu + s * nu[..., i]))
        else:
            lo, hi = _support(table, i)
            cols.append(_invert(lambda x, i=i: _cdf(table, i, x), lambda x, i=i: _pdf(table, i, x), p, lo, hi))
    return jnp.stack(cols, axis=-1)


def marginal_forward(table: RDKPredictiveTable, theta: Float[Array, "*batch param"]) -> Float[Array, "*batch param"]:
    """Return ``nu_i = Phi^-1[F_i(theta_i)]`` (4.1) for each parameter column.

    Parameters
    ----------
    table : RDKPredictiveTable
        Marginal definitions.
    theta : Array of shape ``(*batch, 6)``
        Physical parameters inside the support (``I_a`` in s.g.).

    Returns
    -------
    Array of shape ``(*batch, 6)``
        Normal-space values.
    """
    cols = [ndtri(_clip_p(_cdf(table, i, theta[..., i]))) for i in range(N_PARAM)]
    return jnp.stack(cols, axis=-1)


def sample_normal_space(
    table: RDKPredictiveTable, key: PRNGKey, scenario: RDKScenario, n: int
) -> tuple[Float[Array, "n param"], Float[Array, "n param"]]:
    """Draw ``n`` normal-space vectors ``nu`` and their standardized residuals ``z`` for one scenario (E28, 5.2).

    ``z ~ N(0, corr)`` has unit variances and correlation ``corr`` (Table 4.9); ``nu = mu + sqrt(tau^2 + sigma^2) z``.

    Parameters
    ----------
    table : RDKPredictiveTable
        Regression and correlation tables.
    key : PRNGKey
        Typed key.
    scenario : RDKScenario
        Scenario regressors.
    n : int
        Number of samples (static).

    Returns
    -------
    tuple of Array
        ``(nu, z)`` each of shape ``(n, 6)``.
    """
    mu = predict_standard_normal_means(
        table, scenario.fault[None], scenario.m[None], scenario.rrup_km[None], scenario.vs30[None]
    )[0]
    chol = jnp.linalg.cholesky(table.corr)
    y = jax.random.normal(key, (n, N_PARAM), dtype=table.beta.dtype)
    z = y @ chol.T
    return mu[None, :] + total_standard_deviation(table)[None, :] * z, z


def sample_parameters(table: RDKPredictiveTable, key: PRNGKey, scenario: RDKScenario, n: int) -> RDKParams:
    """Draw ``n`` physical parameter sets for one scenario (E28): the batched input of ``rdk.model``.

    Parameters
    ----------
    table : RDKPredictiveTable
        Regression, correlation and marginal tables.
    key : PRNGKey
        Typed key.
    scenario : RDKScenario
        Scenario regressors.
    n : int
        Number of samples (static).

    Returns
    -------
    RDKParams
        Every field has shape ``(n,)``; ``arias`` is in m/s (``I_a [s.g.] x g_n``), ``t0`` is 0 (4.9: "T0 is assumed to
        be 0" for simulation) and ``f_mid``, ``f_slope`` are in Hz and Hz/s.
    """
    nu, _ = sample_normal_space(table, key, scenario, n)
    th = marginal_inverse(table, nu)
    return RDKParams(
        arias=th[:, 0] * units.standard_gravity(),
        d595=th[:, 1],
        t_mid=th[:, 2],
        t0=jnp.zeros_like(th[:, 0]),
        f_mid=th[:, 3],
        f_slope=th[:, 4],
        zeta_f=th[:, 5],
    )


# ---------------------------------------------------------------------------------------------------------
# E29 high-pass correction (eq 2.28)
# ---------------------------------------------------------------------------------------------------------
def highpass_correction(acc: Float[Array, "*batch time"], dt: ScalarF, f_c: ScalarF) -> Float[Array, "*batch time"]:
    """Return ``z''`` solving ``z'' + 2 w_c z' + w_c^2 z = x`` for the acceleration ``x`` (E29, eq 2.28).

    The input is taken piecewise constant on each sample interval and the critically damped oscillator is advanced by
    its exact discrete transition (closed form of ``exp(A dt)`` for a double pole at ``-w_c``), so the only error is
    the piecewise-constant input model of eq (2.12). The output at sample ``n`` is ``x_n - 2 w_c z'_n - w_c^2 z_n``
    with the state before the interval ``n``.

    Parameters
    ----------
    acc : Array of shape ``(*batch, time)``
        Acceleration ``x^`` [m/s^2].
    dt : float or scalar Array
        Sample interval [s].
    f_c : float or scalar Array
        High-pass corner frequency ``w_c / (2 pi)`` [Hz], positive.

    Returns
    -------
    Array of shape ``(*batch, time)``
        Corrected acceleration ``z''`` [m/s^2] with zero residual velocity and displacement.

    Raises
    ------
    ValueError
        For a concrete non-positive ``dt`` or ``f_c``.
    """
    if not isinstance(f_c, Tracer) and not isinstance(dt, Tracer) and not (float(f_c) > 0.0 and float(dt) > 0.0):
        raise ValueError("highpass_correction needs dt > 0 and f_c > 0")
    x = jnp.asarray(acc)
    w = 2.0 * jnp.pi * jnp.asarray(f_c, x.dtype)
    h = jnp.asarray(dt, x.dtype)
    e = jnp.exp(-w * h)
    ad = e * jnp.stack([jnp.stack([1.0 + w * h, h]), jnp.stack([-w * w * h, 1.0 - w * h])])
    bd = jnp.stack([(1.0 - (1.0 + w * h) * e) / (w * w), h * e])

    def run(series: Array) -> Array:
        def step(s: Array, xn: Array) -> tuple[Array, Array]:
            return ad @ s + bd * xn, xn - 2.0 * w * s[1] - w * w * s[0]

        return jax.lax.scan(step, jnp.zeros((2,), x.dtype), series)[1]

    flat = x.reshape(-1, x.shape[-1])
    return jax.vmap(run)(flat).reshape(x.shape)
