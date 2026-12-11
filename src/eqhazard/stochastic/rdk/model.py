# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Rezaeian and Der Kiureghian (2008, 2010) modulated, filtered white-noise ground-motion simulator.

Governing equations (contract phase-08 E23 to E27; E28 and E29 live in ``rdk/predictive.py``)
    E23 gamma modulating function: ``q(t) = alpha1 (t - T0)^(alpha2 - 1) exp(-alpha3 (t - T0))`` for ``t > T0``, else 0;
    ``q^2`` is a shifted gamma density in ``s = t - T0`` with shape ``k = 2 alpha2 - 1`` and rate ``2 alpha3``
    (scale ``theta = 1 / (2 alpha3)``).
    E24 physical parameters to alphas: with ``P`` the regularized lower incomplete gamma function and ``x_p`` the
    ``p`` quantile variate of the unit-scale gamma law of shape ``k``: ``D = theta (x_hi - x_lo)``,
    ``t_mid - T0 = theta x_mid``, ``alpha2 = (k + 1) / 2``, ``alpha3 = 1 / (2 theta)``,
    ``alpha1 = sqrt(I_a (2 g / pi) (2 alpha3)^k / Gamma(k))``.
    E25 filter: ``omega_f(tau) = 2 pi f_mid + 2 pi f' (tau - t_mid)``; impulse response for ``s >= 0``
    ``h(s; tau) = omega_f / sqrt(1 - zeta^2) exp(-zeta omega_f s) sin(omega_f sqrt(1 - zeta^2) s)``.
    E26 discrete process: ``x_n = q(t_n) (sum_{i<=n} h(t_n - t_i; t_i) u_i) / sigma_n``,
    ``sigma_n^2 = sum_{i<=n} h(t_n - t_i; t_i)^2``, ``u_i`` iid N(0, 1); ``x_n = 0`` where ``sigma_n = 0``.
    E27 exact discrete expectations (used by the verification tier): ``E[x_n^2] = q_n^2``; Sheppard's orthant formula
    ``P(sign x_n != sign x_{n+1}) = arccos(rho) / pi``.
Source reading (mandatory step 0, lesson 6; Rezaeian, S. and Der Kiureghian, A., 2010, PEER Report 2010/02, the
open report of the model of Earthquake Eng. Struct. Dyn. 39(10), read from the rendered PDF pages (PDF p. 41 to 50,
87 to 89, 125 to 128); the 2008 paper (EESD 37(13)) states the same model and its equation numbers (2.x) are the
report's Chapter 2)
    Discrete process, eq (2.10) to (2.13), report p. 24 and 25: "x^(t) = q(t, alpha) { 1 / sigma^_f(t) sum_{i=1}^{k}
    h[t - t_i, lambda(t_i)] W_i }; t_k <= t < t_{k+1}" with "W_i ... statistically independent and identically
    distributed Gaussian random variables", "u_i = W_i / sqrt(2 pi S dt)", (2.11)
    "sigma^_f^2(t) = 2 pi S dt sum_{i=1}^{k} h^2[t - t_i, lambda(t_i)]", and (2.13)
    "s_i[t, lambda(t_i)] = h[t - t_i, lambda(t_i)] / sqrt(sum_{j=1}^{k} h^2[t - t_j, lambda(t_j)])", so that
    x^(t) = q(t, alpha) sum_i s_i u_i. Agreement with E26: identical (the sum over ``j`` runs to ``k``, the index of
    the current sample, and each ``h`` uses the filter parameters of its own pulse time ``t_i``).
    Modulating function, eq (2.23), p. 29: "q(t, alpha) = 0 if t <= T0; = alpha1 (t - T0)^(alpha2 - 1)
    exp[-alpha3 (t - T0)] if T0 <= t. The model has four parameters alpha = (alpha1, alpha2, alpha3, T0), where
    0 < alpha1, alpha3, and 1 < alpha2." Agreement with E23 (the paper's condition ``1 < alpha2`` is the contract's
    validity ``k > 1``).
    Filter, eq (2.24), p. 30: "h[t - tau, lambda(tau)] = omega_f(tau) / sqrt(1 - zeta_f^2(tau)) exp[-zeta_f(tau)
    omega_f(tau)(t - tau)] x sin[omega_f(tau) sqrt(1 - zeta_f^2(tau)) (t - tau)]; tau <= t, = 0 otherwise ...
    the pseudo-acceleration response of a single-degree-of-freedom linear oscillator subjected to a unit impulse".
    Agreement with E25: identical.
    Physical parameters, p. 71 to 73: eq (4.3) "I_a = E[pi / (2 g) integral_0^{t_n} x^2(t) dt] = pi / (2 g) integral
    q^2(t, alpha) dt"; "D_5-95 as the time interval between the instants at which the 5% and 95% of the expected
    Arias intensity are reached"; "t_mid as the time at which 45% level of the expected Arias intensity is
    reached"; eq (4.5) "q^2 is proportional to a shifted gamma PDF having parameter values a = 2 alpha3 and
    b = 2 alpha2 - 1"; (4.6) "D_5-95 = t_95 - t_5"; (4.7) "t_mid = t_45"; (4.8) "I_a = (pi / 2g) alpha1^2
    Gamma(2 alpha2 - 1) / (2 alpha3)^(2 alpha2 - 1)"; (4.9) "alpha1 = sqrt(2 g / pi I_a (2 alpha3)^(2 alpha2 - 1) /
    Gamma(2 alpha2 - 1))" ("For simulation purposes, T0 is assumed to be 0"); eq (4.10) "omega_f(t) = omega_mid +
    omega'(t - t_mid)", "omega_mid represents the filter frequency at t_mid, and omega' the rate of change"
    (Table 4.4 lists omega_mid / 2 pi in Hz and omega' / 2 pi in Hz/s, so ``f_mid`` and ``f_slope`` here are those).
    Agreement with E24: identical, with the fractions 5 %, 45 % and 95 %. The fractions are NOT typed here: the
    caller supplies them (``arias_fractions_from_reference`` reads the registry leaves
    ``rezaeian_adk2008.fraction_*`` once the auditor verifies them; D5).
    Not implemented: eq (5.6), the lower limit of 0.3 Hz and the constant extension of ``omega_f`` outside the 1 % to
    99 % Arias bracket, which the report applies when simulating from sampled parameters. Here ``omega_f`` is the
    linear form of E25 and a non-positive ``omega_f`` on the grid raises.
Design accuracy
    ``alphas_from_physical`` solves a 5 x 5 system to Newton convergence (residual below 16 eps of the dtype); the
    process is a finite linear map of Gaussian noise, so ``E[x_n^2] = q_n^2`` holds exactly (no discretization error
    beyond the model's own definition).
AD modes and non-smooth points
    ``{"jvp", "vjp", "vjp_implicit"}`` in every field of ``RDKParams``: the E24 solve is differentiated through
    ``optimistix.ImplicitAdjoint`` from a ``stop_gradient`` start (Wilson-Hilferty bracketing by scan bisection), so
    the derivative is the implicit one. Non-smooth: the onset ``t = T0`` of ``q`` (``alpha2 <= 1`` is excluded by the
    validity check ``k > 1``) and samples with ``sigma_n = 0`` (``x_n = 0`` there).
Invariants
    ``seed_reproducibility`` (bitwise regeneration through the same chunk program, contract R5).
Provenance behaviour
    ``simulate`` and ``regenerate`` return Motions tagged ``Provenance.SYNTHETIC_STOCHASTIC`` with a ``config_hash``.
Validity range
    ``arias, d595 > 0``, ``0 < zeta_f < 1``, ``t_mid > t0``, ``k > 1`` and ``omega_f > 0`` on the grid; fractions
    strictly increasing in (0, 1). Concrete violations raise ``ValueError``, traced ones ``eqx.error_if``.
Known limitations
    One component per record; the high-pass correction of eq (2.28) is a separate function
    (``predictive.highpass_correction``) and is not applied by the simulator. The pulse matrix is dense
    (``capacity x capacity``); ``max_lag`` truncates it with a checked energy bound.
"""

import dataclasses
import math
from typing import Any, ClassVar, final

import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
from jax.core import Tracer
from jax.scipy.special import gammainc, gammaln, ndtri
from jaxtyping import Array, Float, Key

from eqhazard.core import units
from eqhazard.core.interfaces import (
    AbstractStochasticModel,
    ModelEntry,
    ModelMetadata,
    Motion,
    PRNGKey,
    ValidityRange,
)
from eqhazard.motion.provenance import Provenance
from eqhazard.stochastic._config import ALGORITHM_VERSION, ConfigStore, config_hash, params_to_config, record_key

__all__ = [
    "ENTRIES",
    "REFERENCE_KEYS",
    "ModulatingAlphas",
    "RDKParams",
    "RDKSimulator",
    "alphas_from_physical",
    "arias_fractions_from_reference",
    "modulating",
    "pulse_matrix",
    "synthesize",
]

MODEL_KEY = "stochastic.rdk"
_NEWTON_STEPS = 64
_BISECT_STEPS = 64
_K_MAX = 1.0e6  # structural: upper end of the shape bracket of the start (not a published value)
_NON_SMOOTH = (
    "onset t = T0 of the modulating function (alpha2 <= 1 excluded by k > 1)",
    "samples with sigma_n = 0 (x_n = 0 there)",
)


def _concrete(*values: Any) -> bool:
    return not any(isinstance(v, Tracer) for v in values)


class RDKParams(eqx.Module):
    """Final. Physical parameters of the model (RDK 2010 eqs 4.3 to 4.10).

    Scalars for ``synthesize``; ``predictive.sample_parameters`` returns fields of shape ``(n,)``, consumed by
    ``jax.vmap`` over the parameter sets.

    Parameters
    ----------
    arias : scalar Array
        Expected Arias intensity ``I_a`` [m/s].
    d595 : scalar Array
        Effective duration between the ``fraction_lo`` and ``fraction_hi`` Arias levels [s].
    t_mid : scalar Array
        Time of the ``fraction_mid`` Arias level [s].
    t0 : scalar Array
        Start time ``T0`` of the modulating function [s].
    f_mid : scalar Array
        Filter frequency at ``t_mid`` [Hz] (``omega_mid / 2 pi``).
    f_slope : scalar Array
        Rate of change of the filter frequency [Hz/s] (``omega' / 2 pi``).
    zeta_f : scalar Array
        Filter damping ratio (-).
    """

    arias: Float[Array, "*batch"]
    d595: Float[Array, "*batch"]
    t_mid: Float[Array, "*batch"]
    t0: Float[Array, "*batch"]
    f_mid: Float[Array, "*batch"]
    f_slope: Float[Array, "*batch"]
    zeta_f: Float[Array, "*batch"]


class ModulatingAlphas(eqx.Module):
    """Final. ``(alpha1, alpha2, alpha3)`` of E23 with the gamma shape ``k`` and scale ``theta`` of E24 (scalars)."""

    alpha1: Float[Array, ""]
    alpha2: Float[Array, ""]
    alpha3: Float[Array, ""]
    k: Float[Array, ""]
    theta: Float[Array, ""]


def arias_fractions_from_reference() -> tuple[float, float, float]:
    """Return the Arias fractions ``(lo, mid, hi)`` defining ``D`` and ``t_mid`` from the registry (R18, D5).

    Reads ``rezaeian_adk2008.fraction_lo``, ``.fraction_mid`` and ``.fraction_hi``.

    Returns
    -------
    tuple of float
        The three fractions in (0, 1).

    Raises
    ------
    eqhazard.testing.provenance.UnverifiedReference
        While any leaf is not VERIFIED.
    """
    from eqhazard.testing.provenance import reference  # lazy: library modules never import testing at load

    vals = tuple(float(reference(f"rezaeian_adk2008.fraction_{n}").value) for n in ("lo", "mid", "hi"))  # pyright: ignore[reportArgumentType]  # why: scalar leaves
    return vals[0], vals[1], vals[2]


def _check_fractions(fractions: tuple[float, float, float]) -> None:
    lo, mid, hi = fractions
    if not (0.0 < lo < mid < hi < 1.0):
        raise ValueError(f"fractions must satisfy 0 < lo < mid < hi < 1, got {fractions}")


def _wh_quantile(k: Array, p: float) -> Array:
    """Wilson-Hilferty approximation of the ``p`` quantile of a unit-scale gamma law of shape ``k`` (start only)."""
    z = ndtri(jnp.asarray(p, k.dtype))
    c = 1.0 / (9.0 * k)
    return k * jnp.maximum(1.0 - c + z * jnp.sqrt(c), 1e-3) ** 3


def _start(fractions: tuple[float, float, float], d595: Array, t_rel: Array) -> Float[Array, " 5"]:
    """Bracket ``k`` by scan bisection on the ratio equation (Wilson-Hilferty quantiles), return a Newton start."""
    lo, mid, hi = fractions
    target = t_rel / d595

    def ratio(k: Array) -> Array:
        return _wh_quantile(k, mid) / (_wh_quantile(k, hi) - _wh_quantile(k, lo))

    def body(carry: tuple[Array, Array], _: None) -> tuple[tuple[Array, Array], None]:
        a, b = carry
        m = 0.5 * (a + b)
        up = ratio(jnp.exp(m)) < target
        return (jnp.where(up, m, a), jnp.where(up, b, m)), None

    a0 = jnp.zeros_like(target)
    b0 = jnp.full_like(target, math.log(_K_MAX))
    (a, b), _ = jax.lax.scan(body, (a0, b0), None, length=_BISECT_STEPS)
    k = jnp.exp(0.5 * (a + b))
    xl, xm, xh = (_wh_quantile(k, p) for p in fractions)
    theta = d595 / (xh - xl)
    return jax.lax.stop_gradient(jnp.stack([k, theta, xl, xm, xh]))


def alphas_from_physical(p: RDKParams, fractions: tuple[float, float, float]) -> ModulatingAlphas:
    """Solve E24: map ``(I_a, D, t_mid)`` to ``(alpha1, alpha2, alpha3)``.

    Newton's method (``optimistix.Newton`` with ``ImplicitAdjoint``) on the five unknowns ``(k, theta, x_lo, x_mid,
    x_hi)`` from a ``stop_gradient`` start found by scan bisection, so reverse and forward derivatives are the
    implicit ones.

    Parameters
    ----------
    p : RDKParams
        Physical parameters (``arias`` [m/s], ``d595``, ``t_mid``, ``t0`` [s]).
    fractions : tuple of float
        Arias fractions ``(lo, mid, hi)`` strictly increasing in (0, 1).

    Returns
    -------
    ModulatingAlphas
        ``alpha1, alpha2, alpha3`` and ``k, theta``.

    Raises
    ------
    ValueError
        For invalid fractions or concrete non-positive ``arias`` / ``d595`` / ``t_mid - t0``.
    """
    _check_fractions(fractions)
    if _concrete(p.arias, p.d595, p.t_mid, p.t0) and not (
        float(p.arias) > 0 and float(p.d595) > 0 and float(p.t_mid) > float(p.t0)
    ):
        raise ValueError("RDKParams need arias > 0, d595 > 0 and t_mid > t0")
    dtype = p.arias.dtype
    t_rel = p.t_mid - p.t0
    y0 = _start(fractions, p.d595, t_rel)
    pl, pm, ph = (jnp.asarray(f, dtype) for f in fractions)

    def residual(y: Array, args: tuple[Array, Array]) -> Array:
        d, t = args
        k, theta, xl, xm, xh = y
        return jnp.stack(
            [
                gammainc(k, xl) - pl,
                gammainc(k, xm) - pm,
                gammainc(k, xh) - ph,
                theta * xm - t,
                theta * (xh - xl) - d,
            ]
        )

    tol = 16.0 * float(jnp.finfo(dtype).eps)
    sol = optx.root_find(
        residual,
        optx.Newton(rtol=tol, atol=tol),
        y0,
        args=(p.d595, t_rel),
        adjoint=optx.ImplicitAdjoint(),
        max_steps=_NEWTON_STEPS,
    )
    k, theta = sol.value[0], sol.value[1]
    k = eqx.error_if(k, k <= 1.0, "E24: shape k = 2 alpha2 - 1 must exceed 1 (alpha2 > 1)")
    alpha3 = 0.5 / theta
    log_a1_sq = jnp.log(p.arias * 2.0 * units.standard_gravity() / jnp.pi) + k * jnp.log(2.0 * alpha3) - gammaln(k)
    return ModulatingAlphas(jnp.exp(0.5 * log_a1_sq), 0.5 * (k + 1.0), alpha3, k, theta)


def modulating(alphas: ModulatingAlphas, t0: Float[Array, ""], t: Float[Array, " time"]) -> Float[Array, " time"]:
    """Return ``q(t)`` of E23 on the grid ``t`` [s]; 0 for ``t <= t0``.

    Parameters
    ----------
    alphas : ModulatingAlphas
        Modulating-function parameters.
    t0 : scalar Array
        Start time ``T0`` [s].
    t : Array of shape ``(time,)``
        Times [s].

    Returns
    -------
    Array of shape ``(time,)``
        ``alpha1 s^(alpha2 - 1) exp(-alpha3 s)`` with ``s = t - t0`` for ``s > 0``, else 0 [m/s^2].
    """
    s = t - t0
    pos = s > 0
    ss = jnp.where(pos, s, 1.0)
    q = alphas.alpha1 * jnp.exp((alphas.alpha2 - 1.0) * jnp.log(ss) - alphas.alpha3 * ss)
    return jnp.where(pos, q, 0.0)


def _full_pulse_matrix(p: RDKParams, t: Array) -> Array:
    """Return the full lower-triangular ``H[n, i] = h(t_n - t_i; t_i)`` of E25 and E26 (zero for ``i > n``)."""
    w_i = 2.0 * jnp.pi * (p.f_mid + p.f_slope * (t - p.t_mid))  # omega_f at each pulse time t_i
    w_i = eqx.error_if(w_i, jnp.any(w_i <= 0.0), "E25: omega_f(t_i) must be positive on the grid")
    z = p.zeta_f
    root = jnp.sqrt(1.0 - z * z)
    s = t[:, None] - t[None, :]
    lower = s >= 0.0
    ss = jnp.where(lower, s, 0.0)
    w = w_i[None, :]
    h = w / root * jnp.exp(-z * w * ss) * jnp.sin(w * root * ss)
    return jnp.where(lower, h, 0.0)


def pulse_matrix(p: RDKParams, t: Float[Array, " time"], max_lag: int | None) -> Float[Array, "time time"]:
    """Return the pulse matrix ``H`` of E25 and E26, optionally banded to ``n - i <= max_lag``.

    Parameters
    ----------
    p : RDKParams
        Physical parameters (filter fields ``f_mid``, ``f_slope``, ``t_mid``, ``zeta_f``).
    t : Array of shape ``(time,)``
        Grid ``t_i = i dt`` [s].
    max_lag : int or None
        Static band width in samples; ``None`` keeps the full lower triangle. The energy discarded by the band, as a
        fraction of ``sum_i H[n, i]^2``, is checked against the unit round-off of the dtype with ``eqx.error_if``
        (R16).

    Returns
    -------
    Array of shape ``(time, time)``
        ``H[n, i]`` (dimensionless filter gain per unit pulse, units of ``omega``: 1/s).

    Raises
    ------
    ValueError
        For a concrete ``zeta_f`` outside (0, 1) or a negative ``max_lag``.
    """
    if _concrete(p.zeta_f) and not 0.0 < float(p.zeta_f) < 1.0:
        raise ValueError(f"E25: 0 < zeta_f < 1 required, got {float(p.zeta_f)}")
    full = _full_pulse_matrix(p, t)
    if max_lag is None:
        return full
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative")
    n = t.shape[0]
    idx = jnp.arange(n)
    band = (idx[:, None] - idx[None, :]) <= max_lag
    banded = jnp.where(band, full, 0.0)
    e_full = jnp.sum(full * full, axis=1)
    e_band = jnp.sum(banded * banded, axis=1)
    frac = jnp.max(jnp.where(e_full > 0, (e_full - e_band) / jnp.where(e_full > 0, e_full, 1.0), 0.0))
    u = float(jnp.finfo(full.dtype).eps) / 2.0
    return eqx.error_if(banded, frac > u, "R16: max_lag truncates more energy than the unit round-off")


def synthesize(
    p: RDKParams,
    fractions: tuple[float, float, float],
    keys: Key[Array, " record"],
    *,
    capacity: int,
    dt: float,
    max_lag: int | None,
) -> Float[Array, "record time"]:
    """Return the E26 process ``x_n`` for each key (acceleration [m/s^2]); pure, jit-able, differentiable.

    Parameters
    ----------
    p : RDKParams
        Physical parameters.
    fractions : tuple of float
        Arias fractions of E24.
    keys : Array of typed keys, shape ``(record,)``
        One key per record (E18: ``record_key(K, r, 0)``); ``u = normal(key, (capacity,))``.
    capacity : int
        Number of samples (static).
    dt : float
        Sample interval [s] (static).
    max_lag : int or None
        Band width of ``H`` (static).

    Returns
    -------
    Array of shape ``(record, time)``
        ``q(t_n) (H u)_n / sigma_n``, zero where ``sigma_n = 0``.
    """
    t = jnp.arange(capacity, dtype=p.arias.dtype) * dt
    alphas = alphas_from_physical(p, fractions)
    q = modulating(alphas, p.t0, t)
    h = pulse_matrix(p, t, max_lag)
    sigma2 = jnp.sum(h * h, axis=1)
    ok = sigma2 > 0
    g = jnp.where(ok, q / jnp.sqrt(jnp.where(ok, sigma2, 1.0)), 0.0)
    u = jax.vmap(lambda k: jax.random.normal(k, (capacity,), dtype=p.arias.dtype))(keys)
    return g[None, :] * (u @ h.T)


@eqx.filter_jit
def _chunk(
    params: RDKParams,
    fractions: tuple[float, float, float],
    base_key: PRNGKey,
    start: Array,
    *,
    capacity: int,
    dt: float,
    max_lag: int | None,
    chunk_size: int,
) -> Float[Array, "record time"]:
    """Run the jitted chunk program: records ``start .. start + chunk_size - 1`` (E18, R5)."""
    idx = start + jnp.arange(chunk_size)
    keys = jax.vmap(lambda r: record_key(base_key, r, 0))(idx)
    return synthesize(params, fractions, keys, capacity=capacity, dt=dt, max_lag=max_lag)


_PARAM_FIELDS = tuple(f.name for f in dataclasses.fields(RDKParams))


@final
class RDKSimulator(AbstractStochasticModel):
    """Final. Simulator of the RDK modulated filtered white-noise process (registry key ``stochastic.rdk``).

    Parameters
    ----------
    dt : float
        Sample interval [s] (static).
    fractions : tuple of float
        Arias fractions ``(lo, mid, hi)`` of E24 (static); production passes ``arias_fractions_from_reference()``.
    max_lag : int or None
        Static band width of the pulse matrix.
    chunk_size : int
        Records per jitted chunk (static; part of the config hash, R6).
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=MODEL_KEY,
        name="Rezaeian and Der Kiureghian modulated filtered white noise",
        references=(),
        ad_modes=frozenset({"jvp", "vjp", "vjp_implicit"}),
        non_smooth=_NON_SMOOTH,
        invariants=frozenset({"seed_reproducibility"}),
        validity=(ValidityRange("zeta_f", 0.0, 1.0, ""),),
        family="stochastic",
        reference_keys=(),
    )
    dt: float = eqx.field(static=True)
    fractions: tuple[float, float, float] = eqx.field(static=True)
    max_lag: int | None = eqx.field(static=True)
    chunk_size: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate static fields."""
        _check_fractions(self.fractions)
        if not (self.dt > 0 and self.chunk_size >= 1):
            raise ValueError("dt must be positive and chunk_size at least 1")

    def config(self, params: RDKParams, *, capacity: int) -> dict[str, Any]:
        """Return the E19 configuration of a batch (canonical-JSON input of ``config_hash``).

        Raises
        ------
        ValueError
            If ``params`` holds a JAX tracer (``simulate`` cannot run under a transformation).
        """
        return {
            "model": MODEL_KEY,
            "algorithm_version": ALGORITHM_VERSION,
            "dtype": str(params.arias.dtype),
            "dt": float(self.dt),
            "capacity": int(capacity),
            "chunk_size": int(self.chunk_size),
            "components": ["C0"],
            "normalization": "none",
            "params": params_to_config(params),
            "static": {"fractions": list(self.fractions), "max_lag": self.max_lag},
            "tables": {},
        }

    def _chunk_acc(self, params: RDKParams, base_key: PRNGKey, start: int, capacity: int) -> Array:
        return _chunk(
            params,
            self.fractions,
            base_key,
            jnp.asarray(start, jnp.int32),
            capacity=capacity,
            dt=float(self.dt),
            max_lag=self.max_lag,
            chunk_size=self.chunk_size,
        )

    def _motion(self, acc: Array, params: RDKParams, digest: str) -> Motion:
        return Motion.create(
            acc[..., None, :],
            self.dt,
            provenance=Provenance.SYNTHETIC_STOCHASTIC,
            source=f"stochastic: {MODEL_KEY}",
            components=("C0",),
            config_hash=digest,
        )

    def simulate(self, params: RDKParams, key: PRNGKey, *, n: int, capacity: int) -> Motion:
        """Simulate records ``0 .. n - 1`` in chunks of ``chunk_size`` (E18, R5).

        Parameters
        ----------
        params : RDKParams
            Concrete physical parameters.
        key : PRNGKey
            Typed base key ``K``; record ``r`` uses ``fold_in(fold_in(K, r), 0)``.
        n : int
            Number of records.
        capacity : int
            Samples per record (even).

        Returns
        -------
        Motion
            Shape ``(n, 1, capacity)``, tagged ``SYNTHETIC_STOCHASTIC`` with the E19 ``config_hash``.
        """
        if n < 1 or capacity < 2 or capacity % 2:
            raise ValueError("n must be at least 1 and capacity even and at least 2")
        digest = config_hash(self.config(params, capacity=capacity))
        chunks = [
            self._chunk_acc(params, key, s, capacity) for s in range(0, n, self.chunk_size)
        ]  # last chunk full size, sliced below
        acc = jnp.concatenate(chunks, axis=0)[:n]
        return self._motion(acc, params, digest)

    def regenerate(self, store: ConfigStore, config_hash: str, key: PRNGKey, record: int) -> Motion:
        """Rebuild record ``record`` from a stored config through the same chunk program (bitwise equal, R5).

        Raises
        ------
        KeyError
            If ``config_hash`` is not in ``store``.
        ValueError
            If the stored config is not an RDK config compatible with this simulator.
        """
        cfg = store.lookup(config_hash)
        static = cfg["static"]
        same = (
            cfg["model"] == MODEL_KEY
            and float.fromhex(cfg["dt"]) == float(self.dt)
            and cfg["chunk_size"] == self.chunk_size
            and tuple(float.fromhex(v) for v in static["fractions"]) == self.fractions
            and static["max_lag"] == self.max_lag
        )
        if not same:
            raise ValueError("stored config does not match this RDKSimulator")
        dtype = jnp.dtype(cfg["dtype"])
        vals = {name: jnp.asarray(float.fromhex(cfg["params"][f".{name}"][0]), dtype) for name in _PARAM_FIELDS}
        params = RDKParams(**vals)
        capacity = int(cfg["capacity"])
        start = (record // self.chunk_size) * self.chunk_size
        acc = self._chunk_acc(params, key, start, capacity)[record - start]
        return self._motion(acc, params, config_hash)


# ---------------------------------------------------------------------------------------------------------
# Registry entry: design parameters only, no reference() call (R9); the seed key is derived from the config hash
# ---------------------------------------------------------------------------------------------------------
_STORE = ConfigStore()
_SMOKE_CAPACITY = 128
_SMOKE_RECORDS = 4


def _design_simulator() -> RDKSimulator:
    # test design values (not the published Arias fractions)
    return RDKSimulator(dt=0.05, fractions=(0.1, 0.5, 0.9), max_lag=None, chunk_size=_SMOKE_RECORDS)


def _design_params() -> RDKParams:
    # test design values of a synthetic motion (not a published parameter set)
    v = {"arias": 0.4, "d595": 2.0, "t_mid": 2.0, "t0": 0.0, "f_mid": 3.0, "f_slope": -0.1, "zeta_f": 0.3}
    return RDKParams(**{k: jnp.asarray(x) for k, x in v.items()})


def _smoke() -> dict[str, Any]:
    from eqhazard.testing.invariants import SeedCase  # lazy: library modules never import testing at load

    sim, params = _design_simulator(), _design_params()
    digest = _STORE.register(sim.config(params, capacity=_SMOKE_CAPACITY))
    seed = int(digest[:8], 16)  # the seed is derived from the config hash, never a literal

    def generate(h: str, key: PRNGKey) -> Motion:
        return sim.regenerate(_STORE, h, key, _SMOKE_RECORDS - 1)

    return {"seed_reproducibility": SeedCase(generate=generate, config_hash=digest, key=jax.random.key(seed))}


ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(RDKSimulator.metadata, factory=_design_simulator, smoke_case=_smoke),)

# entry key -> registry keys its factory reads
REFERENCE_KEYS: dict[str, tuple[str, ...]] = {MODEL_KEY: ()}
