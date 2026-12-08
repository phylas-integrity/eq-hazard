# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Exact single-degree-of-freedom oscillator recurrence for piecewise-linear input (Nigam and Jennings 1969).

Governing equations (contract phase-02, numbers kept)
    E1: ``u'' + 2 zeta omega u' + omega^2 u = -a_g(t)``, ``omega = 2 pi / T``, ``0 <= zeta < 1``.
    E2: piecewise-linear input ``a_g(t_k + s dt) = a_k + s (a_{k+1} - a_k)``.
    E3: scaled state ``y = (omega u, u')`` [m/s], ``theta = omega dt``, ``N = [[0, 1], [-1, -2 zeta]]``,
    ``e = (0, -1)``, ``dy/ds = theta N y + e q(s)``, ``q0 = dt a_k``, ``q1 = dt (a_{k+1} - a_k)``.
    E4: ``y_{k+1} = Phi y_k + Gamma0 q0 + Gamma1 q1`` with ``Phi = exp(theta N)``, ``Gamma0 = phi1(theta N) e``,
    ``Gamma1 = phi2(theta N) e``, ``phi1(z) = (e^z - 1) / z``, ``phi2(z) = (e^z - 1 - z) / z^2``. Exact for every
    piecewise-linear input: no discretisation error.
    E5: the 2 x 2 matrix functions are evaluated through the eigenvalue ``lambda = theta (-zeta + i r)``,
    ``r = sqrt(1 - zeta^2)``, by ``f(theta N) = Re f(lambda) I + (Im f(lambda) / r) [[zeta, 1], [-1, -zeta]]`` (the
    Lagrange-Sylvester form; the factor ``theta`` cancels). Scalar ``f`` is a 22-term series for ``theta < 1`` and
    ``expm1`` of the complex eigenvalue otherwise; both branches use the double-where pattern.
    E8: peaks over the valid samples ``k < n_valid``: ``SD``, ``PSV``, ``PSA``, ``SA`` (absolute acceleration).
    E10: Newmark average acceleration (gamma = 1/2, beta = 1/4), a comparison scheme that is NOT exact.
Design accuracy
    Coefficients within ``10 gamma_4 max|coef|`` (about 40 u) of exact (E19 i); the history within
    ``10 gamma_{32 n + 64} S_y`` of exact (E19 v) with ``S_y = max(max|y|, dt max|a|)``.
AD modes and non-smooth points
    ``jvp`` and ``vjp`` in ``acc`` (reverse mode through the checkpointed ``lax.scan``). Periods and dampings are
    differentiable through E5 but no test verifies those derivatives. Non-smooth: ``|.|`` at 0 and the argmax
    switching of the peaks in E8.
Invariants
    Linear in ``acc`` for fixed ``y0 = 0``; zero input from rest gives zero response; history is exactly zero at
    ``k >= n_valid``.
Provenance behaviour
    Not applicable: arrays in, arrays out (the intensity-measure classes built on these functions own provenance).
Validity range
    ``T > 0``, ``0 <= zeta < 1`` (validated range 0 to 0.5), ``dt > 0``, ``n_valid >= 2``. Violations raise
    ``ValueError`` when the argument is concrete and fail through ``eqx.error_if`` when traced.
Known limitations
    Peaks are sample peaks (contract R3); free vibration past ``n_valid`` is not included (pad with
    ``motion.window.ZeroPad``). Memory of the peak functions is O(time x period x damping) per record.

References: Nigam and Jennings, Bull. Seismol. Soc. Am. 59(2), 1969 (exact step); Newmark, ASCE Proc. 1959 (E10).
"""

import math
from collections.abc import Callable
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from eqhazard.core.interfaces import ScalarF

__all__ = [
    "SDOFCoefficients",
    "newmark_history",
    "newmark_history_np",
    "sdof_coefficients",
    "sdof_coefficients_np",
    "sdof_history",
    "sdof_history_np",
    "sdof_peaks",
    "sdof_peaks_np",
    "sdof_scan",
]

_N_TERMS = 22  # series length of E5 (structural: first omitted term <= 1 / 22!)
_SERIES = tuple(tuple(1.0 / math.factorial(m + j) for m in range(_N_TERMS)) for j in range(3))  # 1 / (m + j)!


class SDOFCoefficients(eqx.Module):
    """Scaled exact-step coefficients of E4 for every (period, damping) pair.

    Attributes
    ----------
    phi : Array of shape ``(*osc, 2, 2)``
        ``Phi = exp(theta N)``.
    gamma0, gamma1 : Array of shape ``(*osc, 2)``
        ``phi1(theta N) e`` and ``phi2(theta N) e``.
    omega : Array of shape ``(*osc,)``
        Circular frequency [rad/s].
    zeta : Array of shape ``(*osc,)``
        Damping ratio [-].
    dt : Array of shape ``()``
        Sample interval [s] (carried so that ``sdof_scan`` can form ``q0 = dt a_k``).
    """

    phi: Float[Array, "*osc 2 2"]
    gamma0: Float[Array, "*osc 2"]
    gamma1: Float[Array, "*osc 2"]
    omega: Float[Array, "*osc"]
    zeta: Float[Array, "*osc"]
    dt: Float[Array, ""]


def _validated(x: Array, bad: Array, msg: str) -> Array:
    """Return ``x``; a concrete violation raises ``ValueError``, a traced one fails through ``eqx.error_if``."""
    try:
        violated = bool(jnp.any(bad))
    except jax.errors.ConcretizationTypeError:  # why: traced predicate, the check moves into the computation
        return cast(Array, eqx.error_if(x, bad, msg))
    if violated:
        raise ValueError(msg)
    return x


def _series(lam: Array, j: int) -> Array:
    """Return ``sum_{m<22} lam^m / (m + j)!`` by Horner's rule (E5, ``theta < 1``)."""
    acc = jnp.full_like(lam, _SERIES[j][-1])
    for m in range(_N_TERMS - 2, -1, -1):
        acc = acc * lam + _SERIES[j][m]
    return acc


def _phi_functions(x: Array, y: Array) -> tuple[Array, Array, Array]:
    """Return ``(exp, phi1, phi2)`` at ``lambda = x + i y`` with ``|lambda| = theta`` (E5, both branches)."""
    cdtype = jnp.result_type(x.dtype, jnp.complex64)
    small = jnp.hypot(x, y) < 1.0
    lam_s = jnp.where(small, x + 1j * y, 0.0).astype(cdtype)
    xl, yl = jnp.where(small, -1.0, x), jnp.where(small, 1.0, y)
    lam_l = (xl + 1j * yl).astype(cdtype)
    em1 = (jnp.expm1(xl) * jnp.cos(yl) - 2.0 * jnp.sin(yl / 2.0) ** 2) + 1j * (jnp.exp(xl) * jnp.sin(yl))
    f0 = jnp.where(small, _series(lam_s, 0), em1 + 1.0)
    f1 = jnp.where(small, _series(lam_s, 1), em1 / lam_l)
    f2 = jnp.where(small, _series(lam_s, 2), (em1 - lam_l) / lam_l**2)
    return f0, f1, f2


def sdof_coefficients(
    periods: Float[Array, " period"], dampings: Float[Array, " damping"], dt: ScalarF
) -> SDOFCoefficients:
    """Return the scaled exact-step coefficients of E4 evaluated by E5.

    Parameters
    ----------
    periods : Array of shape ``(period,)``
        Oscillator periods ``T`` [s], all positive.
    dampings : Array of shape ``(damping,)``
        Damping ratios [-], each in ``[0, 1)``.
    dt : float or Array
        Sample interval [s], positive.

    Returns
    -------
    SDOFCoefficients
        Fields of shape ``(period, damping, ...)``, dtype of ``periods`` promoted with ``dampings`` and ``dt``.

    Raises
    ------
    ValueError
        For a non-positive period or ``dt`` or a damping outside ``[0, 1)`` (concrete arguments; traced arguments
        fail through ``eqx.error_if``).

    Notes
    -----
    E5 with the paper-style symbols ``omega``, ``zeta``, ``theta``; see the module docstring.
    """
    dtype = jnp.result_type(periods, dampings, dt)
    t = _validated(jnp.asarray(periods, dtype), jnp.asarray(periods) <= 0, "periods must be positive")
    z = _validated(
        jnp.asarray(dampings, dtype),
        (jnp.asarray(dampings) < 0) | (jnp.asarray(dampings) >= 1),
        "dampings must lie in [0, 1)",
    )
    h = _validated(jnp.asarray(dt, dtype), jnp.asarray(dt) <= 0, "dt must be positive")
    omega = (2.0 * jnp.pi / t)[:, None] * jnp.ones_like(z)[None, :]
    zeta = jnp.ones_like(t)[:, None] * z[None, :]
    theta = omega * h
    r = jnp.sqrt(1.0 - zeta**2)
    f0, f1, f2 = _phi_functions(-zeta * theta, theta * r)
    s0, s1, s2 = (f.imag / r for f in (f0, f1, f2))
    phi = jnp.stack(
        [jnp.stack([f0.real + zeta * s0, s0], axis=-1), jnp.stack([-s0, f0.real - zeta * s0], axis=-1)], axis=-2
    )
    gamma0 = jnp.stack([-s1, -f1.real + zeta * s1], axis=-1)
    gamma1 = jnp.stack([-s2, -f2.real + zeta * s2], axis=-1)
    return SDOFCoefficients(phi=phi, gamma0=gamma0, gamma1=gamma1, omega=omega, zeta=zeta, dt=h)


def sdof_coefficients_np(periods: np.ndarray, dampings: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """Return the E4 coefficients in NumPy float64 (independent implementation of E5).

    Parameters
    ----------
    periods : ndarray of shape ``(period,)``
        Periods [s], positive.
    dampings : ndarray of shape ``(damping,)``
        Damping ratios [-], in ``[0, 1)``.
    dt : float
        Sample interval [s], positive.

    Returns
    -------
    dict of ndarray
        Keys ``"phi"`` ``(period, damping, 2, 2)``, ``"gamma0"``, ``"gamma1"`` ``(period, damping, 2)``,
        ``"omega"``, ``"zeta"`` ``(period, damping)``.

    Raises
    ------
    ValueError
        For arguments outside the validity range.
    """
    t, z = np.asarray(periods, dtype=np.float64), np.asarray(dampings, dtype=np.float64)
    if np.any(t <= 0) or np.any(z < 0) or np.any(z >= 1) or not dt > 0:
        raise ValueError("need periods > 0, 0 <= dampings < 1, dt > 0")
    omega = np.broadcast_to(2.0 * np.pi / t[:, None], (t.size, z.size)).copy()
    zeta = np.broadcast_to(z[None, :], (t.size, z.size)).copy()
    theta = omega * dt
    r = np.sqrt(1.0 - zeta**2)
    lam = theta * (-zeta + 1j * r)
    f = np.empty((3, *lam.shape), dtype=np.complex128)
    small = theta < 1.0
    for j in range(3):
        term = np.full(lam.shape, 1.0 / math.factorial(j), dtype=np.complex128)
        total = term.copy()
        for m in range(1, _N_TERMS):
            term = term * lam / (m + j)
            total += term
        f[j] = total
    x, y = lam.real, lam.imag
    with np.errstate(all="ignore"):
        em1 = (np.expm1(x) * np.cos(y) - 2.0 * np.sin(y / 2.0) ** 2) + 1j * (np.exp(x) * np.sin(y))
        f[0] = np.where(small, f[0], em1 + 1.0)
        f[1] = np.where(small, f[1], em1 / lam)
        f[2] = np.where(small, f[2], (em1 - lam) / lam**2)
    s0, s1, s2 = f[0].imag / r, f[1].imag / r, f[2].imag / r
    phi = np.empty((*lam.shape, 2, 2))
    phi[..., 0, 0], phi[..., 0, 1] = f[0].real + zeta * s0, s0
    phi[..., 1, 0], phi[..., 1, 1] = -s0, f[0].real - zeta * s0
    return {
        "phi": phi,
        "gamma0": np.stack([-s1, -f[1].real + zeta * s1], axis=-1),
        "gamma1": np.stack([-s2, -f[2].real + zeta * s2], axis=-1),
        "omega": omega,
        "zeta": zeta,
    }


@eqx.filter_jit
def sdof_scan(
    acc: Float[Array, "*batch component time"],
    n_valid: Int[Array, "*batch"],
    coeffs: SDOFCoefficients,
    y0: Float[Array, "*batch component period damping 2"] | None = None,
) -> Float[Array, "*batch component period damping time 2"]:
    """Return the scaled state history ``y_k = (omega u_k, u'_k)`` by the exact recurrence E4 (one ``lax.scan``).

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Ground acceleration [m/s^2]; samples at ``k >= n_valid`` are ignored (NaN padding cannot leak).
    n_valid : Array of shape ``(*batch,)``
        Number of valid samples, at least 2.
    coeffs : SDOFCoefficients
        From ``sdof_coefficients`` (carries ``dt``).
    y0 : Array of shape ``(*batch, component, period, damping, 2)``, optional
        Initial state [m/s]; zero when omitted.

    Returns
    -------
    Array of shape ``(*batch, component, period, damping, time, 2)``
        ``y_k`` [m/s] for ``k < n_valid`` and exactly 0 for ``k >= n_valid``.

    Notes
    -----
    E3 and E4. The step ``k`` uses ``q0 = dt a_k``, ``q1 = dt (a_{k+1} - a_k)``; steps with ``k >= n_valid - 1`` receive
    zero input (``jnp.where`` on the mask). The scan body is wrapped in ``jax.checkpoint`` so reverse mode stores only
    the carry.
    """
    dtype = jnp.result_type(acc, coeffs.phi)
    a = jnp.asarray(acc, dtype)
    n = a.shape[-1]
    k = jnp.arange(n)
    step = (k < (n_valid[..., None] - 1))[..., None, :]  # (*batch, 1, time): steps that cross a valid segment
    a_next = jnp.concatenate([a[..., 1:], jnp.zeros_like(a[..., :1])], axis=-1)
    q0 = jnp.where(step, coeffs.dt * a, 0.0)
    q1 = jnp.where(step, coeffs.dt * (a_next - a), 0.0)
    state = jnp.zeros((*a.shape[:-1], *coeffs.omega.shape, 2), dtype) if y0 is None else jnp.asarray(y0, dtype)

    def body(y: Array, x: tuple[Array, Array]) -> tuple[Array, Array]:
        c0, c1 = x[0][..., None, None, None], x[1][..., None, None, None]
        y_next = jnp.einsum("pdij,...pdj->...pdi", coeffs.phi, y) + coeffs.gamma0 * c0 + coeffs.gamma1 * c1
        return y_next, y

    checkpointed = cast(Callable[[Array, tuple[Array, Array]], tuple[Array, Array]], jax.checkpoint(body))
    _, ys = jax.lax.scan(checkpointed, state, (jnp.moveaxis(q0, -1, 0), jnp.moveaxis(q1, -1, 0)))
    ys = jnp.moveaxis(ys, 0, -2)
    live = (k < n_valid[..., None])[..., None, None, None, :, None]
    return jnp.where(live, ys, 0.0)


def _check_inputs(acc: Array, n_valid: Array) -> Array:
    """Validate ``n_valid`` (at least 2, at most the capacity) and return it."""
    nv = jnp.asarray(n_valid)
    nv = _validated(nv, nv < 2, "n_valid must be at least 2")
    return _validated(nv, nv > acc.shape[-1], "n_valid exceeds the record capacity")


def sdof_history(
    acc: Float[Array, "*batch component time"],
    n_valid: Int[Array, "*batch"],
    dt: ScalarF,
    periods: Float[Array, " period"],
    dampings: Float[Array, " damping"],
    *,
    u0: ScalarF | None = None,
    v0: ScalarF | None = None,
) -> tuple[Float[Array, "*batch component period damping time"], Float[Array, "*batch component period damping time"]]:
    """Return the relative displacement and velocity histories of every oscillator (E4).

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Ground acceleration [m/s^2].
    n_valid : Array of shape ``(*batch,)``
        Valid samples, at least 2.
    dt : float or Array
        Sample interval [s].
    periods, dampings : Array
        Oscillator periods [s] and damping ratios [-]; every pair is evaluated.
    u0, v0 : float, optional
        Initial relative displacement [m] and velocity [m/s] (zero when omitted).

    Returns
    -------
    tuple of Array
        ``(u, v)`` of shape ``(*batch, component, period, damping, time)`` in m and m/s; zero for ``k >= n_valid``.

    Raises
    ------
    ValueError
        For arguments outside the validity range (see ``sdof_coefficients``) or ``n_valid`` outside ``[2, time]``.
    """
    acc = jnp.asarray(acc)
    coeffs = sdof_coefficients(jnp.asarray(periods, acc.dtype), jnp.asarray(dampings, acc.dtype), dt)
    nv = _check_inputs(acc, n_valid)
    shape = (*acc.shape[:-1], *coeffs.omega.shape)
    u_init = jnp.zeros((), acc.dtype) if u0 is None else jnp.asarray(u0, acc.dtype)
    v_init = jnp.zeros((), acc.dtype) if v0 is None else jnp.asarray(v0, acc.dtype)
    y0 = jnp.stack([jnp.broadcast_to(coeffs.omega * u_init, shape), jnp.broadcast_to(v_init, shape)], axis=-1)
    ys = sdof_scan(acc, nv, coeffs, y0)
    return ys[..., 0] / coeffs.omega[..., None], ys[..., 1]


@eqx.filter_jit
def _peaks_from_scan(
    ys: Float[Array, "*batch component period damping time 2"],
    n_valid: Int[Array, "*batch"],
    coeffs: SDOFCoefficients,
) -> dict[str, Float[Array, "*batch component period damping"]]:
    live = (jnp.arange(ys.shape[-2]) < n_valid[..., None])[..., None, None, None, :]
    om, ze = coeffs.omega, coeffs.zeta
    peak0 = jnp.max(jnp.where(live, jnp.abs(ys[..., 0]), 0.0), axis=-1)
    peaka = jnp.max(jnp.where(live, jnp.abs(ys[..., 0] + 2.0 * ze[..., None] * ys[..., 1]), 0.0), axis=-1)
    return {"SD": peak0 / om, "PSV": peak0, "PSA": om * peak0, "SA": om * peaka}


def sdof_peaks(
    acc: Float[Array, "*batch component time"],
    n_valid: Int[Array, "*batch"],
    dt: ScalarF,
    periods: Float[Array, " period"],
    dampings: Float[Array, " damping"],
) -> dict[str, Float[Array, "*batch component period damping"]]:
    """Return the sample peaks of E8 for every oscillator.

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Ground acceleration [m/s^2].
    n_valid : Array of shape ``(*batch,)``
        Valid samples, at least 2.
    dt : float or Array
        Sample interval [s].
    periods, dampings : Array
        Oscillator periods [s] and damping ratios [-].

    Returns
    -------
    dict of Array
        ``"SD"`` [m], ``"PSV"`` [m/s], ``"PSA"`` [m/s^2], ``"SA"`` [m/s^2], each ``(*batch, component, period,
        damping)``.

    Raises
    ------
    ValueError
        For arguments outside the validity range.

    Notes
    -----
    E8. Memory is O(time x period x damping) per record (4000 x 100 x 4 x 2 float64 is 25.6 MB).
    """
    acc = jnp.asarray(acc)
    coeffs = sdof_coefficients(jnp.asarray(periods, acc.dtype), jnp.asarray(dampings, acc.dtype), dt)
    nv = _check_inputs(acc, n_valid)
    return _peaks_from_scan(sdof_scan(acc, nv, coeffs), nv, coeffs)


def sdof_history_np(
    acc: np.ndarray,
    n_valid: int,
    dt: float,
    periods: np.ndarray,
    dampings: np.ndarray,
    u0: float = 0.0,
    v0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the E4 histories in NumPy float64 with a Python loop over time (one component, no batch).

    Parameters
    ----------
    acc : ndarray of shape ``(time,)``
        Acceleration [m/s^2].
    n_valid : int
        Valid samples, in ``[2, time]``.
    dt : float
        Sample interval [s].
    periods, dampings : ndarray
        Periods [s] and damping ratios [-].
    u0, v0 : float, optional
        Initial displacement [m] and velocity [m/s].

    Returns
    -------
    tuple of ndarray
        ``(u, v)`` of shape ``(period, damping, time)``, zero for ``k >= n_valid``.

    Raises
    ------
    ValueError
        For ``n_valid`` outside ``[2, time]`` or arguments outside the validity range.
    """
    a = np.asarray(acc, dtype=np.float64)
    if not 2 <= n_valid <= a.shape[-1]:
        raise ValueError(f"n_valid must lie in [2, {a.shape[-1]}], got {n_valid}")
    c = sdof_coefficients_np(periods, dampings, dt)
    y = np.stack([c["omega"] * u0, np.full_like(c["omega"], v0)], axis=-1)
    out = np.zeros((*c["omega"].shape, a.shape[-1], 2))
    for k in range(n_valid):
        out[..., k, :] = y
        if k < n_valid - 1:
            q0, q1 = dt * a[k], dt * (a[k + 1] - a[k])
            y = np.einsum("pdij,pdj->pdi", c["phi"], y) + c["gamma0"] * q0 + c["gamma1"] * q1
    return out[..., 0] / c["omega"][..., None], out[..., 1]


def sdof_peaks_np(
    acc: np.ndarray, n_valid: int, dt: float, periods: np.ndarray, dampings: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the sample peaks of E8 in NumPy float64 (one component, no batch).

    Parameters
    ----------
    acc : ndarray of shape ``(time,)``
        Acceleration [m/s^2].
    n_valid : int
        Valid samples, in ``[2, time]``.
    dt : float
        Sample interval [s].
    periods, dampings : ndarray
        Periods [s] and damping ratios [-].

    Returns
    -------
    dict of ndarray
        ``"SD"``, ``"PSV"``, ``"PSA"``, ``"SA"``, each ``(period, damping)``.
    """
    u, v = sdof_history_np(acc, n_valid, dt, periods, dampings)
    c = sdof_coefficients_np(periods, dampings, dt)
    om, ze = c["omega"], c["zeta"]
    y0, y1 = om[..., None] * u[..., :n_valid], v[..., :n_valid]
    peak0 = np.max(np.abs(y0), axis=-1)
    return {
        "SD": peak0 / om,
        "PSV": peak0,
        "PSA": om * peak0,
        "SA": om * np.max(np.abs(y0 + 2.0 * ze[..., None] * y1), axis=-1),
    }


@eqx.filter_jit
def _newmark_scan(
    acc: Float[Array, "*batch component time"],
    n_valid: Int[Array, "*batch"],
    dt: Float[Array, ""],
    omega: Float[Array, "period damping"],
    zeta: Float[Array, "period damping"],
) -> tuple[Float[Array, "*batch component period damping time"], Float[Array, "*batch component period damping time"]]:
    dtype = acc.dtype
    n = acc.shape[-1]
    wz, w2 = 2.0 * zeta * omega, omega**2
    denom = 1.0 + 0.5 * wz * dt + 0.25 * w2 * dt**2
    k = jnp.arange(n)
    a_in = jnp.where((k < n_valid[..., None])[..., None, :], acc, 0.0)  # padding (and NaN) never enters
    shape = (*acc.shape[:-1], *omega.shape)
    a0 = jnp.broadcast_to(-a_in[..., 0, None, None], shape)  # u'' at t_0 from E1 with u_0 = v_0 = 0
    zero = jnp.zeros(shape, dtype)

    def body(c: tuple[Array, Array, Array], a1: Array) -> tuple[tuple[Array, Array, Array], tuple[Array, Array]]:
        u, v, acc_k = c
        rhs = -a1[..., None, None] - wz * (v + 0.5 * dt * acc_k) - w2 * (u + dt * v + 0.25 * dt**2 * acc_k)
        acc_next = rhs / denom
        v1 = v + 0.5 * dt * (acc_k + acc_next)
        u1 = u + dt * v + 0.25 * dt**2 * (acc_k + acc_next)
        return (u1, v1, acc_next), (u1, v1)

    checkpointed = cast(
        Callable[[tuple[Array, Array, Array], Array], tuple[tuple[Array, Array, Array], tuple[Array, Array]]],
        jax.checkpoint(body),
    )
    _, (us, vs) = jax.lax.scan(checkpointed, (zero, zero, a0), jnp.moveaxis(a_in[..., 1:], -1, 0))
    live = (k < n_valid[..., None])[..., None, None, None, :]
    u_all = jnp.concatenate([zero[..., None], jnp.moveaxis(us, 0, -1)], axis=-1)
    v_all = jnp.concatenate([zero[..., None], jnp.moveaxis(vs, 0, -1)], axis=-1)
    return jnp.where(live, u_all, 0.0), jnp.where(live, v_all, 0.0)


def newmark_history(
    acc: Float[Array, "*batch component time"],
    n_valid: Int[Array, "*batch"],
    dt: ScalarF,
    periods: Float[Array, " period"],
    dampings: Float[Array, " damping"],
) -> tuple[Float[Array, "*batch component period damping time"], Float[Array, "*batch component period damping time"]]:
    """Return the Newmark average-acceleration histories (E10; a comparison scheme, not exact).

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Ground acceleration [m/s^2]; the record is sampled, not interpolated.
    n_valid : Array of shape ``(*batch,)``
        Valid samples, at least 2.
    dt : float or Array
        Sample interval [s].
    periods, dampings : Array
        Oscillator periods [s] and damping ratios [-].

    Returns
    -------
    tuple of Array
        ``(u, v)`` of shape ``(*batch, component, period, damping, time)`` in m and m/s, zero for ``k >= n_valid``,
        started from rest.

    Raises
    ------
    ValueError
        For arguments outside the validity range.

    Notes
    -----
    E10 with gamma = 1/2 and beta = 1/4; the implicit relation is solved in closed form for the linear oscillator,
    ``(1 + zeta omega dt + omega^2 dt^2 / 4) A_{k+1} = -a_{k+1} - 2 zeta omega (v_k + dt A_k / 2)
    - omega^2 (u_k + dt v_k + dt^2 A_k / 4)``. The global error is O(dt^2).
    """
    acc = jnp.asarray(acc)
    coeffs = sdof_coefficients(jnp.asarray(periods, acc.dtype), jnp.asarray(dampings, acc.dtype), dt)
    nv = _check_inputs(acc, n_valid)
    return _newmark_scan(acc, nv, coeffs.dt, coeffs.omega, coeffs.zeta)


def newmark_history_np(
    acc: np.ndarray, n_valid: int, dt: float, period: float, damping: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the E10 histories in NumPy float64 (one component, one oscillator, Python loop).

    Parameters
    ----------
    acc : ndarray of shape ``(time,)``
        Acceleration [m/s^2].
    n_valid : int
        Valid samples, in ``[2, time]``.
    dt : float
        Sample interval [s].
    period, damping : float
        Oscillator period [s] and damping ratio [-].

    Returns
    -------
    tuple of ndarray
        ``(u, v)`` of shape ``(time,)``, zero for ``k >= n_valid``.

    Raises
    ------
    ValueError
        For ``n_valid`` outside ``[2, time]`` or arguments outside the validity range.
    """
    a = np.asarray(acc, dtype=np.float64)
    if not 2 <= n_valid <= a.shape[-1]:
        raise ValueError(f"n_valid must lie in [2, {a.shape[-1]}], got {n_valid}")
    if not (period > 0 and 0 <= damping < 1 and dt > 0):
        raise ValueError("need period > 0, 0 <= damping < 1, dt > 0")
    w = 2.0 * np.pi / period
    u, v = np.zeros(a.shape[-1]), np.zeros(a.shape[-1])
    acc_k = -a[0]
    for k in range(n_valid - 1):
        rhs = (
            -a[k + 1] - 2.0 * damping * w * (v[k] + 0.5 * dt * acc_k) - w**2 * (u[k] + dt * v[k] + 0.25 * dt**2 * acc_k)
        )
        acc_next = rhs / (1.0 + damping * w * dt + 0.25 * w**2 * dt**2)
        v[k + 1] = v[k] + 0.5 * dt * (acc_k + acc_next)
        u[k + 1] = u[k] + dt * v[k] + 0.25 * dt**2 * (acc_k + acc_next)
        acc_k = acc_next
    return u, v
