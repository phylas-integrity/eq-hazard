# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Random vibration theory (RVT) peak motions for the stochastic point-source model.

Governing equations (contract phase-08 E4, E20 to E22; equation numbers (n) are those of Boore 2003)
    E20 oscillator: ``|H(f)|^2 = f_o^4 / ((f_o^2 - f^2)^2 + (2 zeta f_o f)^2)``, ``Y = H A``.
    E4 moments (35): ``m_j = 2 int_0^inf (2 pi f)^j |Y(f)|^2 df`` (trapezoid rule on a uniform grid here).
    E21 peak (29) to (36), (38): ``y_rms = sqrt(m_0 / T_rms)`` (36); ``N_z = (1 / pi) sqrt(m_2 / m_0) T_gm``,
    ``N_e = (1 / pi) sqrt(m_4 / m_2) T_gm`` (32 to 34); ``xi = N_z / N_e`` (30);
    ``PF = sqrt(2) int_0^inf (1 - (1 - xi exp(-z^2))^{N_e}) dz``; ``PSA = PF y_rms``. Rms duration options
    ``"gm"`` (``T_rms = T_gm``) and ``"boore_joyner1984"`` (38): ``T_rms = T_gm + T_o gamma^n / (gamma^n + alpha)``,
    ``T_o = 1 / (2 pi zeta f_o)``, ``gamma = T_gm / T_o``.
    E22 (tests): for integer ``N_e = N``, ``PF(N, xi) = sum_{j=1}^N (-1)^{j+1} C(N, j) xi^j sqrt(pi / (2 j))``.
Source reading (mandatory step 0, lesson 6; Boore, D. M. 2003, Pure Appl. Geophys. 160, pp. 651, 658 to 660, read
from the PDF text layer ``contracts/verify08/pdf/boore2003.txt``; eq (29) also from the rendered p. 658)
    (22) oscillator: "I(f) = -V f^2 / (f^2 - f_r^2 - 2 i zeta f_r f) for an oscillator with undamped natural frequency
    f_r, damping zeta, and gain V (for computation of response spectra, V = 1)". Pseudo-acceleration response is
    ``f_r^2`` times the displacement response, whose modulus squared is E20 (the contract's form, equal to the
    paper's modulus for ``V = f_r^2``).
    p. 658: "After a change of variable to remove an integrable singularity, CARTWRIGHT and LONGUET-HIGGINS' (1956)
    equation (their equation (6.8)) for the ratio of peak to rms motion is" (29) ``ymax / yrms = [prefactor]
    int_0^inf {1 - [1 - xi exp(-z^2)]^{N_e}} dz`` "where" (30) ``xi = N_z / N_e``, "and N_z, N_e are the number of
    zero crossings and extrema". (31) "For large N: ymax / yrms = [2 ln(N_z)]^{1/2} + 0.5772 [2 ln(N_z)]^{-1/2}".
    "The integral in equation (29) is well-behaved numerically, and therefore in my applications it, rather than the
    asymptotic equations in equation (31), is used." (32) ``N_{z,e} = 2 f~_{z,e} T``, (33) ``f~_z = (1 / 2 pi)
    (m_2 / m_0)^{1/2}``, (34) ``f~_e = (1 / 2 pi) (m_4 / m_2)^{1/2}``, (35) ``m_k = 2 int_0^inf (2 pi f)^k |Y(f)|^2
    df``, (36) ``y_rms = (m_0 / T)^{1/2}``. p. 659: (38) ``T_rms = T_gm + T_o (gamma^n / (gamma^n + alpha))``,
    "where gamma = T_gm / T_o and the oscillator duration is given by T_o = 1 / (2 pi f_r zeta)", "with values n = 3
    and alpha = 1/3" (read from the registry leaves ``boore2003_smsim.rms_duration_n`` and ``..._alpha``, never typed).
    Agreement with the contract: E4, E20 (as the squared modulus), (30) to (36) and (38) agree. MISPRINT (R26, the
    case pre-resolved by the contract, not a halt): eq (29) is printed with the prefactor 2. The authority is
    Cartwright and Longuet-Higgins (1956) eq (6.8) after the change of variable, which gives ``sqrt(2)``; the paper's
    own large-N asymptote (31) is reproduced by ``sqrt(2)`` and not by 2 (N_e = 1000, xi = 1: 3.8559 with ``sqrt(2)``,
    3.8722 from (31), 5.4531 with 2; contract E21). This module implements ``sqrt(2)``; a ``sqrt(2)`` error would be
    a 41 percent PSA error.
Design accuracy
    ``spectral_moments``: second order in the grid spacing for smooth integrands (trapezoid). ``peak_factor_clh``:
    Gauss-Legendre with ``n_nodes`` nodes on ``[0, z_max]``; the integrand is analytic, so the error decreases
    exponentially in ``n_nodes`` (tested against mpmath) down to round-off.
AD modes and non-smooth points
    ``jvp`` and ``vjp`` throughout. Non-smooth: ``xi = 1`` (the clamp ``min(xi, 1)``); the node count ``z_max`` depends
    on ``N_e xi`` through a ``max`` (a measure-zero kink at ``N_e xi = 1``).
Invariants
    ``PF`` is non-negative; ``PF(1, xi) = xi sqrt(pi / 2)``; PSA is linear in the amplitude scale of the target.
Provenance behaviour
    Not applicable (deterministic arrays; not a registry model).
Validity range
    ``N_e >= 1`` (checked by ``eqx.error_if``); ``0 < xi`` (clamped to ``xi <= 1``); ``f_max`` above the band of the
    target (the moments are truncated at ``f_max``); ``n_freq >= 3``.
Known limitations
    The target comes from ``boore_point.target_fas`` (imported lazily; this module has no import-time dependency on
    it). Only the Boore-Joyner (1984) rms-duration correction is offered, not Liu and Pezeshk (1999) eq (39).
"""

import math
from importlib import import_module
from typing import Any, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from eqhazard.core.interfaces import ScalarF

__all__ = ["RVTPeak", "RmsDuration", "oscillator_gain2", "peak_factor_clh", "spectral_moments"]

RmsDuration = Literal["gm", "boore_joyner1984"]


def oscillator_gain2(
    f: Float[Array, " freq"], f_o: Float[Array, " period"], zeta: ScalarF
) -> Float[Array, "period freq"]:
    """Return ``|H(f)|^2 = f_o^4 / ((f_o^2 - f^2)^2 + (2 zeta f_o f)^2)`` for each oscillator (E20).

    Parameters
    ----------
    f : Array of shape ``(freq,)``
        Frequencies [Hz].
    f_o : Array of shape ``(period,)``
        Undamped natural frequencies of the oscillators [Hz], ``> 0``.
    zeta : float or scalar Array
        Damping ratio [-], ``> 0``.

    Returns
    -------
    Array of shape ``(period, freq)``
        Squared gain of the pseudo-acceleration response [-].
    """
    fo = f_o[:, None]
    ff = f[None, :]
    return fo**4 / ((fo**2 - ff**2) ** 2 + (2.0 * zeta * fo * ff) ** 2)


def spectral_moments(
    f: Float[Array, " freq"], y2: Float[Array, "*batch freq"], orders: tuple[int, ...]
) -> Float[Array, "*batch order"]:
    """Return ``m_j = 2 int (2 pi f)^j |Y|^2 df`` for each ``j`` in ``orders`` by the trapezoid rule (E4).

    Parameters
    ----------
    f : Array of shape ``(freq,)``
        Uniform one-sided frequency grid [Hz], ``f_0 .. f_max``.
    y2 : Array of shape ``(*batch, freq)``
        Squared amplitude ``|Y(f)|^2``.
    orders : tuple of int
        Moment orders ``j`` (static).

    Returns
    -------
    Array of shape ``(*batch, len(orders))``
        The moments, in the same order as ``orders``.
    """
    w = 2.0 * jnp.pi * f
    cols = [2.0 * jnp.trapezoid(w**j * y2, f, axis=-1) for j in orders]
    return jnp.stack(cols, axis=-1)


def peak_factor_clh(n_e: Float[Array, "*batch"], xi: Float[Array, "*batch"], *, n_nodes: int) -> Float[Array, "*batch"]:
    """Return the peak factor ``sqrt(2) int_0^inf (1 - (1 - xi exp(-z^2))^{N_e}) dz`` (E21).

    The prefactor is ``sqrt(2)`` from Cartwright and Longuet-Higgins (1956) eq (6.8) after the change of variable;
    Boore (2003) eq (29) prints 2, a misprint (R26, see the module docstring).

    Parameters
    ----------
    n_e : Array of shape ``(*batch,)``
        Number of extrema ``N_e >= 1``.
    xi : Array of shape ``(*batch,)``
        ``N_z / N_e``; clamped to ``(0, 1]`` (non-smooth at 1).
    n_nodes : int
        Number of Gauss-Legendre nodes (static).

    Returns
    -------
    Array of shape ``(*batch,)``
        ``y_max / y_rms``.

    Raises
    ------
    Exception
        ``eqx.error_if`` fails at run time if any ``N_e < 1``.
    """
    n_e = eqx.error_if(n_e, n_e < 1.0, "peak_factor_clh: N_e must be at least 1 (E21)")
    xi = jnp.minimum(xi, 1.0)
    dtype = n_e.dtype
    l_u = -math.log(float(np.finfo(dtype).eps) / 2.0)  # -ln(u): the tail below round-off
    z_max = jnp.sqrt(jnp.log(jnp.maximum(n_e * xi, 1.0)) + l_u)
    x, wts = np.polynomial.legendre.leggauss(n_nodes)
    x = jnp.asarray(0.5 * (x + 1.0), dtype)  # nodes in (0, 1), never at z = 0
    wts = jnp.asarray(0.5 * wts, dtype)
    z = z_max[..., None] * x
    integrand = -jnp.expm1(n_e[..., None] * jnp.log1p(-xi[..., None] * jnp.exp(-(z**2))))
    return jnp.sqrt(jnp.asarray(2.0, dtype)) * z_max * jnp.sum(wts * integrand, axis=-1)


class RVTPeak(eqx.Module):
    """RVT peak motion of the Boore point-source model: pseudo-spectral acceleration and PGA (E21).

    Attributes
    ----------
    n_nodes : int
        Gauss-Legendre nodes of the peak factor (static).
    rms_duration : ``"gm"`` or ``"boore_joyner1984"``
        Rms duration option (static).
    f_max : float
        Upper frequency of the moment integrals [Hz] (static); at least the Nyquist of any compared time series.
    n_freq : int
        Number of points of the uniform frequency grid ``0 .. f_max`` (static).
    bj_n, bj_alpha : float or None
        Constants of eq (38); required (not None) for ``"boore_joyner1984"`` and read from the registry by
        :meth:`from_reference`. Never defaulted to a published number.
    """

    n_nodes: int = eqx.field(static=True)
    rms_duration: RmsDuration = eqx.field(static=True)
    f_max: float = eqx.field(static=True)
    n_freq: int = eqx.field(static=True)
    bj_n: float | None = eqx.field(static=True, default=None)
    bj_alpha: float | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.n_freq < 3 or self.n_nodes < 2 or not self.f_max > 0:
            raise ValueError("n_freq >= 3, n_nodes >= 2 and f_max > 0 are required")
        if self.rms_duration == "boore_joyner1984" and (self.bj_n is None or self.bj_alpha is None):
            raise ValueError("rms_duration 'boore_joyner1984' needs bj_n and bj_alpha (use RVTPeak.from_reference)")
        if self.rms_duration not in ("gm", "boore_joyner1984"):
            raise ValueError(f"unknown rms_duration {self.rms_duration!r}")

    @classmethod
    def from_reference(cls, *, n_nodes: int, f_max: float, n_freq: int) -> "RVTPeak":
        """Build the ``"boore_joyner1984"`` variant with ``n`` and ``alpha`` of eq (38) from the registry.

        Raises ``UnverifiedReference`` while ``boore2003_smsim.rms_duration_n`` or ``..._alpha`` is UNVERIFIED.
        """
        from eqhazard.testing.provenance import reference  # lazy: library modules never import testing at top level

        return cls(
            n_nodes=n_nodes,
            rms_duration="boore_joyner1984",
            f_max=f_max,
            n_freq=n_freq,
            bj_n=float(reference("boore2003_smsim.rms_duration_n").value),
            bj_alpha=float(reference("boore2003_smsim.rms_duration_alpha").value),
        )

    def _target(self, params: Any, f: Float[Array, " freq"]) -> Float[Array, " freq"]:
        """Return ``A(f)`` from ``boore_point.target_fas`` (imported lazily, E11)."""
        return import_module("eqhazard.stochastic.boore_point").target_fas(params, f)

    def _peak(
        self,
        f: Float[Array, " freq"],
        y2: Float[Array, "row freq"],
        t_gm: Float[Array, ""],
        t_rms: Float[Array, " row"],
    ) -> Float[Array, " row"]:
        """Return ``PF y_rms`` per row from ``|Y|^2`` (E21)."""
        m = spectral_moments(f, y2, (0, 2, 4))
        m0, m2, m4 = m[..., 0], m[..., 1], m[..., 2]
        n_z = jnp.sqrt(m2 / m0) * t_gm / jnp.pi
        n_e = jnp.sqrt(m4 / m2) * t_gm / jnp.pi
        pf = peak_factor_clh(n_e, n_z / n_e, n_nodes=self.n_nodes)
        return pf * jnp.sqrt(m0 / t_rms)

    def _grid_and_duration(self, params: Any) -> tuple[Float[Array, " freq"], Float[Array, ""]]:
        dtype = jnp.asarray(params.r_km).dtype
        f = jnp.linspace(0.0, self.f_max, self.n_freq, dtype=dtype)
        t_gm = params.duration(params.source.duration_corner(), params.r_km)
        return f, t_gm

    def psa(self, params: Any, periods: Float[Array, " period"], zeta: ScalarF) -> Float[Array, " period"]:
        """Return the RVT pseudo-spectral acceleration [m/s^2] at ``periods`` [s] for damping ``zeta`` (E21).

        Parameters
        ----------
        params : BooreParams
            Model parameters (public fields ``source``, ``duration``, ``r_km`` and the target of ``target_fas``).
        periods : Array of shape ``(period,)``
            Oscillator periods [s], ``> 0``.
        zeta : float or scalar Array
            Damping ratio.

        Returns
        -------
        Array of shape ``(period,)``
            ``PF y_rms`` per period.
        """
        f, t_gm = self._grid_and_duration(params)
        a = self._target(params, f)
        f_o = 1.0 / periods
        y2 = oscillator_gain2(f, f_o, zeta) * a**2
        if self.rms_duration == "gm":
            t_rms = jnp.full_like(f_o, 1.0) * t_gm
        else:
            n, alpha = float(self.bj_n), float(self.bj_alpha)  # type: ignore[arg-type]  # why: checked in __check_init__
            t_o = 1.0 / (2.0 * jnp.pi * zeta * f_o)
            gam = t_gm / t_o
            t_rms = t_gm + t_o * gam**n / (gam**n + alpha)
        return self._peak(f, y2, t_gm, t_rms)

    def pga(self, params: Any) -> Float[Array, ""]:
        """Return the RVT peak ground acceleration [m/s^2]: ``PF sqrt(m_0 / T_gm)`` of the target itself (E21)."""
        f, t_gm = self._grid_and_duration(params)
        a = self._target(params, f)
        return self._peak(f, (a**2)[None, :], t_gm, jnp.reshape(t_gm, (1,)))[0]
