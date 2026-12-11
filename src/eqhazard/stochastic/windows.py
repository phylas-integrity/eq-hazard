# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Shaping windows of the stochastic method: Saragoni-Hart exponential window and boxcar.

Governing equations (contract phase-08 E13)
    Saragoni-Hart: ``t' = t - t_start``, ``t_eta = f_Tgm T_gm``,
    ``b = -eps ln(eta) / (1 + eps (ln(eps) - 1))``, ``c = b / eps``, ``a = (e / eps)^b``,
    ``w(t') = a (t' / t_eta)^b exp(-c t' / t_eta)`` for ``t' > 0`` and ``w = 0`` for ``t' <= 0``, evaluated on the
    whole grid (no truncation, so ``w`` is smooth in ``T_gm``). Derived: ``w(eps t_eta) = 1`` and
    ``w(t_eta) = eta`` (substitute and simplify; exact in exact arithmetic).
    Boxcar: ``w = 1`` for ``0 < t' <= f_Tgm T_gm``, else 0.
Source reading (mandatory step 0, lesson 6; Boore, D. M. 2003, Pure Appl. Geophys. 160, pp. 652 to 655, eqs (24) to
(28), read from the PDF text layer ``contracts/verify08/pdf/boore2003.txt``)
    p. 652: "The shaping window applied to the noise (Fig. 14b) can be either a box window or a window that gives a
    more realistic shape for the acceleration time series [...]. By studying a number of recorded motions,
    SARAGONI and HART (1974) found that the following function is a good representation of the envelope of
    acceleration time series:" (24) ``w(t; eps, eta, t_eta) = a (t / t_eta)^b exp(-c (t / t_eta))``,
    "where the parameters a, b, and c are determined such that w(t) has a peak with value of unity when
    t = eps x t_eta and w(t) = eta when t = t_eta (see Fig. 15). The equations for a, b, and c follow:"
    (25) ``b = -(eps ln eta) / [1 + eps (ln eps - 1)]``, (26) ``c = b / eps``, (27) ``a = (exp(1) / eps)^b``.
    "As discussed in BOORE (1983), a can also be chosen such that the integral of the square of w(t) equals unity;
    this is appropriate if the spectrum of the windowed noise is not normalized so that it has a mean square
    amplitude of unity." (28) ``t_eta = f_Tgm x T_gm``, "where T_gm is the duration of ground motion. Based on
    SARAGONI and HART (1974), I use eps = 0.2 and eta = 0.05 in applications. I find a good comparison between
    response spectra computed using the box and exponential windows if f_Tgm = 2.0."
    Agreement with the contract: E13 reproduces eqs (24) to (28) exactly. The onset time ``t_start`` (so that the
    window can start after ``t = 0``) is a contract addition, not in the paper (the paper's window starts at 0), and
    ``a`` is the peak-of-unity choice of eq (27), not the unit-integral choice (the generator normalizes the noise
    spectrum instead, E15). The numbers 0.2, 0.05 and 2.0 are never typed here: ``eps``, ``eta`` and ``f_tgm`` are
    fields filled from the ``boore2003_smsim.window_*`` leaves. The boxcar form is the paper's "box window" with the
    same duration ``f_Tgm T_gm``; the paper does not give its formula (contract design decision).
Design accuracy
    Closed-form evaluation: round-off only (a handful of operations, logarithm and exponential).
AD modes and non-smooth points
    ``SaragoniHart``: ``jvp`` and ``vjp`` in ``eps``, ``eta``, ``f_tgm``, ``t_start``, ``T_gm`` and ``t``; non-smooth
    at the onset ``t' = 0`` (the window is 0 there from both sides for ``b > 0`` but its derivative jumps for
    ``b <= 1``; a fixed grid point never equals a traced onset when the test grid is offset by half a sample).
    ``BoxcarWindow``: ``jvp`` and ``vjp`` are defined (zero almost everywhere); non-smooth at the window edges
    in ``f_tgm``, ``T_gm`` and ``t_start`` (the output is piecewise constant in them).
Invariants
    ``0 <= w <= 1`` for Saragoni-Hart with maximum 1 at ``t' = eps t_eta``; the boxcar takes only the values 0 and 1.
Provenance behaviour
    Not applicable (arrays only).
Validity range
    ``0 < eps < 1``, ``0 < eta < 1``, ``f_tgm > 0`` (checked where concrete); ``T_gm > 0``.
Known limitations
    The windows are untruncated on the grid: a window longer than the record is cut by the grid, not rescaled.
"""

import jax.numpy as jnp
from jax.core import Tracer
from jaxtyping import Array, Float

from eqhazard.stochastic._components import AbstractWindow

__all__ = ["BoxcarWindow", "SaragoniHart"]


def _concrete(*values: Array) -> bool:
    """Return True when none of ``values`` is a JAX tracer (the value checks need numbers)."""
    return not any(isinstance(v, Tracer) for v in values)


class SaragoniHart(AbstractWindow):
    """Saragoni-Hart exponential window with unit peak at ``eps t_eta`` and value ``eta`` at ``t_eta`` (E13).

    Attributes
    ----------
    eps : scalar Array
        Fraction of ``t_eta`` at which the window peaks, ``0 < eps < 1``.
    eta : scalar Array
        Window value at ``t_eta``, ``0 < eta < 1``.
    f_tgm : scalar Array
        Ratio ``t_eta / T_gm`` (eq 28), ``> 0``.
    t_start : scalar Array
        Time at which the window starts [s].
    """

    eps: Float[Array, ""]
    eta: Float[Array, ""]
    f_tgm: Float[Array, ""]
    t_start: Float[Array, ""]

    def __check_init__(self) -> None:
        """Validate the fields that are concrete (E13 validity range)."""
        if _concrete(self.eps) and not bool(0 < self.eps < 1):
            raise ValueError(f"eps must lie in (0, 1), got {float(self.eps)}")
        if _concrete(self.eta) and not bool(0 < self.eta < 1):
            raise ValueError(f"eta must lie in (0, 1), got {float(self.eta)}")
        if _concrete(self.f_tgm) and not bool(self.f_tgm > 0):
            raise ValueError(f"f_tgm must be positive, got {float(self.f_tgm)}")

    def shape_constants(self) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
        """Return ``(a, b, c)`` of eqs (25) to (27).

        Returns
        -------
        tuple of three scalar Arrays
            ``a = (e / eps)^b``, ``b = -eps ln(eta) / (1 + eps (ln(eps) - 1))``, ``c = b / eps``.
        """
        b = -self.eps * jnp.log(self.eta) / (1.0 + self.eps * (jnp.log(self.eps) - 1.0))
        c = b / self.eps
        a = jnp.exp(b * (1.0 - jnp.log(self.eps)))  # (e / eps)^b
        return a, b, c

    def __call__(self, t: Float[Array, " time"], t_gm: Float[Array, ""]) -> Float[Array, " time"]:
        """Return ``w(t)`` of E13 on the grid ``t`` [s] for the duration ``t_gm`` [s].

        Parameters
        ----------
        t : Array of shape ``(time,)``
            Time grid [s].
        t_gm : scalar Array
            Ground-motion duration ``T_gm`` [s], ``> 0``.

        Returns
        -------
        Array of shape ``(time,)``
            Window values in ``[0, 1]``; 0 for ``t <= t_start``.
        """
        a, b, c = self.shape_constants()
        tp = t - self.t_start
        t_eta = self.f_tgm * t_gm
        on = tp > 0
        x = jnp.where(on, tp / t_eta, 1.0)  # safe argument: both branches finite
        return jnp.where(on, a * x**b * jnp.exp(-c * x), 0.0)


class BoxcarWindow(AbstractWindow):
    """Box window: 1 for ``0 < t - t_start <= f_Tgm T_gm``, else 0 (E13).

    Attributes
    ----------
    f_tgm : scalar Array
        Ratio of the box length to ``T_gm``, ``> 0``.
    t_start : scalar Array
        Time at which the box starts [s].
    """

    f_tgm: Float[Array, ""]
    t_start: Float[Array, ""]

    def __check_init__(self) -> None:
        """Validate the fields that are concrete (E13 validity range)."""
        if _concrete(self.f_tgm) and not bool(self.f_tgm > 0):
            raise ValueError(f"f_tgm must be positive, got {float(self.f_tgm)}")

    def __call__(self, t: Float[Array, " time"], t_gm: Float[Array, ""]) -> Float[Array, " time"]:
        """Return the box window on the grid ``t`` [s] for the duration ``t_gm`` [s].

        Parameters
        ----------
        t : Array of shape ``(time,)``
            Time grid [s].
        t_gm : scalar Array
            Ground-motion duration ``T_gm`` [s], ``> 0``.

        Returns
        -------
        Array of shape ``(time,)``
            1 inside ``(t_start, t_start + f_tgm T_gm]``, 0 elsewhere (dtype of ``t``).
        """
        tp = t - self.t_start
        return jnp.where((tp > 0) & (tp <= self.f_tgm * t_gm), 1.0, 0.0).astype(t.dtype)
