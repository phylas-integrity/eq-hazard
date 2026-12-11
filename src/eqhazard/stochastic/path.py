# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Path effect of the stochastic point-source model: geometric spreading and anelastic attenuation (Boore 2003).

Governing equations (contract phase-08 E8, E9; paper equation numbers)
    Eq (8): ``P(R, f) = Z(R) exp[-pi f R / (Q(f) c_Q)]`` (``E11`` multiplies it into the target spectrum).
    Eq (9), ``E8`` (``PiecewiseSpreading``): ``Z(R) = R0 / R`` for ``R <= R_1`` and
    ``Z(R) = Z(R_j) (R_j / R)^{p_j}`` for ``R_j <= R <= R_{j+1}`` (``R_{n+1}`` infinite), ``n >= 0`` static.
Source reading (mandatory step 0, lesson 6). Boore, D. M. (2003), Pure Appl. Geophys. 160, 635-676, read from the
rendered page 643 (``contracts/verify08/pdf/boore2003.pdf``, PDF page 9; the rendered page is authoritative over the
text layer, which garbles the symbols). Quoted lines relied on:
    "The simplified path effect P is given by the multiplication of the geometrical spreading and Q functions
    P(R, f) = Z(R) exp[-pi f R / Q(f) c_Q]   (8)
    where c_Q is the seismic velocity used in the determination of Q(f), and the geometrical spreading function Z(R)
    is given by a piecewise continuous series of straight lines:
    Z(R) = R0/R (R <= R_1); Z(R_1) (R_1/R)^{p_1} (R_1 <= R <= R_2); ...; Z(R_n) (R_n/R)^{p_n} (R_n <= R)   (9)"
    Page 643: "the attenuation operator is made up of three piecewise-continuous line segments (Fig. 7). The outer
    lines are specified by slopes and intercepts at specified reference frequencies, and the middle line joins the
    outer lines between frequencies ft1 and ft2."
    Page 643, example of eq (9): "For this example, R0 = 1, R1 = 70, p1 = 0.0, R2 = 130, and p2 = 0.5."
    Fig. 7 (rendered p. 645): ordinate ``Q^-1`` against frequency, both axes logarithmic; the low line passes through
    the labelled point ``(fr1, Qr1)`` with "slope = s1", the high line through ``(fr2, Qr2)`` with "slope = s2",
    vertical guides at ``ft1`` and ``ft2`` where the middle line meets the outer lines.
Agreement with the contract. E8 and eq (9) agree exactly (first segment ``R0 / R``, exponent 1 fixed by the paper).
For E9 the paper gives only the picture and the sentence above: an outer line is fixed by a reference point
``(f_r, Q_r)`` and a slope, the middle line joins the outer lines between ``f_t1`` and ``f_t2``. The contract's field
set ``(q, s, f_r)`` per outer line is that parameterization (``q`` is ``Q_r``). One point the paper leaves open and
this module fixes: Fig. 7's slopes ``s1`` and ``s2`` are drawn on the ``Q^-1`` axis; the fields ``s1`` and ``s2`` here
are the exponents of ``Q`` itself, ``Q(f) = q (f / f_r)^s``, so the slope the paper plots is ``-s``; any real
value is accepted. With that convention the single power law of the paper's Table 4 (``Q = 180 f^0.45``,
``c_Q = 3.5 km/s``) is ``power_law_q(q0, eta, c_q)`` with ``s = eta`` and ``f_r = 1 Hz``, and its middle
line coincides with the power law.
There is no ``Q`` floor (the paper has none).
Design accuracy
    Closed form in ``log`` space; round-off only (``gamma_n`` with ``n`` a few tens, ``assert_roundoff``).
AD modes and non-smooth points
    ``jvp`` and ``vjp`` in every field and in ``r_km`` and ``f``. Non-smooth: ``R`` at each hinge ``R_j`` (kink of
    ``Z``), ``f = f_t1`` and ``f = f_t2`` (kinks of ``Q``); ``Z`` and ``Q`` are continuous across them when the lines
    intersect at the transition (``Q`` is continuous at ``f_t1`` and ``f_t2`` by construction of the middle line).
Invariants
    ``Z(R_1) = R0 / R_1``; ``Z`` is continuous in ``R``; ``P(R, 0) = Z(R)`` (no attenuation at zero frequency);
    ``0 < P <= Z`` for positive ``Q``, ``c_Q``.
Provenance behaviour
    Arrays only; carries no ``Motion``.
Validity range
    Hinges strictly increasing and positive, ``R > 0``, ``R0 > 0``; ``q``, ``f_r``, ``f_t``, ``c_Q`` positive and
    ``f_t1 <= f_t2`` (checked at construction where the values are concrete; skipped under tracing).
Known limitations
    One distance per call (vmap for several). The distance is the one the caller means by ``R`` (the paper allows
    hypocentral or closest distance, with a pseudo-depth); this module applies no depth term.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, Float

from eqhazard.core.units import convert_length
from eqhazard.stochastic._components import AbstractPath

__all__ = ["BoorePath", "PiecewiseSpreading", "ThreeSegmentQ", "power_law_q"]


def _concrete(x: Array) -> np.ndarray | None:
    """Return ``x`` as NumPy if it is concrete, else ``None`` (a traced value cannot be checked statically)."""
    return None if isinstance(x, Tracer) else np.asarray(x)


class PiecewiseSpreading(eqx.Module):
    """Final. Geometric spreading ``Z(R)`` of eq (9) (``E8``): ``R0 / R`` up to ``R_1``, then power-law segments.

    Parameters
    ----------
    hinges_km : Array of shape ``(segment,)``
        Hinge distances ``R_1 < .. < R_n`` [km]; the count ``n >= 0`` is static (it is the array shape).
    exponents : Array of shape ``(segment,)``
        ``p_1 .. p_n``, one per hinge (the exponent of the segment that starts at that hinge), dimensionless.
    r_ref_km : Array of shape ``()``
        Reference distance ``R0`` [km] (the same ``R0`` as in the source factor).
    """

    hinges_km: Float[Array, " segment"]
    exponents: Float[Array, " segment"]
    r_ref_km: Float[Array, ""]

    def __check_init__(self) -> None:
        """Reject mismatched counts, non-positive or non-increasing hinges and a non-positive ``R0``.

        Raises
        ------
        ValueError
            If the hinge and exponent counts differ, the hinges are not positive and strictly increasing, or
            ``r_ref_km`` is not positive (checked when the values are concrete).
        """
        if self.hinges_km.shape != self.exponents.shape:
            raise ValueError(
                f"one exponent per hinge required, got {self.hinges_km.shape} hinges "
                f"and {self.exponents.shape} exponents"
            )
        h, r0 = _concrete(self.hinges_km), _concrete(self.r_ref_km)
        if h is not None and h.size and (np.any(h <= 0.0) or np.any(np.diff(h) <= 0.0)):
            raise ValueError(f"hinges must be positive and strictly increasing, got {h.tolist()}")
        if r0 is not None and not r0 > 0.0:
            raise ValueError(f"reference distance must be positive, got {float(r0)}")

    def __call__(self, r_km: Float[Array, ""]) -> Float[Array, ""]:
        """Evaluate ``Z(R)``.

        Parameters
        ----------
        r_km : Array of shape ``()``
            Distance ``R > 0`` [km].

        Returns
        -------
        Array of shape ``()``
            Dimensionless ``Z(R)`` (``R0 / R`` for ``n = 0``).

        Notes
        -----
        Evaluated in ``log`` space: ``ln Z = ln R0 - min(ln R, ln R_1) - sum_j p_j [clip(ln R, ln R_j, ln R_{j+1}) -
        ln R_j]`` with ``R_{n+1}`` infinite, which is eq (9) segment by segment and continuous at the hinges.
        """
        lr = jnp.log(r_km)
        lh = jnp.log(self.hinges_km)
        if lh.shape[0] == 0:
            return jnp.exp(jnp.log(self.r_ref_km) - lr)
        upper = jnp.concatenate([lh[1:], jnp.full((1,), jnp.inf, lh.dtype)])
        run = jnp.minimum(jnp.maximum(lr, lh), upper) - lh  # log length inside each segment j >= 1
        ln_z = jnp.log(self.r_ref_km) - jnp.minimum(lr, lh[0]) - jnp.sum(self.exponents * run)
        return jnp.exp(ln_z)


class ThreeSegmentQ(eqx.Module):
    """Final. Quality factor ``Q(f)`` of Fig. 7 (``E9``): three straight lines in ``(log f, log Q)``.

    Low line ``Q = q1 (f / f_r1)^s1`` for ``f <= f_t1``; high line ``Q = q2 (f / f_r2)^s2`` for ``f >= f_t2``; for
    ``f_t1 < f < f_t2`` the line in ``(log f, log Q)`` joining ``(f_t1, Q_low(f_t1))`` to ``(f_t2, Q_high(f_t2))``.
    The paper's ``(f_r, Q_r)`` reference points are ``(f_r1, q1)`` and ``(f_r2, q2)``; ``s1``, ``s2`` are exponents
    of ``Q`` (the paper plots ``Q^-1``, so its slopes are ``-s``). No floor on ``Q`` (the paper has none).

    Parameters
    ----------
    q1, q2 : Array of shape ``()``
        ``Q`` at the reference frequencies of the low and high line, dimensionless, positive.
    s1, s2 : Array of shape ``()``
        Exponents of ``Q`` on the low and high line, dimensionless.
    f_r1, f_r2 : Array of shape ``()``
        Reference frequencies [Hz], positive.
    f_t1, f_t2 : Array of shape ``()``
        Transition frequencies [Hz], positive, ``f_t1 <= f_t2``.
    c_q : Array of shape ``()``
        Velocity ``c_Q`` used to determine ``Q`` [m/s], positive (``R / c_Q`` in eq (8) is a time).
    """

    q1: Float[Array, ""]
    s1: Float[Array, ""]
    f_r1: Float[Array, ""]
    q2: Float[Array, ""]
    s2: Float[Array, ""]
    f_r2: Float[Array, ""]
    f_t1: Float[Array, ""]
    f_t2: Float[Array, ""]
    c_q: Float[Array, ""]

    def __check_init__(self) -> None:
        """Reject non-positive scales and frequencies and ``f_t1 > f_t2`` (checked when the values are concrete).

        Raises
        ------
        ValueError
            If ``q1``, ``q2``, ``f_r1``, ``f_r2``, ``f_t1``, ``f_t2`` or ``c_q`` is not positive, or ``f_t1 > f_t2``.
        """
        for name in ("q1", "q2", "f_r1", "f_r2", "f_t1", "f_t2", "c_q"):
            v = _concrete(getattr(self, name))
            if v is not None and not v > 0.0:
                raise ValueError(f"{name} must be positive, got {float(v)}")
        t1, t2 = _concrete(self.f_t1), _concrete(self.f_t2)
        if t1 is not None and t2 is not None and t1 > t2:
            raise ValueError(f"f_t1 must not exceed f_t2, got f_t1={float(t1)} and f_t2={float(t2)}")

    def q(self, f: Float[Array, " freq"]) -> Float[Array, " freq"]:
        """Evaluate ``Q(f)``.

        Parameters
        ----------
        f : Array of shape ``(freq,)``
            Frequencies [Hz], ``f >= 0``.

        Returns
        -------
        Array of shape ``(freq,)``
            Dimensionless ``Q(f) > 0``. At ``f = 0`` the low line is evaluated at ``f_t1`` (no log of zero; the
            attenuation factor of eq (8) is 1 there for any ``Q``).

        Notes
        -----
        Everything is computed as ``ln Q`` (``jnp.where`` keeps every branch finite, including the empty middle line
        ``f_t1 = f_t2``) and exponentiated once at the end.
        """
        lf = jnp.log(jnp.where(f > 0.0, f, self.f_t1))
        lt1, lt2 = jnp.log(self.f_t1), jnp.log(self.f_t2)
        ln_low = jnp.log(self.q1) + self.s1 * (lf - jnp.log(self.f_r1))
        ln_high = jnp.log(self.q2) + self.s2 * (lf - jnp.log(self.f_r2))
        at1 = jnp.log(self.q1) + self.s1 * (lt1 - jnp.log(self.f_r1))
        at2 = jnp.log(self.q2) + self.s2 * (lt2 - jnp.log(self.f_r2))
        span = lt2 - lt1
        ln_mid = at1 + (at2 - at1) * (lf - lt1) / jnp.where(span > 0.0, span, jnp.ones_like(span))
        ln_q = jnp.where(lf <= lt1, ln_low, jnp.where(lf >= lt2, ln_high, ln_mid))
        return jnp.exp(ln_q)


def power_law_q(q0: Float[Array, ""], eta: Float[Array, ""], c_q: Float[Array, ""]) -> ThreeSegmentQ:
    """Build the single power law ``Q = q0 f^eta`` (Table 4 form) as a ``ThreeSegmentQ``.

    Parameters
    ----------
    q0 : Array of shape ``()``
        ``Q`` at 1 Hz, positive.
    eta : Array of shape ``()``
        Exponent of the power law (any real value).
    c_q : Array of shape ``()``
        Velocity ``c_Q`` [m/s], positive.

    Returns
    -------
    ThreeSegmentQ
        ``q1 = q2 = q0``, ``s1 = s2 = eta``, ``f_r1 = f_r2 = f_t1 = f_t2 = 1`` Hz (the transition is empty and the
        outer lines coincide, so ``Q`` is the same power law at every frequency).
    """
    one = jnp.ones_like(q0)
    return ThreeSegmentQ(q1=q0, s1=eta, f_r1=one, q2=q0, s2=eta, f_r2=one, f_t1=one, f_t2=one, c_q=c_q)


class BoorePath(AbstractPath):
    """Final. Path effect ``P(R, f) = Z(R) exp[-pi f R / (Q(f) c_Q)]`` of eq (8): ``E8`` times ``E9``.

    Parameters
    ----------
    spreading : PiecewiseSpreading
        Geometric spreading ``Z(R)`` of eq (9), distance in km.
    attenuation : ThreeSegmentQ
        ``Q(f)`` and ``c_Q`` [m/s].
    """

    spreading: PiecewiseSpreading
    attenuation: ThreeSegmentQ

    def __call__(self, f: Float[Array, " freq"], r_km: Float[Array, ""]) -> Float[Array, " freq"]:
        """Evaluate the path factor.

        Parameters
        ----------
        f : Array of shape ``(freq,)``
            Frequencies [Hz], ``f >= 0``.
        r_km : Array of shape ``()``
            Distance ``R > 0`` [km]; converted to metres (``core.units``) for the exponent of eq (8), because
            ``c_Q`` is in m/s.

        Returns
        -------
        Array of shape ``(freq,)``
            Dimensionless ``P(R, f)``; equals ``Z(R)`` at ``f = 0``.
        """
        r_m = convert_length(r_km, "km", "m")
        exponent = -jnp.pi * f * r_m / (self.attenuation.q(f) * self.attenuation.c_q)
        return self.spreading(r_km) * jnp.exp(exponent)
