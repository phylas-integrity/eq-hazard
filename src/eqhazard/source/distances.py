"""Rupture-to-site distances Rrup, Rjb, Rx and Ry0 for planar ruptures (contract phase-04 E2 to E9).

Governing equations (Kaklamanos, Baise and Boore, Earthquake Spectra 27(4), 2011, conventions; rupture frame E1
is in ``eqhazard.source.geometry``)
    E2: site coordinates ``u`` (along strike from P0) and ``t`` (horizontal, positive toward the dip direction),
    differences ``site - P0`` formed first (``geometry.site_coordinates``).
    E3: ``Rx = t`` (positive on the hanging-wall side, reference key ``kaklamanos2011.distance_conventions``).
    E4: ``Ry0 = max(0, -u, u - L)``.
    E5: ``Dt = max(0, -t, t - W cos(delta))`` and ``Rjb = sqrt(Ry0^2 + Dt^2)``.
    E6: ``b_S = t cos(delta) - Ztor sin(delta)``, ``a* = clip(u, 0, L)``, ``b* = clip(b_S, 0, W)`` and
    ``Rrup = sqrt((u - a*)^2 + (t - b* cos(delta))^2 + (Ztor + b* sin(delta))^2)`` (exact closed form: the nearest
    point of the rectangle is the clamp of the in-plane projection because (s, w) is orthonormal).
    E7: ``sqrt_safe(q) = where(q > 0, sqrt(where(q > 0, q, 1)), 0)``.
    E8: a point rupture is ``L = W = 0``; Rx and Ry0 then depend on the nominal strike.
    E9: ordering invariants ``Rjb <= Rrup``, ``Ztor <= Rrup <= sqrt(Rjb^2 + (Ztor + W sin(delta))^2)``,
    ``Ry0 <= Rjb`` and the trace-reversal, mirror and rigid-motion symmetries (tested in
    ``tests/verification/source/test_distances.py``).
Design accuracy
    Squares are only ever taken of differences (E2), so the absolute error of each distance is
    O(u_mach * extent) with ``extent = max(|S - P0|, L, W, Ztor + W)``; about 10 operations on coordinates of that
    size plus a square root (tests use n_ops 32 against an exact SymPy reference).
AD modes and non-smooth points
    Declared modes: ``jvp`` and ``vjp`` in every float input (site x and y, P0, Ztor, strike, dip, length,
    width). No loop, no ``lax.while_loop``. Non-smooth points: Rjb at ``u`` in {0, L} and ``t`` in {0, W cos(delta)}
    (kinks; inside the surface projection Rjb = 0 and its gradient is exactly 0); Ry0 at ``u`` in {0, L}; Rrup at
    the clamp switches ``u`` in {0, L}, ``b_S`` in {0, W} (C1 there, the second derivative jumps) and at
    Rrup = 0 (``Ztor = 0`` and the site on the rupture; E7 subgradient 0). Rx is smooth.
Invariants
    ``Rjb <= Rrup``, ``Ry0 <= Rjb``, ``Rjb == 0`` bitwise inside the projection, ``Rx`` flips sign and ``Ry0`` is
    unchanged under trace reversal, and all four distances are invariant under rigid motion (E9).
Provenance behaviour
    Not applicable: ruptures and distances are not motions, so no ``Provenance`` tag exists. Instead every
    returned quantity is labelled by its definition (this docstring) and the unit km; the provenance of the
    convention is the registry key ``kaklamanos2011.distance_conventions`` (read only in the tests).
Validity range
    Dip in (0, 90] deg, ``Ztor >= 0``, ``L, W >= 0``; not checked on traced input. Local Cartesian km frame only
    (x east, y north, depth down); geographic input is out of scope (R14).
Known limitations
    Planar rectangular ruptures only; point and area sources use ``L = W = 0``, strike 0 and dip 90, for which Rx
    and Ry0 are not physically meaningful.
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from eqhazard.core.interfaces import RuptureContext, RuptureSet
from eqhazard.core.units import convert_angle
from eqhazard.source.geometry import site_coordinates

__all__ = [
    "AD_MODES",
    "NON_SMOOTH",
    "Distances",
    "plane_distances",
    "rupture_context",
    "rupture_distances",
    "sqrt_safe",
]

_ArrayOrFloat = Float[Array, "..."] | float

AD_MODES: frozenset[str] = frozenset({"jvp", "vjp"})
"""Declared differentiation modes of every function here (no scan, no implicit solve, no loop)."""

NON_SMOOTH: tuple[str, ...] = (
    "Rjb kinks at u in {0, L} and t in {0, W cos(dip)}; Rjb = 0 inside the surface projection (gradient exactly 0)",
    "Ry0 kinks at u in {0, L}",
    "Rrup clamp switches at u in {0, L} and b_S in {0, W} (C1, second derivative jumps)",
    "Rrup = 0 (Ztor = 0 and the site on the rupture): E7 subgradient 0",
)
"""Points where a derivative is undefined or discontinuous (the module docstring states them with the equations)."""


class Distances(eqx.Module):
    """Final. The four site-to-rupture distances of E3 to E6, all in km.

    Parameters
    ----------
    rrup : Array of shape ``(*batch,)``
        Closest distance to the rupture surface [km] (E6).
    rjb : Array of shape ``(*batch,)``
        Joyner-Boore distance to the surface projection [km] (E5).
    rx : Array of shape ``(*batch,)``
        Signed strike-normal distance, positive on the hanging-wall side [km] (E3).
    ry0 : Array of shape ``(*batch,)``
        Distance off either end of the rupture along strike, 0 within the strike extent [km] (E4).
    """

    rrup: Float[Array, "..."]
    rjb: Float[Array, "..."]
    rx: Float[Array, "..."]
    ry0: Float[Array, "..."]


def sqrt_safe(q: Float[Array, "..."]) -> Float[Array, "..."]:
    """Return ``sqrt(q)`` for ``q > 0`` and 0 otherwise, with a finite derivative everywhere (E7).

    Parameters
    ----------
    q : Array
        Argument (a sum of squares, so ``q >= 0`` up to round-off).

    Returns
    -------
    Array
        Same shape and dtype as ``q``; the value is exact, the derivative is ``1 / (2 sqrt q)`` for ``q > 0`` and 0
        at and below 0 (the documented subgradient).
    """
    pos = q > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, q, jnp.ones_like(q))), jnp.zeros_like(q))


def plane_distances(
    site_x: _ArrayOrFloat,
    site_y: _ArrayOrFloat,
    x0: _ArrayOrFloat,
    y0: _ArrayOrFloat,
    ztor: _ArrayOrFloat,
    strike: _ArrayOrFloat,
    dip: _ArrayOrFloat,
    length: _ArrayOrFloat,
    width: _ArrayOrFloat,
) -> Distances:
    """Return Rrup, Rjb, Rx and Ry0 of sites for planar ruptures (E2 to E6).

    Parameters
    ----------
    site_x, site_y : Array or float
        Site coordinates in the local frame (x east, y north, depth 0) [km].
    x0, y0, ztor : Array or float
        Start of the top edge ``P0 = (x0, y0, Ztor)`` [km].
    strike, dip : Array or float
        Strike (clockwise from north) and dip [deg].
    length, width : Array or float
        Along-strike length ``L`` and down-dip width ``W`` [km].

    Returns
    -------
    Distances
        ``rrup``, ``rjb``, ``rx``, ``ry0`` [km], with the broadcast shape of the arguments.

    Notes
    -----
    ``u, t`` from E2; ``Rx = t`` (E3); ``Ry0`` by E4; ``Rjb`` by E5; ``Rrup`` by the clamp of E6, whose square
    root is the safe square root of E7. All arguments broadcast against each other.
    """
    u, t = site_coordinates(site_x, site_y, x0, y0, strike)
    delta = convert_angle(jnp.asarray(dip), "deg", "rad")
    cos_d, sin_d = jnp.cos(delta), jnp.sin(delta)
    ln, wd, z = jnp.asarray(length), jnp.asarray(width), jnp.asarray(ztor)
    zero = jnp.zeros_like(u)
    ry0 = jnp.maximum(jnp.maximum(-u, u - ln), zero)  # E4
    d_t = jnp.maximum(jnp.maximum(-t, t - wd * cos_d), zero)  # E5
    rjb = sqrt_safe(ry0 * ry0 + d_t * d_t)
    b_s = t * cos_d - z * sin_d  # E6: in-plane coordinate down dip
    a_star = jnp.clip(u, zero, ln)
    b_star = jnp.clip(b_s, zero, wd)
    da, dh, dz = u - a_star, t - b_star * cos_d, z + b_star * sin_d
    rrup = sqrt_safe(da * da + dh * dh + dz * dz)
    return Distances(rrup=rrup, rjb=rjb, rx=t, ry0=ry0)


def rupture_distances(rset: RuptureSet, sites: Float[Array, "site 2"]) -> Distances:
    """Return the distances of every site to every rupture slot of a rupture set (E2 to E6).

    Parameters
    ----------
    rset : RuptureSet
        Fixed-capacity rupture set; padded slots carry finite geometry (copied from slot 0) and rate 0, so their
        distances are finite and carry finite gradients.
    sites : Array of shape ``(site, 2)``
        Site coordinates ``(x, y)`` in the local frame [km] (depth 0).

    Returns
    -------
    Distances
        Each field has shape ``(site, rupture)`` [km].
    """
    col = lambda v: v[None, :]  # noqa: E731
    return plane_distances(
        sites[:, 0:1],
        sites[:, 1:2],
        col(rset.x0),
        col(rset.y0),
        col(rset.ztor),
        col(rset.strike),
        col(rset.dip),
        col(rset.length),
        col(rset.width),
    )


def rupture_context(rset: RuptureSet, site: Float[Array, " 2"]) -> RuptureContext:
    """Return the scenario context of one site: scenario ``j`` is rupture slot ``j`` (E2 to E6).

    Parameters
    ----------
    rset : RuptureSet
        Fixed-capacity rupture set.
    site : Array of shape ``(2,)``
        Site coordinates ``(x, y)`` [km].

    Returns
    -------
    RuptureContext
        Magnitude, rake, dip, Ztor and width copied from the set; ``rjb``, ``rrup``, ``rx`` from this module
        (``ry0`` is not a field of ``RuptureContext``; use ``rupture_distances``). ``estimated`` is empty: every
        input is given, none is estimated.
    """
    d = rupture_distances(rset, site[None, :])
    return RuptureContext(
        magnitude=rset.magnitude,
        rake=rset.rake,
        dip=rset.dip,
        ztor=rset.ztor,
        width=rset.width,
        rjb=d.rjb[0],
        rrup=d.rrup[0],
        rx=d.rx[0],
    )
