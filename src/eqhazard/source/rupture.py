"""Rupture-set helpers: construction with masked fill, strike reversal, concatenation, counting.

Governing equations
    E9 (v) trace reversal: ``P0' = P0 + L s`` and ``phi' = mod(phi + 180, 360)``, i.e.
    ``x0' = x0 + L sin(phi)``, ``y0' = y0 + L cos(phi)``; same dip, ``Ztor``, ``L`` and ``W``. The reversed
    rupture is the mirror image of the rupture about the vertical plane through the trace.
Design accuracy
    ``reverse_strike`` applied twice returns the start point to O(u_mach extent) with extent ``max(|x0|, |y0|, L)``.
AD modes and non-smooth points
    All helpers are linear or smooth in the float fields (forward and reverse mode); the strike wrap
    ``mod(. , 360)`` is piecewise linear with derivative 1 away from multiples of 360 (non-smooth there).
Invariants
    Padded slots (``mask`` False) carry ``rate = 0`` exactly and finite geometry copied from the first valid
    slot, so no NaN reaches a gradient (contract conventions).
Provenance behaviour
    Not applicable (ruptures are not motions).
Validity range
    Dip in (0, 90] deg; lengths and widths non-negative [km].
Known limitations
    Capacity is static: ``concat_rupture_sets`` sums the capacities; overflow checks belong to the sources.
    A rupture set with no valid slot copies slot 0.
"""

from collections.abc import Sequence

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from eqhazard.core.interfaces import RuptureSet
from eqhazard.core.units import convert_angle

__all__ = ["concat_rupture_sets", "make_rupture_set", "n_ruptures", "reverse_strike"]

_FLOAT_FIELDS = ("magnitude", "rake", "dip", "ztor", "width", "strike", "length", "x0", "y0")
_HALF_TURN = 180.0  # structural: strike reversal
_FULL_TURN = 360.0  # structural: strike wrap


def make_rupture_set(
    *,
    magnitude: Float[Array, " rupture"],
    rake: Float[Array, " rupture"],
    dip: Float[Array, " rupture"],
    ztor: Float[Array, " rupture"],
    width: Float[Array, " rupture"],
    rate: Float[Array, " rupture"],
    mask: Bool[Array, " rupture"],
    strike: Float[Array, " rupture"],
    length: Float[Array, " rupture"],
    x0: Float[Array, " rupture"],
    y0: Float[Array, " rupture"],
) -> RuptureSet:
    """Build a ``RuptureSet`` with the padded-slot convention applied.

    Parameters
    ----------
    magnitude, rake, dip, ztor, width, strike, length, x0, y0 : Array of shape ``(rupture,)``
        Rupture parameters (units as in ``RuptureSet``).
    rate : Array of shape ``(rupture,)``
        Annual rate [1/yr].
    mask : Array of bool, shape ``(rupture,)``
        True for populated slots.

    Returns
    -------
    RuptureSet
        Padded slots (``mask`` False) carry ``rate = 0`` and every other field copied from the first valid slot
        (slot 0 if none is valid), so that padded geometry is finite.

    Raises
    ------
    ValueError
        If the shapes differ or ``mask`` is not boolean (``RuptureSet.__check_init__``).
    """
    first = jnp.argmax(mask)
    given = {
        "magnitude": magnitude,
        "rake": rake,
        "dip": dip,
        "ztor": ztor,
        "width": width,
        "strike": strike,
        "length": length,
        "x0": x0,
        "y0": y0,
    }
    filled = {name: jnp.where(mask, arr, arr[first]) for name, arr in given.items()}
    rate_f = jnp.where(mask, rate, jnp.zeros_like(rate))
    return RuptureSet(
        magnitude=filled["magnitude"],
        rake=filled["rake"],
        dip=filled["dip"],
        ztor=filled["ztor"],
        width=filled["width"],
        rate=rate_f,
        mask=mask,
        strike=filled["strike"],
        length=filled["length"],
        x0=filled["x0"],
        y0=filled["y0"],
    )


def reverse_strike(rset: RuptureSet) -> RuptureSet:
    """Return the trace-reversed rupture set of E9 (v).

    Parameters
    ----------
    rset : RuptureSet
        Input ruptures.

    Returns
    -------
    RuptureSet
        ``x0 + L sin(phi)``, ``y0 + L cos(phi)``, ``mod(phi + 180, 360)``; every other field unchanged.
    """
    phi = convert_angle(rset.strike, "deg", "rad")
    return RuptureSet(
        magnitude=rset.magnitude,
        rake=rset.rake,
        dip=rset.dip,
        ztor=rset.ztor,
        width=rset.width,
        rate=rset.rate,
        mask=rset.mask,
        strike=jnp.mod(rset.strike + _HALF_TURN, _FULL_TURN),
        length=rset.length,
        x0=rset.x0 + rset.length * jnp.sin(phi),
        y0=rset.y0 + rset.length * jnp.cos(phi),
    )


def concat_rupture_sets(rsets: Sequence[RuptureSet]) -> RuptureSet:
    """Concatenate rupture sets along the rupture axis (capacities add).

    Parameters
    ----------
    rsets : sequence of RuptureSet
        At least one set.

    Returns
    -------
    RuptureSet
        Fields concatenated in order.

    Raises
    ------
    ValueError
        For an empty sequence.
    """
    if len(rsets) == 0:
        raise ValueError("concat_rupture_sets needs at least one rupture set")
    names = (*_FLOAT_FIELDS, "rate")
    cat = {n: jnp.concatenate([getattr(r, n) for r in rsets]) for n in names}
    return RuptureSet(mask=jnp.concatenate([r.mask for r in rsets]), **cat)


def n_ruptures(rset: RuptureSet) -> Int[Array, ""]:
    """Return the number of populated slots (``mask`` True).

    Parameters
    ----------
    rset : RuptureSet
        Rupture set.

    Returns
    -------
    Array
        Integer scalar.
    """
    return jnp.sum(rset.mask.astype(jnp.int32))
