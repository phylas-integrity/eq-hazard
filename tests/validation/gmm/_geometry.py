"""Planar-rupture geometry written once for the Phase 03 validation and AD tests (contract phase-03 4.0, R16).

Test data, not a reference value: the rectangle sizes and site offsets chosen by the callers are test design
choices. The distances follow the definitions printed in the reports (ASK14 report 2013/04 and CY14 report
2013/07, predictor definitions):

* Rrup: closest distance to the rupture plane (a rectangle), km.
* Rjb: closest distance to the surface projection of the rupture, km.
* Rx: horizontal distance from the top edge of the rupture, measured perpendicular to the strike, positive over
  the hanging wall (down-dip side), km.
* Ry0: horizontal distance off the end of the rupture measured parallel to the strike, 0 inside the strike
  extent, km.

Coordinates: strike along ``y``, the surface trace of the top edge is ``x = 0``, the plane dips toward ``+x`` at
``dip`` degrees. Depth ``z`` is positive down and the site is at ``(x, y, 0)``. The plane is the rectangle
``P(a, y') = (a cos dip, y', ztor + a sin dip)`` with ``0 <= a <= width`` (down-dip distance) and
``|y'| <= length / 2``. The axes ``a`` and ``y'`` are orthogonal, so the closest point of the rectangle to any
point is found by clamping the two coordinates separately: the Rrup below is exact, not an approximation.

All functions use ``jax.numpy`` and ``jnp.deg2rad`` so they can be differentiated (the AD tests use them).
"""

import dataclasses
from typing import Any

import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class Plane:
    """A planar rupture: ``dip`` [deg], ``ztor`` [km], ``width`` [km], ``length`` [km]."""

    dip: float
    ztor: float
    width: float
    length: float


def distances(plane: Plane, x: Any, y: Any = 0.0) -> dict[str, Any]:
    """Return ``rrup``, ``rjb``, ``rx`` and ``ry0`` [km] of the sites ``(x, y)`` (arrays broadcast together)."""
    x = jnp.asarray(x)
    y = jnp.asarray(y) + jnp.zeros_like(x)
    delta = jnp.deg2rad(plane.dip)
    cos_d, sin_d = jnp.cos(delta), jnp.sin(delta)
    half = plane.length / 2
    a_star = jnp.clip(x * cos_d - plane.ztor * sin_d, 0.0, plane.width)
    y_star = jnp.clip(y, -half, half)
    rrup = jnp.sqrt((x - a_star * cos_d) ** 2 + (y - y_star) ** 2 + (plane.ztor + a_star * sin_d) ** 2)
    x_max = plane.width * cos_d
    dx = jnp.maximum(jnp.maximum(x - x_max, -x), 0.0)
    ry0 = jnp.maximum(jnp.abs(y) - half, 0.0)
    rjb = jnp.sqrt(dx * dx + ry0 * ry0)
    return {"rrup": rrup, "rjb": rjb, "rx": x, "ry0": ry0}


def site_at_rrup(plane: Plane, target: float, side: str) -> float:
    """Return the offset ``x`` on the line ``y = 0`` where Rrup equals ``target`` [km], by bisection.

    ``side`` is ``"footwall"`` (``x <= 0``; Rrup decreases to ``ztor`` at the trace, so ``target >= ztor`` is
    required) or ``"hanging_wall"`` (``x`` beyond the position of least Rrup, ``ztor tan(dip)``, where Rrup
    increases monotonically: the distance of a point to a convex set is convex along a line and this branch is past
    its minimum; ``target`` must be at least that minimum ``ztor cos(dip)``). Raises ValueError otherwise.
    """
    import math

    delta = math.radians(plane.dip)
    if side == "footwall":
        lo, hi = -2.0 * target - 2.0 * plane.ztor, 0.0
        floor = plane.ztor
    elif side == "hanging_wall":
        lo = plane.ztor * math.tan(delta) if plane.dip < 89.0 else 0.0
        hi = lo + 2.0 * target + 2.0 * plane.width
        floor = plane.ztor * math.cos(delta)
    else:
        raise ValueError(f"side must be 'footwall' or 'hanging_wall', got {side!r}")
    if target < floor:
        raise ValueError(f"target Rrup {target} km is below the least reachable value {floor} km on the {side}")

    cos_d, sin_d = math.cos(delta), math.sin(delta)

    def rrup(x: float) -> float:
        # the Rrup formula of ``distances`` in plain floats (the bisection calls it hundreds of times)
        a_star = min(max(x * cos_d - plane.ztor * sin_d, 0.0), plane.width)
        return math.sqrt((x - a_star * cos_d) ** 2 + (plane.ztor + a_star * sin_d) ** 2)

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        below = rrup(mid) < target
        if below == (side == "hanging_wall"):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
