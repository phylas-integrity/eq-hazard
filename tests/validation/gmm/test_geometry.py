"""Test-side planar geometry against hand-derived distances (contract phase-03 4.0, R16).

Law: the closest-point distances of a rectangle in 3-D, evaluated by hand for sites whose nearest feature is known
(the top edge, the plane interior, the bottom edge, a corner). No reference key (definitional geometry).
"""

import math

import jax
import numpy as np
import pytest
from _geometry import Plane, distances, site_at_rrup

from eqhazard.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.validation

PLANE = Plane(dip=30.0, ztor=2.0, width=10.0, length=20.0)
DELTA = math.radians(PLANE.dip)


def _check(site: tuple[float, float], expect: dict[str, float], label: str) -> None:
    got = {k: float(v) for k, v in distances(PLANE, *site).items()}
    for name, want in expect.items():
        assert_roundoff(got[name] - want, scale=max(abs(want), 1.0), n_ops=32, dtype="float64", label=f"{label} {name}")


def test_footwall_site_nearest_to_the_top_edge():
    """Footwall site at x = -3: Rrup = hypot(3, ztor), Rjb = 3, Rx = -3, Ry0 = 0 (nearest point on the top edge)."""
    _check((-3.0, 0.0), {"rrup": math.hypot(3.0, 2.0), "rjb": 3.0, "rx": -3.0, "ry0": 0.0}, "footwall")


def test_hanging_wall_site_over_the_plane_interior():
    """Site over the interior: Rrup is the perpendicular distance ``x sin(dip) + ztor cos(dip)``; Rjb = 0."""
    x = 4.0
    want = x * math.sin(DELTA) + PLANE.ztor * math.cos(DELTA)
    _check((x, 0.0), {"rrup": want, "rjb": 0.0, "rx": x, "ry0": 0.0}, "interior")


def test_site_beyond_the_bottom_edge_and_the_end():
    """Beyond the bottom edge: nearest point is the bottom edge; beyond the end the corner is nearest (3-D hypot)."""
    xb = PLANE.width * math.cos(DELTA)
    zb = PLANE.ztor + PLANE.width * math.sin(DELTA)
    _check((xb + 5.0, 0.0), {"rrup": math.hypot(5.0, zb), "rjb": 5.0, "rx": xb + 5.0, "ry0": 0.0}, "bottom")
    _check((0.0, 13.0), {"rrup": math.hypot(3.0, PLANE.ztor), "rjb": 3.0, "ry0": 3.0}, "end of the top edge")
    _check(
        (xb + 12.0, -14.0),
        {"rrup": math.sqrt(144.0 + 16.0 + zb * zb), "rjb": math.hypot(12.0, 4.0), "ry0": 4.0},
        "corner",
    )


def test_site_at_rrup_returns_the_target_on_both_sides():
    """Bisection hits the target Rrup on each side; targets below the least reachable value raise."""
    for side in ("footwall", "hanging_wall"):
        for target in (2.5, 10.0, 200.0):
            x = site_at_rrup(PLANE, target, side)
            assert_roundoff(
                float(distances(PLANE, x)["rrup"]) - target, scale=target, n_ops=64, dtype="float64", label=side
            )
            assert (x <= 0.0) == (side == "footwall")
    with pytest.raises(ValueError, match="below the least reachable"):
        site_at_rrup(PLANE, 1.0, "footwall")


def test_distances_are_differentiable_with_the_exact_slope():
    """The slope of Rrup in x over the top-edge branch is x / Rrup, over the interior it is sin(dip) (analytic)."""
    g = jax.grad(lambda x: distances(PLANE, x)["rrup"])
    assert_roundoff(float(g(-3.0)) - (-3.0 / math.hypot(3.0, 2.0)), scale=1.0, n_ops=32, dtype="float64", label="top")
    assert_roundoff(float(g(4.0)) - math.sin(DELTA), scale=1.0, n_ops=32, dtype="float64", label="interior")
    assert np.isfinite(float(jax.grad(lambda x: distances(PLANE, x)["rjb"])(-3.0)))
