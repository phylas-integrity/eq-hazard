"""The band machinery of ``test_developer_checks`` on verified data (contract phase-03 5.2, R13), not blocked.

Laws: (1) ``half_unit`` is half a unit in the last printed digit of the cell text; (2) the first-order coefficient
band ``sum_j |d ln Y / d c_j| h(c_j)`` equals the change of ``ln Y`` when every coefficient is moved by
``t h(c_j) sign(d/dc_j)`` as ``t -> 0``: the remainder ``|dlnY(t) - t S|`` has Taylor slope 2
(``assert_taylor_slopes``),
and the change itself has slope 1, so the sensitivity sum is not off by a factor. Reference keys: the five model
containers (coefficient tables read through the model constructors).
"""

import jax.numpy as jnp
import numpy as np
import pytest
from _checks import _tables, coefficient_sensitivity_band, half_unit, shifted_by_half_units
from _geometry import Plane, distances

from eqhazard import registry
from eqhazard.core import units
from eqhazard.core.interfaces import IMSpec, RuptureContext, SiteContext
from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import (
    ORDER_SLACK,
    assert_roundoff,
    assert_taylor_slopes,
    observed_order,
    roundoff_atol,
)

pytestmark = [pytest.mark.validation, *reference_marks("ask14", "bssa14", "cb14", "cy14", "i14")]


@pytest.mark.parametrize(
    ("text", "half"),
    [
        ("0.01", 0.005),
        ("0.587", 0.0005),
        ("-1.47", 0.005),
        ("660.0", 0.05),
        ("50", 0.5),
        ("1.5e-3", 5e-5),
        ("2E+2", 50.0),
    ],
)
def test_half_unit_is_half_the_last_printed_digit(text, half):
    """The unit of the last printed digit: decimals counted in the mantissa, the exponent shifts it."""
    assert_roundoff(half_unit(text) - half, scale=half, n_ops=4, dtype="float64", label=f"half unit of {text}")
    assert half_unit("nan") == 0.0
    assert half_unit("") == 0.0


def _scenario():
    plane = Plane(45.0, 1.0, 12.0, 40.0)
    d = distances(plane, jnp.asarray([20.0]))
    one = jnp.ones(1)
    rupture = RuptureContext(
        magnitude=6.5 * one,
        rake=90.0 * one,
        dip=45.0 * one,
        ztor=one,
        width=12.0 * one,
        rjb=d["rjb"],
        rrup=d["rrup"],
        rx=d["rx"],
        ry0=d["ry0"],
    )
    return rupture, SiteContext(vs30=500.0 * one, vs30_measured=jnp.ones(1, dtype=bool))


LINEAR_IN_COEFFICIENTS = {"i14"}


@pytest.mark.parametrize("k", ["ask14", "bssa14", "cb14", "cy14", "i14"])
def test_coefficient_band_equals_the_first_order_change(k):
    """The sensitivity sum S equals ``d/dt lnY(c + t h sign(g))`` at t = 0 (Taylor slopes 1 and 2 in ``t``)."""
    entry = next(e for e in registry.select(family="gmm") if e.metadata.key == f"gmm.ngaw2.{k}")
    model = entry.factory()
    rupture, site = _scenario()
    table = next(iter(_tables(model).values()))
    period = float(table.periods[int(np.argmin(np.abs(np.asarray(table.periods) - 0.2)))])
    im = IMSpec(periods=jnp.asarray([period]), damping=jnp.asarray(0.05))
    shift = units.ln_acceleration_shift("g", "m/s^2")

    def ln_y(m):
        return m.predict(rupture, site, im).mean_ln[0, 0] - shift

    s, grads = coefficient_sensitivity_band(model, ln_y)
    assert s > 0
    base = float(ln_y(model))
    ts = [2.0**-j for j in range(1, 7)]
    r0, r1 = [], []
    for t in ts:
        change = float(ln_y(shifted_by_half_units(model, grads, t))) - base
        r0.append(abs(change))
        r1.append(abs(change - t * s))
    # the change over the t = 1 perturbation is of the order of the band; scale is |lnY|
    if k in LINEAR_IN_COEFFICIENTS:
        # I14: ln Y is linear in its alphas, betas, xi, gamma and phi at a tabulated period (w = 0 or 1), so the
        # first-order change is exact and the remainder is round-off.
        assert max(r1) <= 100 * roundoff_atol(1, abs(base), "float64"), r1
        assert abs(observed_order(ts, r0)[0] - 1) <= ORDER_SLACK
        return
    assert_taylor_slopes(ts, r0, r1, scale=abs(base), dtype="float64", label=f"{k} coefficient band")
