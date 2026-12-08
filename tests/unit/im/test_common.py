"""Shared IM helpers (contract phase-02 section 2.8): units set, motion check, entry names, assembly, smoke pair.

Law: IMVector layout (kind-major, then component, then period) and IR-1 unit set. No reference key.
"""

import jax.numpy as jnp
import pytest

from eqhazard.core import units
from eqhazard.core.interfaces import IMVector
from eqhazard.im import _common
from eqhazard.testing.motions import harmonic

pytestmark = pytest.mark.unit


def test_im_units_are_the_ir1_members():
    """IM_UNITS is built from the units module sets, never typed: acceleration, velocity, length, time."""
    assert (
        units.ACCELERATION_UNITS[0],
        *units.VELOCITY_UNITS,
        units.LENGTH_UNITS[1],
        units.TIME_UNITS[0],
    ) == _common.IM_UNITS
    assert len(set(_common.IM_UNITS)) == len(_common.IM_UNITS) == 4


def test_check_im_motion_accepts_and_returns_same_object():
    """A valid m/s^2 record is returned unchanged."""
    m = harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=64)
    assert _common.check_im_motion(m) is m


def test_check_im_motion_rejects_wrong_units():
    """A record in g (or cm/s^2) is refused with ValueError naming the unit."""
    m = harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=64)
    bad = m.__class__.create(m.acc, 0.01, provenance=m.provenance, source=m.source, units="cm/s^2")
    with pytest.raises(ValueError, match="cm/s"):
        _common.check_im_motion(bad)


def test_check_im_motion_rejects_short_record():
    """n_valid < 2 (concrete) raises ValueError: one sample defines no piecewise-linear segment."""
    m = harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=64)
    short = m.__class__.create(
        m.acc, 0.01, provenance=m.provenance, source=m.source, units=m.units, n_valid=jnp.asarray(1)
    )
    with pytest.raises(ValueError, match="n_valid"):
        _common.check_im_motion(short)


def test_entry_names_kind_major_then_component():
    """Names are '<kind>:<component>' kind-major; n_periods repeats each name consecutively."""
    assert _common.entry_names(("PSA", "SD"), ("H1", "H2")) == ("PSA:H1", "PSA:H2", "SD:H1", "SD:H2")


def test_entry_names_repeat_per_period():
    """With n_periods = 2 every name appears twice in a row (kind, component, period order)."""
    assert _common.entry_names(("PSA",), ("H1", "V"), n_periods=2) == ("PSA:H1", "PSA:H1", "PSA:V", "PSA:V")


def test_entry_names_invalid_raises():
    """Empty or duplicate kinds and components, and n_periods < 1, raise ValueError."""
    for kinds, comps, n in [((), ("H1",), 1), (("A", "A"), ("H1",), 1), (("A",), (), 1), (("A",), ("H1", "H1"), 1)]:
        with pytest.raises(ValueError, match="non-empty and unique"):
            _common.entry_names(kinds, comps, n_periods=n)
    with pytest.raises(ValueError, match="n_periods"):
        _common.entry_names(("A",), ("H1",), n_periods=0)


def test_assemble_builds_imvector():
    """Assemble returns an IMVector with the given values, periods, names, units and degrees."""
    values = jnp.arange(6.0).reshape(2, 3)
    periods = jnp.asarray([0.0, 0.5, 1.0])
    out = _common.assemble(values, periods, ("a", "b", "c"), ("m/s", "m/s^2", "s"), (1, 2, 0))
    assert isinstance(out, IMVector)
    assert out.values is values
    assert out.names == ("a", "b", "c")
    assert out.degrees == (1, 2, 0)


def test_assemble_rejects_unit_outside_im_units():
    """A unit outside IM_UNITS (for example 'g' or '%') is refused."""
    with pytest.raises(ValueError, match="unit"):
        _common.assemble(jnp.ones((1, 1)), jnp.zeros(1), ("a",), ("g",), (1,))


def test_assemble_rejects_length_mismatch():
    """Names, units and degrees must match the entry axis (periods are checked by the jaxtyping entry dim)."""
    with pytest.raises(ValueError, match="names, units and degrees"):
        _common.assemble(jnp.ones((1, 2)), jnp.zeros(2), ("a",), ("m", "m"), (1, 1))


def test_smoke_pair_shape_and_components():
    """The shared smoke motion has two components, capacity 600 at dt 0.01, units m/s^2; periods are the design set."""
    m, periods, damping = _common.smoke_pair()
    assert m.acc.shape == (2, 600)
    assert m.units == "m/s^2"
    assert len(m.components) == 2
    assert periods.shape == (4,)
    assert float(damping) > 0.0
