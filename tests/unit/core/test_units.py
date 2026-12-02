"""Unit conversions (eqhazard.core.units); the g conversion is lazy and raises while UNVERIFIED."""

import jax.numpy as jnp
import pytest

from eqhazard.core import units
from eqhazard.testing import provenance as prov
from eqhazard.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit


def test_standard_gravity_raises_while_unverified():
    """standard_gravity() reads reference('standard_gravity'), UNVERIFIED in Phase 0, so it raises."""
    with pytest.raises(prov.UnverifiedReference, match="standard_gravity"):
        units.standard_gravity()


def test_g_conversion_raises_while_unverified():
    """Any conversion involving g raises UnverifiedReference (no typed constant exists in the code)."""
    with pytest.raises(prov.UnverifiedReference):
        units.convert_acceleration(jnp.ones(3), "g", "m/s^2")
    with pytest.raises(prov.UnverifiedReference):
        units.convert_acceleration(jnp.ones(3), "g", "g")


def test_internal_unit_convention():
    """The internal convention is m/s^2 and g is among the accepted external units."""
    assert units.ACC_UNITS == "m/s^2"
    assert "g" in units.ACCELERATION_UNITS


def test_cm_per_s2_roundtrip_is_exact_si_prefix():
    """cm/s^2 -> m/s^2 divides by 100 (SI prefix) and round-trips to round-off."""
    a = jnp.asarray([1.0, -250.0, 3.5])
    m = units.convert_acceleration(a, "cm/s^2", "m/s^2")
    assert_array_roundoff(m, a / 100.0, n_ops=2, dtype=a.dtype, label="cm->m")
    back = units.convert_acceleration(m, "m/s^2", "cm/s^2")
    assert_array_roundoff(back, a, n_ops=4, dtype=a.dtype, label="roundtrip")


def test_identity_and_unknown_units():
    """Same-unit conversion returns the input; unknown names raise ValueError."""
    a = jnp.ones(2)
    assert units.convert_acceleration(a, "m/s^2", "m/s^2") is a
    with pytest.raises(ValueError, match="unknown acceleration unit"):
        units.convert_acceleration(a, "ft/s^2", "m/s^2")
    with pytest.raises(ValueError, match="unknown acceleration unit"):
        units.convert_acceleration(a, "ft/s^2", "ft/s^2")


def test_g_conversion_with_stubbed_registry(monkeypatch):
    """With a stubbed registry (value 2.0 is a stand-in, not physical) g converts by multiplication."""
    stub = prov.Reference("standard_gravity", 2.0, 0.0, "published", "m/s^2", "stub", "stub", "stub")
    monkeypatch.setattr(prov, "reference", lambda key: stub)
    a = jnp.asarray([1.0, 2.0])
    to_ms2 = units.convert_acceleration(a, "g", "m/s^2")
    assert_array_roundoff(to_ms2, 2.0 * a, n_ops=2, dtype=a.dtype, label="g->m/s2")
    assert_array_roundoff(units.convert_acceleration(to_ms2, "m/s^2", "g"), a, n_ops=2, dtype=a.dtype, label="back")
    assert units.standard_gravity() == 2.0


def test_length_conversion():
    """Km <-> m multiplies or divides by 1000; unknown units raise."""
    x = jnp.asarray([0.5, 12.0])
    assert_array_roundoff(units.convert_length(x, "km", "m"), 1000.0 * x, n_ops=2, dtype=x.dtype, label="km->m")
    assert_array_roundoff(units.convert_length(1000.0 * x, "m", "km"), x, n_ops=2, dtype=x.dtype, label="m->km")
    assert units.convert_length(x, "km", "km") is x
    with pytest.raises(ValueError, match="unknown length unit"):
        units.convert_length(x, "mi", "km")
