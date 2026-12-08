"""IF-04b: angle, mm, area and moment conversions and the moment magnitude functions of ``eqhazard.core.units``.

Equations: contract phase-04 E11 (Hanks and Kanamori printed form M = k log10 M0 - c, M0 in dyne cm) and the SI and
CGS unit definitions (1 km = 10^3 m, 1 mm = 10^-3 m, 1 dyne = 10^-5 N, 1 cm = 10^-2 m; the prefix exponents are named
in comments so no literal factor is typed). Reference keys: ``hanks_kanamori1979.slope`` and ``.offset``; every test
below runs on a stubbed registry (test design values, labelled) and none reads an UNVERIFIED key. The two tests that
compare against the printed quote are held out until the keys are VERIFIED (DECISIONS-04 item 2).
"""

import math
from decimal import Decimal

import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest

from eqhazard.core import units
from eqhazard.testing import provenance as prov
from eqhazard.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

# Test design parameters for the stubbed Hanks-Kanamori entry: arbitrary, deliberately not the printed constants.
_STUB_K = 1.25
_STUB_C = 4.5
_KM_EXP = 3  # metres per kilometre is 10^3
_MM_EXP = -3  # metres per millimetre is 10^-3
_DYNE_CM_EXP = -5 + -2  # newton per dyne is 10^-5, metre per centimetre is 10^-2


def _stub_registry(monkeypatch):
    def fake(key: str):
        value = {"hanks_kanamori1979.slope": _STUB_K, "hanks_kanamori1979.offset": _STUB_C}[key]
        return prov.Reference(key, value, 0.0, "defined", "", "stub", "stub", "stub")

    monkeypatch.setattr(prov, "reference", fake)


def test_unit_tuples_and_membership():
    """The new unit tuples exist, with the spellings shared with Phase 08."""
    assert units.ANGLE_UNITS == ("deg", "rad")
    assert "mm" in units.LENGTH_UNITS
    assert units.AREA_UNITS == ("km^2", "m^2")
    assert units.MOMENT_UNITS == ("N*m", "dyne*cm")


def test_angle_conversion():
    """Deg -> rad multiplies by pi/180 and the round trip is the identity to round-off."""
    deg = jnp.asarray([0.0, 30.0, 90.0, 180.0, -45.0])
    rad = units.convert_angle(deg, "deg", "rad")
    expected = np.asarray([0.0, 1 / 6, 1 / 2, 1.0, -1 / 4]) * math.pi
    assert_array_roundoff(rad, expected, n_ops=4, dtype=deg.dtype, label="deg->rad")
    assert_array_roundoff(units.convert_angle(rad, "rad", "deg"), deg, n_ops=8, dtype=deg.dtype, label="rad->deg")
    assert units.convert_angle(deg, "deg", "deg") is deg
    with pytest.raises(ValueError, match="unknown angle unit"):
        units.convert_angle(deg, "grad", "rad")


def test_length_millimetre():
    """Mm <-> m and mm <-> km use the SI prefixes (10^-3 and 10^3 per step); km <-> m is unchanged."""
    x = jnp.asarray([0.5, 12.0, 250.0])
    f = float(Decimal(10) ** _KM_EXP)
    g = float(Decimal(10) ** _MM_EXP)
    assert_array_roundoff(units.convert_length(x, "mm", "m"), x * g, n_ops=2, dtype=x.dtype, label="mm->m")
    assert_array_roundoff(units.convert_length(x, "m", "mm"), x / g, n_ops=2, dtype=x.dtype, label="m->mm")
    assert_array_roundoff(units.convert_length(x, "km", "mm"), x * f * f, n_ops=4, dtype=x.dtype, label="km->mm")
    assert_array_roundoff(units.convert_length(x, "mm", "km"), x * g * g, n_ops=4, dtype=x.dtype, label="mm->km")
    assert_array_roundoff(units.convert_length(x, "km", "m"), x * f, n_ops=2, dtype=x.dtype, label="km->m")
    assert units.convert_length(x, "mm", "mm") is x


def test_area_conversion():
    """Km^2 -> m^2 multiplies by (10^3)^2; the round trip is the identity to round-off."""
    a = jnp.asarray([0.25, 3.0, 1200.0])
    factor = float(Decimal(10) ** (2 * _KM_EXP))
    assert_array_roundoff(units.convert_area(a, "km^2", "m^2"), a * factor, n_ops=2, dtype=a.dtype, label="km2->m2")
    back = units.convert_area(units.convert_area(a, "km^2", "m^2"), "m^2", "km^2")
    assert_array_roundoff(back, a, n_ops=4, dtype=a.dtype, label="area roundtrip")
    assert units.convert_area(a, "m^2", "m^2") is a
    with pytest.raises(ValueError, match="unknown area unit"):
        units.convert_area(a, "ha", "m^2")


def test_moment_conversion_is_cgs_definition():
    """Dyne cm -> N m multiplies by 10^-7 (10^-5 N per dyne times 10^-2 m per cm), exactly as a division by 10^7."""
    m0 = jnp.asarray([1.0, 3.5, 2.0e20])
    n_m = units.convert_moment(m0, "dyne*cm", "N*m")
    expected = np.asarray([float(Decimal(v) * Decimal(10) ** _DYNE_CM_EXP) for v in (1.0, 3.5, 2.0e20)])
    assert_array_roundoff(n_m, expected, n_ops=2, dtype=m0.dtype, label="dyne*cm->N*m")
    back = units.convert_moment(n_m, "N*m", "dyne*cm")
    assert_array_roundoff(back, m0, n_ops=4, dtype=m0.dtype, label="moment roundtrip")
    assert units.convert_moment(m0, "N*m", "N*m") is m0
    with pytest.raises(ValueError, match="unknown moment unit"):
        units.convert_moment(m0, "erg", "N*m")


def test_conversions_keep_float32_dtype():
    """The new conversions are dtype-generic: a float32 input gives a float32 output."""
    x = jnp.ones(3, jnp.float32)
    assert units.convert_angle(x, "deg", "rad").dtype == jnp.float32
    assert units.convert_area(x, "km^2", "m^2").dtype == jnp.float32
    assert units.convert_moment(x, "dyne*cm", "N*m").dtype == jnp.float32
    assert units.convert_length(x, "km", "mm").dtype == jnp.float32


# ---------------------------------------------------------------------------------------------------------
# Moment magnitude (E11): structural tests on a stubbed registry, and the UNVERIFIED behaviour
# ---------------------------------------------------------------------------------------------------------
def test_moment_functions_raise_while_unverified(monkeypatch):
    """With the real registry (leaves not VERIFIED) every moment magnitude function raises UnverifiedReference."""
    # Stub an UNVERIFIED registry so the test stays valid after the keys are verified.
    monkeypatch.setattr(prov, "_load", lambda: {"hanks_kanamori1979": {"status": "UNVERIFIED"}})
    with pytest.raises(prov.UnverifiedReference, match="hanks_kanamori1979"):
        units.moment_magnitude_constants()
    with pytest.raises(prov.UnverifiedReference):
        units.moment_from_magnitude(jnp.asarray(6.0))
    with pytest.raises(prov.UnverifiedReference):
        units.magnitude_from_moment(jnp.asarray(1.0))


def test_moment_magnitude_constants_read_registry_keys(monkeypatch):
    """The constants are the two registry leaves, returned as (k, c) floats."""
    _stub_registry(monkeypatch)
    assert units.moment_magnitude_constants() == (_STUB_K, _STUB_C)


def test_moment_from_magnitude_formula(monkeypatch):
    """M0[N m] = 10^((M + c) / k) dyne cm converted to N m (E11), against mpmath at 50 digits (stub k, c)."""
    _stub_registry(monkeypatch)
    mags = jnp.asarray([3.0, 5.5, 7.25, 9.0])
    got = np.asarray(units.moment_from_magnitude(mags))
    mpmath.mp.dps = 50
    scale = mpmath.mpf(10) ** _DYNE_CM_EXP
    expected = np.asarray(
        [
            float(mpmath.mpf(10) ** ((mpmath.mpf(float(m)) + mpmath.mpf(_STUB_C)) / mpmath.mpf(_STUB_K)) * scale)
            for m in mags
        ]
    )
    for g, e, m in zip(got, expected, mags.tolist(), strict=True):
        x = (m + _STUB_C) / _STUB_K * math.log(10)
        assert_roundoff(
            abs(g - e), scale=abs(e), n_ops=8 + 4 * math.ceil(x), dtype=mags.dtype, label=f"M0(M={m}) stub k,c"
        )


def test_magnitude_moment_roundtrip(monkeypatch):
    """magnitude_from_moment inverts moment_from_magnitude to round-off."""
    _stub_registry(monkeypatch)
    mags = jnp.linspace(3.0, 9.0, 13)
    back = units.magnitude_from_moment(units.moment_from_magnitude(mags))
    assert_array_roundoff(back, mags, n_ops=16, dtype=mags.dtype, label="M -> M0 -> M, 13 magnitudes")


def test_moment_from_magnitude_is_increasing_and_differentiable(monkeypatch):
    """M0 increases with M; d ln M0 / dM = ln(10) / k (stub k) by reverse mode, to round-off."""
    _stub_registry(monkeypatch)
    mags = jnp.linspace(4.0, 8.0, 9)
    m0 = units.moment_from_magnitude(mags)
    assert bool(jnp.all(jnp.diff(m0) > 0))
    g = jax.vmap(jax.grad(units.moment_from_magnitude))(mags)
    assert_array_roundoff(
        g / m0, jnp.full_like(mags, math.log(10) / _STUB_K), n_ops=8, dtype=mags.dtype, label="dlnM0/dM"
    )


def test_moment_from_magnitude_mutant_fails(monkeypatch):
    """A wrong implementation (offset sign flipped) fails the formula comparison of the same test."""
    _stub_registry(monkeypatch)
    m = 6.0
    wrong = float(units.convert_moment(jnp.asarray(10.0 ** ((m - _STUB_C) / _STUB_K)), "dyne*cm", "N*m"))
    right = float(units.moment_from_magnitude(jnp.asarray(m)))
    with pytest.raises(ToleranceError):
        assert_roundoff(abs(wrong - right), scale=right, n_ops=16, dtype=np.float64, label="mutant offset sign")
