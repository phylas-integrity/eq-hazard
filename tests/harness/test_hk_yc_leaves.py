"""Printed-form checks of the Hanks-Kanamori (1979) and Youngs-Coppersmith (1985) registry leaves.

Exact arithmetic only (Fraction, Decimal): the quantities are printed definitions, so no tolerance applies.
"""

from __future__ import annotations

import re
from decimal import Decimal
from fractions import Fraction

from eqhazard.testing import provenance

_HK_QUOTE = re.compile(r"M\s*=\s*(\d+)\s*/\s*(\d+)\s*log\s*M0\s*-\s*(\d+\.\d+)")


def _hk_printed() -> tuple[Fraction, Decimal]:
    m = _HK_QUOTE.fullmatch(provenance.reference("hanks_kanamori1979.slope").quote.strip())
    assert m is not None
    return Fraction(int(m.group(1)), int(m.group(2))), Decimal(m.group(3))


def test_hk_slope_matches_printed_eq7_quote():
    """The slope is exactly the printed eq. 7 coefficient 2/3, defined (not fitted)."""
    slope, _ = _hk_printed()
    s = provenance.reference("hanks_kanamori1979.slope")
    assert float(slope) == s.value
    assert s.band_kind == "defined"


def test_hk_offset_matches_printed_eq7_quote():
    """The offset is exactly the printed eq. 7 constant 10.7, and both leaves quote the same printed line."""
    _, offset = _hk_printed()
    o = provenance.reference("hanks_kanamori1979.offset")
    assert float(offset) == o.value
    assert o.band_kind == "defined"
    assert o.quote == provenance.reference("hanks_kanamori1979.slope").quote


def test_hk_eq7_is_midpoint_of_eq4_and_eq6_offsets():
    """Independent re-derivation: k^-1 c = 16.05 is the midpoint of HK79 eq. 4 (16.1) and eq. 6 (16.0).

    This is the 10^0.05 discrepancy with YC85 eq. 4 (d = 16.1): the eq. 4 offset is not the eq. 7 offset.
    """
    slope, offset = _hk_printed()
    log_m0_offset = offset / Decimal(slope.numerator) * Decimal(slope.denominator)  # c / k
    assert log_m0_offset == Decimal("16.05")
    assert log_m0_offset == (Decimal("16.1") + Decimal("16.0")) / 2
    assert log_m0_offset - Decimal("16.1") == Decimal("-0.05")


def test_yc_delta_m1_matches_printed_assumption_3():
    """delta_m1 = 1: from assumption (3) 'n(m^c) ~ n(m' - 1)' (box density = exponential density one magnitude unit lower)."""
    r = provenance.reference("youngs_coppersmith1985.delta_m1")
    m = re.fullmatch(r"n\(m\^c\)\s*~\s*n\(m'\s*-\s*(\d+)\)", r.quote.strip())
    assert m is not None
    assert float(Fraction(int(m.group(1)))) == r.value
    assert r.band_kind == "defined"


def test_yc_delta_m2_matches_printed_assumption_1():
    """delta_m2 = 1/2: from assumption (1) 'Delta m_c equals 1/2 magnitude unit' (characteristic box width)."""
    r = provenance.reference("youngs_coppersmith1985.delta_m2")
    m = re.fullmatch(r"Delta m_c equals (\d+)/(\d+) magnitude unit", r.quote.strip())
    assert m is not None
    assert float(Fraction(int(m.group(1)), int(m.group(2)))) == r.value
    assert r.band_kind == "defined"


def test_yc_leaves_consistent_with_printed_eq16_eq17_exponents():
    """Printed eq. 16 has m^u - m^0 - 1/2 and eq. 17 has m^u - m^0 - 3/2: with m' = m^u - delta_m2 these are
    m' - m^0 and (m' - delta_m1) - m^0, and N(m^c) = n(m^c) delta_m2 gives the printed factor 1/2."""
    d1 = Fraction(provenance.reference("youngs_coppersmith1985.delta_m1").value).limit_denominator(1000)
    d2 = Fraction(provenance.reference("youngs_coppersmith1985.delta_m2").value).limit_denominator(1000)
    assert d2 == Fraction(1, 2)
    assert d2 == Fraction(1, 2) and d1 + d2 == Fraction(3, 2)
