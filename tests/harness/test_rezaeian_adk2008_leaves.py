"""Checks of the Rezaeian and Der Kiureghian (2008 model) registry leaves (``rezaeian_adk2008.*``).

``model`` is derived: SymPy re-derives the unit-variance identity from the printed definition (2.13), (2.14); the
stored number is compared with it. The Arias fractions are compared with the percentages printed in the quote.
"""

from __future__ import annotations

import re
from decimal import Decimal

import pytest
import sympy as sp

from eqhazard.testing import provenance

pytestmark = pytest.mark.unit


def test_model_identity_is_rederived_with_sympy():
    """E[x^2] / q^2 = 1: x = q sum s_i u_i, s_i = h_i / sqrt(sum h_j^2), u_i iid standard normal (k = 3 symbolic)."""
    q = sp.symbols("q", positive=True)
    h = sp.symbols("h1:4", positive=True)
    s = [hi / sp.sqrt(sum(hj**2 for hj in h)) for hi in h]
    variance = q**2 * sum(si**2 for si in s)  # independent unit-variance u_i: Var = q^2 sum s_i^2
    ratio = sp.simplify(variance / q**2)
    assert ratio == 1
    assert float(ratio) == provenance.reference("rezaeian_adk2008.model").value
    assert "Derivation" in provenance.reference("rezaeian_adk2008.model").quote


def test_arias_fractions_equal_the_printed_percentages():
    """fraction_lo, fraction_mid, fraction_hi are the 5, 45 and 95 percent levels printed in the quote."""
    lo = provenance.reference("rezaeian_adk2008.fraction_lo")
    mid = provenance.reference("rezaeian_adk2008.fraction_mid")
    hi = provenance.reference("rezaeian_adk2008.fraction_hi")
    assert lo.quote == mid.quote == hi.quote
    m = re.search(r"the (\d+)% and (\d+)% of the expected Arias.*?(\d+)% level of the expected Arias", lo.quote)
    assert m is not None
    assert [float(Decimal(x) / 100) for x in m.groups()] == [lo.value, hi.value, mid.value]
    assert lo.value < mid.value < hi.value


def test_consumer_reads_the_fractions():
    """``arias_fractions_from_reference`` returns the three leaves in order."""
    from eqhazard.stochastic.rdk.model import arias_fractions_from_reference

    got = arias_fractions_from_reference()
    refs = tuple(provenance.reference(f"rezaeian_adk2008.fraction_{n}").value for n in ("lo", "mid", "hi"))
    assert got == refs
