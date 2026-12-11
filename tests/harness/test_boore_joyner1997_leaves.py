"""Printed-form checks of the Boore and Joyner (1997) registry leaves (``boore_joyner1997.*``).

The V30 is compared with the number parsed from its own quote (Decimal, exact); the table is checked for the layout
the stochastic site-amplification code expects and for the monotone shape of the printed node points.
"""

from __future__ import annotations

import re
from decimal import Decimal

import numpy as np
import pytest

from eqhazard.testing import provenance

pytestmark = pytest.mark.unit


def test_vs30_is_the_value_printed_in_the_table_title():
    """V30 equals the '620 m/sec' of the Table 3 title, and the generic rock quote carries the same title."""
    v = provenance.reference("boore_joyner1997.vs30")
    m = re.search(r"\(V30 = (\d+) m/sec\)", v.quote)
    assert m is not None
    assert float(Decimal(m.group(1))) == v.value
    assert v.units == "m/s"
    assert provenance.reference("boore_joyner1997.generic_rock").quote.startswith(v.quote)


def test_generic_rock_table_layout_and_shape():
    """An (11, 2) array of strictly increasing frequencies and positive, non-decreasing amplification."""
    t = np.asarray(provenance.reference("boore_joyner1997.generic_rock").value)
    assert t.shape == (11, 2)
    assert np.all(np.diff(t[:, 0]) > 0)
    assert np.all(t[:, 1] > 0)
    assert np.all(np.diff(t[:, 1]) >= 0)
    assert t[0, 1] == 1.0  # unit amplification at the lowest node (0.01 Hz)


def test_generic_rock_reaches_the_site_amplification_builder():
    """The consumer ``generic_rock_from_reference`` builds its nodes from the verified leaf without error."""
    from eqhazard.stochastic.site_amp import generic_rock_from_reference

    amp = generic_rock_from_reference()
    t = np.asarray(provenance.reference("boore_joyner1997.generic_rock").value)
    np.testing.assert_array_equal(np.asarray(amp.freq), t[:, 0])
    np.testing.assert_array_equal(np.asarray(amp.amp), t[:, 1])
