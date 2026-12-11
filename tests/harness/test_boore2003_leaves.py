"""Printed-form checks of the Boore (2003) registry leaves (``boore2003_smsim.*``).

Each leaf is read back through ``reference()``; its number is compared with the number parsed independently from
the leaf's own verbatim quote (Decimal and Fraction, exact), and the table layouts are checked against the
consumers' documented layouts. No tolerance applies: the quantities are printed values.
"""

from __future__ import annotations

import re
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from eqhazard.testing import provenance

pytestmark = pytest.mark.unit

_REF = provenance.PKG / "references"


def _header_columns(key: str) -> list[str]:
    node = provenance.reference(key)
    assert node.value is not None
    text = (_REF / provenance._load()["boore2003_smsim"][key.split(".")[1]]["data"]).read_text(encoding="utf-8")
    m = re.search(r"^#\s*columns\s*:\s*(.*?)\s*$", text, re.MULTILINE)
    assert m is not None
    return [c.strip() for c in m.group(1).split(",")]


def test_fc_constant_is_the_printed_eq4_token():
    """c_B equals the '4.9 x 10^6' printed in eq (4), exactly."""
    r = provenance.reference("boore2003_smsim.fc_constant")
    m = re.search(r"f0 = (\d+\.\d+) x 10\^(\d+) beta_s", r.quote)
    assert m is not None
    assert float(Decimal(m.group(1)) * Decimal(10) ** int(m.group(2))) == r.value
    for unit in ("km/s", "bars", "dyne-cm"):
        assert unit in r.quote


def test_rms_duration_constants_are_the_printed_eq38_values():
    """The values n = 3 and alpha = 1/3 as printed after eq (38); alpha is the double nearest the fraction."""
    n = provenance.reference("boore2003_smsim.rms_duration_n")
    a = provenance.reference("boore2003_smsim.rms_duration_alpha")
    assert n.quote == a.quote
    m = re.search(r"values n = (\d+) and alpha = (\d+)/(\d+)\.", n.quote)
    assert m is not None
    assert float(Fraction(int(m.group(1)))) == n.value
    assert float(Fraction(int(m.group(2)), int(m.group(3)))) == a.value
    assert re.search(r"T_o = 1 / \(2 pi f_r zeta\)", n.quote)


def test_window_constants_are_the_printed_values():
    """epsilon, eta and f_Tgm equal the numbers printed after eq (28)."""
    eps = provenance.reference("boore2003_smsim.window_eps")
    eta = provenance.reference("boore2003_smsim.window_eta")
    f = provenance.reference("boore2003_smsim.window_f_tgm")
    m = re.search(r"epsilon = (\d+\.\d+) and eta = (\d+\.\d+) in applications", eps.quote)
    assert m is not None
    assert eps.quote == eta.quote
    assert float(Decimal(m.group(1))) == eps.value
    assert float(Decimal(m.group(2))) == eta.value
    g = re.search(r"f_Tgm = (\d+\.\d+)\.", f.quote)
    assert g is not None
    assert float(Decimal(g.group(1))) == f.value


def test_table3_as00_matches_its_quote_and_layout():
    """Shape (7, 3); cells equal the coefficients parsed from the quote; branch magnitude in row 6."""
    r = provenance.reference("boore2003_smsim.table3_as00")
    t = np.asarray(r.value)
    assert t.shape == (7, 3)
    assert _header_columns("boore2003_smsim.table3_as00") == ["intercept", "slope", "m_ref"]
    hi = re.search(
        r"M >= ([\d.]+): log fa = ([\d.]+) - ([\d.]+)M, log fb = ([\d.]+) - ([\d.]+)M, log eps = ([\d.]+) - ([\d.]+)M;"
        r" M < \1: log fa = log fb = ([\d.]+) - ([\d.]+)\(M - \1\), log eps = ([\d.]+)",
        r.quote,
    )
    assert hi is not None
    g = [Decimal(x) for x in hi.groups()]
    branch, (a0, a1), (b0, b1), (e0, e1), (lo0, lo1), eps_low = g[0], g[1:3], g[3:5], g[5:7], g[7:9], g[9]
    expected = [
        [a0, -a1, 0],
        [b0, -b1, 0],
        [e0, -e1, 0],
        [lo0, -lo1, branch],
        [lo0, -lo1, branch],
        [eps_low, 0, 0],
        [branch, 0, 0],
    ]
    assert t.tolist() == [[float(c) for c in row] for row in expected]


def test_table3_as00_branch_continuity_to_printed_digits():
    """Log fb and log eps are continuous across the branch magnitude to the printed digits (fa is not)."""
    t = np.asarray(provenance.reference("boore2003_smsim.table3_as00").value)
    m = t[6, 0]
    hi = t[0:3, 0] + t[0:3, 1] * (m - t[0:3, 2])
    lo = t[3:6, 0] + t[3:6, 1] * (m - t[3:6, 2])
    assert abs(hi[1] - lo[1]) < 5e-4  # log fb: 2.41 - 0.408 M0 against 1.431 (three printed decimals)
    assert abs(hi[2] - lo[2]) < 1e-2  # log eps -0.007 against 0.0
    assert abs(hi[0] - lo[0]) > 0.4  # log fa jumps by 0.44: recorded in the leaf notes


def test_table4_as00_matches_its_quote_and_consumer_columns():
    """The 15 columns equal TABLE4_KEYS in order; every cell equals the number printed in the quote."""
    from eqhazard.stochastic.boore_point import TABLE4_KEYS

    r = provenance.reference("boore2003_smsim.table4_as00")
    row = np.atleast_2d(r.value)
    assert row.shape == (1, len(TABLE4_KEYS))
    assert _header_columns("boore2003_smsim.table4_as00") == list(TABLE4_KEYS)
    d = dict(zip(TABLE4_KEYS, row[0].tolist(), strict=True))
    q = r.quote
    m = re.search(r": ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+); Geometrical", q)
    assert m is not None
    for k, s in zip(("rho_s", "beta_s", "V", "R_tp", "F", "R0"), m.groups(), strict=True):
        assert d[k] == float(Decimal(s))
    sp = re.search(r"r < ([\d.]+) km: 1/r, \1 km <= r: \(1/\1\)\(\1/r\)\^([\d.]+);", q)
    assert sp is not None
    assert d["R1"] == float(Decimal(sp.group(1)))
    assert d["p1"] == float(Decimal(sp.group(2)))
    qq = re.search(
        r"Q, c_Q: ([\d.]+) f\^([\d.]+), ([\d.]+) km/s; Source duration: ([\d.]+)/fa; Path duration: ([\d.]+) R;", q
    )
    assert qq is not None
    for k, s in zip(("Q0", "eta", "c_Q", "c_s", "slope"), qq.groups(), strict=True):
        assert d[k] == float(Decimal(s))
    fk = re.search(r"\(fmax, kappa\): ([\d.]+), ([\d.]+)\.", q)
    assert fk is not None
    assert d["f_max"] == float(Decimal(fk.group(1)))
    assert d["kappa0"] == float(Decimal(fk.group(2)))
