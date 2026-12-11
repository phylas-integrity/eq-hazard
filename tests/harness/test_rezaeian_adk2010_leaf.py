"""Structural checks of the Rezaeian and Der Kiureghian (2010) predictive-table leaf (``rezaeian_adk2010``).

Checks layout (columns equal the consumer's ``COLUMNS``), the printed structure (correlation matrix, family codes,
eq 4.13 normalization consistent with the printed rounding) and that the consumer builds its table from the leaf.
"""

from __future__ import annotations

import itertools
import math
import re

import numpy as np
import pytest

from eqhazard.testing import provenance

pytestmark = pytest.mark.unit


def _table() -> np.ndarray:
    return np.asarray(provenance.reference("rezaeian_adk2010").value, dtype=float)


def _columns() -> list[str]:
    text = (provenance.PKG / "references" / provenance._load()["rezaeian_adk2010"]["data"]).read_text(encoding="utf-8")
    m = re.search(r"^#\s*columns\s*:\s*(.*?)\s*$", text, re.MULTILINE)
    assert m is not None
    return [c.strip() for c in m.group(1).split(",")]


def test_columns_and_shape_match_the_consumer_schema():
    """Six parameter rows; the header names equal ``predictive.COLUMNS`` in order."""
    from eqhazard.stochastic.rdk.predictive import COLUMNS

    assert _table().shape == (6, len(COLUMNS))
    assert _columns() == list(COLUMNS)


def test_correlation_block_is_a_correlation_matrix():
    """Table 4.9 block: symmetric, unit diagonal, entries in [-1, 1], positive definite."""
    t = _table()
    c = t[:, _columns().index("corr_1") :]
    np.testing.assert_array_equal(c, c.T)
    np.testing.assert_array_equal(np.diag(c), np.ones(6))
    assert np.all(np.abs(c) <= 1.0)
    assert np.linalg.eigvalsh(c).min() > 0.0


def test_families_bounds_and_normalizers_follow_the_printed_structure():
    """One lognormal, three beta, one gamma, one truncated exponential; bounds ordered; shared normalizers."""
    t = _table()
    col = {n: t[:, i] for i, n in enumerate(_columns())}
    assert sorted(col["family"].tolist()) == [0, 1, 1, 1, 2, 3]
    assert np.all(col["lo"] < col["hi"])
    assert np.all(col["log_form"][1:] == 0.0)
    assert col["log_form"][0] == 1.0
    for name in ("m_ref", "r_ref_km", "v_ref"):
        assert np.all(col[name] == col[name][0])
    te = col["family"] == 3
    assert np.all(col["exp_amp"][~te] == 0.0)
    assert np.all(col["exp_amp"][te] > 0.0)
    assert np.all(col["tau"] > 0.0)
    assert np.all(col["sigma"] > 0.0)


def test_eq413_density_integrates_to_one_within_the_printed_rounding():
    """The printed constants 4.85, 6.77, 17.10 integrate to 1 for some choice within half a unit of the last digit."""
    t = _table()
    col = {n: t[:, i] for i, n in enumerate(_columns())}
    i = int(np.flatnonzero(col["family"] == 3)[0])
    a, rn, rp, lo, hi = (float(col[n][i]) for n in ("exp_amp", "exp_rate_neg", "exp_rate_pos", "lo", "hi"))

    def total(a_: float, rn_: float, rp_: float) -> float:
        return a_ / rn_ * (1.0 - math.exp(rn_ * lo)) + a_ / rp_ * (1.0 - math.exp(-rp_ * hi))

    corners = [
        total(a + sa * 0.005, rn + sb * 0.005, rp + sc * 0.005) for sa, sb, sc in itertools.product((-1, 1), repeat=3)
    ]
    assert min(corners) <= 1.0 <= max(corners)


def test_consumer_builds_its_table_from_the_leaf():
    """``load_predictive_table`` accepts the verified leaf (shape, families, positive-definite correlation)."""
    from eqhazard.stochastic.rdk.predictive import load_predictive_table

    table = load_predictive_table()
    assert table.family == (0, 1, 1, 2, 3, 1)
    assert table.log_form == (True, False, False, False, False, False)
