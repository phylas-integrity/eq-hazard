"""Unit tests of ``eqhazard.gmm.i14`` (Idriss 2014, PEER Report 2013/08; contract phase-03 sections 2.8, 5.1).

Every expected value is rebuilt in the test from the VERIFIED registry leaves ``i14.table2_1``, ``i14.table2_2`` and
``i14.constants`` (no coefficient is typed here) with NumPy, following equations (2.1) and (2.2) of the report.
Reference key: ``i14`` (tables, constants, validity).
"""

import dataclasses
import decimal
import functools
import re
from collections.abc import Callable
from typing import Any, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core.interfaces import ADMode, IMSpec, RuptureContext, SiteContext
from eqhazard.gmm import base
from eqhazard.gmm.i14 import COLUMNS, CONSTANTS, I14, REFERENCE_KEYS, VALIDITY_NAMES
from eqhazard.testing import provenance
from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = [pytest.mark.unit, *reference_marks("i14")]

DTYPE = "float64"
ROW = {name: i for i, name in enumerate(COLUMNS)}


def _registry_node(key: str) -> dict[str, Any]:
    node: Any = provenance._load()  # pyright: ignore[reportPrivateUsage]
    for part in key.split("."):
        node = node[part]
    return node


def _header_text(key: str) -> str:
    """Return the ``#`` header lines of the data file of leaf ``key``."""
    path = provenance.PKG / "references" / _registry_node(key)["data"]
    return "\n".join(line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("#"))


@functools.cache
def _table_rows(key: str) -> np.ndarray:
    return np.atleast_2d(np.asarray(provenance.reference(key).value, dtype=float))


@functools.cache
def _constants() -> dict[str, float]:
    return dict(zip(CONSTANTS, _table_rows("i14.constants")[0].tolist(), strict=True))


@pytest.fixture(scope="module")
def model() -> I14:
    """Return the model built from the VERIFIED registry leaves."""
    return I14.from_registry()


def _inputs(
    m: Any, rrup: Any, vs30: Any, rake: Any = 0.0, periods: Any = (0.2,), dtype: Any = jnp.float64
) -> tuple[RuptureContext, SiteContext, IMSpec]:
    """Build scenario arrays of one length from broadcastable values; dip, width and ztor are placeholders."""
    m_a, r_a, v_a, k_a = (np.atleast_1d(np.asarray(x, dtype=float)) for x in (m, rrup, vs30, rake))
    n = max(a.shape[0] for a in (m_a, r_a, v_a, k_a))
    m_a, r_a, v_a, k_a = (jnp.asarray(np.broadcast_to(a, (n,)), dtype=dtype) for a in (m_a, r_a, v_a, k_a))
    ones = jnp.ones(n, dtype=dtype)
    rupture = RuptureContext(m_a, k_a, ones, jnp.zeros(n, dtype=dtype), ones, r_a, r_a, r_a)
    return rupture, SiteContext(v_a), IMSpec(jnp.asarray(periods, dtype=dtype), jnp.asarray(0.5, dtype=dtype) / 10)


def _expected_terms(m: float, rrup: float, vs30: float, f: float, row: np.ndarray, k: dict[str, float]) -> np.ndarray:
    """Equation (2.1) in NumPy for one coefficient row: the five terms [f_mag, f_dis, f_atn, f_site, f_flt] in g."""
    a1, a2, a3, b1, b2, xi, gam, phi = (row[ROW[c]] for c in COLUMNS[1:])
    f_mag = a1 + a2 * m + a3 * (k["magnitude_anchor"] - m) ** int(k["magnitude_quad_exponent"])
    f_dis = -(b1 + b2 * m) * np.log(rrup + k["distance_offset"])
    f_atn = gam * rrup
    f_site = xi * np.log(min(vs30, k["vs30_cap"]))
    return np.array([f_mag, f_dis, f_atn, f_site, phi * f])


def _expected_ln_g(m: float, rrup: float, vs30: float, f: float, t_index: int) -> float:
    """Ln PSA in g from the registry tables at the tabulated period index ``t_index``, with the table switch."""
    k = _constants()
    key = "i14.table2_1" if m <= k["switch_magnitude"] else "i14.table2_2"
    return float(_expected_terms(m, rrup, vs30, f, _table_rows(key)[t_index], k).sum())


def test_i14_columns_match_registry_header():
    """The module COLUMNS and CONSTANTS equal the ``# columns:`` lines and counts of the stored files (R23).

    Law: contract 2.3 (header equality), report Tables 2.1 and 2.2 (9 columns), constants leaf (12 items).
    """
    for key in ("i14.table2_1", "i14.table2_2"):
        header = re.search(r"# columns: (.*)", _header_text(key))
        assert header is not None
        names = tuple(s.strip() for s in header.group(1).split(","))
        assert names == COLUMNS
        assert len(names) == _table_rows(key).shape[1] == 9
    header = re.search(r"# columns: (.*)", _header_text("i14.constants"))
    assert header is not None
    assert tuple(s.strip() for s in header.group(1).split(",")) == CONSTANTS
    assert len(CONSTANTS) == _table_rows("i14.constants").shape[1] == 12
    assert _table_rows("i14.table2_1").shape[0] == _table_rows("i14.table2_2").shape[0] == 22


def test_i14_pga_pgv_rows_by_code(model: I14):
    """PGA is the shortest-period row, and its period equals the one printed in the report quote (S5, R21).

    Law: report section 2.3 p. 17, "The residuals for PGA (i.e., T = 0.01 sec)"; no PGV row is printed. The period is
    taken from the quote text by regex and Decimal, never typed.
    """
    quote = re.search(r"PGA \(i\.e\., T = ([0-9.]+) sec\)", _header_text("i14.constants"))
    assert quote is not None
    printed = decimal.Decimal(quote.group(1))
    for table in (model.table_small, model.table_large):
        assert table.pga_rule == "shortest_row"
        assert table.pgv is None
        assert table.pga is not None
        assert decimal.Decimal(repr(float(table.periods[0]))) == printed
        assert decimal.Decimal(repr(float(table.pga[ROW["period_s"]]))) == printed
        np.testing.assert_array_equal(np.asarray(table.pga), np.asarray(table.rows[0]))
    assert decimal.Decimal(repr(_constants()["pga_rule_period"])) == printed


def test_i14_metadata_and_registry_entry(model: I14):
    """Metadata declares the AD modes, invariants, reference leaves and a non-empty validity from ``i14.validity``.

    Law: contract 2.4 (metadata) and the D10 validity row (M >= 5, Rrup <= 150, Vs30 >= 450, T in the table span).
    """
    from eqhazard import registry

    md = I14.metadata
    assert md.key == "gmm.ngaw2.i14"
    assert md.ad_modes == frozenset({"jvp", "vjp"})
    assert md.invariants == frozenset({"sigma_positive", "sigma_decomposition"})
    assert md.reference_keys == REFERENCE_KEYS
    for key in REFERENCE_KEYS:
        assert provenance.reference(key).value is not None or key == "i14.validity"
    row = _table_rows("i14.validity")[0]
    header = re.search(r"# columns: (.*)", _header_text("i14.validity"))
    assert header is not None
    names = [s.strip() for s in header.group(1).split(",")]
    cell = dict(zip(names, row.tolist(), strict=True))
    by_name = {v.name: v for v in md.validity}
    assert set(by_name) == {"magnitude", "rrup", "vs30", "period"}  # Rjb is fully open and omitted
    assert by_name["magnitude"].lo == cell["M_min"]
    assert by_name["magnitude"].hi == np.inf
    assert by_name["rrup"].lo == -np.inf
    assert by_name["rrup"].hi == cell["Rrup_max"]
    assert by_name["vs30"].lo == cell["Vs30_min"]
    assert by_name["vs30"].hi == np.inf
    assert (by_name["period"].lo, by_name["period"].hi) == (cell["T_min"], cell["T_max"])
    assert VALIDITY_NAMES == ("M", "Rrup", "Rjb", "Vs30", "T")
    assert float(model.table_small.periods[0]) == cell["T_min"]
    assert float(model.table_small.periods[-1]) == cell["T_max"]
    entries = [e for e in registry.ALL if e.metadata.key == md.key]
    assert len(entries) == 1
    assert entries[0].metadata is md
    cases = entries[0].smoke_case()
    assert set(cases) == {"sigma_positive", "sigma_decomposition"}
    from eqhazard.testing.invariants import CATALOG

    for name, case in cases.items():
        CATALOG[name](entries[0], case)


def _predict_fn(model: I14) -> Callable[..., Any]:
    return model.predict


def test_i14_terms_sum_to_mean_ln(model: I14):
    """``mean_ln - ln(g_n) shift == sum_terms(terms, TERM_ORDER)`` bitwise, on both sides of the table switch (S1, S2).

    Law: contract S2 (additive term structure), S1 (g to m/s^2 shift only in ``core.units``).
    """
    from eqhazard.core import units

    k = _constants()
    sw = k["switch_magnitude"]
    rupture, site, im = _inputs(
        [5.0, sw, sw + 0.1, 7.5],
        [10.0, 30.0, 60.0, 5.0],
        [450.0, 760.0, 1500.0, 900.0],
        [0, 90, 0, 90],
        periods=[0.0, 0.2, 0.13, 1.0, 10.0],
    )
    pred = model.predict(rupture, site, im)
    terms = model.terms(rupture, site, im)
    assert tuple(terms) == I14.TERM_ORDER
    total = base.sum_terms(terms, I14.TERM_ORDER)
    shift = units.ln_acceleration_shift("g", "m/s^2")
    np.testing.assert_array_equal(np.asarray(pred.mean_ln), np.asarray(total + shift))
    assert pred.mean_ln.shape == (4, 5)
    assert pred.estimated == ()


def _se(m: float, t: float) -> float:
    """Equation (2.2) with the floor, the cap and the magnitude cap, evaluated directly at period ``t``."""
    k = _constants()
    t_used = min(max(t, k["sigma_t_floor"]), k["sigma_t_cap"])
    return k["sigma_1"] + k["sigma_2"] * np.log(t_used) + k["sigma_3"] * min(m, k["sigma_m_cap"])


def test_i14_exact_at_tabulated_periods(model: I14):
    """Every term, the mean and sigma equal the NumPy evaluation of (2.1) and (2.2) at all 22 tabulated periods and PGA.

    Law: report equations (2.1), (2.2), Tables 2.1 and 2.2. The tolerance follows the forward-error bound
    ``gamma_n sum_i |f_i|`` (Higham 2002, Sec. 3.1) with ``sum |terms|`` from the test's own terms.
    """
    from eqhazard.core import units

    k = _constants()
    sw = k["switch_magnitude"]
    mags = [5.0, 6.0, sw, 7.0, 8.0]
    dists = [1.0, 12.5, 150.0]
    vs30s = [450.0, 760.0, k["vs30_cap"] * 1.5]
    shift = units.ln_acceleration_shift("g", "m/s^2")
    t_all = np.asarray(model.table_small.periods)
    grid = [(m, r, v, rk, f) for m in mags for r in dists for v in vs30s for rk, f in ((0.0, 0.0), (90.0, 1.0))]
    cols = [np.array(c) for c in zip(*grid, strict=True)]
    rupture, site, im = _inputs(cols[0], cols[1], cols[2], cols[3], periods=t_all)
    pred = model.predict(rupture, site, im)
    terms_got = model.terms(rupture, site, im)
    n_s, n_t = len(grid), t_all.shape[0]
    want = np.zeros((n_s, n_t, 5))
    se = np.zeros((n_s, n_t))
    for t_index in range(n_t):
        for s, (m, r, v, _, f) in enumerate(grid):
            key = "i14.table2_1" if m <= sw else "i14.table2_2"
            want[s, t_index] = _expected_terms(m, r, v, f, _table_rows(key)[t_index], k)
            se[s, t_index] = _se(m, float(t_all[t_index]))
    got = np.stack([np.asarray(terms_got[n]) for n in I14.TERM_ORDER], axis=-1)
    scale = float(np.max(np.sum(np.abs(want), axis=-1)))
    defect = float(np.max(np.abs(got - want)))
    assert_roundoff(defect, scale=scale, n_ops=16 * 5, dtype=DTYPE, label="i14 terms")
    mean_defect = float(np.max(np.abs(np.asarray(pred.mean_ln) - (want.sum(axis=-1) + shift))))
    assert_roundoff(mean_defect, scale=scale + abs(shift), n_ops=16 * 5, dtype=DTYPE, label="i14 mean_ln")
    assert float(np.max(np.abs(np.asarray(pred.tau)))) == 0.0
    assert_roundoff(
        float(np.max(np.abs(np.asarray(pred.phi) - se))), scale=float(se.max()), n_ops=8, dtype=DTYPE, label="i14 phi"
    )
    assert_roundoff(
        float(np.max(np.abs(np.asarray(pred.sigma) - se))),
        scale=float(se.max()),
        n_ops=8,
        dtype=DTYPE,
        label="i14 sigma",
    )
    print(f"i14 exact: max term defect {defect:.3e}, max mean defect {mean_defect:.3e}, scale {scale:.3f}")
    # PGA (period 0) equals the shortest-period row, bitwise
    r0, s0, im0 = _inputs(6.0, 20.0, 760.0, 0.0, periods=[0.0])
    r1, s1, im1 = _inputs(6.0, 20.0, 760.0, 0.0, periods=[float(t_all[0])])
    np.testing.assert_array_equal(
        np.asarray(model.predict(r0, s0, im0).mean_ln), np.asarray(model.predict(r1, s1, im1).mean_ln)
    )


def test_i14_table_switch_tie_goes_to_table_2_1(model: I14):
    """At exactly the switch magnitude Table 2.1 is used; one ulp above it Table 2.2 (declared discontinuity).

    Law: report section 2.2 ("Table 2.1 for M <= 6.75 and Table 2.2 for M >= 6.75"); the tie is assigned to Table 2.1
    as in the workbook VBA ``If M <= 6.75``. The jump across the switch is logged.
    """
    k = _constants()
    sw = k["switch_magnitude"]
    above = float(np.nextafter(sw, np.inf))
    t = float(model.table_small.periods[3])
    at = model.predict(*_inputs(sw, 20.0, 760.0, 0.0, periods=[t])).mean_ln
    over = model.predict(*_inputs(above, 20.0, 760.0, 0.0, periods=[t])).mean_ln
    from eqhazard.core import units

    shift = units.ln_acceleration_shift("g", "m/s^2")
    small = _expected_ln_g(sw, 20.0, 760.0, 0.0, 3) + shift
    large = float(_expected_terms(above, 20.0, 760.0, 0.0, _table_rows("i14.table2_2")[3], k).sum()) + shift
    scale = abs(small) + abs(shift)
    assert_roundoff(abs(float(at[0, 0]) - small), scale=scale, n_ops=80, dtype=DTYPE, label="i14 tie table 2.1")
    assert_roundoff(abs(float(over[0, 0]) - large), scale=scale, n_ops=80, dtype=DTYPE, label="i14 above table 2.2")
    print(f"i14 table switch jump at M={sw}: {float(over[0, 0]) - float(at[0, 0]):.6e} ln units (PGA-row period)")
    kinks = model.kinks(*_inputs(sw, 20.0, 760.0, 0.0, periods=[t]))
    assert float(kinks["switch_magnitude"][0, 0]) == 0.0


def test_i14_interpolation_matches_independent_loglog(model: I14):
    """At the geometric-mean periods between adjacent tabulated periods the mean equals the test's ln-ln mix (S5, 4.2).

    Law: S5, ``q(T) = (1 - w) q(T_lo) + w q(T_hi)`` with ``w = (ln T - ln T_lo) / (ln T_hi - ln T_lo)``. The expected
    value is the test's own NumPy mix of two ``predict`` calls at the bracketing tabulated periods; a mix linear in T
    differs by more than the tolerance on at least one period, so a linear implementation fails. The standard error
    at the in-between period is also compared with equation (2.2) evaluated directly at that period.
    """
    t_tab = np.asarray(model.table_small.periods)
    pairs = sorted(
        {
            (int(np.searchsorted(t_tab, target, side="left")) - 1, int(np.searchsorted(t_tab, target, side="left")))
            for target in (0.2, 1.0, 3.0, 0.2 + 1e-3, 1.0 + 1e-3, 3.0 + 1e-3)
        }
    )
    linear_differs = False
    for lo, hi in pairs:
        t_lo, t_hi = float(t_tab[lo]), float(t_tab[hi])
        t_mid = float(np.sqrt(t_lo * t_hi))
        w = (np.log(t_mid) - np.log(t_lo)) / (np.log(t_hi) - np.log(t_lo))
        for m, r, v, rake in ((5.5, 10.0, 760.0, 0.0), (7.0, 60.0, 450.0, 90.0)):
            y = {
                t: float(model.predict(*_inputs(m, r, v, rake, periods=[t])).mean_ln[0, 0]) for t in (t_lo, t_mid, t_hi)
            }
            expected = (1 - w) * y[t_lo] + w * y[t_hi]
            scale = max(abs(y[t_lo]), abs(y[t_hi]))
            assert_roundoff(abs(y[t_mid] - expected), scale=scale, n_ops=8, dtype=DTYPE, label="i14 ln-ln mix")
            w_lin = (t_mid - t_lo) / (t_hi - t_lo)
            lin = (1 - w_lin) * y[t_lo] + w_lin * y[t_hi]
            linear_differs |= abs(lin - y[t_mid]) > 100 * abs(expected - y[t_mid]) + 1e-12
            pred = model.predict(*_inputs(m, r, v, rake, periods=[t_mid]))
            assert_roundoff(
                abs(float(pred.sigma[0, 0]) - _se(m, t_mid)), scale=_se(m, t_mid), n_ops=16, dtype=DTYPE, label="i14 SE"
            )
    assert linear_differs
    assert len(pairs) >= 4


def test_i14_vs30_cap(model: I14):
    """Vs30 above the cap is evaluated at the cap (bitwise); below it the site term follows ``xi ln Vs30``.

    Law: report section 2.2, "for Vs30 > 1200 m/sec, the PSA values calculated using Vs30 = 1200 m/sec are used".
    The cap is read from ``i14.constants``.
    """
    cap = _constants()["vs30_cap"]
    periods = [0.0, 0.2, 1.0]
    at_cap = model.predict(*_inputs(6.0, 20.0, cap, periods=periods))
    for v in (cap * 1.0000001, cap * 1.5, cap * 2):
        above = model.predict(*_inputs(6.0, 20.0, v, periods=periods))
        np.testing.assert_array_equal(np.asarray(above.mean_ln), np.asarray(at_cap.mean_ln))
    below = model.predict(*_inputs(6.0, 20.0, cap * 0.9, periods=periods))
    assert bool(jnp.all(below.mean_ln != at_cap.mean_ln))
    k = model.kinks(*_inputs(6.0, 20.0, cap * 1.5, periods=periods))
    assert float(k["vs30_cap"][0, 0]) == cap * 0.5


def test_i14_rake_coding(model: I14):
    """F = 1 for a rake strictly inside (0, half a turn) mod a full turn, else 0; the jump equals the ``phi`` column.

    Law: report equation (2.1), "F = 0 referring to strike slip and F = 1 referring to reverse mechanisms"; the rake
    window is this implementation's documented choice (module docstring). At a tabulated period the change in
    ``mean_ln`` from F = 0 to F = 1 is the table's ``phi`` entry.
    """
    k = _constants()
    sw = k["switch_magnitude"]
    t_index = 8
    t = float(model.table_small.periods[t_index])
    strike = [0.0, 180.0, -180.0, 360.0, -90.0, -30.0, -179.0, 181.0, -0.0]
    reverse = [90.0, 30.0, 1.0, 179.0, -270.0, 450.0, 120.0]
    for m, key in ((6.0, "i14.table2_1"), (sw + 1.0, "i14.table2_2")):
        phi = _table_rows(key)[t_index, ROW["phi"]]
        base_ln = model.predict(*_inputs(m, 15.0, 760.0, 0.0, periods=[t])).mean_ln
        for rake in strike:
            got = model.predict(*_inputs(m, 15.0, 760.0, rake, periods=[t])).mean_ln
            np.testing.assert_array_equal(np.asarray(got), np.asarray(base_ln))
        for rake in reverse:
            got = model.predict(*_inputs(m, 15.0, 760.0, rake, periods=[t])).mean_ln
            assert_roundoff(
                abs(float(got[0, 0] - base_ln[0, 0]) - phi),
                scale=abs(float(base_ln[0, 0])),
                n_ops=16,
                dtype=DTYPE,
                label="i14 phi step",
            )
    assert phi != 0.0


def test_i14_sigma_magnitude_and_period_dependence(model: I14):
    """SE follows (2.2): linear in M and ln T, constant above the magnitude cap, below the floor and above the cap.

    Law: report equation (2.2) and the three sentences after it (p. 18); the hinges are the constants
    ``sigma_m_cap``, ``sigma_t_floor`` and ``sigma_t_cap`` read from ``i14.constants``. tau is 0 and phi is SE
    (module docstring), so ``sigma == phi`` and ``sigma^2 == tau^2 + phi^2``.
    """
    k = _constants()
    mc, tf, tc = k["sigma_m_cap"], k["sigma_t_floor"], k["sigma_t_cap"]
    mags = [5.0, 5.5, 6.0, mc - 0.25, mc, mc + 0.5, mc + 1.0]
    periods = [0.0, 0.01, tf / 2, tf, 0.2, 1.0, tc, tc + 0.5, 10.0]
    pred = model.predict(*_inputs(mags, 20.0, 760.0, 0.0, periods=periods))
    want = np.array([[_se(m, t) for t in periods] for m in mags])
    assert_roundoff(
        float(np.max(np.abs(np.asarray(pred.sigma) - want))),
        scale=float(want.max()),
        n_ops=16,
        dtype=DTYPE,
        label="i14 SE grid",
    )
    sig = np.asarray(pred.sigma)
    np.testing.assert_array_equal(sig[mags.index(mc)], sig[mags.index(mc + 1.0)])  # constant above the cap
    np.testing.assert_array_equal(sig[:, 0], sig[:, 3])  # PGA and the floor period share one SE
    np.testing.assert_array_equal(sig[:, 1], sig[:, 3])
    np.testing.assert_array_equal(sig[:, periods.index(tc)], sig[:, periods.index(10.0)])
    # linear between the first magnitudes: equal steps for equal dM
    assert_roundoff(
        abs((sig[1, 4] - sig[0, 4]) - (sig[2, 4] - sig[1, 4])),
        scale=float(sig.max()),
        n_ops=16,
        dtype=DTYPE,
        label="i14 SE linear in M",
    )
    assert float(np.max(np.abs(np.asarray(pred.tau)))) == 0.0
    np.testing.assert_array_equal(np.asarray(pred.phi), np.asarray(pred.sigma))
    assert bool(np.all(sig > 0))
    ks = model.kinks(*_inputs(mags, 20.0, 760.0, 0.0, periods=periods))
    assert float(ks["sigma_m_cap"][mags.index(mc), 0]) == 0.0


def test_i14_derivatives_match_analytic_and_adjoint(model: I14):
    """Jvp and vjp wrt magnitude, Vs30 and the distance path match the analytic derivatives of (2.1); the adjoint holds.

    Law: ``d lnY/dM = alpha2 - 2 alpha3 (8.5 - M) - beta2 ln(Rrup + 10)`` (exponent 2, anchor 8.5 from the constants),
    ``d lnY/dVs30 = xi / Vs30`` below the cap and 0 above, ``d lnY/dRrup = -(beta1 + beta2 M) / (Rrup + 10) + gamma``.
    Points sit in both tables, below and above the Vs30 cap and at Rrup = 0 (branch coverage, all gradients finite).
    """
    k = _constants()
    sw, cap = k["switch_magnitude"], k["vs30_cap"]
    ms = np.array([5.5, sw - 0.5, sw + 0.5, 7.8])
    rr = np.array([0.0, 7.0, 90.0, 150.0])
    vs = np.array([450.0, 760.0, cap * 0.99, cap * 1.5])
    t_index = [4, 12, 17]
    periods = [float(model.table_small.periods[i]) for i in t_index]
    rupture, site, im = _inputs(ms, rr, vs, 0.0, periods=periods)
    one = jnp.ones(4)
    jm = np.asarray(base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt="magnitude", direction=one))
    jv = np.asarray(base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt="vs30", direction=one))
    path = dict.fromkeys(("rjb", "rrup", "rx"), one)
    jr = np.asarray(base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt="rrup_path", direction=path))
    want_m, want_v, want_r = (np.zeros((4, 3)) for _ in range(3))
    for s in range(4):
        key = "i14.table2_1" if ms[s] <= sw else "i14.table2_2"
        for j, ti in enumerate(t_index):
            _a1, a2, a3, b1, b2, xi, gam, _ = (_table_rows(key)[ti, ROW[c]] for c in COLUMNS[1:])
            want_m[s, j] = a2 - 2 * a3 * (k["magnitude_anchor"] - ms[s]) - b2 * np.log(rr[s] + k["distance_offset"])
            want_v[s, j] = xi / vs[s] if vs[s] < cap else 0.0
            want_r[s, j] = -(b1 + b2 * ms[s]) / (rr[s] + k["distance_offset"]) + gam
    for got, want, label in ((jm, want_m, "dM"), (jv, want_v, "dVs30"), (jr, want_r, "dRrup")):
        assert np.all(np.isfinite(got))
        assert_roundoff(
            float(np.max(np.abs(got - want))),
            scale=float(np.max(np.abs(want))) + 1.0,
            n_ops=32,
            dtype=DTYPE,
            label=f"i14 {label}",
        )
    # adjoint identity <J dx, y> = <dx, J^T y> for each input
    y = jnp.asarray(np.random.default_rng(3).normal(size=(4, 3)))
    dx = jnp.asarray(np.random.default_rng(4).normal(size=4))
    for wrt in ("magnitude", "vs30"):
        vjp_val = base.mean_ln_derivative(model, rupture, site, im, mode="vjp", wrt=wrt, direction=y)
        jvp_dx = np.asarray(base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt=wrt, direction=dx))
        lhs = float(np.sum(jvp_dx * np.asarray(y)))
        rhs = float(np.sum(np.asarray(dx) * np.asarray(vjp_val)))
        assert_roundoff(
            abs(lhs - rhs), scale=abs(lhs) + abs(rhs) + 1.0, n_ops=64, dtype=DTYPE, label=f"i14 adjoint {wrt}"
        )
    vjp_path = base.mean_ln_derivative(model, rupture, site, im, mode="vjp", wrt="rrup_path", direction=y)
    assert set(vjp_path) == {"rjb", "rrup", "rx"}
    assert float(np.max(np.abs(np.asarray(vjp_path["rjb"])))) == 0.0  # I14 uses Rrup only
    assert float(np.max(np.abs(np.asarray(vjp_path["rx"])))) == 0.0
    assert_array_roundoff(
        np.asarray(vjp_path["rrup"]),
        np.sum(want_r * np.asarray(y), axis=1),
        n_ops=64,
        dtype=DTYPE,
        label="i14 vjp rrup",
    )


def test_i14_undeclared_modes_and_period_tangent_raise(model: I14):
    """Undeclared AD modes, an unknown ``wrt`` and any tangent in the periods raise ``ValueError`` (S7, R5).

    Law: contract S7; the period selects table rows and is not differentiable.
    """
    rupture, site, im = _inputs(6.0, 20.0, 760.0, periods=[0.2, 1.0])
    declared = I14.metadata.ad_modes
    for mode in sorted(set(get_args(ADMode)) - declared):
        with pytest.raises(ValueError, match="not declared"):
            base.mean_ln_derivative(model, rupture, site, im, mode=mode, wrt="magnitude", direction=jnp.ones(1))  # type: ignore[arg-type]  # why: undeclared modes on purpose
    with pytest.raises(ValueError, match="wrt"):
        base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt="period", direction=jnp.ones(1))

    def f(periods: Any) -> Any:
        return model.predict(rupture, site, dataclasses.replace(im, periods=periods)).mean_ln

    with pytest.raises(ValueError, match="period"):
        jax.jvp(f, (im.periods,), (jnp.ones(2),))
    with pytest.raises(ValueError, match="period"):
        jax.vjp(f, im.periods)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_i14_dtype_jit_vmap_agree(model: I14, dtype: Any):
    """Jit equals eager, vmap over scenarios equals the batch, and float32 agrees with float64 at round-off.

    Law: forward error ``gamma_n sum_i |f_i|`` (Higham 2002, Sec. 3.1) with n = 16 n_terms; the float32 run is compared
    with the float64 run on inputs exactly representable in both dtypes.
    """
    ms, rr, vs, rk = (
        [5.5, 6.75, 7.5, 6.0],
        [1.0, 12.5, 100.0, 50.0],
        [450.0, 760.0, 1100.0, 1500.0],
        [0.0, 90.0, 0.0, 90.0],
    )
    periods = [0.0, 0.2, 0.3, 1.0, 2.5]
    rupture, site, im = _inputs(ms, rr, vs, rk, periods=periods, dtype=dtype)
    eager = model.predict(rupture, site, im)
    jitted = eqx.filter_jit(lambda mdl, r, s, i: mdl.predict(r, s, i))(model, rupture, site, im)
    scale = float(np.max(np.abs(np.asarray(eager.mean_ln))))
    n_ops = 16 * 5
    tol_dtype = np.dtype(dtype)
    assert_roundoff(
        float(np.max(np.abs(np.asarray(jitted.mean_ln) - np.asarray(eager.mean_ln)))),
        scale=scale,
        n_ops=n_ops,
        dtype=tol_dtype,
        label=f"i14 jit {tol_dtype}",
    )
    assert eager.mean_ln.dtype == dtype
    batch_mean = np.asarray(eager.mean_ln)
    one_by_one = jax.vmap(
        lambda r, s: model.predict(
            jax.tree_util.tree_map(lambda x: x[None], r), jax.tree_util.tree_map(lambda x: x[None], s), im
        ).mean_ln[0]
    )(rupture, site)
    assert_roundoff(
        float(np.max(np.abs(np.asarray(one_by_one) - batch_mean))),
        scale=scale,
        n_ops=n_ops,
        dtype=tol_dtype,
        label=f"i14 vmap {tol_dtype}",
    )
    if dtype == jnp.float32:
        r64, s64, i64 = _inputs(ms, rr, vs, rk, periods=periods, dtype=jnp.float64)
        ref = model.predict(r64, s64, i64)
        for name in ("mean_ln", "sigma"):
            a, b = np.asarray(getattr(eager, name)), np.asarray(getattr(ref, name))
            assert_roundoff(
                float(np.max(np.abs(a - b))),
                scale=float(np.max(np.abs(b))),
                n_ops=n_ops,
                dtype=np.dtype(np.float32),
                label=f"i14 f32 vs f64 {name}",
            )


def test_i14_invalid_inputs_raise(model: I14):
    """Out-of-range or unsupported inputs raise ``ValueError`` naming the input; values on the bounds do not.

    Law: ``i14.validity`` (M >= 5, Rrup <= 150 km, Vs30 >= 450 m/s, periods 0.01 s to 10 s and PGA), RotD50 only, no
    PGV row in the report. Bounds are read from the registry validity leaf through the model metadata.
    """
    bounds = {v.name: v for v in I14.metadata.validity}
    ok = {"m": 6.0, "rrup": 20.0, "vs30": 760.0}

    def call(**kw: Any) -> Any:
        args = {**ok, **{k: v for k, v in kw.items() if k in ok}}
        rupture, site, im = _inputs(args["m"], args["rrup"], args["vs30"], periods=kw.get("periods", [0.2]))
        if "component" in kw or "kind" in kw:
            im = dataclasses.replace(im, **{k: v for k, v in kw.items() if k in ("component", "kind")})
        return model.predict(rupture, site, im)

    d = 1e-6
    for name, key, lo_bad, hi_bad in (
        ("magnitude", "m", True, False),
        ("rrup", "rrup", False, True),
        ("vs30", "vs30", True, False),
    ):
        v = bounds[name]
        if lo_bad:
            with pytest.raises(ValueError, match=name):
                call(**{key: v.lo - d})
            call(**{key: v.lo})
        if hi_bad:
            with pytest.raises(ValueError, match=name):
                call(**{key: v.hi + d})
            call(**{key: v.hi})
    t = bounds["period"]
    with pytest.raises(ValueError, match="period"):
        call(periods=[t.lo * 0.5])
    with pytest.raises(ValueError, match="period"):
        call(periods=[t.hi * 1.01])
    call(periods=[t.lo, t.hi, 0.0])
    with pytest.raises(ValueError, match="RotD50"):
        call(component="RotD100")
    with pytest.raises(ValueError, match="PGV"):
        call(kind="PGV", periods=[0.0])
    with pytest.raises(ValueError, match="magnitude"):
        call(m=float("nan"))
