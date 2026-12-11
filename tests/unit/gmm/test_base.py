"""Unit tests of ``eqhazard.gmm.base`` and interface change IF-3 (contract phase-03 sections 2.1, 2.3, 5.1).

No reference key is read here: every table is built in the test (lesson 3 does not apply to generic tables).
"""

import dataclasses
import hashlib
import math
from typing import ClassVar, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eqhazard.core import interfaces as I
from eqhazard.core import units
from eqhazard.gmm import base
from eqhazard.testing import provenance as prov
from eqhazard.testing.strategies import period_grids
from eqhazard.testing.tolerances import assert_roundoff, roundoff_atol

pytestmark = pytest.mark.unit


def test_if3_defaults_and_positional_compat():
    """IF-3 (contract 2.1, DECISIONS-03 D3): old positional constructions stay valid, new inputs default to None.

    Law: appended fields carry defaults, so every pre-IF-3 construction (8 positional rupture arrays, 3 positional
    site arrays, 4 positional GMM outputs, keyword-only metadata) is unchanged. Reference key: none.
    """
    n = jnp.ones(3)
    r = I.RuptureContext(n, n, n, n, n, n, n, n)
    assert r.ry0 is None
    assert r.zhyp is None
    assert r.estimated == ()
    s = I.SiteContext(n, n, n)
    assert s.vs30_measured is None
    assert s.estimated == ()
    p = I.GMMPrediction(*(jnp.ones((3, 2)),) * 4)
    assert p.estimated == ()
    md = I.ModelMetadata("k", "name")
    assert md.reference_keys == ()
    # new inputs: optional z1p0 and z2p5, ry0, zhyp as arrays, vs30_measured as a Bool array
    s2 = I.SiteContext(n, None, None, vs30_measured=jnp.array([True, False, True]))
    assert s2.z1p0 is None
    assert s2.z2p5 is None
    r2 = I.RuptureContext(n, n, n, n, n, n, n, n, ry0=n, zhyp=n, estimated=("ztor=k:loc",))
    assert r2.ry0 is not None
    assert r2.estimated == ("ztor=k:loc",)
    p2 = I.GMMPrediction(*(jnp.ones((3, 2)),) * 4, estimated=("z1p0=k:loc",))
    assert p2.estimated == ("z1p0=k:loc",)
    md2 = I.ModelMetadata("k", "name", reference_keys=("a", "b"))
    assert md2.reference_keys == ("a", "b")
    # field order: ry0 and zhyp directly after rx, then estimated; vs30_measured before estimated
    rnames = [f.name for f in dataclasses.fields(I.RuptureContext)]
    assert rnames[rnames.index("rx") + 1 :] == ["ry0", "zhyp", "estimated"]
    snames = [f.name for f in dataclasses.fields(I.SiteContext)]
    assert snames == ["vs30", "z1p0", "z2p5", "vs30_measured", "estimated"]
    # None is an empty pytree node: leaf counts follow the given arrays only
    assert len(jax.tree_util.tree_leaves(r)) == 8
    assert len(jax.tree_util.tree_leaves(r2)) == 10
    assert len(jax.tree_util.tree_leaves(s)) == 3
    # a Float array is not a Bool flag, and a shape mismatch is rejected
    with pytest.raises(jaxtyping.TypeCheckError):
        I.SiteContext(n, n, n, vs30_measured=n)
    with pytest.raises(jaxtyping.TypeCheckError):
        I.RuptureContext(n, n, n, n, n, n, n, n, ry0=jnp.ones(5))


def _table(periods, ncol=3, seed=0, with_codes=False):
    """Build a generic CoefficientTable in the test: column 0 holds the period, the others are drawn."""
    rng = np.random.default_rng(seed)
    tp = np.asarray(periods, dtype=float)
    rows = np.column_stack([tp, rng.normal(size=(len(tp), ncol - 1))])
    pga = jnp.asarray(rng.normal(size=ncol)) if with_codes else None
    pgv = jnp.asarray(rng.normal(size=ncol)) if with_codes else None
    return base.CoefficientTable(
        periods=jnp.asarray(tp),
        rows=jnp.asarray(rows),
        pga=pga,
        pgv=pgv,
        columns=tuple(f"c{i}" for i in range(ncol)),
        key="generic",
        sha256="0",
        pga_rule="code_row",
    )


@given(periods=period_grids(), data=st.data())
def test_bracket_exact_at_table_periods(periods, data):
    """S5: at a tabulated period w is exactly 0 or 1 and the bracketed value equals the table row bitwise.

    Law: log-period bracketing, w = (ln T - ln T_lo) / (ln T_hi - ln T_lo). Reference key: none (generic table).
    Between two rows the weight is the open-interval ln-ratio, computed here with NumPy independently.
    """
    table = _table(periods)
    tp = np.asarray(table.periods)
    lo, hi, w, inside = base.bracket(table, table.periods)
    assert bool(np.all(np.asarray(inside)))
    q = np.asarray(table.rows[:, 1])
    got = (1.0 - np.asarray(w)) * q[np.asarray(lo)] + np.asarray(w) * q[np.asarray(hi)]
    assert np.array_equal(got, q), "interpolating at a tabulated period must return the row bitwise"
    assert set(np.unique(np.asarray(w)).tolist()) <= {0.0, 1.0}
    k = data.draw(st.integers(min_value=0, max_value=len(tp) - 2))
    frac = data.draw(st.floats(min_value=0.05, max_value=0.95))
    t = float(np.exp(np.log(tp[k]) + frac * (np.log(tp[k + 1]) - np.log(tp[k]))))
    lo2, hi2, w2, inside2 = base.bracket(table, jnp.asarray([t]))
    assert (int(lo2[0]), int(hi2[0])) == (k, k + 1)
    assert bool(inside2[0])
    expected = (np.log(t) - np.log(tp[k])) / (np.log(tp[k + 1]) - np.log(tp[k]))
    assert_roundoff(float(w2[0]) - expected, scale=1.0, n_ops=8, dtype=np.float64, label="bracket weight")
    out = base.bracket(table, jnp.asarray([tp[0] / 2.0, tp[-1] * 2.0]))
    assert not bool(np.any(np.asarray(out[3])))


@given(
    periods=period_grids(),
    frac=st.floats(min_value=0.05, max_value=0.95),
    seed=st.integers(min_value=0, max_value=2**16),
)
def test_interp_is_linear_in_log_period(periods, frac, seed):
    """S5: ``q(T) = (1 - w) q_lo + w q_hi`` with ``w`` linear in ln T, never linear in T.

    Law: log-period interpolation. The expected value is the test's NumPy formula; a linear-in-T implementation
    is shown to fail the same bound on a fixed pair (lesson 1). Reference key: none (generic arrays).
    """
    tp = np.asarray(periods)
    rng = np.random.default_rng(seed)
    q_all = rng.normal(scale=3.0, size=(3, len(tp)))
    k = seed % (len(tp) - 1)
    t = float(np.exp(np.log(tp[k]) + frac * (np.log(tp[k + 1]) - np.log(tp[k]))))
    table = _table(tp)
    _, _, w, _ = base.bracket(table, jnp.asarray([t]))
    got = np.asarray(base.interp_log_period(jnp.asarray(q_all[:, [k]]), jnp.asarray(q_all[:, [k + 1]]), w))
    expected = (1 - frac) * q_all[:, [k]] + frac * q_all[:, [k + 1]]
    scale = float(np.max(np.abs(q_all)))
    # conditioning of w = (ln T - ln T_lo) / (ln T_hi - ln T_lo): each log carries a relative error u, the
    # difference of logs cancels by the factor max|ln| / (ln T_hi - ln T_lo), so n_ops grows with that factor
    kappa = float(
        np.ceil(max(abs(np.log(tp[k])), abs(np.log(tp[k + 1])), abs(np.log(t))) / (np.log(tp[k + 1]) - np.log(tp[k])))
    )
    n_ops = 8 * max(1, int(kappa))
    assert_roundoff(
        float(np.max(np.abs(got - expected))), scale=scale, n_ops=n_ops, dtype=np.float64, label="ln-T interp"
    )
    # mutant: the same formula with w linear in T, on the fixed pair (0.1 s, 1 s) at the log midpoint
    t_lo, t_hi = 0.1, 1.0
    t_mid = float(np.sqrt(t_lo * t_hi))
    w_lin = (t_mid - t_lo) / (t_hi - t_lo)
    q0, q1 = jnp.zeros((1, 1)), jnp.ones((1, 1))
    exact = float(base.interp_log_period(q0, q1, jnp.asarray([0.5]))[0, 0])
    linear = float(base.interp_log_period(q0, q1, jnp.asarray([w_lin]))[0, 0])
    tol = roundoff_atol(8, 1.0, np.float64)
    assert abs(exact - 0.5) <= tol
    assert abs(linear - exact) > tol, "a linear-in-T implementation would pass: the test is vacuous"


def test_period_outside_table_raises():
    """S5: T above the last row, in (0, T_0) or negative raises ValueError (concrete) or error_if (traced).

    Reference key: none (generic table). PGA (T = 0) selects the coded row bitwise, and a table with no PGA row
    refuses T = 0.
    """
    table = _table([0.1, 0.5, 2.0], with_codes=True)
    ok = jnp.asarray([0.1, 0.3, 2.0])
    lo, hi, _w = base.select_rows(table, ok)
    assert lo.shape == hi.shape == (3, 3)
    assert np.array_equal(np.asarray(lo[0]), np.asarray(table.rows[0]))
    for bad in (2.0000001, 0.0999, -0.5):
        with pytest.raises(ValueError, match="outside"):
            base.select_rows(table, jnp.asarray([0.2, bad]))
    lo0, hi0, w0 = base.select_rows(table, jnp.asarray([0.0, 1.0]))
    assert np.array_equal(np.asarray(lo0[0]), np.asarray(table.pga))
    assert np.array_equal(np.asarray(hi0[0]), np.asarray(table.pga))
    assert float(w0[0]) == 0.0
    lo1, _, _ = base.select_rows(table, jnp.asarray([0.0]), kind="PGV")
    assert np.array_equal(np.asarray(lo1[0]), np.asarray(table.pgv))
    nocode = _table([0.1, 0.5, 2.0])
    with pytest.raises(ValueError, match="no PGA row"):
        base.select_rows(nocode, jnp.asarray([0.0]))
    with pytest.raises(ValueError, match="no PGV row"):
        base.select_rows(nocode, jnp.asarray([0.0]), kind="PGV")
    with pytest.raises(ValueError, match="kind"):
        base.select_rows(table, ok, kind="Arias")
    traced = eqx.filter_jit(lambda t: base.select_rows(table, t)[2])
    assert traced(ok).shape == (3,)
    with pytest.raises(eqx.EquinoxRuntimeError, match="outside"):
        traced(jnp.asarray([0.2, 3.0, 0.2]))
    with pytest.raises(eqx.EquinoxRuntimeError, match="outside"):
        traced(jnp.asarray([0.2, 0.05, 0.2]))


@given(
    tau=st.floats(min_value=0.05, max_value=1.5),
    phi=st.floats(min_value=0.05, max_value=1.5),
)
def test_total_sigma_decomposition(tau, phi):
    """S3: ``sigma^2 = tau^2 + phi^2`` (the invariant ``sigma_decomposition``), formed once by ``total_sigma``.

    Reference key: none. The mutant ``tau + phi`` changes sigma^2 by 2 tau phi >= 0.005 at the smallest draw
    (tau = phi = 0.05), far above the bound, so a wrong assembly fails (lesson 1).
    """
    t, p = jnp.full((2, 3), tau), jnp.full((2, 3), phi)
    sigma = np.asarray(base.total_sigma(t, p))
    assert sigma.shape == (2, 3)
    scale = tau * tau + phi * phi
    assert_roundoff(
        float(np.max(np.abs(sigma**2 - scale))), scale=scale, n_ops=4, dtype=np.float64, label="sigma^2 - (tau^2+phi^2)"
    )
    wrong = tau + phi
    assert abs(wrong**2 - scale) > roundoff_atol(4, scale, np.float64), "tau + phi would pass: the test is vacuous"
    zero = np.asarray(base.total_sigma(jnp.zeros((1, 1)), jnp.zeros((1, 1))))
    assert zero[0, 0] == 0.0


def test_sum_terms_follows_the_declared_order_and_keys():
    """S2: ``mean_ln`` is the left fold of the terms in the declared ORDER; a missing or extra term raises.

    Reference key: none. Order is observable in floating point: (1e16 + 1) - 1e16 = 0 but (1e16 - 1e16) + 1 = 1.
    """
    big = jnp.full((2, 3), 1e16)
    one = jnp.ones((2, 3))
    terms = {"a": big, "b": one, "c": -big}
    assert float(base.sum_terms(terms, ("a", "b", "c"))[0, 0]) == 0.0
    assert float(base.sum_terms(terms, ("a", "c", "b"))[0, 0]) == 1.0
    rng = np.random.default_rng(3)
    arrs = {k: jnp.asarray(rng.normal(size=(2, 3))) for k in "wxyz"}
    folded = np.asarray(arrs["w"]) + np.asarray(arrs["x"]) + np.asarray(arrs["y"]) + np.asarray(arrs["z"])
    assert np.array_equal(np.asarray(base.sum_terms(arrs, ("w", "x", "y", "z"))), folded)
    with pytest.raises(ValueError, match="missing"):
        base.sum_terms({"a": one}, ("a", "b"))
    with pytest.raises(ValueError, match="unexpected"):
        base.sum_terms({"a": one, "b": one}, ("a",))
    with pytest.raises(ValueError, match="duplicate"):
        base.sum_terms({"a": one}, ("a", "a"))
    with pytest.raises(ValueError, match="empty"):
        base.sum_terms({}, ())


def test_no_period_tangent_raises_for_jvp_and_vjp():
    """S7, R4: the period is not differentiable; any tangent in ``im.periods`` raises at trace time.

    Reference key: none. Derivatives with respect to the other inputs are untouched (the period tangent is a
    symbolic zero): d/dM sum(T M) = sum(T) in both jit and eager mode.
    """
    t = jnp.asarray([0.1, 1.0, 3.0])

    def f(m, periods):
        return jnp.sum(base.no_period_tangent(periods) * m)

    assert np.array_equal(np.asarray(base.no_period_tangent(t)), np.asarray(t))
    expected = float(np.sum(np.asarray(t)))
    assert float(jax.grad(f)(2.0, t)) == expected
    assert float(jax.jit(jax.grad(f))(2.0, t)) == expected
    _, tangent = jax.jvp(lambda m: f(m, t), (2.0,), (1.0,))
    assert float(tangent) == expected
    with pytest.raises(ValueError, match="period"):
        jax.jvp(lambda p: f(2.0, p), (t,), (jnp.ones(3),))
    with pytest.raises(ValueError, match="period"):
        jax.grad(lambda p: f(2.0, p))(t)
    with pytest.raises(ValueError, match="period"):
        jax.jit(jax.grad(lambda p: f(2.0, p)))(t)
    with pytest.raises(ValueError, match="period"):
        jax.vjp(lambda p: f(2.0, p), t)


def test_safe_log_sqrt_gradients_finite_in_unused_branch():
    """S6(a), S6(c): ``safe_log`` and ``safe_sqrt`` keep gradients finite where the unused branch has x <= 0.

    Reference key: none. The naive ``jnp.where(live, jnp.log(x), 0)`` returns NaN gradients at x <= 0 (asserted),
    so the test can fail; in live lanes the gradient equals 1/x and 1/(2 sqrt x) at round-off.
    """
    x = jnp.asarray([-2.0, 0.0, 0.5, 3.0])
    live = x > 0

    def naive_log(v):
        return jnp.sum(jnp.where(live, jnp.log(v), 0.0))

    def naive_sqrt(v):
        return jnp.sum(jnp.where(live, jnp.sqrt(v), 0.0))

    assert not bool(jnp.all(jnp.isfinite(jax.grad(naive_log)(x))))
    assert not bool(jnp.all(jnp.isfinite(jax.grad(naive_sqrt)(x))))
    g_log = np.asarray(jax.grad(lambda v: jnp.sum(base.safe_log(v, where=live)))(x))
    g_sqrt = np.asarray(jax.grad(lambda v: jnp.sum(base.safe_sqrt(v, where=live)))(x))
    xs = np.asarray(x)
    for name, got, expected in (
        ("safe_log", g_log, np.where(xs > 0, 1.0 / np.where(xs > 0, xs, 1.0), 0.0)),
        ("safe_sqrt", g_sqrt, np.where(xs > 0, 0.5 / np.sqrt(np.where(xs > 0, xs, 1.0)), 0.0)),
    ):
        assert np.all(np.isfinite(got)), name
        assert_roundoff(float(np.max(np.abs(got - expected))), scale=2.0, n_ops=4, dtype=np.float64, label=name)
    assert np.array_equal(np.asarray(base.safe_log(x, where=live))[2:], np.log(xs[2:]))
    assert np.array_equal(np.asarray(base.safe_sqrt(x, where=live))[2:], np.sqrt(xs[2:]))
    assert np.all(np.asarray(base.safe_log(x, where=live))[:2] == 0.0)
    assert np.all(np.asarray(base.safe_sqrt(x, where=live))[:2] == 0.0)
    # second derivative through the guard is finite too (forward over reverse)
    hess = jax.jacfwd(jax.grad(lambda v: jnp.sum(base.safe_log(v, where=live))))(x)
    assert bool(jnp.all(jnp.isfinite(hess)))


def test_safe_exp_gradient_finite_in_unused_branch():
    """S6(d): ``safe_exp`` clamps the argument in the dead branch, so an overflowing exp gives no inf and no NaN.

    Reference key: none. The argument 1e3 is past float64 overflow (exp(710) = inf); the naive
    ``jnp.where(live, jnp.exp(x), 0)`` has a NaN gradient there (asserted), the guarded one is 0 in that lane and
    equals exp(x) in the live lanes.
    """
    x = jnp.asarray([1.0e3, -2.0, 0.5, 1.0e3])
    live = jnp.asarray([False, True, True, False])
    assert not bool(jnp.all(jnp.isfinite(jax.grad(lambda v: jnp.sum(jnp.where(live, jnp.exp(v), 0.0)))(x))))
    value = np.asarray(base.safe_exp(x, where=live))
    grad = np.asarray(jax.grad(lambda v: jnp.sum(base.safe_exp(v, where=live)))(x))
    assert np.all(np.isfinite(value))
    assert np.all(np.isfinite(grad))
    assert np.array_equal(value[1:3], np.exp(np.asarray(x)[1:3]))
    assert np.array_equal(grad[1:3], np.exp(np.asarray(x)[1:3]))
    assert value[0] == 0.0
    assert value[3] == 0.0
    assert grad[0] == 0.0
    assert grad[3] == 0.0


def _fake_leaf(monkeypatch, tmp_path, values, names, *, key="generic.coeffs", status="VERIFIED", sha=None, header=None):
    """Register a one-leaf fake registry whose data file is written under ``tmp_path`` (absolute ``data`` path)."""
    path = tmp_path / "leaf.csv"
    lines = ["# source: test", "# locator: test", f"# columns: {header if header is not None else ','.join(names)}"]
    nl = chr(10)
    body = nl.join(",".join(repr(float(v)) for v in row) for row in np.atleast_2d(values))
    path.write_text(nl.join([*lines, body]) + nl, encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if sha is None else sha
    head, leaf = key.split(".")
    registry = {
        head: {
            leaf: {
                "status": status,
                "source": "test",
                "locator": "test",
                "quote": "test",
                "data": str(path),
                "sha256": digest,
                "units": "",
                "band": 0.0,
                "band_kind": "published",
            }
        }
    }
    monkeypatch.setattr(prov, "_load", lambda: registry)
    return path


def test_load_table_splits_pga_pgv_rows_and_sorts(monkeypatch, tmp_path):
    """S5, R21: code rows (0 PGA, -1 PGV) are split off by code; positive-period rows are sorted ascending.

    Reference key: none (a fake registry leaf is patched into ``_load``). The table is built with the coded rows
    LAST and the periods out of order, as in the four workbook tables.
    """
    names = ("T_s", "a", "b")
    data = np.array(
        [
            [1.0, 11.0, 12.0],
            [0.1, 21.0, 22.0],
            [10.0, 31.0, 32.0],
            [0.5, 41.0, 42.0],
            [0.0, 51.0, 52.0],
            [-1.0, 61.0, 62.0],
        ]
    )
    _fake_leaf(monkeypatch, tmp_path, data, names)
    table = base.load_table("generic.coeffs", names, period_column="T_s")
    assert np.asarray(table.periods).tolist() == [0.1, 0.5, 1.0, 10.0]
    assert np.array_equal(np.asarray(table.rows), data[[1, 3, 0, 2]])
    assert np.array_equal(np.asarray(table.pga), data[4])
    assert np.array_equal(np.asarray(table.pgv), data[5])
    assert table.columns == names
    assert table.key == "generic.coeffs"
    assert table.pga_rule == "code_row"
    assert table.col("b") == 2
    with pytest.raises(ValueError, match="no column"):
        table.col("zzz")
    assert table.sha256 == hashlib.sha256((tmp_path / "leaf.csv").read_bytes()).hexdigest()
    # a table with no coded rows has pga = pgv = None
    _fake_leaf(monkeypatch, tmp_path, data[:4], names)
    plain = base.load_table("generic.coeffs", names, period_column="T_s")
    assert plain.pga is None
    assert plain.pgv is None
    # a second code-0 row, a second code -1 row, an unknown code, a duplicate period and a single row all raise
    two_pga = np.vstack([data, [0.0, 1.0, 2.0]])
    two_pgv = np.vstack([data, [-1.0, 1.0, 2.0]])
    bad_code = np.vstack([data, [-2.0, 1.0, 2.0]])
    duplicate = np.vstack([data, [0.5, 1.0, 2.0]])
    for bad, pattern in (
        (two_pga, "PGA"),
        (two_pgv, "PGV"),
        (bad_code, "code"),
        (duplicate, "duplicate"),
        (data[:1], "two"),
    ):
        _fake_leaf(monkeypatch, tmp_path, bad, names)
        with pytest.raises(ValueError, match=pattern):
            base.load_table("generic.coeffs", names, period_column="T_s")


def test_load_table_shortest_row_pga_rule(monkeypatch, tmp_path):
    """R21: with ``pga_rule="shortest_row"`` PGA is the shortest-period row and coded rows are refused.

    Reference key: none (fake leaf). The I14 report states PGA is its shortest-period row; the real quote is
    checked by the I14 worker's own test.
    """
    names = ("period_s", "alpha1", "gamma")
    data = np.array([[0.5, 1.0, 2.0], [0.01, 3.0, 4.0], [2.0, 5.0, 6.0]])
    _fake_leaf(monkeypatch, tmp_path, data, names)
    table = base.load_table("generic.coeffs", names, period_column="period_s", pga_rule="shortest_row")
    assert table.pga_rule == "shortest_row"
    assert np.array_equal(np.asarray(table.pga), data[1]), "PGA must be the 0.01 s row"
    assert float(table.pga[0]) == float(table.periods[0])
    assert table.pgv is None
    assert np.asarray(table.periods).tolist() == [0.01, 0.5, 2.0], "the shortest row also stays a period row"
    coded = np.vstack([data, [0.0, 7.0, 8.0]])
    _fake_leaf(monkeypatch, tmp_path, coded, names)
    with pytest.raises(ValueError, match="forbids coded rows"):
        base.load_table("generic.coeffs", names, period_column="period_s", pga_rule="shortest_row")
    with pytest.raises(jaxtyping.TypeCheckError):  # the Literal annotation is checked at call time
        base.load_table("generic.coeffs", names, period_column="period_s", pga_rule="nearest")  # type: ignore[arg-type]  # why: deliberately invalid rule name
    with pytest.raises(ValueError, match="period column"):
        base.load_table("generic.coeffs", names, period_column="T")


def test_load_table_rejects_duplicate_and_mismatched_columns(monkeypatch, tmp_path):
    """R23: the ``# columns:`` header must equal the module's COLUMNS exactly (names, order, count, no duplicates).

    Reference key: none (fake leaf). Each failure names the key and the first differing position.
    """
    names = ("T_s", "a", "b", "c")
    data = np.array([[0.1, 1.0, 2.0, 3.0], [1.0, 4.0, 5.0, 6.0], [0.0, 7.0, 8.0, 9.0]])
    _fake_leaf(monkeypatch, tmp_path, data, names)
    assert base.load_table("generic.coeffs", names, period_column="T_s").columns == names
    # (1) a duplicated name in the header (the same name twice at positions 1 and 3)
    _fake_leaf(monkeypatch, tmp_path, data, names, header="T_s,a,b,a")
    with pytest.raises(ValueError, match=r"generic\.coeffs: duplicate column name 'a' at positions 1 and 3"):
        base.load_table("generic.coeffs", ("T_s", "a", "b", "a"), period_column="T_s")
    # (2) one name too many for the data (5 names, 4 columns), the module and the header agreeing with each other
    longer = (*names, "d")
    _fake_leaf(monkeypatch, tmp_path, data, names, header=",".join(longer))
    with pytest.raises(ValueError, match=r"generic\.coeffs: header names 5 columns but the data has 4"):
        base.load_table("generic.coeffs", longer, period_column="T_s")
    # (3) the same names in a different order: first difference at position 1
    swapped = ("T_s", "b", "a", "c")
    _fake_leaf(monkeypatch, tmp_path, data, names, header=",".join(swapped))
    with pytest.raises(ValueError, match=r"generic\.coeffs: header differs .* position 1: 'b' vs 'a'"):
        base.load_table("generic.coeffs", names, period_column="T_s")
    # (4) a renamed column: first difference at position 3
    renamed = ("T_s", "a", "b", "z")
    _fake_leaf(monkeypatch, tmp_path, data, names, header=",".join(renamed))
    with pytest.raises(ValueError, match=r"generic\.coeffs: header differs .* position 3: 'z' vs 'c'"):
        base.load_table("generic.coeffs", names, period_column="T_s")
    # (5) the module's COLUMNS is the wrong one while the header is right
    _fake_leaf(monkeypatch, tmp_path, data, names)
    with pytest.raises(ValueError, match=r"position 2: 'b' vs 'q'"):
        base.load_table("generic.coeffs", ("T_s", "a", "q", "c"), period_column="T_s")
    # (6) no header line at all
    path = _fake_leaf(monkeypatch, tmp_path, data, names)
    text = path.read_text(encoding="utf-8").replace("# columns: T_s,a,b,c", "# note: none")
    path.write_text(text, encoding="utf-8")
    registry = prov._load()
    registry["generic"]["coeffs"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="no '# columns:' header"):
        base.load_table("generic.coeffs", names, period_column="T_s")


def test_load_table_rejects_unverified_and_sha_mismatch(monkeypatch, tmp_path):
    """Registry gate: ``load_table`` reads only VERIFIED leaves whose data file matches the registered sha256.

    Reference key: none (fake leaf patched into ``eqhazard.testing.provenance._load``).
    """
    names = ("T_s", "a")
    data = np.array([[0.1, 1.0], [1.0, 2.0]])
    _fake_leaf(monkeypatch, tmp_path, data, names)
    assert base.load_table("generic.coeffs", names, period_column="T_s").sha256 != "0"
    _fake_leaf(monkeypatch, tmp_path, data, names, status="UNVERIFIED")
    with pytest.raises(prov.UnverifiedReference, match="UNVERIFIED"):
        base.load_table("generic.coeffs", names, period_column="T_s")
    path = _fake_leaf(monkeypatch, tmp_path, data, names, sha="0" * 64)
    with pytest.raises(prov.UnverifiedReference, match="sha256 mismatch"):
        base.load_table("generic.coeffs", names, period_column="T_s")
    assert path.exists()
    _fake_leaf(monkeypatch, tmp_path, data, names)
    with pytest.raises(prov.UnverifiedReference, match="not in registry"):
        base.load_table("generic.absent", names, period_column="T_s")


def test_load_constants_reads_one_row_by_name(monkeypatch, tmp_path):
    """2.3: ``load_constants`` returns ``{name: float}`` for a one-row VERIFIED leaf whose header equals ``names``.

    Reference key: none (fake leaf). Values come back bitwise as stored; a header that differs from ``names`` in
    names or order, a multi-row leaf and an UNVERIFIED leaf each raise.
    """
    names = ("alpha", "beta", "gamma")
    row = np.array([0.1, -2.5, 3.0e-4])
    _fake_leaf(monkeypatch, tmp_path, row, names)
    got = base.load_constants("generic.coeffs", names)
    assert list(got) == list(names)
    assert all(type(v) is float for v in got.values())
    assert np.array_equal(np.array(list(got.values())), row)
    with pytest.raises(ValueError, match="position 1"):
        base.load_constants("generic.coeffs", ("alpha", "gamma", "beta"))
    with pytest.raises(ValueError, match=r"position 3: '\(none\)' vs 'delta'"):
        base.load_constants("generic.coeffs", (*names, "delta"))
    _fake_leaf(monkeypatch, tmp_path, np.vstack([row, row]), names)
    with pytest.raises(ValueError, match="exactly one data row"):
        base.load_constants("generic.coeffs", names)
    _fake_leaf(monkeypatch, tmp_path, row[:1], names[:1])
    assert base.load_constants("generic.coeffs", names[:1]) == {"alpha": 0.1}
    _fake_leaf(monkeypatch, tmp_path, row, names, status="UNVERIFIED")
    with pytest.raises(prov.UnverifiedReference):
        base.load_constants("generic.coeffs", names)


def test_validity_from_registry_empty_when_unverified(monkeypatch, tmp_path):
    """R2: ``validity_from_registry`` builds ``ValidityRange`` rows and returns ``()`` for an UNVERIFIED leaf.

    Reference key: none (fake leaf). Columns are ``<item>_min`` and ``<item>_max``; a missing side (nan) becomes
    an infinite bound, an item with both sides open is omitted, and the item names map to the input names the
    checks use (``M`` to ``magnitude``, ``T`` to ``period``). A model with empty validity refuses to predict.
    """
    header = "M_min,M_max,Rrup_min,Rrup_max,Rjb_min,Rjb_max,Vs30_min,Vs30_max,T_min,T_max"
    row = np.array([3.0, 8.5, 0.0, 300.0, np.nan, np.nan, 180.0, np.nan, 0.0, 10.0])
    names = ("M", "Rrup", "Rjb", "Vs30", "T")
    units = ("1", "km", "km", "m/s", "s")
    _fake_leaf(monkeypatch, tmp_path, row, header.split(","))
    got = base.validity_from_registry("generic.coeffs", names, units)
    assert [v.name for v in got] == ["magnitude", "rrup", "vs30", "period"]
    assert [(v.lo, v.hi) for v in got] == [(3.0, 8.5), (0.0, 300.0), (180.0, np.inf), (0.0, 10.0)]
    assert [v.units for v in got] == ["1", "km", "m/s", "s"]
    assert all(isinstance(v, I.ValidityRange) for v in got)
    # lower side open: -inf; unknown item names keep their own name
    _fake_leaf(monkeypatch, tmp_path, np.array([np.nan, 5.0, 1.0, 2.0]), ["Z_min", "Z_max", "q_min", "q_max"])
    open_lo = base.validity_from_registry("generic.coeffs", ("Z", "q"), ("1", "1"))
    assert [(v.name, v.lo, v.hi) for v in open_lo] == [("Z", -np.inf, 5.0), ("q", 1.0, 2.0)]
    # an UNVERIFIED leaf, a sha256 mismatch and an absent key give an empty tuple (the model then refuses to predict)
    _fake_leaf(monkeypatch, tmp_path, row, header.split(","), status="UNVERIFIED")
    assert base.validity_from_registry("generic.coeffs", names, units) == ()
    _fake_leaf(monkeypatch, tmp_path, row, header.split(","), sha="0" * 64)
    assert base.validity_from_registry("generic.coeffs", names, units) == ()
    _fake_leaf(monkeypatch, tmp_path, row, header.split(","))
    assert base.validity_from_registry("generic.absent", names, units) == ()
    # structural errors are not swallowed
    with pytest.raises(ValueError, match="no column 'X_min'"):
        base.validity_from_registry("generic.coeffs", ("X",), ("1",))
    with pytest.raises(ValueError, match="one unit per item"):
        base.validity_from_registry("generic.coeffs", names, units[:2])
    _fake_leaf(monkeypatch, tmp_path, np.array([9.0, 3.0]), ["M_min", "M_max"])
    with pytest.raises(ValueError, match=r"lo=9\.0 > hi=3\.0"):
        base.validity_from_registry("generic.coeffs", ("M",), ("1",))


def _ruptures(n=3, **kw):
    one = jnp.ones(n)
    fields = {
        "magnitude": 6.0 * one,
        "rake": 0.0 * one,
        "dip": 90.0 * one,
        "ztor": 0.0 * one,
        "width": 10.0 * one,
        "rjb": 10.0 * one,
        "rrup": 11.0 * one,
        "rx": 5.0 * one,
    }
    fields.update(kw)
    return I.RuptureContext(**fields)


def _sites(n=3, **kw):
    fields = {"vs30": 400.0 * jnp.ones(n)}
    fields.update(kw)
    return I.SiteContext(**fields)


def _ims(periods=(0.1, 1.0), **kw):
    return I.IMSpec(jnp.asarray(periods), jnp.asarray(0.05), **kw)


_VALIDITY = (
    I.ValidityRange("magnitude", 3.0, 8.5, "1"),
    I.ValidityRange("rrup", 0.0, 300.0, "km"),
    I.ValidityRange("vs30", 180.0, 1000.0, "m/s"),
    I.ValidityRange("period", 0.0, 10.0, "s"),
)


def _metadata(validity=_VALIDITY, ad_modes=frozenset({"jvp", "vjp"})):
    return I.ModelMetadata("test.toy", "toy", ad_modes=ad_modes, validity=validity, family="test")


def test_check_static_inputs_names_the_problem():
    """R2, 2.3: static inputs outside validity, missing required inputs, a wrong component or kind raise ValueError.

    Reference key: none. Boundary values lo and hi pass; a value just outside each side raises naming the input,
    lo and hi; an empty validity (UNVERIFIED leaf) refuses to predict; traced values raise through ``error_if``.
    """
    md = _metadata()
    base.check_static_inputs(md, _ruptures(), _sites(), _ims(), required=())
    edge = _ruptures(magnitude=jnp.asarray([3.0, 8.5, 6.0]), rrup=jnp.asarray([0.0, 300.0, 1.0]))
    base.check_static_inputs(md, edge, _sites(vs30=jnp.asarray([180.0, 1000.0, 500.0])), _ims((0.0, 10.0)), required=())
    for field, value, name in (
        ("magnitude", 2.999, "magnitude"),
        ("magnitude", 8.501, "magnitude"),
        ("rrup", -0.001, "rrup"),
        ("rrup", 300.001, "rrup"),
    ):
        bad = _ruptures(**{field: jnp.asarray([6.0, value, 6.0])})
        with pytest.raises(ValueError, match=rf"test\.toy: {name} outside \[.*\]"):
            base.check_static_inputs(md, bad, _sites(), _ims(), required=())
    for value in (179.9, 1000.1):
        with pytest.raises(ValueError, match="vs30 outside"):
            base.check_static_inputs(
                md, _ruptures(), _sites(vs30=jnp.asarray([400.0, value, 400.0])), _ims(), required=()
            )
    with pytest.raises(ValueError, match="period outside"):
        base.check_static_inputs(md, _ruptures(), _sites(), _ims((0.1, 10.5)), required=())
    with pytest.raises(ValueError, match="nan"):
        base.check_static_inputs(
            md, _ruptures(magnitude=jnp.asarray([6.0, jnp.nan, 6.0])), _sites(), _ims(), required=()
        )
    # required inputs: every missing one is named
    with pytest.raises(ValueError, match=r"requires ry0, vs30_measured"):
        base.check_static_inputs(
            md, _ruptures(zhyp=jnp.zeros(3)), _sites(), _ims(), required=("ry0", "zhyp", "vs30_measured")
        )
    zero = jnp.zeros(3)
    base.check_static_inputs(
        md,
        _ruptures(ry0=zero, zhyp=zero),
        _sites(vs30_measured=jnp.ones(3, bool)),
        _ims(),
        required=("ry0", "zhyp", "vs30_measured"),
    )
    with pytest.raises(ValueError, match="unknown required input"):
        base.check_static_inputs(md, _ruptures(), _sites(), _ims(), required=("nonsense",))
    # IM definition
    with pytest.raises(ValueError, match="RotD50"):
        base.check_static_inputs(md, _ruptures(), _sites(), _ims(component="GMRotI50"), required=())
    with pytest.raises(ValueError, match="kind"):
        base.check_static_inputs(md, _ruptures(), _sites(), _ims(kind="AI"), required=())
    # PGV and PGA ignore the period values
    base.check_static_inputs(md, _ruptures(), _sites(), _ims((99.0,), kind="PGV"), required=())
    # empty validity: the model refuses to predict
    with pytest.raises(ValueError, match=r"test\.toy UNVERIFIED"):
        base.check_static_inputs(_metadata(validity=()), _ruptures(), _sites(), _ims(), required=())
    # traced inputs go through error_if
    flagged = eqx.filter_jit(lambda r, s, i: base.flag_traced_inputs(md, r, s, i)[0].magnitude)
    assert flagged(_ruptures(), _sites(), _ims()).shape == (3,)
    with pytest.raises(eqx.EquinoxRuntimeError, match="magnitude outside"):
        flagged(_ruptures(magnitude=jnp.asarray([6.0, 9.0, 6.0])), _sites(), _ims())
    flagged_vs = eqx.filter_jit(lambda r, s, i: base.flag_traced_inputs(md, r, s, i)[1].vs30)
    with pytest.raises(eqx.EquinoxRuntimeError, match="vs30 outside"):
        flagged_vs(_ruptures(), _sites(vs30=jnp.asarray([400.0, 50.0, 400.0])), _ims())


_TOY_COLUMNS = ("T_s", "c1", "c2", "c3", "c4")


class _Toy(I.AbstractGroundMotionModel):
    """A two-term toy GMM on a generic table: ``ln Y = c1 M + c2 ln Rrup`` with tau = c3 and phi = c4 (test only)."""

    metadata: ClassVar[I.ModelMetadata] = _metadata()
    TERM_ORDER: ClassVar[tuple[str, ...]] = ("f1", "f2")
    REQUIRED_INPUTS: ClassVar[tuple[str, ...]] = ("ry0",)
    table: base.CoefficientTable

    def predict(self, rupture, site, im):
        return base.model_predict(self, rupture, site, im, self._evaluate)

    def terms(self, rupture, site, im):
        return base.interpolated_evaluation(self.table, rupture, site, im, self._evaluate).terms

    @staticmethod
    def _evaluate(coef, rupture, site, im):
        m = rupture.magnitude[:, None]
        shape = jnp.broadcast_to(coef[None, :, 3], (m.shape[0], coef.shape[0]))
        terms = {"f1": coef[None, :, 1] * m, "f2": coef[None, :, 2] * jnp.log(rupture.rrup)[:, None]}
        return base.Evaluation(terms, shape, jnp.broadcast_to(coef[None, :, 4], shape.shape), ("toy=k:loc",))


def _toy():
    rng = np.random.default_rng(11)
    tp = np.array([0.1, 1.0, 5.0, 0.0, -1.0])
    rows = np.column_stack([tp, rng.normal(size=(5, 2)), rng.uniform(0.2, 0.5, size=(5, 2))])
    table = base.CoefficientTable(
        periods=jnp.asarray(tp[:3]),
        rows=jnp.asarray(rows[:3]),
        pga=jnp.asarray(rows[3]),
        pgv=jnp.asarray(rows[4]),
        columns=_TOY_COLUMNS,
        key="toy",
        sha256="0",
        pga_rule="code_row",
    )
    return _Toy(table), rows


def _toy_expected(rows, m, rrup, w, i_lo, i_hi):
    """NumPy ln Y, tau and phi at the bracketing rows i_lo and i_hi mixed with weight w (the test's own formula)."""

    def lny(i):
        return rows[i, 1] * m + rows[i, 2] * np.log(rrup)

    return (
        (1 - w) * lny(i_lo) + w * lny(i_hi),
        (1 - w) * rows[i_lo, 3] + w * rows[i_hi, 3],
        (1 - w) * rows[i_lo, 4] + w * rows[i_hi, 4],
    )


def test_model_predict_assembles_the_single_prediction_path():
    """S1, S2, S3, S5, 2.3: ``model_predict`` interpolates whole-row evaluations, sums terms once, shifts to m/s^2.

    Reference key: none (toy model on a generic table). Expected values are rebuilt in NumPy from the test's own
    rows: ``mean_ln = ln Y_g + ln g_n`` with ``ln Y_g`` mixed in ln T, tau and phi mixed the same way, sigma the
    root of the SUM OF SQUARES of the mixed tau and phi, and ``estimated`` the ordered union of three sources.
    """
    model, rows = _toy()
    m = np.array([5.5, 6.5, 7.0])
    rrup = np.array([5.0, 20.0, 80.0])
    rupture = _ruptures(
        magnitude=jnp.asarray(m), rrup=jnp.asarray(rrup), ry0=jnp.zeros(3), estimated=("ztor=k2:loc2", "toy=k:loc")
    )
    site = _sites(estimated=("z1p0=k3:loc3",))
    shift = units.ln_acceleration_shift("g", "m/s^2")
    t_mid = math.sqrt(0.1 * 1.0)
    periods = jnp.asarray([0.1, t_mid, 1.0, 5.0, 0.0])
    pred = model.predict(rupture, site, _ims(tuple(periods.tolist())))
    assert pred.mean_ln.shape == pred.sigma.shape == (3, 5)
    cases = ((0, 0, 0.0), (0, 1, 0.5), (1, 2, 0.0), (2, 2, 0.0))
    for col, (lo, hi, w) in enumerate(cases[:3]):
        lny, tau, phi = _toy_expected(rows, m, rrup, w, lo, hi)
        scale = max(float(np.max(np.abs(rows[i, 1] * m) + np.abs(rows[i, 2] * np.log(rrup)))) for i in (lo, hi)) + abs(
            shift
        )
        got = np.asarray(pred.mean_ln[:, col])
        assert_roundoff(
            float(np.max(np.abs(got - (lny + shift)))),
            scale=scale,
            n_ops=40,
            dtype=np.float64,
            label=f"toy mean_ln col {col}",
        )
        assert_roundoff(
            float(np.max(np.abs(np.asarray(pred.tau[:, col]) - tau))),
            scale=1.0,
            n_ops=8,
            dtype=np.float64,
            label="toy tau",
        )
        assert_roundoff(
            float(np.max(np.abs(np.asarray(pred.phi[:, col]) - phi))),
            scale=1.0,
            n_ops=8,
            dtype=np.float64,
            label="toy phi",
        )
        assert_roundoff(
            float(np.max(np.abs(np.asarray(pred.sigma[:, col]) - np.sqrt(tau**2 + phi**2)))),
            scale=1.0,
            n_ops=8,
            dtype=np.float64,
            label="toy sigma",
        )
    # exact at a tabulated period: the direct evaluation of the row (w = 0 selects the row alone)
    direct = rows[0, 1] * m + rows[0, 2] * np.log(rrup)
    defect = float(np.max(np.abs(np.asarray(pred.mean_ln[:, 0]) - shift - direct)))
    assert_roundoff(
        defect, scale=float(np.max(np.abs(direct))) + abs(shift), n_ops=40, dtype=np.float64, label="toy row 0"
    )
    # PGA column (period 0) uses the coded row
    lny_pga = rows[3, 1] * m + rows[3, 2] * np.log(rrup)
    pga_defect = float(np.max(np.abs(np.asarray(pred.mean_ln[:, 4]) - shift - lny_pga)))
    assert_roundoff(
        pga_defect, scale=float(np.max(np.abs(lny_pga))) + abs(shift), n_ops=40, dtype=np.float64, label="toy PGA"
    )
    assert np.array_equal(np.asarray(pred.tau[:, 4]), np.full(3, rows[3, 3]))
    assert pred.mean_ln.dtype == jnp.float64
    pgv = model.predict(rupture, site, _ims((7.0, 8.0), kind="PGV"))
    assert np.array_equal(np.asarray(pgv.phi), np.full((3, 2), rows[4, 4]))
    # terms and mean_ln share one summation: mean_ln - shift is sum_terms of the interpolated terms
    ims = _ims((0.1, t_mid))
    terms = model.terms(rupture, site, ims)
    total = base.sum_terms(terms, model.TERM_ORDER)
    again = model.predict(rupture, site, ims).mean_ln
    assert np.array_equal(np.asarray(again), np.asarray(total + shift))
    # estimated: evaluation entries first, then rupture, then site, duplicates dropped
    assert pred.estimated == ("toy=k:loc", "ztor=k2:loc2", "z1p0=k3:loc3")
    # an interpolated sigma is NOT the interpolation of sigma (S3: sigma formed after mixing tau and phi)
    mixed_sigma = 0.5 * (np.hypot(rows[0, 3], rows[0, 4]) + np.hypot(rows[1, 3], rows[1, 4]))
    assert abs(float(pred.sigma[0, 1]) - mixed_sigma) > roundoff_atol(8, mixed_sigma, np.float64)


def test_mean_ln_derivative_rejects_undeclared_modes():
    """S7, R5: ``mean_ln_derivative`` serves exactly the declared AD modes and the declared ``wrt`` inputs.

    Reference key: none (toy model). Law: for ``ln Y = c1 M + c2 ln Rrup`` at a tabulated period the jvp equals
    ``c1 dM`` and ``c2 dRrup / Rrup``; the adjoint identity ``<J dx, y> = <dx, J^T y>`` holds at round-off.
    """
    model, rows = _toy()
    m = jnp.asarray([5.5, 6.5, 7.0])
    rrup = jnp.asarray([5.0, 20.0, 80.0])
    rupture = _ruptures(magnitude=m, rrup=rrup, ry0=jnp.zeros(3))
    site = _sites()
    im = _ims((1.0, 5.0))
    declared = model.metadata.ad_modes
    assert declared == {"jvp", "vjp"}
    kw = {"wrt": "magnitude", "direction": jnp.ones(3)}
    for mode in sorted(set(get_args(I.ADMode)) - declared):
        with pytest.raises(ValueError, match=r"not declared.*\['jvp', 'vjp'\]"):
            base.mean_ln_derivative(model, rupture, site, im, mode=mode, **kw)  # type: ignore[arg-type]  # why: undeclared modes on purpose
    for wrt in ("period", "rjb", "z1p0"):
        with pytest.raises(ValueError, match="wrt"):
            base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt=wrt, direction=jnp.ones(3))
    # jvp: d mean_ln / d M = c1 at both tabulated periods
    jm = base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt="magnitude", direction=jnp.ones(3))
    assert jm.shape == (3, 2)
    expect_m = np.broadcast_to(rows[[1, 2], 1], (3, 2))
    assert_roundoff(
        float(np.max(np.abs(np.asarray(jm) - expect_m))),
        scale=float(np.max(np.abs(expect_m))),
        n_ops=8,
        dtype=np.float64,
        label="toy dM",
    )
    # jvp along the distance path: d mean_ln = c2 dRrup / Rrup
    d_rrup = jnp.asarray([0.5, 1.0, 2.0])
    path = {"rjb": jnp.zeros(3), "rrup": d_rrup, "rx": jnp.zeros(3), "ry0": jnp.zeros(3)}
    jp = base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt="rrup_path", direction=path)
    expect_p = rows[[1, 2], 2][None, :] * np.asarray(d_rrup / rrup)[:, None]
    assert_roundoff(
        float(np.max(np.abs(np.asarray(jp) - expect_p))),
        scale=float(np.max(np.abs(expect_p))),
        n_ops=8,
        dtype=np.float64,
        label="toy dRrup",
    )
    # vs30 is not used by the toy: derivative exactly 0
    jv = base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt="vs30", direction=jnp.ones(3))
    assert float(jnp.max(jnp.abs(jv))) == 0.0
    # adjoint identity <J dx, y> = <dx, J^T y> for magnitude and for the path
    y = jnp.asarray(np.random.default_rng(5).normal(size=(3, 2)))
    dx = jnp.asarray([0.3, -1.0, 0.7])
    jdx = base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt="magnitude", direction=dx)
    jty = base.mean_ln_derivative(model, rupture, site, im, mode="vjp", wrt="magnitude", direction=y)
    lhs, rhs = float(jnp.sum(jdx * y)), float(jnp.sum(dx * jty))
    scale = float(jnp.sum(jnp.abs(jdx * y)))
    assert_roundoff(lhs - rhs, scale=scale, n_ops=16, dtype=np.float64, label="adjoint magnitude")
    path_dx = {k: jnp.asarray(np.random.default_rng(i).normal(size=3)) for i, k in enumerate(path)}
    jdx_p = base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt="rrup_path", direction=path_dx)
    jty_p = base.mean_ln_derivative(model, rupture, site, im, mode="vjp", wrt="rrup_path", direction=y)
    rhs_p = sum(float(jnp.sum(path_dx[k] * jty_p[k])) for k in path)
    assert_roundoff(
        float(jnp.sum(jdx_p * y)) - rhs_p,
        scale=float(jnp.sum(jnp.abs(jdx_p * y))),
        n_ops=16,
        dtype=np.float64,
        label="adjoint path",
    )
    # the path direction must name exactly the distance fields the rupture carries
    with pytest.raises(ValueError, match="rrup_path direction"):
        base.mean_ln_derivative(model, rupture, site, im, mode="jvp", wrt="rrup_path", direction={"rrup": d_rrup})
    # a tangent in the periods raises through predict (S7)
    with pytest.raises(ValueError, match="period"):
        jax.jvp(
            lambda p: model.predict(rupture, site, dataclasses.replace(im, periods=p)).mean_ln,
            (im.periods,),
            (jnp.ones(2),),
        )


def test_model_predict_enforces_inputs_and_agrees_under_jit():
    """2.3: ``predict`` through ``model_predict`` refuses missing or out-of-range input and is jit-stable.

    Reference key: none (toy model). eager and ``filter_jit`` agree at round-off; an out-of-range traced
    magnitude raises through ``error_if`` and a missing ``ry0`` raises ValueError naming it.
    """
    model, _ = _toy()
    rupture = _ruptures(ry0=jnp.zeros(3))
    site, im = _sites(), _ims((0.1, 0.3, 5.0))
    eager = model.predict(rupture, site, im)
    jitted = eqx.filter_jit(model.predict)(rupture, site, im)
    for name in ("mean_ln", "tau", "phi", "sigma"):
        a, b = np.asarray(getattr(eager, name)), np.asarray(getattr(jitted, name))
        assert_roundoff(
            float(np.max(np.abs(a - b))),
            scale=float(np.max(np.abs(a))),
            n_ops=40,
            dtype=np.float64,
            label=f"jit vs eager {name}",
        )
    assert jitted.estimated == eager.estimated == ("toy=k:loc",)
    with pytest.raises(ValueError, match="requires ry0"):
        model.predict(_ruptures(), site, im)
    with pytest.raises(ValueError, match="magnitude outside"):
        model.predict(_ruptures(ry0=jnp.zeros(3), magnitude=jnp.asarray([6.0, 9.5, 6.0])), site, im)
    with pytest.raises(eqx.EquinoxRuntimeError, match="magnitude outside"):
        eqx.filter_jit(model.predict)(_ruptures(ry0=jnp.zeros(3), magnitude=jnp.asarray([6.0, 9.5, 6.0])), site, im)
    with pytest.raises(ValueError, match="outside"):
        model.predict(rupture, site, _ims((0.05,)))
    f32 = model.predict(
        _ruptures(ry0=jnp.zeros(3, jnp.float32)).__class__(
            *(
                jnp.asarray(getattr(rupture, f), jnp.float32)
                for f in ("magnitude", "rake", "dip", "ztor", "width", "rjb", "rrup", "rx")
            ),
            ry0=jnp.zeros(3, jnp.float32),
        ),
        I.SiteContext(jnp.asarray(site.vs30, jnp.float32)),
        I.IMSpec(jnp.asarray([0.1, 0.3, 5.0], jnp.float32), jnp.asarray(0.05, jnp.float32)),
    )
    assert f32.mean_ln.dtype == jnp.float32
    scale = float(np.max(np.abs(np.asarray(eager.mean_ln))))
    defect = float(np.max(np.abs(np.asarray(f32.mean_ln, dtype=np.float64) - np.asarray(eager.mean_ln))))
    assert_roundoff(defect, scale=scale, n_ops=40, dtype=np.float32, label="float32 vs float64 mean_ln")
