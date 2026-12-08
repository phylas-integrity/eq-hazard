"""Unit tests of ``eqhazard.source.msr`` (contract phase-04 section 2.4, E10, R7, R8).

Reference key: none. Every table here is synthetic (random coefficients drawn by Hypothesis or fixed design
numbers), never a published value; the published tables are checked in ``tests/validation/source/test_msr.py``.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eqhazard import registry
from eqhazard.source import msr
from eqhazard.source.msr import RakeClass
from eqhazard.testing.tolerances import (
    ToleranceError,
    assert_array_roundoff,
    assert_roundoff,
    assert_taylor_slopes,
)

pytestmark = pytest.mark.unit

_NAN = float("nan")
_F64 = "float64"
_TILING = (RakeClass(-180.0, -45.0, 1), RakeClass(-45.0, 45.0, 2), RakeClass(45.0, 180.0, 3))


def _row(relation, mech, form, a, b, s=_NAN, lo=_NAN, hi=_NAN):
    return [relation, mech, form, a, _NAN, b, _NAN, s, lo, hi, _NAN, _NAN]


def _table(rows):
    return jnp.asarray(np.array(rows, dtype=float))


_coef = st.floats(min_value=-6.0, max_value=6.0, allow_nan=False)
_slope = st.floats(min_value=0.3, max_value=2.5, allow_nan=False)
_sig = st.floats(min_value=0.05, max_value=0.6, allow_nan=False)
_mag = st.floats(min_value=4.0, max_value=8.0, allow_nan=False)


# ---------------------------------------------------------------- classify_rake
def test_classify_rake_half_open_intervals_and_closed_end():
    """Intervals are half-open (lo <= rake < hi); the last one is closed at 180; edges go to the upper class."""
    rake = jnp.array([-180.0, -45.0, -44.9999, 0.0, 45.0, 179.0, 180.0])
    got = np.asarray(msr.classify_rake(rake, _TILING)).tolist()
    assert got == [1, 2, 2, 2, 3, 3, 3]


@pytest.mark.parametrize(
    "classes",
    [
        (),
        (RakeClass(-170.0, 180.0, 1),),
        (RakeClass(-180.0, 0.0, 1), RakeClass(10.0, 180.0, 2)),
        (RakeClass(-180.0, 20.0, 1), RakeClass(0.0, 180.0, 2)),
        (RakeClass(-180.0, -180.0, 1), RakeClass(-180.0, 180.0, 2)),
    ],
    ids=["empty", "short", "gap", "overlap", "empty-interval"],
)
def test_classify_rake_rejects_bad_tilings(classes):
    """Classes that do not tile [-180, 180] raise ValueError."""
    with pytest.raises(ValueError, match="rake class"):
        msr.classify_rake(jnp.array([0.0]), classes)


def test_classify_rake_unclassified_concrete_and_traced():
    """A rake outside [-180, 180] raises ValueError (concrete) and an error under jit (traced)."""
    with pytest.raises(ValueError, match="unclassified"):
        msr.classify_rake(jnp.array([0.0, 181.0]), _TILING)
    with pytest.raises(ValueError, match="unclassified"):
        msr.classify_rake(jnp.array([jnp.nan]), _TILING)
    f = jax.jit(lambda r: msr.classify_rake(r, _TILING))
    assert np.asarray(f(jnp.array([10.0, 90.0]))).tolist() == [2, 3]
    with pytest.raises(Exception, match="unclassified"):
        f(jnp.array([200.0]))


# ---------------------------------------------------------------- evaluate_rows
@given(a=_coef, b=_slope, s=_sig, M=_mag)
def test_evaluate_rows_form0_matches_formula_and_sigma(a, b, s, M):
    """E10 form 0: log10 X = a + b M and sigma_ln = ln(10) s, at round-off; swapped a and b must fail (control)."""
    table = _table([_row(1, 1, 0, a, b, s), _row(1, 2, 0, b, a, s)])
    med, sig = msr.evaluate_rows(table, 1, jnp.array([1]), jnp.array([M]))
    scale = abs(a) + abs(b) * abs(M)
    assert_roundoff(abs(math.log10(float(med[0])) - (a + b * M)), scale=scale, n_ops=8, dtype=_F64, label="msr form0")
    assert_roundoff(
        abs(float(sig[0]) - math.log(10.0) * s), scale=math.log(10.0) * s, n_ops=2, dtype=_F64, label="sigma0"
    )
    # control: the swapped-coefficient row (mech 2) must not reproduce row 1 unless a == b
    med2, _ = msr.evaluate_rows(table, 1, jnp.array([2]), jnp.array([M]))
    wrong = abs(math.log10(float(med2[0])) - (a + b * M))
    if abs(a - b) * max(1.0, abs(M - 1.0)) > 1e-6:
        with pytest.raises(ToleranceError):
            assert_roundoff(wrong, scale=scale, n_ops=8, dtype=_F64, label="msr control swapped")


@given(a=_coef, b=_slope, s=_sig, M=_mag)
def test_evaluate_rows_form1_is_exact_inverse_with_nan_sigma(a, b, s, M):
    """E10 form 1: the published form M = a + b log10 X is reproduced from the median; sigma_ln is NaN (R7)."""
    table = _table([_row(2, 1, 1, a, b, s)])
    med, sig = msr.evaluate_rows(table, 2, jnp.array([1]), jnp.array([M]))
    back = a + b * math.log10(float(med[0]))
    log10x = (M - a) / b
    assert_roundoff(
        abs(back - M), scale=abs(a) + abs(b) * abs(log10x), n_ops=8, dtype=_F64, label="msr form1 round trip"
    )
    assert bool(jnp.isnan(sig[0]))


def test_evaluate_rows_prefers_form0_and_selects_by_mech_per_element():
    """Form 0 beats form 1 for the same (relation, mech); each element uses the row of its own mech code."""
    table = _table([_row(1, 1, 1, 0.5, 2.0), _row(1, 1, 0, 1.0, 0.5, 0.3), _row(1, 2, 1, -1.0, 4.0)])
    mech = jnp.array([1, 2, 1])
    M = jnp.array([5.0, 5.0, 6.0])
    med, sig = msr.evaluate_rows(table, 1, mech, M)
    expect = np.array([10 ** (1.0 + 0.5 * 5.0), 10 ** ((5.0 + 1.0) / 4.0), 10 ** (1.0 + 0.5 * 6.0)])
    assert_array_roundoff(med, expect, n_ops=8, dtype=_F64, label="msr per-element rows")
    assert np.isnan(np.asarray(sig)).tolist() == [False, True, False]


def test_evaluate_rows_missing_combination_raises_or_flags():
    """A missing (relation, mech) raises ValueError for concrete input and gives NaN under jit."""
    table = _table([_row(1, 1, 0, 1.0, 0.5, 0.3)])
    with pytest.raises(ValueError, match="no row"):
        msr.evaluate_rows(table, 2, jnp.array([1]), jnp.array([5.0]))
    with pytest.raises(ValueError, match="no row"):
        msr.evaluate_rows(table, 1, jnp.array([9]), jnp.array([5.0]))
    med, sig = jax.jit(lambda t, m, M: msr.evaluate_rows(t, 1, m, M))(table, jnp.array([9]), jnp.array([5.0]))
    assert bool(jnp.isnan(med[0]))
    assert bool(jnp.isnan(sig[0]))


def test_evaluate_rows_duplicate_rows_are_ambiguous():
    """Two rows of one (relation, mech, form) raise ValueError for concrete input."""
    table = _table([_row(1, 1, 0, 1.0, 0.5, 0.3), _row(1, 1, 0, 2.0, 0.6, 0.3)])
    with pytest.raises(ValueError, match="ambiguous"):
        msr.evaluate_rows(table, 1, jnp.array([1]), jnp.array([5.0]))


def test_evaluate_rows_table_is_stop_gradient():
    """The table is a constant for AD: the gradient with respect to it is exactly 0."""
    table = _table([_row(1, 1, 0, 1.0, 0.5, 0.3)])
    g = jax.grad(lambda t: msr.evaluate_rows(t, 1, jnp.array([1]), jnp.array([5.0]))[0][0])(table)
    assert float(jnp.max(jnp.abs(g))) == 0.0


# ---------------------------------------------------------------- validity
def test_magnitude_in_validity_uses_form0_range_only():
    """Form 0 rows with a finite range flag out-of-range M; form 1 rows and NaN ranges never do."""
    table = _table(
        [_row(1, 1, 0, 1.0, 0.5, 0.3, 5.0, 7.0), _row(2, 1, 1, 1.0, 0.5, 0.3, 1.0, 10.0), _row(3, 1, 0, 1.0, 0.5)]
    )
    m = jnp.array([1])
    ok = lambda rel, mag: bool(msr.magnitude_in_validity(table, rel, m, jnp.array([mag]))[0])  # noqa: E731
    assert ok(1, 5.0)
    assert ok(1, 7.0)
    assert ok(1, 6.0)
    assert not ok(1, 4.99)
    assert not ok(1, 7.01)
    assert ok(2, 99.0)
    assert ok(3, 99.0)


# ---------------------------------------------------------------- power_law_segments
def test_power_law_segments_chooses_segment_and_flags_ends():
    """Segments are lo <= X < hi; X below the first lo and at or above the last hi are flagged; X>0 is guarded."""
    table = _table(
        [
            _row(1, 1, 2, 0.5, 1.0, lo=10.0, hi=100.0),
            _row(1, 1, 2, 1.0, 0.5, lo=100.0, hi=1000.0),
            _row(1, 2, 2, 0.0, 1.0, lo=0.0),
        ]
    )
    X = jnp.array([5.0, 10.0, 99.0, 100.0, 999.0, 1000.0])
    y, below, above = msr.power_law_segments(table, 1, jnp.ones(6, dtype=int), X)
    expect = np.array(
        [
            _NAN,
            10 ** (0.5 + math.log10(10.0)),
            10 ** (0.5 + math.log10(99.0)),
            10 ** (1.0 + 0.5 * 2.0),
            10 ** (1.0 + 0.5 * math.log10(999.0)),
            _NAN,
        ]
    )
    np.testing.assert_array_equal(np.isnan(np.asarray(y)), np.isnan(expect))
    finite = ~np.isnan(expect)
    assert_array_roundoff(np.asarray(y)[finite], expect[finite], n_ops=8, dtype=_F64, label="msr power-law segments")
    assert np.asarray(below).tolist() == [True, False, False, False, False, False]
    assert np.asarray(above).tolist() == [False, False, False, False, False, True]
    # open-ended segment (hi NaN): never above
    _, _, above2 = msr.power_law_segments(table, 1, jnp.full(2, 2), jnp.array([1.0, 1e9]))
    assert np.asarray(above2).tolist() == [False, False]
    with pytest.raises(ValueError, match="no form-2 row"):
        msr.power_law_segments(table, 7, jnp.ones(1, dtype=int), jnp.array([1.0]))


# ---------------------------------------------------------------- LogLinearScaling
def _loglinear(a=-3.0, b=0.9, sig=0.25, rho=2.0):
    return msr.LogLinearScaling(
        a=jnp.asarray(a), b=jnp.asarray(b), sigma_log10=jnp.asarray(sig), aspect_ratio=jnp.asarray(rho)
    )


@given(a=_coef, b=_slope, sig=_sig, rho=st.floats(min_value=0.2, max_value=20.0), M=_mag)
def test_loglinear_length_times_width_is_area(a, b, sig, rho, M):
    """L W = A and L / W = rho at round-off; sigma_ln(A) = ln(10) sigma_log10 and half of it for L and W."""
    model = _loglinear(a, b, sig, rho)
    m, r = jnp.array([M]), jnp.array([0.0])
    area, sa = model.area(m, r)
    length, sl = model.length(m, r)
    width, sw = model.width(m, r)
    assert_roundoff(abs(float(length[0] * width[0] - area[0])), scale=float(area[0]), n_ops=8, dtype=_F64, label="LW=A")
    assert_roundoff(abs(float(length[0] / width[0] - rho)), scale=rho, n_ops=8, dtype=_F64, label="L/W=rho")
    assert_roundoff(
        abs(float(sa[0]) - math.log(10.0) * sig), scale=math.log(10.0) * sig, n_ops=2, dtype=_F64, label="loglin sigma"
    )
    assert float(sl[0]) == float(sw[0]) == float(sa[0]) / 2.0


def test_loglinear_validation_errors():
    """A non-positive aspect ratio or a negative sigma raises ValueError at construction."""
    with pytest.raises(ValueError, match="aspect_ratio"):
        _loglinear(rho=0.0)
    with pytest.raises(ValueError, match="sigma_log10"):
        _loglinear(sig=-0.1)


# ---------------------------------------------------------------- WellsCoppersmith1994 on a synthetic table
_WC_REL = msr._WC94_RELATIONS


def _wc_table():
    rows = []
    for rel, base in zip((_WC_REL["length"], _WC_REL["width"], _WC_REL["area"]), (0.0, 1.0, 2.0), strict=True):
        rows.extend(
            _row(rel, mech, 0, base + 0.1 * mech, 0.5 + 0.05 * mech, 0.2 + 0.01 * mech, 5.0, 7.5) for mech in (1, 2, 3)
        )
    return _table(rows)


def test_wc94_selects_row_of_rake_class_and_returns_sigma():
    """Each rake class uses its mechanism row of the matching relation: area, length and width at round-off."""
    model = msr.WellsCoppersmith1994(table=_wc_table(), rake_classes=_TILING)
    M = jnp.array([6.0, 6.0, 6.0])
    rake = jnp.array([-90.0, 0.0, 90.0])
    for name, base in (("length", 0.0), ("width", 1.0), ("area", 2.0)):
        med, sig = getattr(model, name)(M, rake)
        mech = np.array([1, 2, 3])
        expect = 10 ** (base + 0.1 * mech + (0.5 + 0.05 * mech) * 6.0)
        assert_array_roundoff(med, expect, n_ops=8, dtype=_F64, label=f"wc94 synthetic {name}")
        assert_array_roundoff(
            sig, math.log(10.0) * (0.2 + 0.01 * mech), n_ops=2, dtype=_F64, label=f"wc94 sigma {name}"
        )


def test_wc94_rejects_missing_rows_and_out_of_range_magnitude():
    """A class code without rows raises at construction; M outside the row range raises (concrete) or errors (jit)."""
    with pytest.raises(ValueError, match="no row"):
        msr.WellsCoppersmith1994(table=_wc_table(), rake_classes=(RakeClass(-180.0, 180.0, 4),))
    with pytest.raises(ValueError, match="shape"):
        msr.WellsCoppersmith1994(table=jnp.zeros((3, 5)), rake_classes=_TILING)
    model = msr.WellsCoppersmith1994(table=_wc_table(), rake_classes=_TILING)
    with pytest.raises(ValueError, match="validity"):
        model.area(jnp.array([7.6]), jnp.array([0.0]))
    with pytest.raises(ValueError, match="validity"):
        model.area(jnp.array([4.9]), jnp.array([0.0]))
    f = eqx.filter_jit(model.area)
    assert bool(jnp.isfinite(f(jnp.array([7.5]), jnp.array([0.0]))[0][0]))
    with pytest.raises(Exception, match="validity"):
        f(jnp.array([8.0]), jnp.array([0.0]))


# ---------------------------------------------------------------- Leonard2010 on a synthetic table
def _leo_table():
    rows = []
    for mech in (5, 6):
        rows.append(_row(7, mech, 1, 4.0 + 0.1 * mech, 1.0))  # M = a + b log10 A
        rows.append(_row(8, mech, 1, 4.2 + 0.1 * mech, 1.67))  # M = a + b log10 L (L km)
    # width: log W = a + b log L (metres); segments 1000 <= L < 20000 and 20000 <= L < 40000 (mech 6 only upper end)
    rows.append(_row(1, 5, 2, 1.0, 0.667, lo=1000.0, hi=_NAN))
    rows.append(_row(1, 6, 2, 1.5, 0.6, lo=1000.0, hi=20000.0))
    rows.append(_row(1, 6, 2, 2.0, 0.4, lo=20000.0, hi=40000.0))
    return _table(rows)


def test_leonard_area_length_width_follow_synthetic_table():
    """Area and length invert the form-1 rows exactly (sigma NaN); width applies relation 1 to the length in metres."""
    model = msr.Leonard2010(table=_leo_table(), rake_classes=(RakeClass(-180.0, 180.0, 5),))
    M = jnp.array([6.5, 7.0])
    rake = jnp.zeros(2)
    area, sa = model.area(M, rake)
    length, sl = model.length(M, rake)
    width, sw = model.width(M, rake)
    assert_array_roundoff(area, 10 ** ((np.asarray(M) - 4.5) / 1.0), n_ops=8, dtype=_F64, label="leonard synth area")
    l_km = 10 ** ((np.asarray(M) - 4.7) / 1.67)
    assert_array_roundoff(length, l_km, n_ops=8, dtype=_F64, label="leonard synth length")
    w_m = 10 ** (1.0 + 0.667 * np.log10(l_km * 1000.0))
    assert_array_roundoff(width, w_m / 1000.0, n_ops=16, dtype=_F64, label="leonard synth width")
    assert bool(jnp.all(jnp.isnan(sa) & jnp.isnan(sl) & jnp.isnan(sw)))


def test_leonard_width_below_first_segment_is_circular_and_above_range_raises():
    """Below the first printed segment W = L; above the highest printed segment width raises."""
    model = msr.Leonard2010(table=_leo_table(), rake_classes=(RakeClass(-180.0, 180.0, 6),))
    rake = jnp.zeros(1)
    # choose M so that L is 400 m (below 1000 m) and 60 km (above 40 km): invert the length row (a=4.8, b=1.67)
    m_small = jnp.array([4.8 + 1.67 * math.log10(0.4)])
    m_big = jnp.array([4.8 + 1.67 * math.log10(60.0)])
    length, _ = model.length(m_small, rake)
    width, _ = model.width(m_small, rake)
    assert_roundoff(
        abs(float(width[0] - length[0])), scale=float(length[0]), n_ops=4, dtype=_F64, label="W=L below range"
    )
    with pytest.raises(ValueError, match="above the highest"):
        model.width(m_big, rake)
    with pytest.raises(Exception, match="above the printed"):
        eqx.filter_jit(model.width)(m_big, rake)


def test_leonard_width_segment_jump_is_finite_and_selects_by_length():
    """Across the 20 km segment boundary both sides are finite; the segment follows L, not M."""
    model = msr.Leonard2010(table=_leo_table(), rake_classes=(RakeClass(-180.0, 180.0, 6),))
    rake = jnp.zeros(2)
    m = jnp.array([4.8 + 1.67 * math.log10(19.99), 4.8 + 1.67 * math.log10(20.01)])
    w, _ = model.width(m, rake)
    assert bool(jnp.all(jnp.isfinite(w)))
    l_m = np.array([19990.0, 20010.0])
    expect = np.array([10 ** (1.5 + 0.6 * math.log10(l_m[0])), 10 ** (2.0 + 0.4 * math.log10(l_m[1]))]) / 1000.0
    assert_array_roundoff(w, expect, n_ops=16, dtype=_F64, label="leonard synth segments")


def test_leonard_rejects_missing_rows():
    """A class without area, length and width rows raises at construction."""
    with pytest.raises(ValueError, match="no row"):
        msr.Leonard2010(table=_leo_table(), rake_classes=(RakeClass(-180.0, 180.0, 7),))


# ---------------------------------------------------------------- registry, metadata, provenance
def test_entries_registered_once_with_declared_modes():
    """The three classes are registered once in family msr with ad_modes {jvp, vjp} and their factories build."""
    rows = registry.select(family="msr")
    keys = {e.metadata.key for e in rows}
    assert keys == {"source.msr.wells_coppersmith1994", "source.msr.leonard2010", "source.msr.loglinear"}
    assert len(rows) == 3
    for e in rows:
        assert e.metadata.ad_modes == frozenset({"jvp", "vjp"})
        model = e.factory()
        assert model.metadata.key == e.metadata.key
        area, _ = model.area(jnp.array([6.0]), jnp.array([0.0]))
        assert bool(jnp.isfinite(area[0]))


def test_provenance_records_name_key_locator_units_and_sigma_status():
    """Each class states the source key, locator, units and sigma status of what it returns."""
    rec = msr.WellsCoppersmith1994.provenance_record("area")
    assert rec["reference_key"] == "wells_coppersmith1994"
    assert rec["units"] == "km^2"
    assert "Table 2A" in str(rec["locator"])
    rec = msr.Leonard2010.provenance_record("width")
    assert rec["reference_key"] == "leonard2010"
    assert rec["units"] == "km"
    assert "NaN" in str(rec["sigma_ln"])
    rec = msr.LogLinearScaling.provenance_record("length")
    assert rec["reference_key"] is None


# ---------------------------------------------------------------- AD (jvp and vjp in M)
def _ad_models():
    leo = msr.Leonard2010(table=_leo_table(), rake_classes=(RakeClass(-180.0, 180.0, 6),))
    return {
        "loglinear": (_loglinear(), 6.0),
        "wc94": (msr.WellsCoppersmith1994(table=_wc_table(), rake_classes=_TILING), 6.0),
        "leonard": (leo, 4.8 + 1.67 * math.log10(10.0)),
    }


@pytest.mark.parametrize("name", ["loglinear", "wc94", "leonard"])
@pytest.mark.parametrize("quantity", ["area", "length", "width"])
def test_jvp_taylor_slopes_and_adjoint(name, quantity):
    """Taylor slopes 1 and 2 for the median in M, and <jvp v, w> = <v, vjp w> at round-off; rake derivative is 0."""
    model, m0 = _ad_models()[name]
    f = lambda M: getattr(model, quantity)(M, jnp.zeros_like(M))[0]  # noqa: E731
    M0 = jnp.array([m0, m0 + 0.2])
    v = jnp.array([1.0, -0.5])
    y0, dy = jax.jvp(f, (M0,), (v,))
    hs = [2.0**-k for k in range(5, 10)]
    r0 = [float(jnp.max(jnp.abs(f(M0 + h * v) - y0))) for h in hs]
    r1 = [float(jnp.max(jnp.abs(f(M0 + h * v) - y0 - h * dy))) for h in hs]
    scale = float(jnp.max(jnp.abs(y0)))
    assert_taylor_slopes(hs, r0, r1, scale=scale, label=f"msr {name} {quantity} taylor")
    w = jnp.array([0.7, 1.3])
    _, vjp = jax.vjp(f, M0)
    lhs = float(jnp.vdot(dy, w))
    rhs = float(jnp.vdot(v, vjp(w)[0]))
    assert_roundoff(
        abs(lhs - rhs), scale=abs(lhs) + abs(rhs), n_ops=8, dtype=_F64, label=f"msr {name} {quantity} adjoint"
    )
    g_rake = jax.grad(lambda r: jnp.sum(getattr(model, quantity)(M0, r)[0]))(jnp.zeros(2))
    assert float(jnp.max(jnp.abs(g_rake))) == 0.0


# ---------------------------------------------------------------- imports
def test_import_does_not_pull_other_source_modules():
    """Importing msr in a fresh interpreter works and does not import mfd, fault, point or area."""
    import subprocess
    import sys

    code = (
        "import sys, eqhazard.source.msr;"
        "bad=[m for m in ('mfd','fault','point','area') if 'eqhazard.source.' + m in sys.modules];"
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
