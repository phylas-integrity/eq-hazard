"""Validation of ``eqhazard.source.msr`` against the published tables (contract phase-04 P04-C02).

Law checked: the regression forms of Wells and Coppersmith (1994) Table 2A/2B/2C (``log X = a + b M`` and
``M = a + b log X``) and of Leonard (2010) Tables 5 and 6 (Leonard prints ``a`` = slope, ``b`` = intercept).
Reference keys: ``wells_coppersmith1994`` and ``leonard2010`` (VERIFIED by double entry). Coefficients are parsed
from the registry data file TEXT with ``decimal.Decimal`` (path from the registry entry), never through the library,
so a transposed table, a wrong column or a swapped a and b in the library is caught. The BSSA erratum on Leonard
equations 9, 10 and 13 was not checked; these tests therefore verify the code against the table as printed in the
original article, not against the corrected values.
"""

import decimal
import math
import tomllib

import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.source import msr
from eqhazard.source.msr import RakeClass
from eqhazard.testing.provenance import PKG, reference
from eqhazard.testing.tolerances import ToleranceError, assert_positive, assert_roundoff

pytestmark = pytest.mark.validation

_F64 = "float64"
_KEYS = ("wells_coppersmith1994", "leonard2010")
_N_MAG = 7
_WC_MECH = {1: "SS", 2: "R", 3: "N", 4: "All"}
_LEONARD_MECH = {5: "DS", 6: "SS", 7: "SCR"}
_NAN = float("nan")


def _text_rows(key: str) -> list[list[float]]:
    """Parse the data rows of the registry file of ``key`` from TEXT with Decimal (nan stays nan)."""
    entry = tomllib.loads((PKG / "references" / "registry.toml").read_text(encoding="utf-8"))[key]
    text = (PKG / "references" / entry["data"]).read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rows.append([float(decimal.Decimal(c)) if c.lower() != "nan" else _NAN for c in line.split(",")])
    return rows


def _header_text(key: str) -> str:
    entry = tomllib.loads((PKG / "references" / "registry.toml").read_text(encoding="utf-8"))[key]
    return (PKG / "references" / entry["data"]).read_text(encoding="utf-8")


def _table(key: str) -> jnp.ndarray:
    """Library table in E10 order (Leonard swapped by from_reference)."""
    classes = (RakeClass(-180.0, 180.0, 4 if key == "wells_coppersmith1994" else 5),)
    cls = msr.WellsCoppersmith1994 if key == "wells_coppersmith1994" else msr.Leonard2010
    return cls.from_reference(classes).table


def _e10_ab(key: str, row: list[float]) -> tuple[float, float]:
    """Return (intercept a, slope b) of a text row in E10 order (Leonard's printed order is reversed)."""
    return (row[5], row[3]) if key == "leonard2010" else (row[3], row[5])


def _rows(key: str, forms: tuple[int, ...]) -> list[list[float]]:
    return [r for r in _text_rows(key) if int(r[2]) in forms and not math.isnan(r[3]) and not math.isnan(r[5])]


def _ids(key: str, forms: tuple[int, ...]):
    return [(key, i) for i, _ in enumerate(_rows(key, forms))]


def _grid(lo: float, hi: float, n: int) -> np.ndarray:
    return np.linspace(lo, hi, n)


# ------------------------------------------------------------------ schema
@pytest.mark.parametrize("key", _KEYS)
def test_table_schema(key):
    """The table loads (sha256 checked by reference), has 12 columns, valid codes and every needed row exists."""
    t = np.asarray(reference(key).value)
    assert t.ndim == 2
    assert t.shape[1] == 12
    assert t.shape[0] > 0
    assert np.array_equal(t, np.asarray(_text_rows(key)), equal_nan=True)  # file text and loaded table agree
    mech_ok = {1, 2, 3, 4} if key == "wells_coppersmith1994" else {5, 6, 7}
    assert set(t[:, 1].astype(int)) <= mech_ok
    assert set(t[:, 2].astype(int)) <= ({0, 1, 2} if key == "wells_coppersmith1994" else {1, 2})
    if key == "wells_coppersmith1994":
        needed = [(rel, m) for rel in msr._WC94_RELATIONS.values() for m in (1, 2, 3, 4)]
        forms = (0,)
    else:
        needed = [(rel, m) for rel in msr._LEONARD_RELATIONS.values() for m in (5, 6, 7)]
        needed += [(1, m) for m in (5, 6, 7)]
        forms = (1, 2)
    for rel, m in needed:
        sel = (t[:, 0] == rel) & (t[:, 1] == m) & np.isin(t[:, 2], forms)
        assert sel.any(), (key, rel, m)


def test_leonard_header_states_a_is_slope():
    """The stored file says a is the slope and b the intercept: the swap in from_reference depends on it."""
    assert "a = SLOPE" in _header_text("leonard2010")
    assert "b = INTERCEPT" in _header_text("leonard2010")
    raw = np.asarray(reference("leonard2010").value)
    lib = np.asarray(_table("leonard2010"))
    np.testing.assert_array_equal(lib[:, 3], raw[:, 5])
    np.testing.assert_array_equal(lib[:, 5], raw[:, 3])


# ------------------------------------------------------------------ regression rows reproduced
@pytest.mark.parametrize(("key", "i"), _ids("wells_coppersmith1994", (0,)))
def test_wc94_form0_rows_reproduced(key, i):
    """log10 median = a + b M with a, b parsed from the CSV text, over 7 magnitudes of the row's range (E10)."""
    row = _rows(key, (0,))[i]
    rel, mech = int(row[0]), int(row[1])
    a, b = _e10_ab(key, row)
    t = _table(key)
    M = _grid(row[8], row[9], _N_MAG)
    med, sig = msr.evaluate_rows(t, rel, jnp.full(M.shape, mech), jnp.asarray(M))
    for k, mag in enumerate(M):
        defect = abs(math.log10(float(med[k])) - (a + b * mag))
        assert_roundoff(
            defect,
            scale=abs(a) + abs(b) * abs(mag),
            n_ops=8,
            dtype=_F64,
            label=f"wc94 rel {rel} mech {mech} M {mag:.3f}",
        )
    s = row[7]
    assert_roundoff(
        abs(float(sig[0]) - math.log(10.0) * s),
        scale=math.log(10.0) * s,
        n_ops=2,
        dtype=_F64,
        label=f"wc94 sigma rel {rel} mech {mech}",
    )


@pytest.mark.parametrize(("key", "i"), _ids("wells_coppersmith1994", (1,)))
def test_wc94_form1_rows_reproduced(key, i):
    """The printed form M = a + b log10 X is reproduced from the library median; sigma_ln is NaN (R7)."""
    row = _rows(key, (1,))[i]
    rel, mech = int(row[0]), int(row[1])
    a, b = _e10_ab(key, row)
    t = _table(key)
    M = _grid(a + b * math.log10(row[8]), a + b * math.log10(row[9]), _N_MAG)
    med, sig = msr.evaluate_rows(t, rel, jnp.full(M.shape, mech), jnp.asarray(M))
    for k, mag in enumerate(M):
        defect = abs(a + b * math.log10(float(med[k])) - mag)
        scale = abs(a) + abs(b) * abs(math.log10(float(med[k])))
        assert_roundoff(
            defect, scale=scale, n_ops=8, dtype=_F64, label=f"wc94 inverse rel {rel} mech {mech} M {mag:.3f}"
        )
    assert bool(jnp.all(jnp.isnan(sig)))


@pytest.mark.parametrize(("key", "i"), _ids("leonard2010", (1,)))
def test_leonard_form1_rows_reproduced(key, i):
    """Leonard Table 6: Mw = b_printed + a_printed log10 X reproduced from the library median; sigma NaN."""
    row = _rows(key, (1,))[i]
    rel, mech = int(row[0]), int(row[1])
    slope, intercept = row[3], row[5]
    t = _table(key)
    M = _grid(5.0, 8.0, _N_MAG)
    med, sig = msr.evaluate_rows(t, rel, jnp.full(M.shape, mech), jnp.asarray(M))
    for k, mag in enumerate(M):
        lx = math.log10(float(med[k]))
        assert_roundoff(
            abs(intercept + slope * lx - mag),
            scale=abs(intercept) + abs(slope) * abs(lx),
            n_ops=8,
            dtype=_F64,
            label=f"leonard T6 rel {rel} mech {mech} M {mag:.1f}",
        )
    assert bool(jnp.all(jnp.isnan(sig)))


def _segment_points(lo: float, hi: float) -> np.ndarray:
    """Seven X values inside [lo, hi) of a printed segment (nan bounds are open; lo 0 starts at 1)."""
    start = 1.0 if (math.isnan(lo) or lo <= 0.0) else lo
    if math.isnan(hi):
        return start * 10.0 ** (np.arange(_N_MAG) / 2.0)
    stop = hi * (1.0 - 1e-9)
    return start * (stop / start) ** (np.arange(_N_MAG) / (_N_MAG - 1.0))


@pytest.mark.parametrize(("key", "i"), _ids("leonard2010", (2,)))
def test_leonard_form2_rows_reproduced(key, i):
    """Table 5 rows: log10 Y = b_printed + a_printed log10 X on the printed segment (metres, m^2, N m)."""
    row = _rows(key, (2,))[i]
    rel, mech = int(row[0]), int(row[1])
    slope, intercept = row[3], row[5]
    t = _table(key)
    X = _segment_points(row[8], row[9])
    y, _, _ = msr.power_law_segments(t, rel, jnp.full(X.shape, mech), jnp.asarray(X))
    for k, x in enumerate(X):
        lx = math.log10(x)
        assert_roundoff(
            abs(math.log10(float(y[k])) - (intercept + slope * lx)),
            scale=abs(intercept) + abs(slope) * abs(lx),
            n_ops=8,
            dtype=_F64,
            label=f"leonard T5 rel {rel} mech {mech} X {x:.3g}",
        )


# ------------------------------------------------------------------ rake selection, boundaries, mutant
_CLASSES = {
    "wells_coppersmith1994": (RakeClass(-180.0, -45.0, 3), RakeClass(-45.0, 45.0, 1), RakeClass(45.0, 180.0, 2)),
    "leonard2010": (RakeClass(-180.0, -45.0, 5), RakeClass(-45.0, 45.0, 6), RakeClass(45.0, 180.0, 7)),
}  # test configuration only: neither paper states a rake rule (R8)


@pytest.mark.parametrize("key", _KEYS)
def test_rake_selection_uses_row_of_class(key):
    """Each rake lands on the row of its class (parsed from text): area at round-off for three rakes."""
    wc = key == "wells_coppersmith1994"
    cls = msr.WellsCoppersmith1994 if wc else msr.Leonard2010
    model = cls.from_reference(_CLASSES[key])
    rakes = {-90.0: _CLASSES[key][0].code, 0.0: _CLASSES[key][1].code, 90.0: _CLASSES[key][2].code}
    rel = msr._WC94_RELATIONS["area"] if wc else msr._LEONARD_RELATIONS["area"]
    M = 6.5
    for rake, code in rakes.items():
        row = next(r for r in _text_rows(key) if int(r[0]) == rel and int(r[1]) == code)
        a, b = _e10_ab(key, row)
        area, _ = model.area(jnp.array([M]), jnp.array([rake]))
        if wc:
            expect = a + b * M
            got = math.log10(float(area[0]))
            scale = abs(a) + abs(b) * M
        else:
            slope, intercept = row[3], row[5]
            expect = (M - intercept) / slope
            got = math.log10(float(area[0]))
            scale = abs(intercept) + abs(M)
        assert_roundoff(abs(got - expect), scale=scale, n_ops=8, dtype=_F64, label=f"{key} rake {rake} code {code}")


def test_segment_boundaries_logged_leonard2010():
    """Log every jump of a segmented Table 5 relation at its break point (value just below vs at the boundary)."""
    t = _table("leonard2010")
    rows = _rows("leonard2010", (2,))
    jumps = []
    for r in rows:
        rel, mech, hi = int(r[0]), int(r[1]), r[9]
        if math.isnan(hi):
            continue
        nxt = [q for q in rows if int(q[0]) == rel and int(q[1]) == mech and q[8] == hi]
        if not nxt:
            continue
        x = np.array([hi * (1.0 - 1e-9), hi])
        y, _, _ = msr.power_law_segments(t, rel, jnp.full((2,), mech), jnp.asarray(x))
        jumps.append((rel, mech, hi, float(y[0]), float(y[1])))
    assert jumps, "no segment boundary found"
    ratios = [abs(hi_y / lo_y) for (_, _, _, lo_y, hi_y) in jumps]
    for rel, mech, hi, lo_y, hi_y in jumps:
        print(
            f"leonard segment jump rel {rel} mech {mech} at {hi:g}: {lo_y:.6g} -> {hi_y:.6g} (ratio {hi_y / lo_y:.4f})"
        )
    assert_positive(ratios, scale=max(ratios), label="leonard2010 segment jump ratios")


@pytest.mark.parametrize("key", _KEYS)
def test_msr_mutant_fails(key):
    """Control: a mutant with a and b swapped fails the row reproduction (the test can fail)."""
    wc = key == "wells_coppersmith1994"
    rel = msr._WC94_RELATIONS["area"] if wc else msr._LEONARD_RELATIONS["area"]
    mech = 4 if wc else 5
    row = next(r for r in _text_rows(key) if int(r[0]) == rel and int(r[1]) == mech)
    a, b = _e10_ab(key, row)
    t = np.array(_table(key))
    mask = (t[:, 0] == rel) & (t[:, 1] == mech)
    t[np.ix_(mask, [3, 5])] = t[np.ix_(mask, [5, 3])]  # swap a and b of the selected row
    mutant = jnp.asarray(t)
    M = jnp.array([6.5])
    med, _ = msr.evaluate_rows(mutant, rel, jnp.array([mech]), M)
    if wc:
        defect, scale = abs(math.log10(float(med[0])) - (a + b * 6.5)), abs(a) + abs(b) * 6.5
    else:
        lx = math.log10(float(med[0]))
        slope, intercept = row[3], row[5]
        defect, scale = abs(intercept + slope * lx - 6.5), abs(intercept) + abs(slope) * abs(lx)
    with pytest.raises(ToleranceError):
        assert_roundoff(defect, scale=scale, n_ops=8, dtype=_F64, label=f"{key} mutant a<->b")
