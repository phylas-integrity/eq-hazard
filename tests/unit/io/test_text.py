"""Two-column text reader (eqhazard.io.text): exact parse layer and m/s^2 read layer (contract 3.3, P01-C03, R16).

Law checked: the parse layer returns the numbers written, bitwise; times are read with ``decimal.Decimal`` and every
successive difference must be exactly equal (no tolerance); the read layer converts with core.units only.
Reference key: ``standard_gravity`` (VERIFIED) for the "g" case.

Every text below is hand-written synthetic test text, never a real record.
"""

import decimal
import inspect

import numpy as np
import pytest

from eqhazard.io._common import RawRecord
from eqhazard.io.text import parse_two_column, read_two_column
from eqhazard.motion.provenance import Provenance, rank
from eqhazard.testing.provenance import reference
from eqhazard.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

TAGS = tuple(Provenance)
LOW_RANK = tuple(t for t in TAGS if rank(t) < rank(Provenance.SYNTHETIC_PHYSICS))

TEXT_OK = (
    "# eqhazard two-column text fixture\n"
    "# time[s] acceleration\n"
    "0.000  1.5e-3\n"
    "0.010 -2.0e-3\n"
    "0.020  0.0\n"
    "0.030  4.25e-2\n"
)
VALUE_TOKENS = ("1.5e-3", "-2.0e-3", "0.0", "4.25e-2")
TEXT_NONUNIFORM = TEXT_OK.replace("0.030", "0.031")
TEXT_SYNTH = TEXT_OK.replace("# eqhazard two-column text fixture", "# stochastic simulation")


def _expected() -> np.ndarray:
    return np.asarray([float(t) for t in VALUE_TOKENS], dtype=np.float64)


def test_parse_two_column_exact():
    """Values bitwise equal the literals; dt is float of the exact Decimal difference; comments are kept as header."""
    raw = parse_two_column(TEXT_OK, units="cm/s^2", component="H1")
    assert isinstance(raw, RawRecord)
    assert np.array_equal(raw.values, _expected())
    assert raw.values.dtype == np.float64
    assert raw.dt == float(decimal.Decimal("0.010"))
    assert raw.npts == 4
    assert raw.units == "cm/s^2"
    assert raw.component == "H1"
    assert raw.header == ("# eqhazard two-column text fixture", "# time[s] acceleration")
    default = parse_two_column(TEXT_OK, units="g")
    assert default.component == "C0"


def test_parse_two_column_blank_lines_and_spelling_of_times():
    """Blank lines are skipped and equal spacing is decided by value, not by spelling (0.01 versus 0.010)."""
    text = "\n0.00 1.0\n\n0.01 2.0\n0.010E+1 3.0\n".replace("0.010E+1", "0.02")
    raw = parse_two_column(text, units="g")
    assert raw.npts == 3
    assert raw.dt == 0.01


@pytest.mark.parametrize(
    "bad",
    [
        TEXT_NONUNIFORM,
        "0.0 1.0\n0.01 2.0\n0.03 3.0\n",
        "0.0 1.0\n0.0 2.0\n",
        "0.02 1.0\n0.01 2.0\n",
    ],
    ids=["last_time_off", "gap", "repeated_time", "decreasing"],
)
def test_two_column_nonuniform_time_raises(bad):
    """Any unequal successive difference (exactly, no tolerance), and non-increasing time, raises."""
    with pytest.raises(ValueError, match="time"):
        parse_two_column(bad, units="g")


@pytest.mark.parametrize(
    "bad",
    [
        "0.0 1.0\n",
        "",
        "# only comment\n",
        "0.0 1.0 2.0\n0.1 1.0 2.0\n",
        "0.0\n0.1\n",
        "0.0 abc\n0.1 2.0\n",
        "x 1.0\n0.1 2.0\n",
        "nan 1.0\n0.1 2.0\n",
        "0.0 nan\n0.1 2.0\n",
    ],
    ids=[
        "one_sample",
        "empty",
        "comment_only",
        "three_columns",
        "one_column",
        "bad_value",
        "bad_time",
        "nan_time",
        "nan_value",
    ],
)
def test_two_column_malformed_raises(bad):
    """Fewer than two samples, wrong column count, or non-numeric or non-finite entries raise ValueError."""
    with pytest.raises(ValueError, match=r"sample|column|number|finite|line"):
        parse_two_column(bad, units="g")


def test_two_column_units_validated():
    """Units must be members of core.units.ACCELERATION_UNITS; others raise."""
    for ok in ("m/s^2", "cm/s^2", "g"):
        assert parse_two_column(TEXT_OK, units=ok).units == ok
    for bad in ("gal", "m/s", "G", "", "cm/sec2"):
        with pytest.raises(ValueError, match="unit"):
            parse_two_column(TEXT_OK, units=bad)


def test_read_two_column_converts_and_keeps_tag(tmp_path, request):
    """a[m/s^2] = a[cm/s^2] / 100 and a[g] g_n at round-off; padding is exactly zero; the tag is the argument."""
    path = tmp_path / "fixture.txt"
    path.write_text(TEXT_OK, encoding="utf-8")
    tag = Provenance.SYNTHETIC_STOCHASTIC
    m = read_two_column(path, provenance=tag, units="cm/s^2", component="H2", capacity=6, event="ev", station="st")
    assert m.provenance is tag
    assert m.units == "m/s^2"
    assert m.components == ("H2",)
    assert (m.event, m.station) == ("ev", "st")
    assert m.source == "file:text:fixture.txt"
    assert m.acc.shape == (1, 6)
    assert int(m.n_valid) == 4
    assert float(m.dt) == float(decimal.Decimal("0.010"))
    assert_array_roundoff(
        np.asarray(m.acc[0, :4]),
        _expected() / np.asarray(100.0),
        n_ops=2,
        dtype=np.float64,
        label=f"{request.node.name} cm/s^2 acc",
    )
    assert np.all(np.asarray(m.acc[:, 4:]) == 0.0)
    g = reference("standard_gravity").value
    mg = read_two_column(path, provenance=tag, units="g")
    assert_array_roundoff(
        np.asarray(mg.acc[0]), _expected() * g, n_ops=2, dtype=np.float64, label=f"{request.node.name} g acc"
    )
    with pytest.raises(ValueError, match="capacity"):
        read_two_column(path, provenance=tag, units="g", capacity=3)


def test_read_two_column_requires_explicit_provenance(tmp_path):
    """``provenance`` is keyword-only with no default."""
    param = inspect.signature(read_two_column).parameters["provenance"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is inspect.Parameter.empty
    path = tmp_path / "x.txt"
    path.write_text(TEXT_OK, encoding="utf-8")
    with pytest.raises(TypeError):
        read_two_column(path, units="g")  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize("tag", TAGS, ids=lambda t: t.name)
def test_read_two_column_guard_low_rank_tags(tmp_path, tag):
    """A synthetic-looking header comment, event or station string: low-rank tags raise, the others read."""
    path = tmp_path / "x.txt"
    path.write_text(TEXT_SYNTH, encoding="utf-8")
    clean = tmp_path / "clean.txt"
    clean.write_text(TEXT_OK, encoding="utf-8")
    cases = [
        (path, {}),
        (clean, {"event": "Simulated event"}),
        (clean, {"station": "analytic:ricker"}),
    ]
    for p, kw in cases:
        if tag in LOW_RANK:
            with pytest.raises(ValueError, match="synthetic-looking"):
                read_two_column(p, provenance=tag, units="g", **kw)
        else:
            assert read_two_column(p, provenance=tag, units="g", **kw).provenance is tag
