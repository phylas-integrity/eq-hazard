"""PEER NGA-West2 AT2 reader (eqhazard.io.peer_at2): exact parse layer and m/s^2 read layer (contract 3.1, P01-C03).

Law checked: the parse layer returns the numbers written in the file, bitwise (the expectation is the same Fortran
token rule applied to the literal tokens below: D exponents become E, then ``float``); the read layer converts with
``a[m/s^2] = a[g] g_n`` (contract E17) where ``g_n`` comes from ``reference("standard_gravity")``.
Reference key: ``standard_gravity`` (VERIFIED). Header layout source: PEER Report 2017/09, Appendix A, Figure A.1
(quoted in the module docstring of ``eqhazard.io.peer_at2``).

Every text below is hand-written synthetic test text. No fixture is, or is copied from, a real record, and the
only MEASURED tags in this file are those of the pass-through and guard tests.
"""

import dataclasses
import inspect

import numpy as np
import pytest

from eqhazard.io._common import RawRecord
from eqhazard.io.peer_at2 import parse_at2, read_at2
from eqhazard.motion.provenance import Provenance, rank
from eqhazard.testing.provenance import reference
from eqhazard.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

TAGS = tuple(Provenance)
LOW_RANK = tuple(t for t in TAGS if rank(t) < rank(Provenance.SYNTHETIC_PHYSICS))
HIGH_RANK = tuple(t for t in TAGS if rank(t) >= rank(Provenance.SYNTHETIC_PHYSICS))

# Literal data tokens of the fixtures (file text, before the Fortran D rule).
TOKENS = (
    ".1000000E-02",
    "-.2500000E-02",
    ".3125000E-03",
    ".0000000E+00",
    "-.1000000E-01",
    ".7500000E-02",
    "-.1234567D-03",
)


def _expected(tokens=TOKENS) -> np.ndarray:
    return np.asarray([float(t.replace("D", "E").replace("d", "e")) for t in tokens], dtype=np.float64)


# Line 4 follows Figure A.1 of PEER Report 2017/09 (a trailing comma after "SEC").
AT2_NEW = (
    "PEER NGA STRONG MOTION DATABASE RECORD\n"
    "Chi-Chi, Taiwan, 9/20/1999, TCU999, E\n"
    "ACCELERATION TIME SERIES IN UNITS OF G\n"
    "NPTS=    7, DT=   .0100 SEC,\n"
    "  .1000000E-02 -.2500000E-02  .3125000E-03  .0000000E+00 -.1000000E-01\n"
    "  .7500000E-02 -.1234567D-03\n"
)
AT2_NEW_NOCOMMA = AT2_NEW.replace("SEC,\n", "SEC\n")
AT2_OLD = AT2_NEW.replace("NPTS=    7, DT=   .0100 SEC,", "    7   .0100    NPTS, DT")
AT2_ABUT = AT2_NEW.replace(
    "  .1000000E-02 -.2500000E-02  .3125000E-03  .0000000E+00 -.1000000E-01",
    " .1000000E-02-.2500000E-02 .3125000E-03 .0000000E+00-.1000000E-01",
)
AT2_SYNTH = AT2_NEW.replace("PEER NGA STRONG MOTION DATABASE RECORD", "SYNTHETIC RECORD FOR TESTING")


def _check_new(raw: RawRecord) -> None:
    assert raw.npts == 7
    assert raw.dt == float(".0100")
    assert raw.units == "g"
    assert raw.event == "Chi-Chi, Taiwan"
    assert raw.station == "TCU999"
    assert raw.component == "E"
    assert ("date", "9/20/1999") in raw.metadata
    assert raw.values.dtype == np.float64
    assert np.array_equal(raw.values, _expected())
    assert len(raw.header) == 4
    assert raw.header[0] == "PEER NGA STRONG MOTION DATABASE RECORD"


def test_parse_at2_new_header_exact():
    """NPTS=/DT= header (Figure A.1 shape, with and without the trailing comma): every field equals the literal."""
    _check_new(parse_at2(AT2_NEW))
    _check_new(parse_at2(AT2_NEW_NOCOMMA))


def test_parse_at2_legacy_header_exact():
    """Legacy fourth line ``npts dt NPTS, DT`` (secondary-source variant, see module docstring): same fields."""
    _check_new(parse_at2(AT2_OLD))


def test_parse_at2_abutting_fields():
    """A minus sign abutting the previous field starts a new token; the values are the written literals, bitwise."""
    raw = parse_at2(AT2_ABUT)
    assert raw.npts == 7
    assert np.array_equal(raw.values, _expected())


def test_parse_at2_fortran_d_exponent():
    """The D exponent equals the E exponent bitwise: the last token reads -.1234567D-03 == -1.234567e-4 exactly."""
    raw = parse_at2(AT2_NEW)
    assert raw.values[6] == float("-.1234567E-03")
    assert raw.values[6] == float("-1.234567e-4")
    lower = parse_at2(AT2_NEW.replace("D-03", "d-03"))
    assert np.array_equal(lower.values, raw.values)


def test_parse_at2_event_with_comma():
    """The date is found by regex, a comma in the event name survives, as do multi-word stations."""
    raw = parse_at2(AT2_NEW)
    assert raw.event == "Chi-Chi, Taiwan"
    other = AT2_NEW.replace(
        "Chi-Chi, Taiwan, 9/20/1999, TCU999, E", "Testquake-03, 11/28/1974, Fake Station 24 Elm St, 33"
    )
    r2 = parse_at2(other)
    assert (r2.event, r2.station, r2.component) == ("Testquake-03", "Fake Station 24 Elm St", "33")
    assert ("date", "11/28/1974") in r2.metadata
    three = AT2_NEW.replace("Chi-Chi, Taiwan, 9/20/1999, TCU999, E", "A, B, C, 1/2/2003, STN, 090")
    assert parse_at2(three).event == "A, B, C"
    with pytest.raises(ValueError, match="date"):
        parse_at2(AT2_NEW.replace("9/20/1999", "no date here"))


@pytest.mark.parametrize(
    "bad",
    [
        AT2_NEW.replace("NPTS=    7", "NPTS=    8"),
        AT2_NEW.replace("NPTS=    7", "NPTS=    6"),
        AT2_OLD.replace("    7   .0100", "    9   .0100"),
        AT2_NEW + "  .5000000E-02 .1000000E-02\n",
        AT2_NEW.replace("-.1234567D-03", "-.1234567D-03 garbage"),
    ],
    ids=["too_few", "too_many", "legacy_mismatch", "extra_tokens", "non_numeric_text"],
)
def test_parse_at2_npts_mismatch_raises(bad):
    """A data token count different from NPTS, or text that is not a number in the data block, raises."""
    with pytest.raises(ValueError, match=r"NPTS|token|number"):
        parse_at2(bad)


@pytest.mark.parametrize(
    "bad",
    [
        AT2_NEW.replace("ACCELERATION TIME SERIES IN UNITS OF G", "VELOCITY TIME SERIES IN UNITS OF CM/SEC"),
        AT2_NEW.replace("ACCELERATION TIME SERIES IN UNITS OF G", "DISPLACEMENT TIME SERIES IN UNITS OF CM"),
        AT2_NEW.replace("UNITS OF G", "UNITS OF CM/SEC/SEC"),
        AT2_NEW.replace("ACCELERATION", "TIME"),
    ],
    ids=["velocity", "displacement", "acceleration_other_units", "no_acceleration_word"],
)
def test_parse_at2_rejects_velocity_file(bad):
    """Line 3 must say ACCELERATION and UNITS OF G; velocity, displacement and other units raise."""
    with pytest.raises(ValueError, match=r"ACCELERATION|UNITS OF G"):
        parse_at2(bad)


@pytest.mark.parametrize("bad", ["", "one line", "a\nb\nc\n"], ids=["empty", "one", "three"])
def test_parse_at2_short_file_raises(bad):
    """Fewer than the four header lines raises ValueError."""
    with pytest.raises(ValueError, match="header"):
        parse_at2(bad)


def test_parse_at2_bad_dt_raises():
    """A non-positive DT raises."""
    with pytest.raises(ValueError, match="DT"):
        parse_at2(AT2_NEW.replace(".0100", ".0000"))
    with pytest.raises(ValueError, match="NPTS"):
        parse_at2(AT2_NEW.replace("NPTS=    7, DT=   .0100 SEC,", "no sizes here"))


def test_read_at2_converts_with_standard_gravity(tmp_path, request):
    """a[m/s^2] = a[g] g_n (E17), g_n from the VERIFIED registry key; padding exactly zero; tag is the argument."""
    path = tmp_path / "chichi_fixture.AT2"
    path.write_text(AT2_NEW, encoding="utf-8")
    tag = Provenance.SYNTHETIC_STOCHASTIC
    m = read_at2(path, provenance=tag)
    g = reference("standard_gravity").value
    assert m.provenance is tag
    assert m.units == "m/s^2"
    assert m.components == ("E",)
    assert (m.event, m.station) == ("Chi-Chi, Taiwan", "TCU999")
    assert m.source == "file:at2:chichi_fixture.AT2"
    assert float(m.dt) == float(".0100")
    assert int(m.n_valid) == 7
    assert m.acc.shape == (1, 7)
    assert_array_roundoff(
        np.asarray(m.acc[0]), _expected() * g, n_ops=2, dtype=np.float64, label=f"{request.node.name} acc vs values*g_n"
    )


def test_read_at2_passes_measured_through(tmp_path):
    """The MEASURED tag is passed through unchanged for clean headers (the only place a reader may hold the tag)."""
    path = tmp_path / "plain_name.AT2"
    path.write_text(AT2_NEW, encoding="utf-8")
    assert read_at2(path, provenance=Provenance.MEASURED).provenance is Provenance.MEASURED


def test_read_at2_requires_explicit_provenance(tmp_path):
    """``provenance`` is keyword-only with no default: omitting it or passing it positionally is a TypeError."""
    param = inspect.signature(read_at2).parameters["provenance"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is inspect.Parameter.empty
    path = tmp_path / "x.AT2"
    path.write_text(AT2_NEW, encoding="utf-8")
    with pytest.raises(TypeError):
        read_at2(path)  # pyright: ignore[reportCallIssue]
    with pytest.raises(TypeError):
        read_at2(path, Provenance.MEASURED)  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize("tag", TAGS, ids=lambda t: t.name)
def test_read_at2_guard_low_rank_tags(tmp_path, tag):
    """Synthetic-looking header or file name: tags ranked below SYNTHETIC_PHYSICS raise, the others read."""
    path = tmp_path / "x.AT2"
    path.write_text(AT2_SYNTH, encoding="utf-8")
    named = tmp_path / "stochastic_run.AT2"
    named.write_text(AT2_NEW, encoding="utf-8")
    for p in (path, named):
        if tag in LOW_RANK:
            with pytest.raises(ValueError, match="synthetic-looking"):
                read_at2(p, provenance=tag)
        else:
            assert read_at2(p, provenance=tag).provenance is tag


def test_read_at2_capacity_padding_and_overflow(tmp_path):
    """Capacity pads with exact zeros after n_valid, None means npts, and capacity < npts raises."""
    path = tmp_path / "x.AT2"
    path.write_text(AT2_NEW, encoding="utf-8")
    tag = Provenance.SYNTHETIC_STOCHASTIC
    m = read_at2(path, provenance=tag, capacity=12)
    assert m.acc.shape == (1, 12)
    assert int(m.n_valid) == 7
    assert np.all(np.asarray(m.acc[:, 7:]) == 0.0)
    assert read_at2(path, provenance=tag, capacity=None).acc.shape == (1, 7)
    with pytest.raises(ValueError, match="capacity"):
        read_at2(path, provenance=tag, capacity=6)


def test_parse_at2_returns_frozen_raw_record():
    """The parse result is the shared RawRecord and is immutable."""
    raw = parse_at2(AT2_NEW)
    assert isinstance(raw, RawRecord)
    with pytest.raises(dataclasses.FrozenInstanceError):
        raw.dt = 1.0  # pyright: ignore[reportAttributeAccessIssue]
