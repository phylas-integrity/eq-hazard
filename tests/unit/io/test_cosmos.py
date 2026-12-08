"""COSMOS Strong-Motion Data Format v1.20 reader (``eqhazard.io.cosmos``, P01-C03, contract 3.2).

Every fixture below is SYNTHETIC TEST TEXT written by hand for these tests from the layout quoted in
``docs/decisions/cosmos_format.md`` (columns of the COSMOS v1.20 specification, Figure 1 and the header tables);
none of it is a real record and none is read from a file in the repository. Numbers in the fixtures are fixture
data, not reference values.

Laws checked
    The parse layer returns exactly the numbers written in the file (bitwise ``np.array_equal`` against the literal
    tokens, no tolerance); ``dt`` is Rhdr(62) in milliseconds converted with ``core.units.convert_time`` (exactly
    ``float(Fraction(x) / 1000)``, contract E17); the component comes from Ihdr(54) (Table 11); units come from the
    data-header code (Table 2); positions come from the counts read, not from fixed line numbers. The read layer
    converts with ``core.units`` and agrees with the independent expectation at round-off.
Reference key
    ``standard_gravity`` (VERIFIED) for the one test that reads a file written in g.
MEASURED tag
    Appears only in ``test_read_cosmos_measured_tag_passes_through`` (the test is about MEASURED handling); every
    other reader test uses SYNTHETIC_STOCHASTIC.
"""

import inspect
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core.units import convert_acceleration, convert_time
from eqhazard.io import cosmos
from eqhazard.motion.provenance import Provenance, rank
from eqhazard.testing.provenance import reference
from eqhazard.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

TAGS = tuple(Provenance)
LOW_RANK = tuple(t for t in TAGS if rank(t) < rank(Provenance.SYNTHETIC_PHYSICS))
SAFE = Provenance.SYNTHETIC_STOCHASTIC

# ---------------------------------------------------------------------------------------------------------------
# Fixture writer (columns of COSMOS v1.20, spec Figure 1). All values are fixture data.
# ---------------------------------------------------------------------------------------------------------------

# 10-character tokens abut in 8F10.3 (no separating blank), as the spec allows for wide negative values.
TOKENS_1 = ["-12345.678", "-12345.679", "1.5", "-0.25", ".125", "100.000", "-7.125", "0.000", "42.5", "-3.0"]
TOKENS_2 = ["0.5", "-0.75", "2.25", "-1234.567", "88.000", "-.5", "6.0", "1.125", "-9.875", "0.0"]
TOKENS_VEL = ["1.0", "-2.0", "3.5", "-4.25", "5.0", "-6.0", "7.75", "-8.0", "9.0", "-10.5"]
RHDR62_MS = 5.0


def _put(line: str, col: int, text: str) -> str:
    """Place ``text`` so that its first character sits in 1-based column ``col`` of an 80-column line."""
    line = line.ljust(80)
    return (line[: col - 1] + text + line[col - 1 + len(text) :]).rstrip()


def _text_header(
    first: str, n_text: int, null_int: str, null_real: str, event: str, station: str, mark: str
) -> list[str]:
    out = [""] * n_text
    out[0] = _put(_put("", 1, first), 27, f"(Format v01.20 with {n_text:2d} text lines)")
    out[1] = _put(_put("", 1, event), 41, "January 17, 1994 04:31 PST")
    out[2] = _put("", 1, "Hypocenter: 34.215  -118.531  H= 28km(TEST) ML=6.6")
    out[3] = _put("", 1, "Origin: 01/17/1994, 12:30:55.4 UTC (TEST)")
    out[4] = _put(_put("", 1, f"Statn No: 01- 24236 Code:CE-{station}"), 41, "Test station name")
    out[5] = _put("", 1, "Coords: 24.0900 -118.3390")
    for i in range(6, n_text - 1):
        out[i] = _put("", 1, f"fixture text line {i + 1} {mark}")
    last = _put("", 1, "Values used when parameter or data value is unknown/unspecified:")
    last = _put(last, 65, null_int.rjust(7))  # cols 65-71, integers
    last = _put(last, 72, ",")
    out[n_text - 1] = _put(last, 73, null_real.rjust(8))  # cols 73-80, reals
    return out


def _grouped(items: list[str], per_line: int) -> list[str]:
    return ["".join(items[i : i + per_line]) for i in range(0, len(items), per_line)]


def _file(
    *,
    ihdr: dict[int, int],
    tokens: list[str],
    first: str = "Corrected acceleration",
    rhdr: dict[int, float] | None = None,
    phys: str = "acceleration",
    units_text: str = "cm/sec2",
    units_code: int = 4,
    fmt_text: str = "Format=(8F10.3)",
    fmt_col: int = 64,
    width: int = 10,
    comments: tuple[str, ...] = ("| fixture comment one, test text", "| fixture comment two, test text"),
    n_text: int = 13,
    null_int: str = "-999",
    null_real: str = "-999.0",
    int_fmt: str = "Format= (10I8)",
    int_fmt_col: int = 50,
    per_line: int = 8,
    event: str = "Test event alpha",
    station: str = "J236",
    mark: str = "",
    end_line: str | None = "End-of-data for Chan  1 acceleration",
    drop_data_lines: int = 0,
    extra_data_lines: int = 0,
    npts_override: int | None = None,
    int_line_count: int | None = None,
) -> str:
    """Build one complete COSMOS file as text; values are formatted with the declared Fortran formats."""
    rh = {62: RHDR62_MS} if rhdr is None else rhdr
    iv = [int(null_int)] * 100
    for k, v in ihdr.items():
        iv[k - 1] = v
    rv = [float(null_real)] * 100
    for k, x in rh.items():
        rv[k - 1] = x
    out = _text_header(first, n_text, null_int, null_real, event, station, mark)
    i_lines = _grouped([f"{v:8d}" for v in iv], 10)
    c = _put(
        _put(_put("", 1, f"{len(iv):4d} Integer-header values follow on"), 38, f"{int_line_count or len(i_lines):3d}"),
        int_fmt_col,
        int_fmt,
    )
    out += [c, *i_lines]
    r_lines = _grouped([f"{v:13.6f}" for v in rv], 6)
    c = _put(
        _put(_put("", 1, f"{len(rv):4d} Real-header values follow on"), 35, f"{len(r_lines):3d}"),
        50,
        "Format= (6F13.6)",
    )
    out += [c, *r_lines]
    out += [_put("", 1, f'{len(comments):4d} Comment line(s) follow, each starting with a "|":'), *comments]
    npts = len(tokens) if npts_override is None else npts_override
    d = _put("", 1, f"{npts:8d}")  # cols 1-8
    d = _put(d, 10, phys)  # cols 10-21
    d = _put(d, 23, "pts, approx")
    d = _put(d, 35, f"{0:4d}")  # cols 35-38
    d = _put(d, 40, "secs, units=")
    d = _put(d, 52, units_text)  # cols 52-58
    d = _put(d, 59, f"({units_code:02d}),")  # code at cols 60-61
    d = _put(d, fmt_col, fmt_text)  # spec Figure 1: group at cols 71-78
    data = _grouped([t.rjust(width) for t in tokens], per_line)
    if drop_data_lines:
        data = data[:-drop_data_lines]
    data += [data[0]] * extra_data_lines
    out += [d, *data]
    if end_line is not None:
        out.append(end_line)
    return "\n".join(out) + "\n"


def _acc1(**kw) -> str:
    kw.setdefault("ihdr", {1: 2, 2: 1, 3: 4, 54: 360})
    return _file(tokens=TOKENS_1, **kw)


def _acc2(**kw) -> str:
    kw.setdefault("ihdr", {1: 2, 2: 1, 3: 4, 54: 400})
    return _file(tokens=TOKENS_2, **kw)


def _vel(**kw) -> str:
    return _file(
        first="Velocity data",
        ihdr={1: 2, 2: 2, 3: 5, 54: 360},
        tokens=TOKENS_VEL,
        phys="velocity",
        units_text="cm/sec",
        units_code=5,
        end_line="End-of-data for Chan  1 velocity",
        **kw,
    )


def _concat() -> str:
    return _acc1() + _acc2() + _vel()


def _expected(tokens: list[str]) -> np.ndarray:
    return np.asarray([float(t.replace("D", "E").replace("d", "e")) for t in tokens])


# ---------------------------------------------------------------------------------------------------------------
# Parse layer
# ---------------------------------------------------------------------------------------------------------------


def test_fixture_layout_matches_spec_columns():
    """The fixture puts every field where the quoted spec columns say (guards the writer, not the reader)."""
    lines = _acc1().splitlines()
    assert lines[0][:22] == "Corrected acceleration"
    assert lines[0][46:48] == "13"  # cols 47-48
    assert lines[12][71] == ","  # the comma follows the integer null field (cols 65-71)
    assert lines[12][64:71].strip() == "-999"
    assert lines[12][72:80].strip() == "-999.0"
    data_header = next(ln for ln in lines if ln.startswith("      10 acceleration"))
    assert data_header[51:58] == "cm/sec2"  # cols 52-58
    assert data_header[59:61] == "04"  # cols 60-61
    assert data_header[70:78] == "(8F10.3)"  # cols 71-78, Figure 1 spacing
    assert "-12345.678-12345.679" in "\n".join(lines)  # abutting negatives


def test_parse_cosmos_concatenated_exact():
    """Three concatenated complete files give three blocks; values equal the literal tokens bitwise (spec Q1)."""
    blocks = cosmos.parse_cosmos(_concat())
    assert len(blocks) == 3
    for blk, toks in zip(blocks, (TOKENS_1, TOKENS_2, TOKENS_VEL), strict=True):
        assert np.array_equal(blk.data.values, _expected(toks))
        assert blk.data.npts == len(toks)
        assert blk.data.values.dtype == np.float64
    b1, b2, b3 = blocks
    assert (b1.data.component, b2.data.component, b3.data.component) == ("360", "Up", "360")
    assert (b1.data.units, b2.data.units) == ("cm/s^2", "cm/s^2")
    assert (b1.processing_stage, b1.physical_parameter, b1.units_code, b1.direction_code) == (2, 1, 4, 360)
    assert (b3.physical_parameter, b3.units_code) == (2, 5)
    assert b1.data.event == "Test event alpha"
    assert b1.data.station == "J236"
    assert b1.comments == ("| fixture comment one, test text", "| fixture comment two, test text")
    assert b1.int_header.shape == (100,)
    assert b1.real_header.shape == (100,)
    assert (b1.null_int, b1.null_real) == (-999, -999.0)
    assert b1.data.header[0].startswith("Corrected acceleration")
    assert len(b1.data.header) == 13


def test_parse_cosmos_v1_exact():
    """A V1 (uncorrected) file: Ihdr(1) = 1, one block, same layout."""
    text = _acc1(first="Uncorrected acceleration", ihdr={1: 1, 2: 1, 3: 4, 54: 360})
    (blk,) = cosmos.parse_cosmos(text)
    assert blk.processing_stage == 1
    assert np.array_equal(blk.data.values, _expected(TOKENS_1))
    assert blk.data.header[0].startswith("Uncorrected acceleration")


def test_cosmos_dt_from_rhdr62_milliseconds():
    """The sample interval is Rhdr(62) in ms via core.units: exactly float(Fraction(x) / 1000) (contract E17)."""
    (blk,) = cosmos.parse_cosmos(_acc1())
    assert blk.data.dt == convert_time(RHDR62_MS, "ms", "s")
    assert blk.data.dt == float(Fraction(RHDR62_MS) / 1000)
    assert float(blk.real_header[61]) == RHDR62_MS  # Rhdr(62) is the 62nd real value (1-based)
    for ms in (8.3, 40.0, 0.125, 1.0):
        (b,) = cosmos.parse_cosmos(_acc1(rhdr={62: ms}))
        assert b.data.dt == float(Fraction(ms) / 1000), ms


def test_cosmos_fixed_width_abutting_values():
    """Values are split by the declared width, so abutting negative fields separate exactly (spec Q7)."""
    (blk,) = cosmos.parse_cosmos(_acc1())
    assert blk.data.values[0] == float("-12345.678")
    assert blk.data.values[1] == float("-12345.679")
    assert cosmos.split_fixed("-12345.678-12345.679", 10, 2) == ["-12345.678", "-12345.679"]
    assert cosmos.split_fixed("-1332.770-1331.000", 9, 2) == ["-1332.770", "-1331.000"]
    assert cosmos.split_fixed("  1.5  2.5", 5, 2) == ["1.5", "2.5"]
    assert cosmos.split_fixed("  1.5  2.5", 5, 0) == []
    with pytest.raises(ValueError, match="blank"):
        cosmos.split_fixed("  1.5", 5, 2)
    with pytest.raises(ValueError, match="width"):
        cosmos.split_fixed("1.5", 0, 1)


def test_cosmos_null_line_with_comma():
    """Line 13 is ``-999, -999.0``: integer null in cols 65-71, comma, real null in cols 73-80 (spec Q3, Q9)."""
    (blk,) = cosmos.parse_cosmos(_acc1())
    assert (blk.null_int, blk.null_real) == (-999, -999.0)
    (other,) = cosmos.parse_cosmos(_acc1(null_int="-777", null_real="-777.0"))
    assert (other.null_int, other.null_real) == (-777, -777.0)
    assert int(other.int_header[3]) == -777  # an unset header entry carries the file's own null value
    # a comma written directly after the digits still parses
    text = _acc1().splitlines()
    text[12] = _put(_put(text[12][:64], 65, "-999,"), 73, "  -999.0")
    (tight,) = cosmos.parse_cosmos("\n".join(text) + "\n")
    assert (tight.null_int, tight.null_real) == (-999, -999.0)


@pytest.mark.parametrize(
    ("code", "name"),
    [
        (360, "360"),
        (1, "1"),
        (45, "45"),
        (400, "Up"),
        (401, "Down"),
        (402, "Vert"),
        (700, "code700"),
        (-999, "code-999"),
    ],
)
def test_cosmos_component_from_ihdr54(code, name):
    """Component is Ihdr(54) through Table 11: azimuth as its integer string, 400 Up, 401 Down, 402 Vert (Q11, Q15)."""
    (blk,) = cosmos.parse_cosmos(_acc1(ihdr={1: 2, 2: 1, 3: 4, 54: code}))
    assert blk.direction_code == code
    assert blk.data.component == name


@pytest.mark.parametrize(
    ("code", "text", "phys", "ihdr2", "units", "fmt", "width", "toks"),
    [
        (2, "g", "acceleration", 1, "g", "Format=(8F10.6)", 10, ["0.123456", "-0.5", "1.0"]),
        (4, "cm/sec2", "acceleration", 1, "cm/s^2", "Format=(8F10.3)", 10, TOKENS_1),
        (5, "cm/sec", "velocity", 2, "table2:5", "Format=(8F10.3)", 10, TOKENS_VEL),
    ],
)
def test_cosmos_units_by_code(code, text, phys, ihdr2, units, fmt, width, toks):
    """Units come from the data-header code (Table 2): 2 g, 4 cm/s^2, 5 velocity (parsed, labelled by its code)."""
    ihdr = {1: 2, 2: ihdr2, 3: code, 54: 360}
    (blk,) = cosmos.parse_cosmos(
        _file(ihdr=ihdr, tokens=toks, phys=phys, units_text=text, units_code=code, fmt_text=fmt, width=width)
    )
    assert blk.units_code == code
    assert blk.data.units == units
    assert np.array_equal(blk.data.values, _expected(toks))


def test_cosmos_ihdr3_mismatch_tolerated():
    """Ihdr(3) = 3 with data-header code 04 (the spec's own Figure 1 pairing, Q16) is accepted; the code decides."""
    (blk,) = cosmos.parse_cosmos(_acc1(ihdr={1: 2, 2: 1, 3: 3, 54: 360}))
    assert int(blk.int_header[2]) == 3
    assert blk.units_code == 4
    assert blk.data.units == "cm/s^2"


def test_cosmos_format_group_spec_and_shifted():
    """The format is the parenthesised group in the field: spec-exact ``Format=(8F10.3)`` or shifted ``=(8F10.3)``."""
    base = cosmos.parse_cosmos(_acc1())[0]
    shifted = cosmos.parse_cosmos(_acc1(fmt_text="=(8F10.3)", fmt_col=71, int_fmt="=(10I8)", int_fmt_col=57))[0]
    assert np.array_equal(shifted.data.values, base.data.values)
    assert np.array_equal(shifted.int_header, base.int_header)
    other = cosmos.parse_cosmos(_acc1(fmt_text="Format=(5F12.3)", width=12, per_line=5))[0]
    assert np.array_equal(other.data.values, base.data.values)


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [
        ("(8F10.3)", (8, 10, "F")),
        ("(10I8)", (10, 8, "I")),
        ("(5E16.7)", (5, 16, "E")),
        ("(6d13.6)", (6, 13, "D")),
        (" ( 8f10.3 ) ", (8, 10, "F")),
        ("(I8)", (1, 8, "I")),
    ],
)
def test_parse_fortran_format(fmt, expected):
    """Repeat count, width and kind of the supported edit descriptors; a missing repeat count is 1."""
    assert cosmos.parse_fortran_format(fmt) == expected


@pytest.mark.parametrize("fmt", ["8F10.3", "(8X10.3)", "(F)", "", "(8F10.3", "(0F10.3)", "(8F0.3)"])
def test_parse_fortran_format_rejects(fmt):
    """Anything that is not a repeat, one of I F E D, and a positive width raises."""
    with pytest.raises(ValueError, match="format"):
        cosmos.parse_fortran_format(fmt)


def test_cosmos_exponential_format_and_d_exponent():
    """Exponential data formats parse, with Fortran D exponents handled."""
    toks = ["1.5000000E+01", "-2.2500000E-02", "3.1250000D+00"]
    (blk,) = cosmos.parse_cosmos(
        _file(ihdr={1: 2, 2: 1, 3: 4, 54: 360}, tokens=toks, fmt_text="Format=(5E16.7)", width=16, per_line=5)
    )
    assert np.array_equal(blk.data.values, _expected(toks))


def test_cosmos_blank_lines_between_files_are_skipped():
    """Blank lines before, between and after complete files are ignored."""
    blocks = cosmos.parse_cosmos("\n\n" + _acc1() + "\n\n" + _acc2() + "\n")
    assert len(blocks) == 2


def test_cosmos_positions_come_from_counts_not_fixed_lines():
    """A 15-line text header, 4 comment lines and a different data format parse identically (R12)."""
    text = _acc1(n_text=15, comments=tuple(f"| fixture comment {i}" for i in range(4)))
    (blk,) = cosmos.parse_cosmos(text)
    assert len(blk.data.header) == 15
    assert len(blk.comments) == 4
    assert np.array_equal(blk.data.values, _expected(TOKENS_1))
    zero = cosmos.parse_cosmos(_acc1(comments=()))[0]
    assert zero.comments == ()


def test_cosmos_blocks_are_final_dataclasses():
    """CosmosBlock is a frozen dataclass with slots."""
    (blk,) = cosmos.parse_cosmos(_acc1())
    with pytest.raises(AttributeError):
        blk.units_code = 2  # type: ignore[misc]  # why: asserts immutability


_BAD = {
    "too_few_data_lines": lambda: _acc1(drop_data_lines=1),
    "too_many_data_lines": lambda: _acc1(extra_data_lines=1),
    "npts_larger_than_values": lambda: _acc1(npts_override=11),
    "unknown_units_code": lambda: _acc1(ihdr={1: 2, 2: 1, 3: 6, 54: 360}, units_text="cm", units_code=6),
    "acceleration_header_says_velocity": lambda: _acc1(phys="velocity", units_text="cm/sec", units_code=5),
    "acceleration_code_on_velocity_block": lambda: _file(
        ihdr={1: 2, 2: 2, 3: 4, 54: 360}, tokens=TOKENS_VEL, phys="velocity", units_code=4
    ),
    "missing_end_flag": lambda: _acc1(end_line=None),
    "wrong_end_flag": lambda: _acc1(end_line="this is not the flag"),
    "comment_without_bar": lambda: _acc1(comments=("| fine", "no bar here")),
    "int_header_line_count_wrong": lambda: _acc1(int_line_count=9),
    "rhdr62_null": lambda: _acc1(rhdr={62: -999.0}),
    "rhdr62_zero": lambda: _acc1(rhdr={62: 0.0}),
    "short_text_header": lambda: _acc1(n_text=12),
    "unsupported_data_format": lambda: _acc1(fmt_text="Format=(8X10.3)"),
    "implied_decimal_token": lambda: _file(ihdr={1: 2, 2: 1, 3: 4, 54: 360}, tokens=["1234", "5.5"]),
    "garbage_after_file": lambda: _acc1() + "this is not a COSMOS file\n",
    "empty": lambda: "",
    "only_blank_lines": lambda: "\n\n   \n",
    "truncated_header": lambda: "\n".join(_acc1().splitlines()[:20]) + "\n",
}


@pytest.mark.parametrize("case", sorted(_BAD))
def test_cosmos_bad_blocks_raise(case):
    """Structurally wrong files raise ValueError instead of returning partial data."""
    with pytest.raises(ValueError, match=r"cosmos|COSMOS"):
        cosmos.parse_cosmos(_BAD[case]())


# ---------------------------------------------------------------------------------------------------------------
# Read layer
# ---------------------------------------------------------------------------------------------------------------


def _write(tmp_path, text, name="TST001.V2c"):
    p = tmp_path / name
    p.write_text(text, encoding="ascii", newline="\n")
    return p


def test_read_cosmos_selects_acceleration_and_converts(tmp_path, request):
    """Acceleration blocks only, stacked, in m/s^2: acc vs convert_acceleration(values, 'cm/s^2', 'm/s^2')."""
    path = _write(tmp_path, _concat())
    m = cosmos.read_cosmos(path, provenance=SAFE, capacity=16)
    assert m.provenance is SAFE
    assert m.units == "m/s^2"
    assert m.components == ("360", "Up")
    assert m.acc.shape == (2, 16)
    assert int(m.n_valid) == 10
    assert float(m.dt) == convert_time(RHDR62_MS, "ms", "s")
    assert (m.event, m.station, m.source) == ("Test event alpha", "J236", "file:cosmos:TST001.V2c")
    expected = np.stack([_expected(TOKENS_1), _expected(TOKENS_2)])
    ref = np.asarray(convert_acceleration(jnp.asarray(expected), "cm/s^2", "m/s^2"))
    assert_array_roundoff(
        np.asarray(m.acc)[:, :10], ref, n_ops=2, dtype=np.float64, label=f"{request.node.name} acc (2, 10) m/s^2"
    )
    assert np.all(np.asarray(m.acc)[:, 10:] == 0.0)


def test_read_cosmos_default_capacity_and_str_path(tmp_path):
    """capacity=None means npts; a str path works as well as a Path."""
    path = _write(tmp_path, _acc1())
    m = cosmos.read_cosmos(str(path), provenance=SAFE)
    assert m.acc.shape == (1, 10)
    with pytest.raises(ValueError, match="capacity"):
        cosmos.read_cosmos(path, provenance=SAFE, capacity=5)


def test_read_cosmos_g_units_use_standard_gravity(tmp_path, request):
    """A file written in g (code 02) converts with the registry's VERIFIED standard gravity."""
    toks = ["0.123456", "-0.5", "1.0", "0.25"]
    text = _file(
        ihdr={1: 2, 2: 1, 3: 2, 54: 360},
        tokens=toks,
        units_text="g",
        units_code=2,
        fmt_text="Format=(8F10.6)",
    )
    m = cosmos.read_cosmos(_write(tmp_path, text), provenance=SAFE)
    expected = _expected(toks) * reference("standard_gravity").value
    assert_array_roundoff(
        np.asarray(m.acc)[0], expected, n_ops=2, dtype=np.float64, label=f"{request.node.name} acc (4,) m/s^2"
    )


def test_read_cosmos_channels_select_acceleration_blocks(tmp_path):
    """The channels argument indexes the acceleration blocks in file order; duplicates and out-of-range raise."""
    path = _write(tmp_path, _concat())
    only_up = cosmos.read_cosmos(path, provenance=SAFE, channels=[1])
    assert only_up.components == ("Up",)
    swapped = cosmos.read_cosmos(path, provenance=SAFE, channels=[1, 0])
    assert swapped.components == ("Up", "360")
    for bad in ([0, 0], [2], [-1], []):
        with pytest.raises(ValueError, match="channels"):
            cosmos.read_cosmos(path, provenance=SAFE, channels=bad)


def test_read_cosmos_rejects_unequal_blocks_and_missing_acceleration(tmp_path):
    """Components must share dt exactly and npts; a file with no acceleration block has nothing to return."""
    slow = _write(tmp_path, _acc1() + _acc2(rhdr={62: 10.0}), "a.V2c")
    with pytest.raises(ValueError, match="dt"):
        cosmos.read_cosmos(slow, provenance=SAFE)
    short = _write(tmp_path, _acc1() + _file(ihdr={1: 2, 2: 1, 3: 4, 54: 400}, tokens=TOKENS_2[:8]), "b.V2c")
    with pytest.raises(ValueError, match="npts"):
        cosmos.read_cosmos(short, provenance=SAFE)
    velocity_only = _write(tmp_path, _vel(), "c.V2c")
    with pytest.raises(ValueError, match="acceleration"):
        cosmos.read_cosmos(velocity_only, provenance=SAFE)


def test_read_cosmos_requires_explicit_provenance(tmp_path):
    """``provenance`` is keyword-only with no default: omitting it or passing it by position fails."""
    param = inspect.signature(cosmos.read_cosmos).parameters["provenance"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is inspect.Parameter.empty
    path = _write(tmp_path, _acc1())
    with pytest.raises(TypeError):
        cosmos.read_cosmos(path)  # type: ignore[call-arg]  # why: asserts the argument is mandatory
    with pytest.raises(TypeError):
        cosmos.read_cosmos(path, SAFE)  # type: ignore[misc]  # why: asserts the argument is keyword-only


@pytest.mark.parametrize("tag", TAGS, ids=lambda t: t.name)
@pytest.mark.parametrize("where", ["comment", "text_header", "event_name"])
def test_read_cosmos_guard_low_rank_tags(tmp_path, tag, where):
    """Synthetic-looking comment, header or event text is refused for tags ranked below SYNTHETIC_PHYSICS (R17)."""
    if where == "comment":
        text = _acc1(comments=("| This is a Stochastic Simulation, written as test text",))
    elif where == "text_header":
        text = _acc1(mark="SIMULATED")
    else:
        text = _acc1(event="Synthetic event")
    path = _write(tmp_path, text)
    if tag in LOW_RANK:
        with pytest.raises(ValueError, match="synthetic-looking"):
            cosmos.read_cosmos(path, provenance=tag)
    else:
        assert cosmos.read_cosmos(path, provenance=tag).provenance is tag


def test_read_cosmos_measured_tag_passes_through(tmp_path):
    """MEASURED is attached unchanged for text that does not read as synthetic (the reader never infers a tag)."""
    m = cosmos.read_cosmos(_write(tmp_path, _acc1()), provenance=Provenance.MEASURED)
    assert m.provenance is Provenance.MEASURED
