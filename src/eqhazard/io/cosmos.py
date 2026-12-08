"""COSMOS Strong-Motion Data Format v1.20 reader (acceleration time series).

Primary sources, re-read for this module (see ``docs/decisions/cosmos_format.md`` for the full record)
    COSMOS Strong-Motion Data Format, Version 1.20, 8/15/2001
    (https://scedc.caltech.edu/research-tools/cosmos_format_1_20.pdf), page 2 "Data File Structure", pages 6 to 9
    (Figure 1 and the text, data and header-section descriptions), pages 10 to 12 "Contents of Integer and Real
    Headers" and pages 13 and 16 (Tables 1, 2 and 11), checked on the rendered pages (the text layer of Table 2 and
    of Figure 1 is column-shifted). The CESMD page "Formats of Data Files"
    (https://www.strongmotioncenter.org/NCESMD/reports/DataFormat.pdf, one page) only says that CESMD distributes
    COSMOS-format text files; it adds no layout fact.

Lines of the specification relied on (quoted exactly; columns are 1-based and inclusive)
    Q1 "a file contains a header and data for a single component of motion and for a single type of data
    (acceleration, velocity, displacement, etc.) (The component files can be easily concatenated to form
    traditional multi-component files, and some networks may take this step for convenience in distribution.)"
    Q2 "1 1-25 Type of physical parameter of the data that follows. ... 47-48 Number of lines in text header
    (including this one)."
    Q3 "13 65-80 Value used in file to indicate a parameter or data value is unknown or not specified: 65-71,
    value for integers; 73-80, value for reals." Figure 1, line 13: "-999, -999.0".
    Q4 "14 1 - 4 Number of values in Integer Header. 38-40 Number of lines of Integer Header values that follow.
    57-80 Format by which the Integer Header values are written."
    Q5 "25 1 - 4 Number of values in Real Header. 35-37 Number of lines of Real Header values that follow. 54-80
    Format by which the Real Header values are written."
    Q6 "43 1 - 4 Number of comment lines that follow, each starting with "|"; may be zero."
    Q7 "1st 1 - 8 Number of data points following; 10-21 Physical parameter of the data. 35-38 Approximate length
    of record (rounded to nearest sec; see Rhdr(66) for precise value). 52-58 Units of the data values (e.g.,
    cm/sec2); 60-61 Index code for units (see Table 2). 71-80 Format of the data values written on the following
    lines."
    Q8 "End-of-Data Flag Line: N+1 1 -11 End of data flag string, "End-of-data for..""
    Q10 Ihdr(1) "Processing stage index of data in this file (0,1,2,3 for v0 through v3)"; Ihdr(2) "Physical
    parameter of data in this file (1,2,3..=acceleration, velocity, displ., etc; see Table 1"; Ihdr(3) "Units of
    data following this header (1,2,etc; see Table 2)".
    Q11 Ihdr(54) "- Azimuth of sensor relative to True North (1-360 deg; see Table 11 for other values"; Table 11
    "1-360 Horizontal azimuth, clockwise (east) from North", "400 Up", "401 Down", "402 Vertical, sense not
    indicated".
    Q12 Rhdr(62) "Sample interval of time series in file (dt, in msec)".
    Q13 Table 1: "01 Acceleration", "02 Velocity"; Table 2: "02 g", "04 cm/sec/sec", "05 cm/sec"; Figure 1 data
    header: "units=cm/sec2(04),Format=(8F10.3)".
    Q14 "5 10-80 Station identification: ... 29-34 Station alphanumeric code (left justified)".
    Q15 "9 9 -20 Station channel number for this sensor, and sensing direction (azimuth or word; refer to code in
    Ihdr(54) and Table 11)."
    Q16 Figure 1, line 15 (first integer-header line) prints Ihdr(1..3) = 2 1 3 while line 46 prints
    "units=cm/sec2(04)": the spec's own example has Ihdr(3) = 3 against data-header code 04, so Ihdr(3) is read,
    kept and not compared (contract R24).

Governing equations
    Parse layer: exact transcription of the fixed-width fields (no arithmetic; contract R3). Read layer:
    ``dt[s] = Rhdr(62)[ms] / 1000`` through ``core.units.convert_time`` (contract E17) and
    ``a[m/s^2] = a[file units] * factor`` through ``core.units.convert_acceleration`` (E17).
Design accuracy
    Parse layer bitwise exact (``float(token)`` of the file text); read layer one multiplication or division per
    sample.
AD modes and non-smooth points
    Not differentiable: readers are not registry models, they build data.
Invariants
    The provenance tag of the result is the tag passed in, unchanged. ``reject_synthetic_looking`` refuses a tag
    ranked below ``SYNTHETIC_PHYSICS`` when the text header, the comment lines, the event or the station read as
    synthetic.
Provenance behaviour
    ``read_cosmos`` takes ``provenance`` as a keyword-only argument without default and never infers a tag. A
    COSMOS file carries no provenance field; whoever calls the reader states what the file is.
Validity range
    Complete COSMOS v1.20 files (one component and one data type each), possibly concatenated. Positions after
    line 1 are computed from the counts read in the file (text-header line count at cols 47-48, header value counts
    and line counts), never from fixed line numbers. Data and header values are read by fixed width from the
    declared Fortran format ``(nXw.d)`` with ``X`` one of I, F, E, D; a tolerance on ``Format`` spacing is taken by
    reading the parenthesised group. Acceleration blocks must carry data-header units code 02 (g) or 04 (cm/s^2)
    and Ihdr(2) = 1; velocity blocks (Ihdr(2) = 2, code 05, cm/sec) are parsed and labelled ``"table2:5"`` but
    never returned by ``read_cosmos``. Any other physical parameter or units code raises.
Known limitations
    Fortran implied-decimal input (an F field without a decimal point or exponent) is rejected rather than
    guessed. Table 2 codes 10 (gal) and 11 (mg) are not accepted in Phase 01. The older CSMIP V2 format is not
    COSMOS and is out of scope. The reader was developed from the specification and hand-written fixtures; the
    only third-party COSMOS file it was run against locally is recorded in ``docs/decisions/cosmos_format.md``.
    The end-of-data flag is matched as ``end[- ]of[- ]data`` anywhere in the line because a COSMOS-format file
    written by third-party software was seen with ``/&  ---  End of data for channel  1  ---``.
"""

import dataclasses
import math
import os
import pathlib
import re
from collections.abc import Sequence

import numpy as np

from eqhazard.core.interfaces import Motion
from eqhazard.core.units import convert_time
from eqhazard.io._common import RawRecord, raw_to_motion, reject_synthetic_looking
from eqhazard.motion.provenance import Provenance

__all__ = ["CosmosBlock", "parse_cosmos", "parse_fortran_format", "read_cosmos", "split_fixed"]

_MIN_TEXT_LINES = 13  # "The basic text header has 13 lines, but can be longer"
_IHDR_NEEDED = 54  # Ihdr(54): sensing direction
_RHDR_NEEDED = 62  # Rhdr(62): sample interval in msec
_PHYS_ACCELERATION = 1  # Table 1 code 01
_PHYS_VELOCITY = 2  # Table 1 code 02
_ACC_UNITS_BY_CODE = {2: "g", 4: "cm/s^2"}  # Table 2 codes 02 and 04 (data-header cols 60-61)
_VELOCITY_UNITS_CODE = 5  # Table 2 code 05, cm/sec
_DIRECTION_NAMES = {400: "Up", 401: "Down", 402: "Vert"}  # Table 11
_AZIMUTH_RANGE = (1, 360)  # Table 11: 1-360 horizontal azimuth
_FORTRAN_FORMAT = re.compile(r"^\(\s*(\d*)\s*([IFEDifed])\s*(\d+)(?:\.\d+)?\s*\)$")
_GROUP = re.compile(r"\(([^()]*)\)")
_FLOAT_TOKEN = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?$")
_END_FLAG = re.compile(r"end[- ]of[- ]data", re.IGNORECASE)


@dataclasses.dataclass(frozen=True, slots=True)
class CosmosBlock:
    """Final. One complete COSMOS file: ONE component and ONE data type (spec quote Q1).

    Parameters
    ----------
    data : RawRecord
        Values exactly as written (file units, float64); ``dt`` [s] converted from Rhdr(62) [ms] by
        ``core.units.convert_time``; ``component`` from Ihdr(54); ``units`` is ``"g"`` or ``"cm/s^2"`` for
        acceleration blocks and ``"table2:<code>"`` for other data types (no velocity unit exists in
        ``core.units`` in Phase 01). ``header`` holds the text-header lines.
    processing_stage : int
        Ihdr(1): 0 to 3 for V0 to V3.
    physical_parameter : int
        Ihdr(2), Table 1 code (1 acceleration, 2 velocity).
    units_code : int
        Table 2 code read from data-header cols 60-61 (the code that decides the units). Ihdr(3) is kept in
        ``int_header`` and not compared with it (contract R24).
    direction_code : int
        Ihdr(54), Table 11 code.
    int_header, real_header : ndarray
        Full integer header (int64) and real header (float64) in file order; the 1-based Ihdr(k) is
        ``int_header[k - 1]``.
    comments : tuple of str
        Comment lines (each starts with ``|``), as written.
    null_int : int
        Value that marks an unknown integer, from line 13 cols 65-71.
    null_real : float
        Value that marks an unknown real, from line 13 cols 73-80.
    """

    data: RawRecord
    processing_stage: int
    physical_parameter: int
    units_code: int
    direction_code: int
    int_header: np.ndarray
    real_header: np.ndarray
    comments: tuple[str, ...]
    null_int: int
    null_real: float


def parse_fortran_format(fmt: str) -> tuple[int, int, str]:
    """Parse a Fortran edit descriptor group such as ``"(8F10.3)"``.

    Parameters
    ----------
    fmt : str
        A parenthesised group ``(rXw)`` or ``(rXw.d)`` with ``X`` one of I, F, E, D (any case); the repeat count
        ``r`` may be omitted (meaning 1). Surrounding and inner blanks are ignored.

    Returns
    -------
    tuple of (int, int, str)
        Repeat count (values per line), field width in characters, and the upper-case kind.

    Raises
    ------
    ValueError
        If the text is not a supported group or the repeat count or width is not positive.
    """
    m = _FORTRAN_FORMAT.match(fmt.strip())
    if m is None:
        raise ValueError(f"cosmos: unsupported Fortran format {fmt!r}; expected (rXw[.d]) with X in I F E D")
    count = int(m.group(1)) if m.group(1) else 1
    width = int(m.group(3))
    if count < 1 or width < 1:
        raise ValueError(f"cosmos: Fortran format {fmt!r} needs a positive repeat count and width")
    return count, width, m.group(2).upper()


def split_fixed(line: str, width: int, count: int) -> list[str]:
    """Split the first ``count`` fixed-width fields of a line and strip each one.

    Parameters
    ----------
    line : str
        One text line; fields abut without separators when a value fills its width.
    width : int
        Field width in characters (at least 1).
    count : int
        Number of fields to return (0 gives an empty list).

    Returns
    -------
    list of str
        ``count`` stripped, non-empty field strings.

    Raises
    ------
    ValueError
        If ``width < 1``, ``count < 0``, or a field is missing or blank (the line is too short).
    """
    if width < 1 or count < 0:
        raise ValueError(f"cosmos: split_fixed needs width >= 1 and count >= 0, got width={width}, count={count}")
    out: list[str] = []
    for i in range(count):
        field = line[i * width : (i + 1) * width].strip()
        if not field:
            raise ValueError(f"cosmos: blank field {i + 1} of {count} (width {width}) in line {line!r}")
        out.append(field)
    return out


def _field(line: str, first: int, last: int) -> str:
    """Return the 1-based inclusive column range of a line (shorter if the line is short)."""
    return line[first - 1 : last]


def _group(text: str) -> str:
    m = _GROUP.search(text)
    if m is None:
        raise ValueError(f"cosmos: no parenthesised Fortran format in {text!r}")
    return f"({m.group(1)})"


def _to_float(token: str) -> float:
    t = token.replace("D", "E").replace("d", "e")
    if _FLOAT_TOKEN.match(t) is None:
        raise ValueError(f"cosmos: {token!r} is not a Fortran real value")
    if "." not in t and "e" not in t.lower():
        raise ValueError(f"cosmos: {token!r} has no decimal point or exponent (implied-decimal input is not supported)")
    return float(t)


class _Cursor:
    """Line cursor over one text with block-numbered error messages."""

    def __init__(self, lines: list[str], block: int) -> None:
        self.lines = lines
        self.block = block
        self.pos = 0

    def fail(self, msg: str, at: int | None = None) -> ValueError:
        n = (self.pos if at is None else at) + 1
        return ValueError(f"cosmos block {self.block}, line {n}: {msg}")

    def take(self, what: str) -> str:
        if self.pos >= len(self.lines):
            raise self.fail(f"file ends before {what}", at=len(self.lines) - 1)
        line = self.lines[self.pos]
        self.pos += 1
        return line

    def int_field(self, line: str, first: int, last: int, what: str, *, strip_comma: bool = False) -> int:
        raw = _field(line, first, last)
        try:
            return int((raw.replace(",", "") if strip_comma else raw).strip())
        except ValueError:
            raise self.fail(f"{what} (cols {first}-{last}) is not an integer: {raw!r}", at=self.pos - 1) from None


def _read_values(cur: _Cursor, n_lines: int, count: int, per: int, width: int, kind: str, what: str) -> np.ndarray:
    tokens: list[str] = []
    for j in range(n_lines):
        line = cur.take(f"the {what} value lines")
        n_here = min(per, count - j * per)
        try:
            tokens += split_fixed(line, width, n_here)
        except ValueError as exc:
            raise cur.fail(f"{what}: {exc}", at=cur.pos - 1) from None
    try:
        if kind == "I":
            return np.asarray([int(t) for t in tokens], dtype=np.int64)
        return np.asarray([_to_float(t) for t in tokens], dtype=np.float64)
    except ValueError as exc:
        raise cur.fail(f"{what}: {exc}") from None


def _numeric_header(
    cur: _Cursor, *, lines_cols: tuple[int, int], fmt_first_col: int, what: str, kinds: str
) -> np.ndarray:
    line = cur.take(f"the {what} count line")
    count = cur.int_field(line, 1, 4, f"{what} value count")
    n_lines = cur.int_field(line, *lines_cols, f"{what} line count")
    try:
        per, width, kind = parse_fortran_format(_group(_field(line, fmt_first_col, 80)))
    except ValueError as exc:
        raise cur.fail(f"{what} format: {exc}", at=cur.pos - 1) from None
    if kind not in kinds:
        raise cur.fail(f"{what} written with kind {kind}, expected one of {tuple(kinds)}", at=cur.pos - 1)
    if count < 0 or n_lines != -(-count // per):
        raise cur.fail(
            f"{what}: {count} values in format with {per} per line need {-(-count // per)} lines, line says {n_lines}",
            at=cur.pos - 1,
        )
    return _read_values(cur, n_lines, count, per, width, kind, what)


def _component_name(code: int) -> str:
    if _AZIMUTH_RANGE[0] <= code <= _AZIMUTH_RANGE[1]:
        return str(code)
    return _DIRECTION_NAMES.get(code, f"code{code}")


def _parse_block(lines: list[str], start: int, number: int) -> tuple[CosmosBlock, int]:
    cur = _Cursor(lines, number)
    cur.pos = start
    first = cur.take("the first text-header line")
    n_text = cur.int_field(first, 47, 48, "number of text-header lines")
    if n_text < _MIN_TEXT_LINES:
        raise cur.fail(f"text header has {n_text} lines, the format needs at least {_MIN_TEXT_LINES}", at=start)
    if start + n_text > len(lines):
        raise cur.fail("file ends inside the text header", at=len(lines) - 1)
    header = tuple(lines[start : start + n_text])
    cur.pos = start + n_text
    null_line = header[n_text - 1]
    try:
        null_int = int(_field(null_line, 65, 71).replace(",", "").strip())
        null_real = float(_field(null_line, 73, 80).replace(",", "").strip())
    except ValueError:
        raise cur.fail(f"null-value line is not '-999, -999.0' style: {null_line!r}", at=cur.pos - 1) from None
    ihdr = _numeric_header(cur, lines_cols=(38, 40), fmt_first_col=57, what="integer header", kinds="I")
    rhdr = _numeric_header(cur, lines_cols=(35, 37), fmt_first_col=54, what="real header", kinds="FED")
    if ihdr.size < _IHDR_NEEDED or rhdr.size < _RHDR_NEEDED:
        raise cur.fail(f"headers hold {ihdr.size} and {rhdr.size} values; Ihdr(54) and Rhdr(62) are needed")
    comment_line = cur.take("the comment count line")
    n_comments = cur.int_field(comment_line, 1, 4, "comment count")
    comments = []
    for _ in range(max(n_comments, 0)):
        c = cur.take("a comment line")
        if not c.lstrip().startswith("|"):
            raise cur.fail(f"comment line does not start with '|': {c!r}", at=cur.pos - 1)
        comments.append(c)
    # data header
    dline = cur.take("the data-header line")
    d_at = cur.pos - 1
    npts = cur.int_field(dline, 1, 8, "number of data points")
    if npts < 1:
        raise cur.fail(f"number of data points is {npts}", at=d_at)
    phys_text = _field(dline, 10, 21).strip()
    units_text = _field(dline, 52, 58).strip()
    units_code = cur.int_field(dline, 60, 61, "units code")
    try:
        group = _group(_field(dline, 71, 80)) if _GROUP.search(_field(dline, 71, 80)) else _group(dline[62:])
        per, width, kind = parse_fortran_format(group)
    except ValueError as exc:
        raise cur.fail(f"data format: {exc}", at=d_at) from None
    if kind == "I":
        raise cur.fail("integer-valued data are not supported", at=d_at)
    stage, physical, direction = int(ihdr[0]), int(ihdr[1]), int(ihdr[_IHDR_NEEDED - 1])
    if physical == _PHYS_ACCELERATION:
        if "accel" not in phys_text.lower() or units_code not in _ACC_UNITS_BY_CODE:
            raise cur.fail(
                f"Ihdr(2)=1 (acceleration) with data header {phys_text!r} and units code {units_code}; "
                f"accepted acceleration codes are {sorted(_ACC_UNITS_BY_CODE)}",
                at=d_at,
            )
        units = _ACC_UNITS_BY_CODE[units_code]
    elif physical == _PHYS_VELOCITY:
        if "veloc" not in phys_text.lower() or units_code != _VELOCITY_UNITS_CODE:
            raise cur.fail(
                f"Ihdr(2)=2 (velocity) with data header {phys_text!r} and units code {units_code}; "
                f"the velocity code is {_VELOCITY_UNITS_CODE}",
                at=d_at,
            )
        units = f"table2:{units_code}"
    else:
        raise cur.fail(f"Ihdr(2)={physical} is neither acceleration (1) nor velocity (2)", at=d_at)
    rh62 = float(rhdr[_RHDR_NEEDED - 1])
    if rh62 == null_real or not math.isfinite(rh62) or rh62 <= 0.0:
        raise cur.fail(f"Rhdr(62), the sample interval in msec, is {rh62}", at=d_at)
    dt = float(convert_time(rh62, "ms", "s"))
    n_lines = -(-npts // per)
    values = _read_values(cur, n_lines, npts, per, width, kind, "data")
    end = cur.take("the end-of-data flag line")
    if _END_FLAG.search(end) is None:
        raise cur.fail(f"expected the end-of-data flag after {npts} values, found {end!r}", at=cur.pos - 1)
    station = _field(header[4], 29, 34).strip() if n_text > 4 else ""
    event = _field(header[1], 1, 40).strip()
    raw = RawRecord(
        values=values,
        dt=dt,
        units=units,
        npts=npts,
        component=_component_name(direction),
        event=event,
        station=station,
        header=header,
        metadata=(
            ("format", "COSMOS v1.20"),
            ("data_type", _field(first, 1, 25).strip()),
            ("version", _field(first, 36, 40).strip()),
            ("units_text", units_text),
            ("units_code", str(units_code)),
            ("processing_stage", str(stage)),
            ("physical_parameter", str(physical)),
        ),
    )
    block = CosmosBlock(
        data=raw,
        processing_stage=stage,
        physical_parameter=physical,
        units_code=units_code,
        direction_code=direction,
        int_header=ihdr,
        real_header=rhdr,
        comments=tuple(comments),
        null_int=null_int,
        null_real=null_real,
    )
    return block, cur.pos


def parse_cosmos(text: str) -> tuple[CosmosBlock, ...]:
    """Parse one or more concatenated complete COSMOS v1.20 files.

    Parameters
    ----------
    text : str
        File text. Blank lines between files are ignored.

    Returns
    -------
    tuple of CosmosBlock
        One block per file, in order, with values exactly as written in the file.

    Raises
    ------
    ValueError
        With the block number and line number, for any structural error: a header count that disagrees with the
        lines present, a wrong number of data lines, a missing end-of-data flag, an unknown units code, a physical
        parameter that disagrees with the data header, a missing Rhdr(62), or text that is not a COSMOS file.
    """
    lines = text.splitlines()
    blocks: list[CosmosBlock] = []
    pos = 0
    while True:
        while pos < len(lines) and not lines[pos].strip():
            pos += 1
        if pos >= len(lines):
            break
        block, pos = _parse_block(lines, pos, len(blocks) + 1)
        blocks.append(block)
    if not blocks:
        raise ValueError("cosmos: no COSMOS block found in the text")
    return tuple(blocks)


def read_cosmos(
    path: str | os.PathLike[str],
    *,
    provenance: Provenance,
    channels: Sequence[int] | None = None,
    capacity: int | None = None,
) -> Motion:
    """Read the acceleration blocks of a COSMOS file into one Motion in m/s^2.

    Parameters
    ----------
    path : str or path-like
        COSMOS text file (possibly several concatenated components).
    provenance : Provenance
        Tag attached unchanged to the result; there is no default and it is never inferred.
    channels : sequence of int, optional
        Zero-based indices into the acceleration blocks of the file, in file order, selecting and ordering the
        components. Default: all acceleration blocks. Duplicates, negative or out-of-range indices and an empty
        sequence raise.
    capacity : int, optional
        Time-axis length; default is ``npts``. Samples beyond ``npts`` are exact zeros.

    Returns
    -------
    Motion
        ``acc`` of shape ``(component, capacity)`` in m/s^2, ``dt`` [s], ``n_valid = npts``, component names from
        Ihdr(54) (``"360"``, ``"Up"``, ...), ``source = "file:cosmos:<basename>"``.

    Raises
    ------
    ValueError
        For a malformed file, no acceleration block, a bad ``channels`` selection, blocks with different ``dt`` or
        ``npts``, ``capacity < npts``, or synthetic-looking text under a tag ranked below ``SYNTHETIC_PHYSICS``.
    """
    p = pathlib.Path(path)
    source = f"file:cosmos:{p.name}"
    blocks = parse_cosmos(p.read_bytes().decode("latin-1"))  # latin-1 keeps byte columns equal to character columns
    texts: list[str] = []
    for b in blocks:
        texts += [*b.data.header, *b.comments, b.data.event, b.data.station]
    reject_synthetic_looking(texts, provenance, source=source)
    acc = [b for b in blocks if b.physical_parameter == _PHYS_ACCELERATION]
    if not acc:
        raise ValueError(f"{source}: no acceleration block (Ihdr(2) = 1) in {len(blocks)} COSMOS block(s)")
    if channels is not None:
        idx = list(channels)
        if not idx or len(set(idx)) != len(idx) or any(i < 0 or i >= len(acc) for i in idx):
            raise ValueError(f"{source}: channels {idx} must be distinct indices in [0, {len(acc)}) and not empty")
        acc = [acc[i] for i in idx]
    return raw_to_motion([b.data for b in acc], provenance=provenance, source=source, capacity=capacity)
