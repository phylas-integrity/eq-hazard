"""PEER NGA-West2 AT2 acceleration reader (Phase 01, contract 3.1, P01-C03).

Primary source relied on (format read before any code was written)
    PEER Report No. 2017/09, P. Wang, J. P. Stewart, Y. Bozorgnia, D. M. Boore and T. Kishida, '"R" Package for
    Computation of Earthquake Ground Motion Response Spectra', Pacific Earthquake Engineering Research Center,
    December 2017, https://peer.berkeley.edu/sites/default/files/2017_09_stewart_9.10.18.pdf.
    Section 3.1 (printed p. 13): "The default is the PEER-formatted paired horizontal-component acceleration time
    series data downloaded from the NGA-West2 database, each component of which has an ".AT2" extension."
    Appendix A, Figure A.1 (printed p. 29), "Screen shot of acceleration time series in PEER format". The figure is
    an image; the lines below are transcribed from it, and a data row is cut to its first row::

        PEER NGA STRONG MOTION DATABASE RECORD
        Hollister-03, 11/28/1974, San Juan Bautista 24 Polk St, 33
        ACCELERATION TIME SERIES IN UNITS OF G
        NPTS=    4151, DT=   .0050 SEC,
          -.1309151E-03  -.1313470E-03  -.1309291E-03  -.1280221E-03  -.1218626E-03

    So: four header lines (title; event, date, station text, component; data type and units; sizes), then values in
    five columns of Fortran E format with a leading-dot mantissa and a sign that may abut the previous field
    in principle. PEER Report 2013/03 (Ancheta et al., Sec. 5.2, printed p. 74) confirms only that acceleration files
    carry the extension AT2 (velocity VT2, displacement DT2); it contains no layout description.
    Not found in any primary PEER document: the legacy fourth line ``npts dt NPTS, DT``. It is taken from the secondary
    sources SCECpedia "PEER Data Format" (https://strike.scec.org/scecpedia/PEER_Data_Format: "The PEER headers for
    acceleration files (*.AT2) are always 4 lines. The 4th line format has changed over the years") and the contract
    fixture; it is parsed because the contract asks for it, and it is the least certain part of this module.
    The PEER NGA-West2 Users Manual (ngawest2.berkeley.edu) was not retrievable (HTTP 404 and 403).
    Disagreement with the contract fixture: Figure A.1 prints a comma after ``SEC`` on the fourth line; the fixture
    omitted it. Both spellings are parsed and both are tested.

Governing equations
    Parse layer: none (identity on the written numbers; a Fortran ``D`` exponent is read as ``E``). Read layer:
    ``a[m/s^2] = a[g] g_n`` (contract E17), done by ``eqhazard.core.units`` through ``raw_to_motion``.
Design accuracy
    ``parse_at2`` is exact: every value equals ``float(token)`` bitwise. ``read_at2`` adds one multiplication
    (round-off only).
AD modes and non-smooth points
    Not differentiable (I/O); not a registry model.
Invariants
    The returned tag is the ``provenance`` argument, unchanged (identity). Padding beyond ``n_valid`` is exactly 0.
Provenance behaviour
    ``provenance`` is a required keyword-only argument with no default: the reader never infers a tag and never
    defaults to MEASURED. ``reject_synthetic_looking`` is run on the header lines, event, station and file name, so
    MEASURED, SCALED_MEASURED and SPECTRALLY_MATCHED raise for synthetic-looking files.
Validity range
    Line 3 must contain ``ACCELERATION`` and ``UNITS OF G``; velocity or displacement files and other units raise.
    The data block must hold exactly NPTS numbers and nothing else; ``DT`` must be positive. Files are read as
    latin-1 so odd bytes in station names cannot abort a read.
Known limitations
    The date is kept as written (month/day/year text). Only the layouts above are recognised.
"""

import os
import pathlib
import re

import numpy as np

from eqhazard.core.interfaces import Motion
from eqhazard.io._common import RawRecord, raw_to_motion, reject_synthetic_looking
from eqhazard.motion.provenance import Provenance

__all__ = ["parse_at2", "read_at2"]

_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"
_TOKEN_RE = re.compile(_FLOAT)
_DATE_RE = re.compile(r",\s*(\d{1,2}/\d{1,2}/\d{4})\s*,")
_UNITS_RE = re.compile(r"UNITS\s+OF\s+G\b")
_NEW_SIZES_RE = re.compile(rf"NPTS\s*=\s*(\d+)\s*,\s*DT\s*=\s*({_FLOAT})")
_OLD_SIZES_RE = re.compile(rf"^\s*(\d+)\s+({_FLOAT})\s+NPTS\s*,\s*DT\b")
_N_HEADER = 4


def _fortran_float(token: str) -> float:
    """Float of a Fortran token: a ``D`` or ``d`` exponent letter is replaced by ``E`` before ``float``."""
    return float(token.replace("D", "E").replace("d", "e"))


def parse_at2(text: str) -> RawRecord:
    """Parse the text of one AT2 file into a ``RawRecord`` in file units (g), exactly.

    Parameters
    ----------
    text : str
        Whole file text: four header lines, then the values.

    Returns
    -------
    RawRecord
        ``values`` float64 as written, ``dt`` in s, ``units == "g"``, ``event``, ``station`` and ``component`` from
        line 2 (the date is found by regex, so commas inside the event name survive), ``header`` the four header
        lines and ``metadata`` containing ``("date", <as written>)``.

    Raises
    ------
    ValueError
        For fewer than four lines, no date on line 2, a line 3 that is not an acceleration file in units of g, an
        unreadable line 4, ``DT <= 0``, text in the data block that is not a number, or a number count other than NPTS.
    """
    lines = text.splitlines()
    if len(lines) < _N_HEADER:
        raise ValueError(f"AT2 text has {len(lines)} lines; the {_N_HEADER}-line header is incomplete")
    header = tuple(lines[:_N_HEADER])
    date_match = _DATE_RE.search(header[1])
    if date_match is None:
        raise ValueError(f"AT2 line 2 has no date (m/d/yyyy between commas): {header[1]!r}")
    event = header[1][: date_match.start()].strip()
    station_text, _, component = header[1][date_match.end() :].rpartition(",")
    station, component = station_text.strip(), component.strip()
    upper = header[2].upper()
    if "ACCELERATION" not in upper or _UNITS_RE.search(upper) is None:
        raise ValueError(f"AT2 line 3 must name ACCELERATION and UNITS OF G, got {header[2]!r}")
    sizes = _NEW_SIZES_RE.search(header[3]) or _OLD_SIZES_RE.search(header[3])
    if sizes is None:
        raise ValueError(f"AT2 line 4 has no NPTS and DT: {header[3]!r}")
    npts = int(sizes.group(1))
    dt = _fortran_float(sizes.group(2))
    if not dt > 0.0:
        raise ValueError(f"AT2 DT must be positive, got {dt!r}")
    body = "\n".join(lines[_N_HEADER:])
    if _TOKEN_RE.sub("", body).strip() != "":
        raise ValueError("AT2 data block contains text that is not a number")
    tokens = _TOKEN_RE.findall(body)
    if len(tokens) != npts:
        raise ValueError(f"AT2 header says NPTS={npts} but the data block holds {len(tokens)} numbers (tokens)")
    values = np.asarray([_fortran_float(t) for t in tokens], dtype=np.float64)
    return RawRecord(
        values=values,
        dt=dt,
        units="g",
        npts=npts,
        component=component,
        event=event,
        station=station,
        header=header,
        metadata=(("date", date_match.group(1)),),
    )


def read_at2(path: str | os.PathLike[str], *, provenance: Provenance, capacity: int | None = None) -> Motion:
    """Read an AT2 file as a one-component ``Motion`` in m/s^2.

    Parameters
    ----------
    path : path-like
        File to read.
    provenance : Provenance
        Required keyword. Attached unchanged; never defaulted.
    capacity : int or None
        Time-axis length; ``None`` means ``npts``.

    Returns
    -------
    Motion
        ``acc`` of shape ``(1, capacity)`` in m/s^2, ``source == "file:at2:<basename>"``.

    Raises
    ------
    ValueError
        On any ``parse_at2`` failure, ``capacity < npts``, or a tag ranked below SYNTHETIC_PHYSICS for a file whose
        header or name looks synthetic.
    """
    p = pathlib.Path(path)
    raw = parse_at2(p.read_text(encoding="latin-1"))
    reject_synthetic_looking([*raw.header, raw.event, raw.station, p.name], provenance, source=str(p))
    return raw_to_motion([raw], provenance=provenance, source=f"file:at2:{p.name}", capacity=capacity)
