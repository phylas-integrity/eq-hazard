"""Two-column text reader: ``time acceleration`` per line (Phase 01, contract 3.3, P01-C03, R16).

Governing equations
    Parse layer: none (identity on the written numbers). Read layer: ``a[m/s^2] = a[unit] f`` through
    ``eqhazard.core.units`` (contract E17).
Design accuracy
    ``parse_two_column`` is exact: values equal ``float(token)`` bitwise; ``dt`` is ``float`` of the exact decimal
    difference of the first two times; uniform spacing is decided exactly (no tolerance).
AD modes and non-smooth points
    Not differentiable (I/O); not a registry model.
Invariants
    The tag of the result is the ``provenance`` argument, unchanged. Padding beyond ``n_valid`` is exactly 0.
Provenance behaviour
    ``provenance`` is a required keyword-only argument with no default; the reader never infers a tag.
    ``reject_synthetic_looking`` runs on the ``#`` header comments, event, station and file name.
Validity range
    Lines starting with ``#`` are header comments, blank lines are skipped; every other line has exactly two
    whitespace-separated numbers (time, value), finite. At least two samples; successive time differences must be
    exactly equal (``decimal.Decimal``, evaluated without rounding) and positive. ``units`` must be a member of
    ``eqhazard.core.units.ACCELERATION_UNITS``; the time column is in seconds.
Known limitations
    One component per file; no delimiter other than whitespace.
"""

import decimal
import os
import pathlib

import numpy as np

from eqhazard.core.interfaces import Motion
from eqhazard.core.units import ACCELERATION_UNITS
from eqhazard.io._common import RawRecord, raw_to_motion, reject_synthetic_looking
from eqhazard.motion.provenance import Provenance

__all__ = ["parse_two_column", "read_two_column"]

# Exact subtraction of any two decimals read from a file: Inexact is trapped so a rounded difference can never pass.
_EXACT = decimal.Context(prec=400, traps=[decimal.Inexact, decimal.InvalidOperation])


def parse_two_column(text: str, *, units: str, component: str = "C0") -> RawRecord:
    """Parse two-column ``time value`` text into a ``RawRecord`` in file units, exactly.

    Parameters
    ----------
    text : str
        File text.
    units : str
        Acceleration unit of the value column, a member of ``ACCELERATION_UNITS``.
    component : str
        Component name stored in the record.

    Returns
    -------
    RawRecord
        ``values`` float64 as written, ``dt`` [s], ``header`` the ``#`` comment lines, empty ``event`` and ``station``.

    Raises
    ------
    ValueError
        For an unknown unit, fewer than two samples, a line that is not two finite numbers, or times that are not
        strictly increasing with exactly equal differences.
    """
    if units not in ACCELERATION_UNITS:
        raise ValueError(f"unknown acceleration unit {units!r}; expected one of {ACCELERATION_UNITS}")
    header: list[str] = []
    times: list[decimal.Decimal] = []
    values: list[float] = []
    for n, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            header.append(s)
            continue
        cols = s.split()
        if len(cols) != 2:
            raise ValueError(f"line {n}: expected 'time value', got {len(cols)} columns: {line!r}")
        try:
            t = decimal.Decimal(cols[0])
            v = float(cols[1])
        except (decimal.InvalidOperation, ValueError) as err:
            raise ValueError(f"line {n}: not a number in {line!r}") from err
        if not t.is_finite() or not np.isfinite(v):
            raise ValueError(f"line {n}: non-finite time or value in {line!r}")
        times.append(t)
        values.append(v)
    if len(times) < 2:
        raise ValueError(f"need at least two samples to define dt, found {len(times)}")
    step = _EXACT.subtract(times[1], times[0])
    if step <= 0:
        raise ValueError(f"time must increase strictly; first step is {step}")
    for k in range(1, len(times) - 1):
        if _EXACT.subtract(times[k + 1], times[k]) != step:
            raise ValueError(f"time spacing is not uniform between samples {k} and {k + 1}")
    return RawRecord(
        values=np.asarray(values, dtype=np.float64),
        dt=float(step),
        units=units,
        npts=len(values),
        component=component,
        event="",
        station="",
        header=tuple(header),
        metadata=(),
    )


def read_two_column(
    path: str | os.PathLike[str],
    *,
    provenance: Provenance,
    units: str,
    component: str = "C0",
    capacity: int | None = None,
    event: str = "",
    station: str = "",
) -> Motion:
    """Read a two-column text file as a one-component ``Motion`` in m/s^2.

    Parameters
    ----------
    path : path-like
        File to read.
    provenance : Provenance
        Required keyword. Attached unchanged; never defaulted.
    units : str
        Acceleration unit of the value column.
    component, event, station : str
        Metadata stored in the Motion.
    capacity : int or None
        Time-axis length; ``None`` means ``npts``.

    Returns
    -------
    Motion
        ``acc`` of shape ``(1, capacity)`` in m/s^2, ``source == "file:text:<basename>"``.

    Raises
    ------
    ValueError
        On any ``parse_two_column`` failure, ``capacity < npts``, or a tag ranked below SYNTHETIC_PHYSICS for text
        that looks synthetic.
    """
    p = pathlib.Path(path)
    raw = parse_two_column(p.read_text(encoding="utf-8"), units=units, component=component)
    reject_synthetic_looking([*raw.header, event, station, p.name], provenance, source=str(p))
    raw = RawRecord(
        values=raw.values,
        dt=raw.dt,
        units=raw.units,
        npts=raw.npts,
        component=raw.component,
        event=event,
        station=station,
        header=raw.header,
        metadata=raw.metadata,
    )
    return raw_to_motion([raw], provenance=provenance, source=f"file:text:{p.name}", capacity=capacity)
