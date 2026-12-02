#!/usr/bin/env python3
"""The single write path for coefficient tables (KICKOFF C10, gate rule 6).

Write form::

    write_table.py KEY A.csv B.csv [--reason R]

Two independent transcriptions of the same table are compared cell by cell. The write is refused on
any differing cell, on a header that does not name two distinct transcriber call ids, on a missing
provenance field, and when ``references/data/KEY.csv`` already exists and no ``--reason`` is given. On
success the content of A.csv is written to ``src/eqhazard/references/data/KEY.csv`` (LF line endings), its
sha256 is recorded in the registry entry (``data = "data/KEY.csv"`` and ``sha256 = ...``; the status is
never touched) and ``KEY old_sha new_sha date reason`` is appended to ``docs/decisions/write_table.log``.
A single-CSV call is refused.

Compare form::

    write_table.py --compare A.csv B.csv

Prints every differing cell (row, column, both values) and exits 1 if any differ.

CSV format: lines starting with ``#`` are the header (the loader uses ``np.loadtxt(comments="#")``);
every other line is a row of numeric cells. Required header fields, one per line as ``# name: value``:
``source``, ``locator``, ``date_read`` (YYYY-MM-DD) and ``transcriber_call_id``. The two files must carry
distinct call ids and the same ``source``. An optional ``# columns: a,b,c`` line names columns in reports.
Cells are equal when their numeric values are equal (``0.50`` equals ``0.5``; NaN equals NaN).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import math
import pathlib
import re
import sys
import tomllib
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parents[1]
REQUIRED = ("source", "locator", "date_read", "transcriber_call_id")
KEY_RE = re.compile(r"^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$")


class TableError(Exception):
    """A refusal; the message is printed and the exit status is 1."""


@dataclass
class Table:
    """A parsed transcription: header fields, optional column names, numeric rows."""

    path: pathlib.Path
    header: dict[str, str] = field(default_factory=dict)
    columns: list[str] = field(default_factory=list)
    rows: list[list[float]] = field(default_factory=list)
    text: str = ""


def parse(path: pathlib.Path) -> Table:
    """Parse one transcription CSV; raise TableError on non-numeric cells or ragged rows."""
    text = path.read_bytes().decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    tab = Table(path=path, text=text)
    body: list[str] = []
    for line in text.split("\n"):
        if line.startswith("#"):
            m = re.match(r"#\s*([A-Za-z_]+)\s*:\s*(.*?)\s*$", line)
            if m:
                tab.header[m.group(1).lower()] = m.group(2)
        elif line.strip():
            body.append(line)
    if "columns" in tab.header:
        tab.columns = [c.strip() for c in tab.header["columns"].split(",")]
    for i, rec in enumerate(csv.reader(io.StringIO("\n".join(body))), start=1):
        try:
            tab.rows.append([float(c) for c in rec])
        except ValueError as exc:
            raise TableError(
                f"{path.name}: row {i} has a non-numeric cell ({exc}); tables must load with np.loadtxt"
            ) from exc
    if not tab.rows:
        raise TableError(f"{path.name}: no data rows")
    widths = {len(r) for r in tab.rows}
    if len(widths) > 1:
        raise TableError(f"{path.name}: ragged rows (cell counts {sorted(widths)})")
    return tab


def _same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def compare(a: Table, b: Table) -> list[str]:
    """Return one message per differing cell (row and column 1-based) or shape difference."""
    diffs: list[str] = []
    if len(a.rows) != len(b.rows):
        diffs.append(f"row count differs: {a.path.name} has {len(a.rows)}, {b.path.name} has {len(b.rows)}")
    if len(a.rows[0]) != len(b.rows[0]):
        diffs.append(f"column count differs: {a.path.name} has {len(a.rows[0])}, {b.path.name} has {len(b.rows[0])}")
        return diffs
    for i, (ra, rb) in enumerate(zip(a.rows, b.rows, strict=False), start=1):
        for j, (x, y) in enumerate(zip(ra, rb, strict=True), start=1):
            if not _same(x, y):
                name = a.columns[j - 1] if j <= len(a.columns) else ""
                label = f" ({name})" if name else ""
                diffs.append(f"row {i} column {j}{label}: {a.path.name}={x!r} {b.path.name}={y!r}")
    return diffs


def cmd_compare(a_path: pathlib.Path, b_path: pathlib.Path) -> int:
    """Print every differing cell; return 1 if any."""
    diffs = compare(parse(a_path), parse(b_path))
    for d in diffs:
        print(d)
    print(f"{len(diffs)} differing cell(s)" if diffs else "tables agree cell by cell")
    return 1 if diffs else 0


def validate_headers(a: Table, b: Table) -> None:
    """Both headers carry every required field; distinct call ids; same source; ISO dates."""
    for t in (a, b):
        missing = [k for k in REQUIRED if not t.header.get(k)]
        if missing:
            raise TableError(f"{t.path.name}: provenance header lacks {', '.join(missing)}")
        try:
            dt.date.fromisoformat(t.header["date_read"])
        except ValueError as exc:
            raise TableError(f"{t.path.name}: date_read must be YYYY-MM-DD") from exc
    if a.header["transcriber_call_id"] == b.header["transcriber_call_id"]:
        raise TableError("the two headers name the same transcriber_call_id; double entry needs two distinct calls")
    if a.header["source"] != b.header["source"]:
        raise TableError("the two headers name different sources; both transcriptions must read the same source")


def _section_bounds(lines: list[str], key: str) -> tuple[int, int]:
    """Return (start, end) line indexes of the ``[key]`` table in registry text; end is exclusive."""
    header = re.compile(rf"^\s*\[\s*{re.escape(key)}\s*\]\s*(#.*)?$")
    start = next((i for i, ln in enumerate(lines) if header.match(ln)), None)
    if start is None:
        raise TableError(f"registry has no [{key}] section; add the entry (UNVERIFIED) before writing its table")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    return start, end


def update_registry(registry: pathlib.Path, key: str, rel_data: str, sha: str) -> None:
    """Set ``data`` and ``sha256`` in the ``[key]`` section; every other line, including status, is untouched."""
    raw = registry.read_text(encoding="utf-8")
    tomllib.loads(raw)
    lines = raw.split("\n")
    start, end = _section_bounds(lines, key)
    wanted = {"data": f'data = "{rel_data}"', "sha256": f'sha256 = "{sha}"'}
    for name, new in wanted.items():
        pat = re.compile(rf"^\s*{name}\s*=")
        idx = next((i for i in range(start + 1, end) if pat.match(lines[i])), None)
        if idx is not None:
            lines[idx] = new
        else:
            last = end
            while last - 1 > start and not lines[last - 1].strip():
                last -= 1
            lines.insert(last, new)
            end += 1
    out = "\n".join(lines)
    tomllib.loads(out)
    registry.write_text(out, encoding="utf-8", newline="\n")


def cmd_write(key: str, a_path: pathlib.Path, b_path: pathlib.Path, reason: str, root: pathlib.Path) -> int:
    """Run the compare, validate headers, write the table, update the registry and the log."""
    if not KEY_RE.match(key):
        raise TableError(f"invalid key {key!r}")
    a, b = parse(a_path), parse(b_path)
    diffs = compare(a, b)
    if diffs:
        for d in diffs:
            print(d)
        raise TableError(f"refusing to write {key}: {len(diffs)} differing cell(s); re-read them from the source")
    validate_headers(a, b)
    ref_dir = root / "src" / "eqhazard" / "references"
    target = ref_dir / "data" / f"{key}.csv"
    registry = ref_dir / "registry.toml"
    log = root / "docs" / "decisions" / "write_table.log"
    _section_bounds(registry.read_text(encoding="utf-8").split("\n"), key)  # entry must exist before any write
    old = hashlib.sha256(target.read_bytes()).hexdigest() if target.exists() else "-"
    if target.exists() and not reason:
        raise TableError(f"{target.name} exists; overwriting needs --reason")
    payload = a.text.encode("utf-8")
    new = hashlib.sha256(payload).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    update_registry(registry, key, f"data/{key}.csv", new)
    log.parent.mkdir(parents=True, exist_ok=True)
    clean_reason = " ".join((reason or "initial transcription").split())
    with log.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{key} {old} {new} {dt.date.today().isoformat()} {clean_reason}\n")
    print(f"wrote {target.relative_to(root).as_posix()} sha256={new}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--compare", nargs=2, metavar=("A", "B"), type=pathlib.Path)
    p.add_argument("--reason", default="")
    p.add_argument("--root", type=pathlib.Path, default=ROOT, help="repository root (tests use a temporary copy)")
    p.add_argument("args", nargs="*", help="KEY A.csv B.csv")
    a = p.parse_args(argv)
    try:
        if a.compare:
            if a.args:
                raise TableError("--compare takes exactly two CSV files")
            return cmd_compare(*a.compare)
        if len(a.args) == 2:
            raise TableError("a single transcription cannot be written: double entry needs KEY A.csv B.csv")
        if len(a.args) != 3:
            raise TableError("usage: write_table.py KEY A.csv B.csv [--reason R] | --compare A.csv B.csv")
        return cmd_write(a.args[0], pathlib.Path(a.args[1]), pathlib.Path(a.args[2]), a.reason, a.root)
    except TableError as exc:
        print(f"write_table: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
