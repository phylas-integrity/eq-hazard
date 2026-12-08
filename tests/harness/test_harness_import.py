"""Every file imported from cfdlab is recorded with its source SHA and sha256 (criterion P00-C10).

docs/decisions/harness.md holds a markdown table with columns
``destination | cfdlab source | source SHA | sha256``. The real-file test fails until the conductor
has written that file; the parser is tested separately on a synthetic table.
"""

import hashlib
import pathlib
import re

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
HARNESS_MD = ROOT / "docs" / "decisions" / "harness.md"
COLUMNS = ("destination", "cfdlab source", "source sha", "sha256")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _cell(text: str) -> str:
    return text.strip().strip("`").strip()


def parse_table(text: str) -> list[dict[str, str]]:
    """Return one dict per data row of the harness table; tolerant of outer pipes, backticks and padding."""
    rows: list[dict[str, str]] = []
    header: list[str] | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if "|" not in stripped:
            header = None  # a non-table line ends the table
            continue
        cells = [_cell(c) for c in stripped.strip("|").split("|")]
        lowered = [c.lower() for c in cells]
        if header is None:
            if tuple(lowered[: len(COLUMNS)]) == COLUMNS:
                header = lowered
            continue
        if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c) and cells:
            continue  # the |---|---| separator
        if len(cells) < len(header):
            continue
        rows.append(dict(zip(header, cells, strict=False)))
    return rows


def sha256_of(path: pathlib.Path) -> str:
    """sha256 of the working-tree file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_rows(rows: list[dict[str, str]], root: pathlib.Path) -> list[str]:
    """Return the problems found when comparing recorded sha256 values with the files under ``root``."""
    problems: list[str] = []
    for row in rows:
        dest = row["destination"]
        recorded = row["sha256"].lower()
        path = root / dest
        if not SHA256.match(recorded):
            problems.append(f"{dest}: recorded sha256 {recorded!r} is not 64 hex digits")
        elif not path.is_file():
            problems.append(f"{dest}: file not found in the working tree")
        elif sha256_of(path) != recorded:
            problems.append(f"{dest}: sha256 mismatch (recorded {recorded}, actual {sha256_of(path)})")
        if not row["source sha"]:
            problems.append(f"{dest}: no cfdlab source SHA recorded")
        if not row["cfdlab source"]:
            problems.append(f"{dest}: no cfdlab source path recorded")
    return problems


@pytest.mark.private_harness
def test_real_harness_record_matches_working_tree():
    """Fails with a clear message until docs/decisions/harness.md exists, then checks every row."""
    assert HARNESS_MD.is_file(), (
        "docs/decisions/harness.md does not exist yet; the conductor writes it with one row per imported file "
        "(destination | cfdlab source | source SHA | sha256)"
    )
    rows = parse_table(HARNESS_MD.read_text(encoding="utf-8"))
    assert rows, (
        "docs/decisions/harness.md has no table with columns: destination | cfdlab source | source SHA | sha256"
    )
    assert check_rows(rows, ROOT) == []


SYNTHETIC = """# Harness import

Some prose with a | pipe in it.

| destination | cfdlab source | source SHA | sha256 |
| --- | --- | --- | --- |
| `{a}` | `scripts/a.py` | `0284b8e` | `{sha_a}` |
|  {b}  |  src/b.py  |  0284b8e  |  {sha_b}  |
{c} | src/c.py | 0284b8e | {sha_c}

Later text.
"""


@pytest.fixture
def synthetic(tmp_path):
    """Build three files and a harness.md table that records them in three table styles."""
    files = {"scripts/a.py": b"print(1)\n", "src/b.py": b"x = 2\n", "c.txt": b"c\n"}
    shas = {}
    for rel, data in files.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        shas[rel] = hashlib.sha256(data).hexdigest()
    text = SYNTHETIC.format(
        a="scripts/a.py",
        b="src/b.py",
        c="c.txt",
        sha_a=shas["scripts/a.py"],
        sha_b=shas["src/b.py"],
        sha_c=shas["c.txt"],
    )
    return tmp_path, text, shas


def test_parser_tolerates_pipes_backticks_padding_and_no_outer_pipes(synthetic):
    """Leading and trailing pipes, backticks and padding do not change the parsed rows."""
    _, text, shas = synthetic
    rows = parse_table(text)
    assert [r["destination"] for r in rows] == ["scripts/a.py", "src/b.py", "c.txt"]
    assert [r["sha256"] for r in rows] == [shas["scripts/a.py"], shas["src/b.py"], shas["c.txt"]]
    assert {r["source sha"] for r in rows} == {"0284b8e"}


def test_checker_accepts_matching_files(synthetic):
    """A table that records the true hashes yields no problems."""
    root, text, _ = synthetic
    assert check_rows(parse_table(text), root) == []


def test_checker_reports_modified_missing_and_malformed_rows(synthetic):
    """A modified file, a deleted file and a malformed hash are each reported by destination."""
    root, text, _ = synthetic
    (root / "scripts" / "a.py").write_bytes(b"print(2)\n")
    (root / "src" / "b.py").unlink()
    broken = text.replace("c.txt | src/c.py | 0284b8e | ", "c.txt | src/c.py | 0284b8e | zz")
    problems = check_rows(parse_table(broken), root)
    assert any("scripts/a.py: sha256 mismatch" in p for p in problems)
    assert any("src/b.py: file not found" in p for p in problems)
    assert any("c.txt: recorded sha256" in p for p in problems)
    assert len(problems) == 3


def test_parser_ignores_files_without_the_table(tmp_path):
    """Prose or an unrelated table yields no rows rather than a crash."""
    assert parse_table("no table here\n| a | b |\n| - | - |\n| 1 | 2 |\n") == []
