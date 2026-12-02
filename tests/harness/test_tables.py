"""Coefficient tables have one write path (criterion P00-C15; KICKOFF C10 and gate rule 6).

scripts/write_table.py compares two transcriptions cell by cell and is the only writer of
references/data/. This file tests the script on temporary repository roots and checks, for the real
tree, that every table file has a registry sha256 and a matching last line in write_table.log.
"""

import hashlib
import pathlib
import subprocess
import sys
import tomllib

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "write_table.py"
REF = pathlib.Path("src") / "eqhazard" / "references"
LOG = pathlib.Path("docs") / "decisions" / "write_table.log"

REGISTRY = """# registry
[alpha]
value = nan
units = ""
source = "S"
locator = "Table 1"
quote = ""
status = "UNVERIFIED"

[beta.sub]
value = nan
status = "UNVERIFIED"
"""


def _csv(call_id: str, rows: str, source: str = "Doe 2020, Table 1", date: str = "2026-12-01") -> str:
    return (
        f"# source: {source}\n# locator: Table 1, p. 5\n# date_read: {date}\n"
        f"# transcriber_call_id: {call_id}\n# columns: T,c1,c2\n{rows}"
    )


ROWS = "0.01,1.5,-0.25\n0.10,2.5,-0.30\n1.00,3.5,-0.35\n"


def _run(*args: str | pathlib.Path):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, check=False)


@pytest.fixture
def repo(tmp_path):
    """Build a temporary root with a registry, an empty data directory and two good transcriptions."""
    (tmp_path / REF / "data").mkdir(parents=True)
    (tmp_path / REF / "registry.toml").write_text(REGISTRY, encoding="utf-8")
    (tmp_path / "docs" / "decisions").mkdir(parents=True)
    (tmp_path / "a.csv").write_text(_csv("call-A", ROWS), encoding="utf-8")
    (tmp_path / "b.csv").write_text(_csv("call-B", ROWS), encoding="utf-8")
    return tmp_path


def _write(repo, key="alpha", *extra):
    return _run(key, repo / "a.csv", repo / "b.csv", "--root", repo, *extra)


def sha(path: pathlib.Path) -> str:
    """sha256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _registry_entries(node, prefix=""):
    for k, v in node.items():
        if isinstance(v, dict):
            if "data" in v:
                yield prefix + k, v
            yield from _registry_entries(v, prefix + k + ".")


def check_tables(root: pathlib.Path) -> list[str]:
    """Return a list of problems with the tables under ``root``; empty means consistent."""
    problems: list[str] = []
    data = root / REF / "data"
    reg = tomllib.loads((root / REF / "registry.toml").read_text(encoding="utf-8"))
    by_data = {e["data"]: (k, e) for k, e in _registry_entries(reg)}
    log = root / LOG
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    for f in sorted(p for p in data.iterdir() if p.is_file() and not p.name.startswith(".")):
        rel = f"data/{f.name}"
        digest = sha(f)
        if rel not in by_data:
            problems.append(f"{f.name}: no registry entry with data = {rel!r}")
            continue
        key, entry = by_data[rel]
        if entry.get("sha256") != digest:
            problems.append(f"{f.name}: registry sha256 {entry.get('sha256')} != file {digest}")
        mine = [ln.split() for ln in lines if ln.split()[:1] == [key]]
        if not mine:
            problems.append(f"{f.name}: no line for {key} in write_table.log")
        elif len(mine[-1]) < 3 or mine[-1][2] != digest:
            problems.append(f"{f.name}: last write_table.log line for {key} does not carry sha256 {digest}")
    return problems


def test_real_tree_tables_are_consistent():
    """Every file in references/data/ has a registry sha256 and a matching last log line (vacuous while empty)."""
    assert check_tables(ROOT) == []


def test_checker_passes_after_legitimate_write_and_flags_every_other_route(repo):
    """The consistency check accepts write_table.py output and fails on edits, extra files and log damage."""
    r = _write(repo)
    assert r.returncode == 0, r.stderr
    assert check_tables(repo) == []
    table = repo / REF / "data" / "alpha.csv"
    original = table.read_bytes()

    table.write_bytes(original.replace(b"2.5", b"2.6"))  # edited in an editor
    assert any("registry sha256" in p for p in check_tables(repo))
    table.write_bytes(original)
    assert check_tables(repo) == []

    (repo / REF / "data" / "gamma.csv").write_text("1,2\n", encoding="utf-8")  # cat > route
    assert any("gamma.csv: no registry entry" in p for p in check_tables(repo))
    (repo / REF / "data" / "gamma.csv").unlink()

    log = repo / LOG
    saved = log.read_text(encoding="utf-8")
    log.write_text(saved.replace(sha(table), "0" * 64), encoding="utf-8")
    assert any("last write_table.log line" in p for p in check_tables(repo))
    log.write_text("", encoding="utf-8")
    assert any("no line for alpha" in p for p in check_tables(repo))


def test_write_records_sha_data_log_and_keeps_status(repo):
    """A write puts A's content in data/KEY.csv, sets data and sha256 and leaves status untouched."""
    assert _write(repo).returncode == 0
    table = repo / REF / "data" / "alpha.csv"
    assert table.read_text(encoding="utf-8") == (repo / "a.csv").read_text(encoding="utf-8")
    reg = tomllib.loads((repo / REF / "registry.toml").read_text(encoding="utf-8"))
    assert reg["alpha"]["data"] == "data/alpha.csv"
    assert reg["alpha"]["sha256"] == sha(table)
    assert reg["alpha"]["status"] == "UNVERIFIED"
    assert reg["beta"]["sub"]["status"] == "UNVERIFIED"
    key, old, new, _date, *reason = (repo / LOG).read_text(encoding="utf-8").split()
    assert (key, old, new) == ("alpha", "-", sha(table))
    assert reason


def test_written_table_loads_like_the_registry_loader(repo):
    """The file loads with np.loadtxt(comments='#') exactly as provenance.reference() does."""
    import numpy as np

    _write(repo)
    arr = np.loadtxt(repo / REF / "data" / "alpha.csv", delimiter=",", comments="#")
    assert arr.shape == (3, 3)


def test_dotted_key_updates_nested_section(repo):
    """A dotted key targets the matching [a.b] section."""
    assert _write(repo, "beta.sub").returncode == 0
    reg = tomllib.loads((repo / REF / "registry.toml").read_text(encoding="utf-8"))
    assert reg["beta"]["sub"]["data"] == "data/beta.sub.csv"
    assert "data" not in reg["alpha"]


def test_overwrite_needs_reason_and_logs_old_and_new_sha(repo):
    """A second write is refused without --reason; with it, the log gets old and new sha256."""
    _write(repo)
    first = sha(repo / REF / "data" / "alpha.csv")
    changed = ROWS.replace("2.5", "2.75")
    (repo / "a.csv").write_text(_csv("call-A2", changed), encoding="utf-8")
    (repo / "b.csv").write_text(_csv("call-B2", changed), encoding="utf-8")
    refused = _write(repo)
    assert refused.returncode == 1
    assert "--reason" in refused.stderr
    assert sha(repo / REF / "data" / "alpha.csv") == first
    ok = _write(repo, "alpha", "--reason", "third call re-read row 2")
    assert ok.returncode == 0, ok.stderr
    last = (repo / LOG).read_text(encoding="utf-8").splitlines()[-1].split()
    assert last[0] == "alpha"
    assert last[1] == first
    assert last[2] == sha(repo / REF / "data" / "alpha.csv")
    assert last[2] != first
    assert " ".join(last[4:]) == "third call re-read row 2"
    assert check_tables(repo) == []


def test_any_differing_cell_refuses_and_names_every_difference(repo):
    """Differing cells are all printed with row, column and both values; nothing is written."""
    (repo / "b.csv").write_text(_csv("call-B", "0.01,1.5,-0.25\n0.10,2.6,-0.30\n1.00,3.5,-0.53\n"), encoding="utf-8")
    r = _write(repo)
    assert r.returncode == 1
    assert "row 2 column 2 (c1)" in r.stdout
    assert "row 3 column 3 (c2)" in r.stdout
    assert "2 differing" in r.stderr
    assert not (repo / REF / "data" / "alpha.csv").exists()
    assert (repo / LOG).exists() is False


def test_compare_form_prints_cells_and_exit_codes(repo):
    """--compare exits 0 on agreement, 1 on any difference, and treats 0.50 as 0.5."""
    assert _run("--compare", repo / "a.csv", repo / "b.csv").returncode == 0
    (repo / "b.csv").write_text(_csv("call-B", "0.01,1.50,-0.25\n0.10,2.5,-0.30\n1.00,9,-0.35\n"), encoding="utf-8")
    r = _run("--compare", repo / "a.csv", repo / "b.csv")
    assert r.returncode == 1
    assert "row 3 column 2" in r.stdout
    assert "row 1" not in r.stdout


def test_shape_differences_are_differences(repo):
    """A missing row or column is a difference."""
    (repo / "b.csv").write_text(_csv("call-B", "0.01,1.5,-0.25\n0.10,2.5,-0.30\n"), encoding="utf-8")
    r = _run("--compare", repo / "a.csv", repo / "b.csv")
    assert r.returncode == 1
    assert "row count differs" in r.stdout
    (repo / "b.csv").write_text(_csv("call-B", "0.01,1.5\n0.10,2.5\n1.00,3.5\n"), encoding="utf-8")
    assert "column count differs" in _run("--compare", repo / "a.csv", repo / "b.csv").stdout


def test_single_csv_call_is_refused(repo):
    """KEY A.csv alone, or A.csv twice with one call id, never writes."""
    r = _run("alpha", repo / "a.csv", "--root", repo)
    assert r.returncode == 1
    assert "single" in r.stderr
    twice = _run("alpha", repo / "a.csv", repo / "a.csv", "--root", repo)
    assert twice.returncode == 1
    assert "same transcriber_call_id" in twice.stderr
    assert not (repo / REF / "data" / "alpha.csv").exists()


@pytest.mark.parametrize("missing", ["source", "locator", "date_read", "transcriber_call_id"])
def test_header_must_carry_every_provenance_field(repo, missing):
    """A header lacking source, locator, date read or call id is refused."""
    text = "\n".join(
        ln for ln in (repo / "a.csv").read_text(encoding="utf-8").splitlines() if not ln.startswith(f"# {missing}:")
    )
    (repo / "a.csv").write_text(text + "\n", encoding="utf-8")
    r = _write(repo)
    assert r.returncode == 1
    assert missing in r.stderr


def test_different_sources_and_bad_dates_are_refused(repo):
    """The two transcriptions must read the same source; date_read is ISO."""
    (repo / "b.csv").write_text(_csv("call-B", ROWS, source="Other 2019"), encoding="utf-8")
    assert "different sources" in _write(repo).stderr
    (repo / "b.csv").write_text(_csv("call-B", ROWS, date="1 Dec"), encoding="utf-8")
    assert "YYYY-MM-DD" in _write(repo).stderr


def test_non_numeric_cell_is_refused(repo):
    """The registry loader uses np.loadtxt, so every body cell must be numeric."""
    (repo / "a.csv").write_text(_csv("call-A", "0.01,abc,1\n"), encoding="utf-8")
    r = _write(repo)
    assert r.returncode == 1
    assert "non-numeric" in r.stderr


def test_unknown_registry_key_is_refused_before_writing(repo):
    """The registry entry must exist; no stray table is left behind."""
    r = _write(repo, "nokey")
    assert r.returncode == 1
    assert "no [nokey] section" in r.stderr
    assert list((repo / REF / "data").iterdir()) == []
