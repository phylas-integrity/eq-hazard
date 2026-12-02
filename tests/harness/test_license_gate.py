"""License gate (criterion P00-C12): copyleft and missing licenses are caught; src imports no oracle code."""

import ast
import importlib.util
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "license_gate.py"

_spec = importlib.util.spec_from_file_location("license_gate", SCRIPT)
assert _spec is not None
assert _spec.loader is not None
lg = importlib.util.module_from_spec(_spec)
sys.modules["license_gate"] = lg
_spec.loader.exec_module(lg)

FAKE_LOCK = """version = 1
[[package]]
name = "proj"
version = "0"
source = { editable = "." }
dependencies = [{ name = "a-pkg" }, { name = "win-only", marker = "sys_platform == 'nonexistent'" }]
[package.optional-dependencies]
extra1 = [{ name = "extra-pkg" }]
[package.dev-dependencies]
dev = [{ name = "dev-pkg" }]
[[package]]
name = "a-pkg"
version = "1.0"
source = { registry = "x" }
dependencies = [{ name = "b_pkg" }]
[[package]]
name = "b-pkg"
version = "2.0"
source = { registry = "x" }
[[package]]
name = "win-only"
version = "3.0"
source = { registry = "x" }
[[package]]
name = "extra-pkg"
version = "4.0"
source = { registry = "x" }
[[package]]
name = "dev-pkg"
version = "5.0"
source = { registry = "x" }
"""


def _lock(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "uv.lock"
    path.write_text(FAKE_LOCK, encoding="utf-8")
    return path


def _lookup(table: dict):
    return lambda pkg: table.get(pkg["name"])


def test_self_test_detects_injected_agpl():
    """--self-test injects a fake AGPL package and must detect it."""
    r = subprocess.run([sys.executable, str(SCRIPT), "--self-test"], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    assert "self-test ok" in r.stdout


def test_real_default_closure_has_no_copyleft_or_missing_license():
    """The actual uv.lock default closure; any failure names the package, version and license."""
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, cwd=ROOT, check=False)
    assert r.returncode == 0, f"license findings:\n{r.stderr}"


@pytest.mark.parametrize(
    "text",
    [
        "GNU Affero General Public License v3 (AGPLv3)",
        "GNU Lesser General Public License v2 or later (LGPLv2+)",
        "LGPL-2.1-only",
        "GPL-3.0-or-later",
        "MIT OR GPLv2",
        "License :: OSI Approved :: GNU General Public License (GPL)",
    ],
)
def test_copyleft_strings_fail(tmp_path, text):
    """Any GPL-family string in a default-closure package makes the gate exit 1."""
    table = {"a-pkg": "MIT", "b-pkg": text}
    assert lg.run(_lock(tmp_path), _lookup(table)) == 1


@pytest.mark.parametrize(
    "text", ["MIT", "BSD-3-Clause", "Apache-2.0", "MPL-2.0", "PSF-2.0", "OSI Approved :: BSD License"]
)
def test_permissive_strings_pass(tmp_path, text):
    """Permissive and weak non-GPL licenses pass."""
    assert lg.run(_lock(tmp_path), _lookup({"a-pkg": text, "b-pkg": "MIT"})) == 0


@pytest.mark.parametrize("missing", [None, "", "UNKNOWN", "  "])
def test_missing_license_fails(tmp_path, missing):
    """A missing or placeholder license is a failure, never a pass."""
    assert lg.run(_lock(tmp_path), _lookup({"a-pkg": "MIT", "b-pkg": missing})) == 1


def test_closure_is_transitive_and_excludes_extras_groups_and_false_markers(tmp_path):
    """The default closure follows dependencies only and honours markers."""
    sets = lg.resolve_sets(lg.load_lock(_lock(tmp_path)))
    assert [p["name"] for p in sets["default"]] == ["a-pkg", "b-pkg"]
    assert [p["name"] for p in sets["group:dev"]] == ["dev-pkg"]
    assert [p["name"] for p in sets["extra:extra1"]] == ["extra-pkg"]


def test_copyleft_in_dev_group_or_extra_is_informational_and_all_writes_report(tmp_path, monkeypatch, capsys):
    """--all reports groups and extras without failing and writes the markdown report."""
    out = tmp_path / "THIRD_PARTY_LICENSES.md"
    monkeypatch.setattr(lg, "OUT", out)
    table = {"a-pkg": "MIT", "b-pkg": "MIT", "dev-pkg": "GPL-3.0", "extra-pkg": "LGPL-3.0"}
    assert lg.run(_lock(tmp_path), _lookup(table), all_sets=True) == 0
    text = out.read_text(encoding="utf-8")
    for head in ("## default", "## group:dev", "## extra:extra1"):
        assert head in text
    assert "| dev-pkg | 5.0 | GPL-3.0 | copyleft |" in text
    assert "INFO group:dev: copyleft: dev-pkg" in capsys.readouterr().out


def test_long_bundled_text_does_not_hide_declared_license_but_is_noted(tmp_path):
    """A long License field is a note when a license is declared; a declared GPL still fails."""
    blob = "x" * 300 + " GNU General Public License " + "y" * 50
    res = lg.assess([{"name": "w", "version": "1"}], lambda _p: ("BSD License", blob))
    assert res[0].problem == ""
    assert "bundled" in res[0].note
    res = lg.assess([{"name": "w", "version": "1"}], lambda _p: ("GPL-3.0", ""))
    assert res[0].problem == "copyleft"


def test_installed_metadata_is_read():
    """Pytest itself is installed and has a license; its declared text must be non-empty."""
    found = lg.installed_license("pytest")
    assert found is not None
    assert found[0]
    assert lg.installed_license("definitely-not-installed-pkg-xyz") is None


def _imported_roots(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, (ast.Name, ast.Attribute))
            and getattr(node.func, "attr", getattr(node.func, "id", "")) in {"import_module", "__import__"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            roots.add(node.args[0].value.split(".")[0])
    return roots


def test_src_imports_neither_pygmm_nor_openquake():
    """No module under src/eqhazard imports the oracle packages (non-negotiable 4)."""
    files = sorted((ROOT / "src" / "eqhazard").rglob("*.py"))
    assert files, "no source files found"
    offenders = {str(f.relative_to(ROOT)): sorted(_imported_roots(f) & {"pygmm", "openquake"}) for f in files}
    assert {k: v for k, v in offenders.items() if v} == {}


def test_import_scan_detects_forbidden_imports(tmp_path):
    """The AST scan sees plain, from and importlib imports."""
    bad = tmp_path / "bad.py"
    bad.write_text(
        "import pygmm\nfrom openquake.hazardlib import gsim\nimport importlib\nimportlib.import_module('pygmm.x')\n"
    )
    assert _imported_roots(bad) >= {"pygmm", "openquake"}
