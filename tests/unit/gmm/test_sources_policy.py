"""Source policy of ``src/eqhazard/gmm`` (contract phase-03 section 5.1, lessons 1, 3, 4; KICKOFF non-negotiable 3).

Law: no coefficient, constant or conversion factor is typed in the GMM sources (they come from
``reference(key)`` through the three loaders in ``gmm/base.py``); ``eqhazard.testing`` is never imported at module
level; ``pygmm`` and OpenQuake never enter ``src``. Each scanner takes ``{repo-relative posix path: source}`` and
returns ``path:line: message`` strings, so the self-test can feed planted violations (lesson 1: a scan that cannot
fail proves nothing). Reference key: none.
"""

import ast
import pathlib

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[3]
GMM = ROOT / "src" / "eqhazard" / "gmm"
SRC = ROOT / "src"
ALLOWED_FLOATS = {0.0, 0.5, 1.0, 2.0}
ALLOWED_INTS = {0, 1, 2}
LOADERS = {"load_table", "load_constants", "load_rows", "validity_from_registry"}
LOADER_FILE = "src/eqhazard/gmm/base.py"
ORACLES = ("pygmm", "openquake")
NUMERIC_CALLS = {"float", "int", "Decimal", "float64", "float32", "asarray", "array"}


def _read(root: pathlib.Path) -> dict[str, str]:
    return {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.py"))}


def _ordered(findings: list[str]) -> list[str]:
    """Sort ``path:line: message`` findings by path then line number."""
    return sorted(findings, key=lambda f: (f.split(":")[0], int(f.split(":")[1])))


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}


def _number(node: ast.AST) -> float | int | None:
    """Return the value of a real numeric literal (not a bool), else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return node.value
    return None


def _exempt_int(node: ast.Constant, parents: dict[ast.AST, ast.AST]) -> bool:
    """Return True for an int that is a subscript or slice index, a ``range`` argument or a ``**`` exponent."""
    child: ast.AST = node
    parent = parents.get(child)
    while parent is not None:
        if isinstance(parent, ast.Subscript) and child is parent.slice:
            return True
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and parent.func.id == "range":
            return True
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Pow) and child is parent.right:
            return True
        if isinstance(parent, ast.UnaryOp | ast.Tuple | ast.Slice | ast.BinOp):
            child, parent = parent, parents.get(parent)
            continue
        return False
    return False


def scan_literals(sources: dict[str, str]) -> list[str]:
    """Flag typed numbers: floats outside {0, 0.5, 1, 2}, ints outside {0, 1, 2} unless an index, range or exponent.

    ``float("0.3")``-style calls with a numeric string are flagged too.
    """
    out: list[str] = []
    for path, text in sources.items():
        tree = ast.parse(text)
        parents = _parents(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                value = _number(node)
                if isinstance(value, float) and value not in ALLOWED_FLOATS:
                    out.append(f"{path}:{node.lineno}: float literal {value!r}")
                elif isinstance(value, int) and value not in ALLOWED_INTS and not _exempt_int(node, parents):
                    out.append(f"{path}:{node.lineno}: int literal {value!r}")
            elif isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                if name in NUMERIC_CALLS and node.args:
                    arg = node.args[0]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        try:
                            parsed = float(arg.value)
                        except ValueError:
                            continue
                        if parsed == parsed and abs(parsed) != float("inf") and parsed not in ALLOWED_FLOATS:
                            out.append(f"{path}:{node.lineno}: numeric string {arg.value!r} passed to {name}()")
    return _ordered(out)


def _module_level_imports(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    """Return imports executed at import time: outside functions and outside ``if TYPE_CHECKING`` blocks."""
    found: list[ast.Import | ast.ImportFrom] = []

    def visit(body: list[ast.stmt]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.Import | ast.ImportFrom):
                found.append(stmt)
            elif isinstance(stmt, ast.If):
                if not (isinstance(stmt.test, ast.Name) and stmt.test.id == "TYPE_CHECKING"):
                    visit(stmt.body)
                visit(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                visit(stmt.body)
                for handler in stmt.handlers:
                    visit(handler.body)
                visit(stmt.orelse)
                visit(stmt.finalbody)
            elif isinstance(stmt, ast.ClassDef | ast.With | ast.For | ast.While):
                visit(stmt.body)

    visit(tree.body)
    return found


def scan_testing_imports(sources: dict[str, str]) -> list[str]:
    """Flag a module-level import of ``eqhazard.testing`` (lazy imports inside functions are the rule, lesson 4)."""
    out: list[str] = []
    for path, text in sources.items():
        for node in _module_level_imports(ast.parse(text)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if isinstance(node, ast.ImportFrom) and (node.module or "") == "eqhazard":
                names = [f"eqhazard.{a.name}" for a in node.names]
            if any(n == "eqhazard.testing" or n.startswith("eqhazard.testing.") for n in names):
                out.append(f"{path}:{node.lineno}: module-level import of {', '.join(names)}")
    return _ordered(out)


def scan_oracle_imports(sources: dict[str, str]) -> list[str]:
    """Flag any import of ``pygmm`` or ``openquake`` (also ``import_module("...")`` and ``__import__``)."""
    out: list[str] = []
    for path, text in sources.items():
        for node in ast.walk(ast.parse(text)):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Call):
                fname = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                if fname in {"import_module", "__import__"} and node.args:
                    arg = node.args[0]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        names = [arg.value]
            out.extend(f"{path}:{node.lineno}: import of oracle {n!r}" for n in names if n.split(".")[0] in ORACLES)
    return _ordered(out)


def scan_reference_callers(sources: dict[str, str]) -> list[str]:
    """Flag a call of ``reference`` (bare, aliased or ``<obj>.reference``) outside the three loaders of base.py."""
    out: list[str] = []
    for path, text in sources.items():
        tree = ast.parse(text)
        aliases = {"reference"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                aliases |= {a.asname or a.name for a in node.names if a.name == "reference"}
        stack: list[tuple[ast.AST, str]] = [(tree, "")]
        while stack:
            node, enclosing = stack.pop()
            for child in ast.iter_child_nodes(node):
                scope = child.name if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef) else enclosing
                if isinstance(child, ast.Call):
                    func = child.func
                    hit = (isinstance(func, ast.Name) and func.id in aliases) or (
                        isinstance(func, ast.Attribute) and func.attr == "reference"
                    )
                    if (
                        isinstance(func, ast.Name)
                        and func.id == "getattr"
                        and len(child.args) > 1
                        and isinstance(child.args[1], ast.Constant)
                        and child.args[1].value == "reference"
                    ):
                        hit = True
                    if hit and not (path == LOADER_FILE and enclosing in LOADERS):
                        out.append(f"{path}:{child.lineno}: reference() called in {enclosing or '<module>'}")
                stack.append((child, scope))
    return _ordered(out)


# ---------------------------------------------------------------------------------------------------------
# Self-test: each planted violation is flagged, each clean snippet is not (lesson 1)
# ---------------------------------------------------------------------------------------------------------
def test_scanners_catch_planted_violations():
    """The scanners flag typed coefficients, ``1e-3``, ``float("0.3")``, aliased ``reference`` and oracle imports."""
    planted = {
        "a.py": "a1 = 0.3\n",  # 1: typed coefficient
        "b.py": "k = x * 1e-3\n",  # 1: conversion factor
        "c.py": "k = x / 1000\nm = x * 0.001\nn = 1e3\n",  # 3 findings
        "d.py": "v = float('0.3')\nw = np.float64('2.5')\n",  # 2 findings
        "e.py": "s = 3\nt = 2.0 * x + 0.5\nu = 1 - x\n",  # only s
    }
    found = scan_literals(planted)
    assert [f.split(":")[0] + ":" + f.split(":")[1] for f in found] == [
        "a.py:1",
        "b.py:1",
        "c.py:1",
        "c.py:2",
        "c.py:3",
        "d.py:1",
        "d.py:2",
        "e.py:1",
    ]
    clean = {
        "ok.py": (
            "a = x[3]\nb = x[..., -3]\nc = x[1:5]\nd = range(10)\ne = x ** 3\nf = x ** -2\n"
            "g = 2.0 * x + 0.5 * y - 1.0 + 0.0\nh = float('nan')\ni = float('inf')\nj = x[n - 1]\nk = (0, 1, 2)\n"
            "l = x[0, 2]\nm = dict[str, int]\nn = True\n"
        )
    }
    assert scan_literals(clean) == []
    leaked = scan_testing_imports(
        {
            "m1.py": "from eqhazard.testing.provenance import reference\n",
            "m2.py": "import eqhazard.testing.provenance as p\n",
            "m3.py": "from eqhazard.testing import provenance\n",
            "m4.py": "from eqhazard import testing\n",
            "m5.py": "try:\n    import eqhazard.testing.x\nexcept ImportError:\n    pass\n",
        }
    )
    assert len(leaked) == 5
    fine = {
        "f1.py": "def f():\n    from eqhazard.testing.provenance import reference\n    return reference\n",
        "f2.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from eqhazard.testing import provenance\n",
        "f3.py": "from eqhazard.core import units\n",
    }
    assert scan_testing_imports(fine) == []
    oracle = {
        "o1.py": "import pygmm\n",
        "o2.py": "from pygmm import model\n",
        "o3.py": "import openquake.hazardlib.gsim\n",
        "o4.py": "def f():\n    import pygmm.baker_jayaram_2008\n",
        "o5.py": "import importlib\nimportlib.import_module('openquake.hazardlib')\n",
        "o6.py": "m = __import__('pygmm')\n",
    }
    assert len(scan_oracle_imports(oracle)) == 6
    assert scan_oracle_imports({"ok.py": "import numpy as np\nfrom eqhazard.core import units\n"}) == []
    callers = {
        "src/eqhazard/gmm/ask14.py": "from x import reference as ref\ndef load():\n    return ref('k')\n",
        "src/eqhazard/gmm/cb14.py": "def f(p):\n    return p.reference('k')\n",
        "src/eqhazard/gmm/bssa14.py": "def f(p):\n    return getattr(p, 'reference')('k')\n",
        "src/eqhazard/gmm/base.py": "def helper(p):\n    return p.reference('k')\n",
        "src/eqhazard/gmm/cy14.py": "def load_table(p):\n    return p.reference('k')\n",
        "src/eqhazard/gmm/i14.py": "reference('k')\n",
    }
    flagged = scan_reference_callers(callers)
    assert sorted(f.split(":")[0] for f in flagged) == sorted(
        [
            "src/eqhazard/gmm/ask14.py",
            "src/eqhazard/gmm/cb14.py",
            "src/eqhazard/gmm/bssa14.py",
            "src/eqhazard/gmm/base.py",
            "src/eqhazard/gmm/cy14.py",
            "src/eqhazard/gmm/i14.py",
        ]
    ), "load_table outside gmm/base.py must not be exempt"
    allowed = {
        LOADER_FILE: (
            "def load_table(p):\n    return p.reference('k')\n"
            "def load_constants(p):\n    return p.reference('k')\n"
            "def validity_from_registry(p):\n    return p.reference('k')\n"
        )
    }
    assert scan_reference_callers(allowed) == []


# ---------------------------------------------------------------------------------------------------------
# The real sources
# ---------------------------------------------------------------------------------------------------------
def test_gmm_sources_type_no_numbers():
    """(a) No typed coefficient, constant or conversion factor in ``src/eqhazard/gmm`` (0, 0.5, 1, 2 excepted)."""
    sources = _read(GMM)
    assert LOADER_FILE in sources, "the scan must see gmm/base.py"
    assert scan_literals(sources) == []


def test_gmm_sources_import_testing_only_lazily():
    """(b) No module-level import of ``eqhazard.testing`` under ``src/eqhazard/gmm`` (lesson 4)."""
    assert scan_testing_imports(_read(GMM)) == []


def test_no_oracle_imports_anywhere_under_src():
    """(c) ``pygmm`` and ``openquake`` are oracles only (tests/validation); nothing under ``src`` imports them."""
    sources = _read(SRC)
    assert len(sources) > 50
    assert scan_oracle_imports(sources) == []


def test_only_the_three_loaders_call_reference():
    """(d) ``load_table``, ``load_constants`` and ``validity_from_registry`` are the only callers of ``reference``."""
    sources = _read(GMM)
    assert scan_reference_callers(sources) == []
    assert "reference(" in sources[LOADER_FILE], "the scan would be vacuous: the loaders no longer call reference"
