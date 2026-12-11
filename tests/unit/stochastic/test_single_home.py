"""Single-home guard for the moment-magnitude functions (contract phase-08 section 2.10, DECISIONS-08 D4; owner W0b).

Law: the Hanks and Kanamori (1979) constants and the functions that apply them live only in ``eqhazard.core.units``.
An AST scan of ``src/eqhazard/source/**/*.py`` and ``src/eqhazard/stochastic/**/*.py`` asserts that no module defines
(``def``, ``async def``, lambda assignment, any other assignment, or class attribute) a name in ``FORBIDDEN`` and no
stochastic module calls ``reference(...)`` with a key starting ``hanks_kanamori1979`` (positional or ``key=``, through
an import alias, an attribute, ``getattr`` or an f-string). A self-test runs the scanner on snippets with each forbidden
form and requires each to be flagged, and requires an import-from of the names from ``eqhazard.core.units`` to pass; a
positive control runs the scanner on ``core/units.py`` (which does define them) and requires the flags. The scan logs
the number of files scanned and the violations through ``record_property``. No reference key is read.
"""

import ast
import pathlib

import pytest

import eqhazard

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(eqhazard.__file__).parent
FORBIDDEN = frozenset(
    {"moment_magnitude_constants", "moment_from_magnitude", "magnitude_from_moment", "convert_moment"}
)
KEY_PREFIX = "hanks_kanamori1979"


def _targets(node: ast.AST) -> list[str]:
    """Return the plain names bound by an assignment target (names inside tuples and lists included)."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [n for e in node.elts for n in _targets(e)]
    return []


def _reference_aliases(tree: ast.AST) -> set[str]:
    """Names that mean ``reference``: the name itself, import aliases, and simple re-bindings."""
    aliases = {"reference"}
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name == "reference" and (a.asname or a.name) not in aliases:
                        aliases.add(a.asname or a.name)
                        changed = True
            elif isinstance(node, ast.Assign) and _is_reference(node.value, aliases):
                for name in (n for t in node.targets for n in _targets(t)):
                    if name not in aliases:
                        aliases.add(name)
                        changed = True
    return aliases


def _is_reference(func: ast.AST, aliases: set[str]) -> bool:
    if isinstance(func, ast.Name):
        return func.id in aliases
    if isinstance(func, ast.Attribute):
        return func.attr == "reference"
    if isinstance(func, ast.Call) and isinstance(func.func, ast.Name) and func.func.id == "getattr":
        return len(func.args) >= 2 and isinstance(func.args[1], ast.Constant) and func.args[1].value == "reference"
    return False


def _key_text(node: ast.AST) -> str | None:
    """Return the leading literal text of a string or f-string argument."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
        return str(node.values[0].value)
    return None


def scan(source: str, *, check_reference_keys: bool) -> list[str]:
    """Return the violations found in ``source`` as short descriptions (empty when clean)."""
    tree = ast.parse(source)
    out: list[str] = []
    aliases = _reference_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in FORBIDDEN:
            out.append(f"line {node.lineno}: defines {node.name}")
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for name in (n for t in targets for n in _targets(t)):
                if name in FORBIDDEN:
                    kind = (
                        "lambda assignment" if isinstance(node.value, ast.Lambda) else "assignment or class attribute"
                    )
                    out.append(f"line {node.lineno}: {kind} of {name}")
        elif isinstance(node, ast.Call) and check_reference_keys and _is_reference(node.func, aliases):
            args = [*node.args, *(k.value for k in node.keywords if k.arg == "key")]
            if any((t := _key_text(a)) is not None and t.startswith(KEY_PREFIX) for a in args):
                out.append(f"line {node.lineno}: reference() of a {KEY_PREFIX} key")
    return out


SNIPPETS_FLAGGED = {
    "def": "def moment_from_magnitude(m):\n    return m\n",
    "async def": "async def magnitude_from_moment(m):\n    return m\n",
    "lambda assignment": "convert_moment = lambda x, a, b: x\n",
    "plain assignment": "moment_magnitude_constants = (1.5, 16.1)\n",
    "class attribute": "class K:\n    moment_from_magnitude = staticmethod(print)\n",
    "method def": "class K:\n    def convert_moment(self):\n        pass\n",
    "annotated assignment": "magnitude_from_moment: object = None\n",
    "reference positional": 'reference("hanks_kanamori1979.slope")\n',
    "reference keyword": 'reference(key="hanks_kanamori1979.offset")\n',
    "reference alias": 'from eqhazard.testing.provenance import reference as ref\nref("hanks_kanamori1979.slope")\n',
    "reference attribute": 'provenance.reference("hanks_kanamori1979.slope")\n',
    "reference getattr": 'getattr(provenance, "reference")("hanks_kanamori1979.slope")\n',
    "reference rebinding": 'r = reference\nr("hanks_kanamori1979.slope")\n',
    "reference f-string": 'reference(f"hanks_kanamori1979.{name}")\n',
}
SNIPPETS_CLEAN = {
    "import-from": (
        "from eqhazard.core.units import moment_from_magnitude, magnitude_from_moment, moment_magnitude_constants\n"
    ),
    "import-from alias": "from eqhazard.core.units import convert_moment as cm\n",
    "calls": "x = moment_from_magnitude(m)\ny = convert_moment(x, 'N*m', 'dyne*cm')\n",
    "other key": 'reference("boore2003_smsim.fc_constant")\n',
    "docstring": '"""Uses moment_from_magnitude from core.units; hanks_kanamori1979 is read there."""\n',
}


@pytest.mark.parametrize("name", sorted(SNIPPETS_FLAGGED))
def test_scanner_flags_every_forbidden_form(name):
    """Self-test: each forbidden form is reported (the guard cannot pass vacuously)."""
    found = scan(SNIPPETS_FLAGGED[name], check_reference_keys=True)
    assert len(found) >= 1, f"{name} not flagged"


@pytest.mark.parametrize("name", sorted(SNIPPETS_CLEAN))
def test_scanner_accepts_imports_calls_and_other_keys(name):
    """Self-test: importing the names from ``core.units``, calling them, and reading other keys is not a violation."""
    assert scan(SNIPPETS_CLEAN[name], check_reference_keys=True) == []


def test_reference_key_check_applies_only_where_requested():
    """The key check is for stochastic modules; with ``check_reference_keys=False`` the key call is not reported."""
    snippet = SNIPPETS_FLAGGED["reference positional"]
    assert scan(snippet, check_reference_keys=True) != []
    assert scan(snippet, check_reference_keys=False) == []


def test_core_units_defines_the_functions_so_the_scanner_would_flag_it():
    """Positive control on real code: ``core/units.py`` is the single home, and the scanner reports its four defs."""
    found = scan((ROOT / "core" / "units.py").read_text(encoding="utf-8"), check_reference_keys=False)
    names = {f.rsplit(" ", 1)[-1] for f in found}
    assert names == set(FORBIDDEN)


def test_source_and_stochastic_modules_never_define_the_moment_functions(record_property):
    """Phase 04 and Phase 08 modules define none of the four names and Phase 08 modules read no ``hanks_*`` key."""
    scanned = 0
    violations: list[str] = []
    for sub, check_keys in (("source", False), ("stochastic", True)):
        for path in sorted((ROOT / sub).rglob("*.py")):
            scanned += 1
            found = scan(path.read_text(encoding="utf-8"), check_reference_keys=check_keys)
            violations.extend(f"{path.relative_to(ROOT).as_posix()}: {v}" for v in found)
    record_property("files_scanned", scanned)
    record_property("violations", len(violations))
    print(f"single-home scan: {scanned} files, {len(violations)} violations")
    assert scanned >= 12  # at least the 8 Phase 04 source modules plus the stochastic modules present on this branch
    assert violations == []
