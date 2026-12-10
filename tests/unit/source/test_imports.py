"""Import order and lazy export of ``eqhazard.source`` (contract phase-04 section 2.7 and lesson 4; owner W6).

Law: ``eqhazard.source`` re-exports lazily (module-level ``__getattr__``), so importing it never imports a submodule
and never imports ``eqhazard.core.interfaces``; ``core.interfaces`` imports ``eqhazard.motion.provenance`` and a
package that imported it eagerly would create a cycle. Each order below runs in a fresh interpreter. The expected
names are read from each submodule's literal ``__all__`` by ``ast`` (not imported), so a submodule that is not on this
branch yet is simply not expected; nothing is skipped. No reference key is read.
"""

import ast
import pathlib
import subprocess
import sys

import pytest

import eqhazard.source as pkg

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(pkg.__file__).parent
MODULES = ("geometry", "rupture", "distances", "msr", "mfd", "point", "area", "fault")
NOT_EXPORTED = {"ENTRIES", "REFERENCE_KEYS"}  # every model module has them; they are reached as submodule attributes


def _literal_all(module: str) -> list[str]:
    tree = ast.parse((ROOT / f"{module}.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return [e.value for e in node.value.elts]  # type: ignore[attr-defined]  # why: literal list built by ast
    raise AssertionError(f"{module}.py has no literal __all__")


def _expected() -> dict[str, str]:
    out: dict[str, str] = {}
    for m in MODULES:
        if not (ROOT / f"{m}.py").exists():
            continue  # a module not merged on this branch yet: its names are checked once the file exists
        for name in _literal_all(m):
            if name in NOT_EXPORTED:
                continue
            assert name not in out, f"{name} exported by {out[name]} and {m}"
            out[name] = m
    return out


SCRIPT = """
import sys
{first}
import eqhazard.source as s
loaded = [m for m in sys.modules if m.startswith("eqhazard.source.")]
assert loaded == [], loaded
bad = []
for name in s.__all__:
    obj = getattr(s, name)
    owner = {owners!r}[name]
    mod = sys.modules["eqhazard.source." + owner]
    if getattr(mod, name) is not obj:
        bad.append(name)
assert not bad, bad
assert set(dir(s)) >= set(s.__all__)
print(len(s.__all__))
"""


def _run(first: str) -> int:
    owners = _expected()
    code = SCRIPT.format(first=first, owners=owners)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr[-2000:]
    return int(res.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "first",
    ["import eqhazard.core.interfaces", "pass"],
    ids=["core-first", "source-first"],
)
def test_every_exported_name_resolves_in_a_fresh_interpreter(first):
    """Lazy exports resolve to the owning submodule's object in each import order; nothing is imported eagerly."""
    n = _run(first)
    assert n == len(_expected())


def test_all_equals_the_union_of_the_submodule_alls():
    """``__all__`` lists exactly the public names of every submodule that exists (minus ENTRIES, REFERENCE_KEYS)."""
    assert sorted(pkg.__all__) == sorted(_expected())
    assert len(set(pkg.__all__)) == len(pkg.__all__)


def test_unknown_name_raises_attribute_error():
    """An unexported name is an ``AttributeError`` (so ``hasattr`` and ``getattr`` defaults work)."""
    with pytest.raises(AttributeError):
        _ = pkg.no_such_name  # type: ignore[attr-defined]  # why: deliberately absent attribute
