"""Import order and lazy export of ``eqhazard.stochastic`` and ``eqhazard.stochastic.rdk`` (contract phase-08 2.10).

Law (lesson 4): both packages re-export lazily (module-level ``__getattr__``), so importing them never imports a
submodule and never imports ``eqhazard.core.interfaces`` (``core.interfaces`` imports ``eqhazard.motion.provenance``;
an eager package import would create a cycle). Each order below runs in a fresh interpreter. The expected names are
read from each submodule's literal ``__all__`` by ``ast`` (not imported), so a module not on this branch yet is simply
not expected; nothing is skipped. No reference key is read.
"""

import ast
import pathlib
import re
import subprocess
import sys

import equinox as eqx
import pytest

import eqhazard.stochastic as pkg
import eqhazard.stochastic.rdk as rdk_pkg
from eqhazard.stochastic import _components as comp

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(pkg.__file__).parent
MODULES = ("_components", "_config", "spectral", "source_spectrum", "path", "site_amp", "duration_model", "windows",
           "boore_point", "rvt", "batch")  # fmt: skip
RDK_MODULES = ("model", "predictive")


def _literal_all(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return [e.value for e in node.value.elts]  # type: ignore[attr-defined]  # why: literal list built by ast
    raise AssertionError(f"{path.name} has no literal __all__")


def _expected(directory: pathlib.Path, modules: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in modules:
        file = directory / f"{m}.py"
        if not file.exists():
            continue  # a module not merged on this branch yet: its names are checked once the file exists
        for name in _literal_all(file):
            if name in ("ENTRIES", "REFERENCE_KEYS"):
                continue  # model modules carry them; they are reached as submodule attributes
            assert name not in out, f"{name} exported by {out[name]} and {m}"
            out[name] = m
    return out


SCRIPT = """
import sys
{first}
import {package} as s
loaded = [m for m in sys.modules if m.startswith("{package}.")]
assert loaded == {preloaded!r}, loaded
assert "eqhazard.core.interfaces" not in sys.modules or {core_ok}, "package import pulled core.interfaces"
bad = []
for name in s.__all__:
    obj = getattr(s, name)
    owner = {owners!r}[name]
    mod = sys.modules["{package}." + owner]
    if getattr(mod, name) is not obj:
        bad.append(name)
assert not bad, bad
assert set(dir(s)) >= set(s.__all__)
print(len(s.__all__))
"""


def _run(
    package: str, directory: pathlib.Path, modules: tuple[str, ...], first: str, preloaded: list[str] | None = None
) -> int:
    owners = _expected(directory, modules)
    core_ok = "import eqhazard.core.interfaces" in first or bool(preloaded)  # a preloaded submodule may import it
    code = SCRIPT.format(first=first, package=package, owners=owners, core_ok=core_ok, preloaded=preloaded or [])
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr[-2000:]
    return int(res.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    ("first", "preloaded"),
    [
        ("import eqhazard.core.interfaces", None),
        ("pass", None),
        ("import eqhazard.stochastic.spectral", ["eqhazard.stochastic.spectral"]),
    ],
    ids=["core-first", "package-first", "submodule-first"],
)
def test_stochastic_exports_resolve_in_a_fresh_interpreter(first, preloaded):
    """Lazy exports resolve to the owning submodule's object in three import orders; only the named one is loaded."""
    n = _run("eqhazard.stochastic", ROOT, MODULES, first, preloaded)
    assert n == len(_expected(ROOT, MODULES))


@pytest.mark.parametrize("first", ["import eqhazard.core.interfaces", "pass"], ids=["core-first", "package-first"])
def test_rdk_exports_resolve_in_a_fresh_interpreter(first):
    """The ``rdk`` subpackage is lazy in the same way; its ``__all__`` equals the union of its submodule lists."""
    n = _run("eqhazard.stochastic.rdk", ROOT / "rdk", RDK_MODULES, first)
    assert n == len(_expected(ROOT / "rdk", RDK_MODULES))


def test_all_equals_the_union_of_the_submodule_alls():
    """``__all__`` lists exactly the public names of every submodule that exists (minus ENTRIES, REFERENCE_KEYS)."""
    assert sorted(pkg.__all__) == sorted(_expected(ROOT, MODULES))
    assert len(set(pkg.__all__)) == len(pkg.__all__)
    assert sorted(rdk_pkg.__all__) == sorted(_expected(ROOT / "rdk", RDK_MODULES))


def test_unknown_name_raises_attribute_error():
    """An unexported name is an ``AttributeError`` (so ``hasattr`` and ``getattr`` defaults work) in both packages."""
    with pytest.raises(AttributeError):
        _ = pkg.no_such_name  # type: ignore[attr-defined]  # why: deliberately absent attribute
    with pytest.raises(AttributeError):
        _ = rdk_pkg.no_such_name  # type: ignore[attr-defined]  # why: deliberately absent attribute


COMPONENTS = {
    "AbstractSourceSpectrum": {"displacement", "duration_corner"},
    "AbstractPath": {"__call__"},
    "AbstractSite": {"__call__"},
    "AbstractDuration": {"__call__"},
    "AbstractWindow": {"__call__"},
}


@pytest.mark.parametrize("name", sorted(COMPONENTS))
def test_component_base_classes_are_abstract_equinox_modules(name):
    """Contract 2.1: each component base is an abstract ``eqx.Module`` with exactly the listed abstract methods.

    Instantiating the base raises ``TypeError``; a subclass implementing every abstract method is instantiable and is
    still an ``eqx.Module`` (so components cross ``jit`` and ``vmap`` as pytrees).
    """
    base = getattr(comp, name)
    assert issubclass(base, eqx.Module)
    assert set(base.__abstractmethods__) == COMPONENTS[name]
    with pytest.raises(TypeError, match="abstract"):
        base()
    impl = type("Impl", (base,), {m: (lambda self, *a, **k: None) for m in COMPONENTS[name]})
    assert isinstance(impl(), base)
    assert name in comp.__all__


REGISTRY_SLOTS = {"boore_point": "BOORE_POINT", "rdk": "RDK"}


@pytest.mark.parametrize("module", sorted(REGISTRY_SLOTS))
def test_registry_has_one_import_slot_and_one_tuple_slot_per_stochastic_model(module):
    """Contract 2.10 and lesson 10: ``registry/entries.py`` pre-allocates a slot pair per model, split by separators.

    Each slot is either the unfilled comment line or, once the owning worker fills it, the real import and splat line
    (``from eqhazard.stochastic.<module> import ENTRIES as <NAME>_ENTRIES`` and ``*<NAME>_ENTRIES,``); exactly one of
    the two forms is present, and a separator comment line sits directly above and below each unfilled slot.
    """
    text = (pathlib.Path(pkg.__file__).parents[1] / "registry" / "entries.py").read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines()]
    sep = re.compile(r"# -{20,}")
    name = REGISTRY_SLOTS[module]
    # ENTRIES of the rdk package lives in its ``model`` submodule (contract 2.10); boore_point is a flat module.
    owner = f"{module}.model" if module == "rdk" else module
    forms = {
        "import": (
            f"# slot-import-stochastic: {module}",
            f"from eqhazard.stochastic.{owner} import ENTRIES as {name}_ENTRIES",
        ),
        "all": (f"# slot-all-stochastic: {module}", f"*{name}_ENTRIES,"),
    }
    for kind, (slot, filled) in forms.items():
        hits = [i for i, ln in enumerate(lines) if ln.startswith(slot)]
        done = [i for i, ln in enumerate(lines) if ln.strip() == filled]
        assert len(hits) + len(done) == 1, (kind, module, hits, done)
        if hits:
            assert sep.fullmatch(lines[hits[0] - 1]), (kind, module, "separator above")
            assert sep.fullmatch(lines[hits[0] + 1]), (kind, module, "separator below")
