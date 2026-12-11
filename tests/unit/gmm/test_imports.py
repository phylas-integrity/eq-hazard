"""Import order and lazy export of ``eqhazard.gmm`` and ``eqhazard.gmm.correlation`` (contract phase-03 5.1, lesson 4).

Law: both packages re-export lazily (module-level ``__getattr__``), so importing a package never imports a submodule
and never imports ``eqhazard.core.interfaces``; ``core.interfaces`` imports ``eqhazard.motion.provenance`` and an
eager package would build a cycle. Each order below runs in a fresh interpreter. The expected owner of every name is
read from the literal ``__all__`` of each submodule that exists (by ``ast``, not imported); a submodule not on this
branch yet is simply not expected, and one that exists without a literal ``__all__`` fails. W9 completes the export
maps in wave 3. Reference key: none.
"""

import ast
import pathlib
import subprocess
import sys

import pytest

import eqhazard.gmm as gmm_pkg
import eqhazard.gmm.correlation as corr_pkg

pytestmark = pytest.mark.unit

GMM_DIR = pathlib.Path(gmm_pkg.__file__).parent
GMM_MODULES = ("base", "ask14", "bssa14", "cb14", "cy14", "i14", "inputs", "logic_tree")
CORR_MODULES = ("bj08",)
NOT_EXPORTED = {"ENTRIES", "REFERENCE_KEYS", "COLUMNS", "CONSTANTS", "VALIDITY_NAMES", "VALIDITY_UNITS"}


def _literal_all(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return [e.value for e in node.value.elts]  # type: ignore[attr-defined]  # why: literal list built by ast
    raise AssertionError(f"{path.name} has no literal __all__")


def _expected(directory: pathlib.Path, modules: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in modules:
        path = directory / f"{m}.py"
        if not path.exists():
            continue  # not merged on this branch yet: its names are checked once the file exists
        for name in _literal_all(path):
            if name in NOT_EXPORTED:
                continue
            assert name not in out, f"{name} exported by {out[name]} and {m}"
            out[name] = m
    return out


SCRIPT = """
import sys
{first}
import {package} as pkg
loaded = [m for m in sys.modules if m.startswith("{package}.")]
assert not {check_lazy} or loaded == [], loaded
bad = []
for name in pkg.__all__:
    obj = getattr(pkg, name)
    owner = {owners!r}[name]
    mod = sys.modules["{package}." + owner]
    if getattr(mod, name) is not obj:
        bad.append(name)
assert not bad, bad
assert set(dir(pkg)) >= set(pkg.__all__)
print(len(pkg.__all__))
"""

ORDERS = {
    "core_first": ("import eqhazard.core.interfaces", True),
    "gmm_first": ("pass", True),
    "registry_first": ("import eqhazard.registry", False),  # the registry imports the model modules itself
}


def _run(package: str, owners: dict[str, str], first: str, check_lazy: bool) -> int:
    code = SCRIPT.format(first=first, package=package, owners=owners, check_lazy=check_lazy)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr[-2000:]
    return int(res.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("order", ORDERS)
def test_every_gmm_name_resolves_in_a_fresh_interpreter(order):
    """Every name in ``eqhazard.gmm.__all__`` resolves to its owning submodule's object in each import order."""
    first, check_lazy = ORDERS[order]
    owners = _expected(GMM_DIR, GMM_MODULES)
    assert _run("eqhazard.gmm", owners, first, check_lazy) == len(owners)


@pytest.mark.parametrize("order", ORDERS)
def test_every_correlation_name_resolves_in_a_fresh_interpreter(order):
    """The same for ``eqhazard.gmm.correlation`` (bj08 arrives in wave 2; an empty package passes trivially)."""
    first, check_lazy = ORDERS[order]
    owners = _expected(GMM_DIR / "correlation", CORR_MODULES)
    assert _run("eqhazard.gmm.correlation", owners, first, check_lazy) == len(owners)


def test_all_equals_the_union_of_the_submodule_alls():
    """``__all__`` lists exactly the public names of every submodule that exists, each once."""
    assert sorted(gmm_pkg.__all__) == sorted(_expected(GMM_DIR, GMM_MODULES))
    assert len(set(gmm_pkg.__all__)) == len(gmm_pkg.__all__)
    assert sorted(corr_pkg.__all__) == sorted(_expected(GMM_DIR / "correlation", CORR_MODULES))
    assert {"CoefficientTable", "model_predict", "load_table"} <= set(gmm_pkg.__all__)


def test_importing_the_packages_loads_no_submodule_and_no_interfaces():
    """A fresh ``import eqhazard.gmm`` loads neither ``eqhazard.gmm.*`` nor ``eqhazard.core.interfaces`` (lesson 4)."""
    code = (
        "import sys, eqhazard.gmm, eqhazard.gmm.correlation\n"
        "mods = [m for m in sys.modules if m.startswith(('eqhazard.gmm.', 'eqhazard.core.interfaces'))]\n"
        "assert mods == [m for m in mods if m == 'eqhazard.gmm.correlation'], mods\n"
        "print('ok')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr[-2000:]


def test_unknown_name_raises_attribute_error():
    """An unexported name is an ``AttributeError`` (so ``hasattr`` and ``getattr`` defaults work)."""
    with pytest.raises(AttributeError):
        _ = gmm_pkg.no_such_name  # type: ignore[attr-defined]  # why: deliberately absent attribute
    with pytest.raises(AttributeError):
        _ = corr_pkg.no_such_name  # type: ignore[attr-defined]  # why: deliberately absent attribute
