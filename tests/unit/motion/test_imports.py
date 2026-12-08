"""Import-order and lazy re-export tests for ``eqhazard.motion`` and ``eqhazard.io`` (contract 2.10, R21).

``core/interfaces.py`` imports ``eqhazard.motion.provenance``, which runs ``eqhazard/motion/__init__.py`` first.
An eager re-export of ``baseline`` or ``motion.py`` there would import ``core.interfaces`` while it is
half-initialised. The package ``__init__`` files therefore resolve names on first access (``__getattr__``).
Each order is run in a fresh interpreter so ``sys.modules`` of this process cannot hide a cycle. No reference key.
"""

import importlib
import subprocess
import sys

import pytest

import eqhazard.io
import eqhazard.motion

pytestmark = pytest.mark.unit

_BASE = ("eqhazard.core.interfaces", "eqhazard.motion", "eqhazard.io")
ORDERS = {
    "core_first": _BASE,
    "motion_first": ("eqhazard.motion", "eqhazard.core.interfaces", "eqhazard.io"),
    "io_first": ("eqhazard.io", "eqhazard.motion", "eqhazard.core.interfaces"),
}

_ACCESS_ALL = (
    "import eqhazard.motion, eqhazard.io\n"
    "names = [('eqhazard.motion', n) for n in eqhazard.motion.__all__]"
    " + [('eqhazard.io', n) for n in eqhazard.io.__all__]\n"
    "assert names\n"
    "for mod, n in names:\n"
    "    getattr(__import__(mod, fromlist=[n]), n)\n"
    "print(len(names))\n"
)


@pytest.mark.parametrize("order", list(ORDERS), ids=list(ORDERS))
def test_import_orders_in_fresh_interpreters(order):
    """Importing core.interfaces, eqhazard.motion and eqhazard.io in any order, then every exported name, exits 0."""
    code = "; ".join(f"import {m}" for m in ORDERS[order]) + "\n" + _ACCESS_ALL
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) == len(eqhazard.motion.__all__) + len(eqhazard.io.__all__)


@pytest.mark.parametrize("package", [eqhazard.motion, eqhazard.io], ids=["motion", "io"])
def test_lazy_exports_are_the_owning_module_objects(package):
    """Every exported name is the very object defined in the submodule that owns it, and ``dir`` lists it."""
    exports = package._EXPORTS  # pyright: ignore[reportPrivateUsage]
    assert set(package.__all__) == set(exports)
    for name, owner in exports.items():
        module = importlib.import_module(f"{package.__name__}.{owner}")
        assert getattr(package, name) is getattr(module, name), name
        assert name in dir(package)


@pytest.mark.parametrize("package", [eqhazard.motion, eqhazard.io], ids=["motion", "io"])
def test_unknown_attribute_raises_attribute_error(package):
    """An unknown name raises AttributeError (so ``from pkg import submodule`` still falls back to importing it)."""
    with pytest.raises(AttributeError, match="no attribute"):
        _ = package.definitely_not_a_name


def test_package_import_loads_no_submodule_eagerly():
    """A fresh ``import eqhazard.motion, eqhazard.io`` leaves every owning submodule unimported (R21)."""
    code = (
        "import sys, eqhazard.motion, eqhazard.io\n"
        "loaded = [m for m in sys.modules if m.startswith(('eqhazard.motion.', 'eqhazard.io.'))]\n"
        "print(sorted(loaded))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", result.stdout


def test_no_cycle_when_provenance_is_the_first_import():
    """Importing ``eqhazard.motion.provenance`` first (the path core.interfaces takes) works in a fresh interpreter."""
    result = subprocess.run(
        [sys.executable, "-c", "import eqhazard.motion.provenance; import eqhazard.core.interfaces"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
