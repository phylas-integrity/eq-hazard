"""Import-order and lazy re-export tests for ``eqhazard.im`` (contract phase-02 sections 2.9 and C03, LESSONS 4).

``core/interfaces.py`` imports ``eqhazard.motion.provenance``; an eager re-export in ``eqhazard.im`` would import
``core.interfaces`` half-initialised. Each order runs in a fresh interpreter. Modules owned by later workers are
accessed only once their file exists (``importlib.util.find_spec``); the count of accessible names is printed.
No reference key.
"""

import importlib
import importlib.util
import subprocess
import sys

import pytest

import eqhazard.im

pytestmark = pytest.mark.unit

_BASE = ("eqhazard.core.interfaces", "eqhazard.motion", "eqhazard.im")
ORDERS = {
    "core_first": _BASE,
    "motion_first": ("eqhazard.motion", "eqhazard.core.interfaces", "eqhazard.im"),
    "im_first": ("eqhazard.im", "eqhazard.motion", "eqhazard.core.interfaces"),
}
OWNERS = {"sdof", "response_spectrum", "rotd", "scalar", "duration", "sa_avg", "fourier"}

_ACCESS_ALL = (
    "import importlib.util, eqhazard.im as im\n"
    "ok = [n for n, o in im._EXPORTS.items() if importlib.util.find_spec('eqhazard.im.' + o) is not None]\n"
    "for n in ok:\n"
    "    getattr(im, n)\n"
    "print(len(ok))\n"
)


def _available() -> list[str]:
    exports = eqhazard.im._EXPORTS  # pyright: ignore[reportPrivateUsage]
    return [n for n, o in exports.items() if importlib.util.find_spec(f"eqhazard.im.{o}") is not None]


@pytest.mark.parametrize("order", list(ORDERS), ids=list(ORDERS))
def test_import_orders_in_fresh_interpreters(order):
    """Importing core.interfaces, eqhazard.motion and eqhazard.im in any order, then every available name, exits 0."""
    code = "; ".join(f"import {m}" for m in ORDERS[order]) + "\n" + _ACCESS_ALL
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) == len(_available())


def test_exports_match_all_and_owners_are_declared():
    """__all__ equals the keys of _EXPORTS; owners are the seven public IM modules of the contract."""
    exports = eqhazard.im._EXPORTS  # pyright: ignore[reportPrivateUsage]
    assert set(eqhazard.im.__all__) == set(exports)
    assert len(eqhazard.im.__all__) == len(set(eqhazard.im.__all__))
    assert set(exports.values()) == OWNERS


def test_available_exports_are_the_owning_module_objects():
    """Every name whose owning module exists is the very object of that module, and dir lists every export."""
    exports = eqhazard.im._EXPORTS  # pyright: ignore[reportPrivateUsage]
    for name in _available():
        module = importlib.import_module(f"eqhazard.im.{exports[name]}")
        assert getattr(eqhazard.im, name) is getattr(module, name), name
    for name in exports:
        assert name in dir(eqhazard.im)


def test_getattr_mechanics_with_a_stand_in_export(monkeypatch):
    """With _EXPORTS pointed at a real helper, __getattr__ imports the owner lazily and caches the object."""
    monkeypatch.setitem(eqhazard.im._EXPORTS, "IM_UNITS", "_common")  # pyright: ignore[reportPrivateUsage]
    monkeypatch.delitem(vars(eqhazard.im), "IM_UNITS", raising=False)
    from eqhazard.im import _common

    assert eqhazard.im.IM_UNITS is _common.IM_UNITS  # pyright: ignore[reportAttributeAccessIssue]
    assert "IM_UNITS" in vars(eqhazard.im)
    monkeypatch.delitem(vars(eqhazard.im), "IM_UNITS")


def test_unknown_attribute_raises_attribute_error():
    """An unknown name raises AttributeError (so ``from eqhazard.im import submodule`` still imports it)."""
    with pytest.raises(AttributeError, match="no attribute"):
        _ = eqhazard.im.definitely_not_a_name  # pyright: ignore[reportAttributeAccessIssue]


def test_package_import_loads_no_submodule_eagerly():
    """A fresh ``import eqhazard.im`` leaves every ``eqhazard.im.*`` submodule unimported."""
    code = (
        "import sys, eqhazard.im\n"
        "loaded = [m for m in sys.modules if m.startswith('eqhazard.im.')]\n"
        "print(sorted(loaded))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", result.stdout
