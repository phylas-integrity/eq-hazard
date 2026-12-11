"""eqhazard.stochastic.rdk: Rezaeian and Der Kiureghian simulation (lazy re-exports).

Governing equations
    None; this module only re-exports names.
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Not applicable.
Invariants
    ``__all__`` equals the keys of ``_EXPORTS``; every exported name is the object of the submodule that owns it
    (``tests/unit/stochastic/test_imports.py``).
Provenance behaviour
    Not applicable.
Validity range
    Not applicable.
Known limitations
    Re-exports are lazy (module-level ``__getattr__``): nothing is imported eagerly, so importing this package never
    imports ``core.interfaces`` (lesson 4). ``ENTRIES`` and ``REFERENCE_KEYS`` of the model modules are not re-exported
    (the names collide); read them from the submodule.
"""

from importlib import import_module
from typing import Any

__all__ = []

_EXPORTS: dict[str, str] = {}


def __getattr__(name: str) -> Any:
    """Import the owning submodule on first access of an exported name.

    Parameters
    ----------
    name : str
        Attribute requested from the package.

    Returns
    -------
    object
        The exported object (also cached in the package namespace).

    Raises
    ------
    AttributeError
        If ``name`` is not exported.
    """
    owner = _EXPORTS.get(name)
    if owner is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{owner}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return the module namespace plus every exported name."""
    return sorted({*globals(), *_EXPORTS})
