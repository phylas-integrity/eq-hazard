"""eqhazard.gmm.correlation: inter-period correlation models (lazy re-exports).

Governing equations
    None; this module only re-exports names. Equations live in ``eqhazard.gmm.correlation.bj08`` (S14).
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Not applicable.
Invariants
    ``__all__`` equals the keys of ``_EXPORTS`` (``tests/unit/gmm/test_imports.py``).
Provenance behaviour
    Not applicable.
Validity range
    Not applicable.
Known limitations
    Re-exports are lazy (module-level ``__getattr__``), so importing the package never imports
    ``core.interfaces`` (lesson 4). The module appears in three places below behind a slot comment; Phase 03
    wave 3 (W9) fills them.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # slot-type-checking: bj08 (W7)
    from eqhazard.gmm.correlation.bj08 import BakerJayaram2008 as BakerJayaram2008

__all__: list[str] = [
    # slot-all: bj08 (W7)
    "BakerJayaram2008",
]

_EXPORTS: dict[str, str] = {
    # slot-exports: bj08 (W7)
    "BakerJayaram2008": "bj08",
}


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
