"""eqhazard.io: record readers and the HDF5 round-trip format (lazy re-exports).

Governing equations
    None; this module only re-exports names.
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Not applicable.
Invariants
    ``__all__`` equals the keys of ``_EXPORTS``; every exported name is the object of the submodule that
    owns it (``tests/unit/motion/test_imports.py``).
Provenance behaviour
    Not applicable.
Validity range
    Not applicable.
Known limitations
    Re-exports are lazy (module-level ``__getattr__``, contract 2.10 and R21). ``core/interfaces.py`` imports
    ``eqhazard.motion.provenance``, which runs ``eqhazard/motion/__init__.py`` first, so an eager import of a
    submodule that imports ``core.interfaces`` would see a half-initialised module. Submodules load on first
    access of a name; ``from eqhazard.io import <submodule>`` still works (``AttributeError`` makes the
    import system load the submodule).
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from eqhazard.io._common import (
        SYNTHETIC_TOKENS as SYNTHETIC_TOKENS,
    )
    from eqhazard.io._common import (
        RawRecord as RawRecord,
    )
    from eqhazard.io._common import (
        raw_to_motion as raw_to_motion,
    )
    from eqhazard.io._common import (
        reject_synthetic_looking as reject_synthetic_looking,
    )
    from eqhazard.io.cosmos import (
        CosmosBlock as CosmosBlock,
    )
    from eqhazard.io.cosmos import (
        parse_cosmos as parse_cosmos,
    )
    from eqhazard.io.cosmos import (
        parse_fortran_format as parse_fortran_format,
    )
    from eqhazard.io.cosmos import (
        read_cosmos as read_cosmos,
    )
    from eqhazard.io.cosmos import (
        split_fixed as split_fixed,
    )
    from eqhazard.io.hdf5 import (
        FORMAT_NAME as FORMAT_NAME,
    )
    from eqhazard.io.hdf5 import (
        FORMAT_VERSION as FORMAT_VERSION,
    )
    from eqhazard.io.hdf5 import (
        H5Target as H5Target,
    )
    from eqhazard.io.hdf5 import (
        read_motion as read_motion,
    )
    from eqhazard.io.hdf5 import (
        read_suite as read_suite,
    )
    from eqhazard.io.hdf5 import (
        write_motion as write_motion,
    )
    from eqhazard.io.hdf5 import (
        write_suite as write_suite,
    )
    from eqhazard.io.peer_at2 import (
        parse_at2 as parse_at2,
    )
    from eqhazard.io.peer_at2 import (
        read_at2 as read_at2,
    )
    from eqhazard.io.seed import (
        read_mseed as read_mseed,
    )
    from eqhazard.io.seed import (
        traces_to_motion as traces_to_motion,
    )
    from eqhazard.io.text import (
        parse_two_column as parse_two_column,
    )
    from eqhazard.io.text import (
        read_two_column as read_two_column,
    )

__all__ = [
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "SYNTHETIC_TOKENS",
    "CosmosBlock",
    "H5Target",
    "RawRecord",
    "parse_at2",
    "parse_cosmos",
    "parse_fortran_format",
    "parse_two_column",
    "raw_to_motion",
    "read_at2",
    "read_cosmos",
    "read_motion",
    "read_mseed",
    "read_suite",
    "read_two_column",
    "reject_synthetic_looking",
    "split_fixed",
    "traces_to_motion",
    "write_motion",
    "write_suite",
]

_EXPORTS: dict[str, str] = {
    "CosmosBlock": "cosmos",
    "FORMAT_NAME": "hdf5",
    "FORMAT_VERSION": "hdf5",
    "H5Target": "hdf5",
    "RawRecord": "_common",
    "SYNTHETIC_TOKENS": "_common",
    "parse_at2": "peer_at2",
    "parse_cosmos": "cosmos",
    "parse_fortran_format": "cosmos",
    "parse_two_column": "text",
    "raw_to_motion": "_common",
    "read_at2": "peer_at2",
    "read_cosmos": "cosmos",
    "read_motion": "hdf5",
    "read_mseed": "seed",
    "read_suite": "hdf5",
    "read_two_column": "text",
    "reject_synthetic_looking": "_common",
    "split_fixed": "cosmos",
    "traces_to_motion": "seed",
    "write_motion": "hdf5",
    "write_suite": "hdf5",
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
