"""eqhazard.source: seismic sources, rupture sets and rupture geometry (lazy re-exports).

Governing equations
    None; this module only re-exports names.
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Not applicable.
Invariants
    ``__all__`` equals the keys of ``_EXPORTS``; every exported name is the object of the submodule that owns it
    (``tests/unit/source/test_geometry.py``).
Provenance behaviour
    Not applicable.
Validity range
    Not applicable.
Known limitations
    Re-exports are lazy (module-level ``__getattr__``): nothing is imported eagerly, so importing this package
    never imports ``core.interfaces`` (lesson 4). Later Phase 04 workers append their names to ``_EXPORTS``,
    ``__all__`` and the ``TYPE_CHECKING`` block.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from eqhazard.source.geometry import check_convex_ccw as check_convex_ccw
    from eqhazard.source.geometry import clip_cells_to_polygon as clip_cells_to_polygon
    from eqhazard.source.geometry import plane_frame as plane_frame
    from eqhazard.source.geometry import polygon_area_centroid as polygon_area_centroid
    from eqhazard.source.geometry import rupture_corners as rupture_corners
    from eqhazard.source.geometry import site_coordinates as site_coordinates
    from eqhazard.source.rupture import concat_rupture_sets as concat_rupture_sets
    from eqhazard.source.rupture import make_rupture_set as make_rupture_set
    from eqhazard.source.rupture import n_ruptures as n_ruptures
    from eqhazard.source.rupture import reverse_strike as reverse_strike

__all__ = [
    "check_convex_ccw",
    "clip_cells_to_polygon",
    "concat_rupture_sets",
    "make_rupture_set",
    "n_ruptures",
    "plane_frame",
    "polygon_area_centroid",
    "reverse_strike",
    "rupture_corners",
    "site_coordinates",
]

_EXPORTS: dict[str, str] = {
    "check_convex_ccw": "geometry",
    "clip_cells_to_polygon": "geometry",
    "concat_rupture_sets": "rupture",
    "make_rupture_set": "rupture",
    "n_ruptures": "rupture",
    "plane_frame": "geometry",
    "polygon_area_centroid": "geometry",
    "reverse_strike": "rupture",
    "rupture_corners": "geometry",
    "site_coordinates": "geometry",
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
