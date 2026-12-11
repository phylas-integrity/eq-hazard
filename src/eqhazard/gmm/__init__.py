"""eqhazard.gmm: ground-motion models, correlation and logic-tree combinators (lazy re-exports).

Governing equations
    None; this module only re-exports names. Equations live in ``eqhazard.gmm.<model>`` (contract phase-03 S1 to S15).
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Not applicable.
Invariants
    ``__all__`` equals the keys of ``_EXPORTS``; every exported name is the object of the submodule that owns it
    (``tests/unit/gmm/test_imports.py``).
Provenance behaviour
    Not applicable.
Validity range
    Not applicable.
Known limitations
    Re-exports are lazy (module-level ``__getattr__``): nothing is imported eagerly, so importing this package
    never imports ``core.interfaces`` (lesson 4). ``ENTRIES``, ``REFERENCE_KEYS``, ``COLUMNS``, ``CONSTANTS``,
    ``VALIDITY_NAMES`` and ``VALIDITY_UNITS`` of the model modules are not re-exported (the names collide); read
    them from the submodule. Each model module appears in three places below (TYPE_CHECKING imports, ``__all__``,
    ``_EXPORTS``) behind a slot comment; Phase 03 wave 3 (W9) fills them. The correlation models live in the
    subpackage ``eqhazard.gmm.correlation``.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from eqhazard.gmm.ask14 import ASK14 as ASK14
    from eqhazard.gmm.base import CoefficientTable as CoefficientTable
    from eqhazard.gmm.base import Evaluation as Evaluation
    from eqhazard.gmm.base import assemble_prediction as assemble_prediction
    from eqhazard.gmm.base import bracket as bracket
    from eqhazard.gmm.base import check_static_inputs as check_static_inputs
    from eqhazard.gmm.base import flag_traced_inputs as flag_traced_inputs
    from eqhazard.gmm.base import interp_log_period as interp_log_period
    from eqhazard.gmm.base import interpolated_evaluation as interpolated_evaluation
    from eqhazard.gmm.base import load_constants as load_constants
    from eqhazard.gmm.base import load_rows as load_rows
    from eqhazard.gmm.base import load_table as load_table
    from eqhazard.gmm.base import mean_ln_derivative as mean_ln_derivative
    from eqhazard.gmm.base import model_predict as model_predict
    from eqhazard.gmm.base import no_period_tangent as no_period_tangent
    from eqhazard.gmm.base import safe_exp as safe_exp
    from eqhazard.gmm.base import safe_log as safe_log
    from eqhazard.gmm.base import safe_sqrt as safe_sqrt
    from eqhazard.gmm.base import select_rows as select_rows
    from eqhazard.gmm.base import sum_terms as sum_terms
    from eqhazard.gmm.base import total_sigma as total_sigma
    from eqhazard.gmm.base import validity_from_registry as validity_from_registry

    # slot-type-checking: ask14 (W1)
    from eqhazard.gmm.bssa14 import BSSA14 as BSSA14

    # slot-type-checking: bssa14 (W2)
    from eqhazard.gmm.cb14 import CB14 as CB14

    # slot-type-checking: cb14 (W3)
    from eqhazard.gmm.cy14 import CY14 as CY14

    # slot-type-checking: cy14 (W4)
    from eqhazard.gmm.i14 import I14 as I14

    # slot-type-checking: i14 (W5)
    from eqhazard.gmm.inputs import EstimationRules as EstimationRules
    from eqhazard.gmm.inputs import PartialRupture as PartialRupture
    from eqhazard.gmm.inputs import complete_rupture as complete_rupture
    from eqhazard.gmm.inputs import default_azimuth as default_azimuth
    from eqhazard.gmm.inputs import estimate_dip as estimate_dip
    from eqhazard.gmm.inputs import estimate_width as estimate_width
    from eqhazard.gmm.inputs import estimate_zhyp as estimate_zhyp
    from eqhazard.gmm.inputs import estimate_ztor as estimate_ztor
    from eqhazard.gmm.inputs import mechanism as mechanism
    from eqhazard.gmm.inputs import rrup_from_rjb as rrup_from_rjb
    from eqhazard.gmm.inputs import rx_from_rjb as rx_from_rjb
    from eqhazard.gmm.inputs import ry0_from_rjb as ry0_from_rjb
    from eqhazard.gmm.logic_tree import BranchPredictions as BranchPredictions
    from eqhazard.gmm.logic_tree import GMMLogicTree as GMMLogicTree
    from eqhazard.gmm.logic_tree import mixture_moments as mixture_moments
    from eqhazard.gmm.logic_tree import validate_weights as validate_weights
    # slot-type-checking: inputs (W6)
    # slot-type-checking: logic_tree (W8)

__all__ = [
    "CoefficientTable",
    "Evaluation",
    "assemble_prediction",
    "bracket",
    "check_static_inputs",
    "flag_traced_inputs",
    "interp_log_period",
    "interpolated_evaluation",
    "load_constants",
    "load_rows",
    "load_table",
    "mean_ln_derivative",
    "model_predict",
    "no_period_tangent",
    "safe_exp",
    "safe_log",
    "safe_sqrt",
    "select_rows",
    "sum_terms",
    "total_sigma",
    "validity_from_registry",
]
__all__ += ["ASK14"]  # pyright: ignore[reportUnsupportedDunderAll]  # slot-all: ask14 (W1)
__all__ += ["BSSA14"]  # pyright: ignore[reportUnsupportedDunderAll]  # slot-all: bssa14 (W2)
__all__ += ["CB14"]  # pyright: ignore[reportUnsupportedDunderAll]  # slot-all: cb14 (W3)
__all__ += ["CY14"]  # pyright: ignore[reportUnsupportedDunderAll]  # slot-all: cy14 (W4)
__all__ += ["I14"]  # pyright: ignore[reportUnsupportedDunderAll]  # slot-all: i14 (W5)
__all__ += [
    "EstimationRules",
    "PartialRupture",
    "complete_rupture",
    "default_azimuth",
    "estimate_dip",
    "estimate_width",
    "estimate_zhyp",
    "estimate_ztor",
    "mechanism",
    "rrup_from_rjb",
    "rx_from_rjb",
    "ry0_from_rjb",
]  # pyright: ignore[reportUnsupportedDunderAll]  # slot-all: inputs (W6)
__all__ += ["BranchPredictions", "GMMLogicTree", "mixture_moments", "validate_weights"]  # pyright: ignore[reportUnsupportedDunderAll]  # slot-all: logic_tree (W8)

_EXPORTS: dict[str, str] = {
    "CoefficientTable": "base",
    "Evaluation": "base",
    "assemble_prediction": "base",
    "bracket": "base",
    "check_static_inputs": "base",
    "flag_traced_inputs": "base",
    "interp_log_period": "base",
    "interpolated_evaluation": "base",
    "load_constants": "base",
    "load_rows": "base",
    "load_table": "base",
    "mean_ln_derivative": "base",
    "model_predict": "base",
    "no_period_tangent": "base",
    "safe_exp": "base",
    "safe_log": "base",
    "safe_sqrt": "base",
    "select_rows": "base",
    "sum_terms": "base",
    "total_sigma": "base",
    "validity_from_registry": "base",
}
_EXPORTS.update(
    {
        "ASK14": "ask14",
    }
)  # slot-exports: ask14 (W1)
_EXPORTS.update(
    {
        "BSSA14": "bssa14",
    }
)  # slot-exports: bssa14 (W2)
_EXPORTS.update(
    {
        "CB14": "cb14",
    }
)  # slot-exports: cb14 (W3)
_EXPORTS.update(
    {
        "CY14": "cy14",
    }
)  # slot-exports: cy14 (W4)
_EXPORTS.update(
    {
        "I14": "i14",
    }
)  # slot-exports: i14 (W5)
_EXPORTS.update(
    {
        "EstimationRules": "inputs",
        "PartialRupture": "inputs",
        "complete_rupture": "inputs",
        "default_azimuth": "inputs",
        "estimate_dip": "inputs",
        "estimate_width": "inputs",
        "estimate_zhyp": "inputs",
        "estimate_ztor": "inputs",
        "mechanism": "inputs",
        "rrup_from_rjb": "inputs",
        "rx_from_rjb": "inputs",
        "ry0_from_rjb": "inputs",
    }
)  # slot-exports: inputs (W6)
_EXPORTS.update(
    {
        "BranchPredictions": "logic_tree",
        "GMMLogicTree": "logic_tree",
        "mixture_moments": "logic_tree",
        "validate_weights": "logic_tree",
    }
)  # slot-exports: logic_tree (W8)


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
