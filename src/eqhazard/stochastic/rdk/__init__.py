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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from eqhazard.stochastic.rdk.model import ModulatingAlphas as ModulatingAlphas
    from eqhazard.stochastic.rdk.model import RDKParams as RDKParams
    from eqhazard.stochastic.rdk.model import RDKSimulator as RDKSimulator
    from eqhazard.stochastic.rdk.model import alphas_from_physical as alphas_from_physical
    from eqhazard.stochastic.rdk.model import arias_fractions_from_reference as arias_fractions_from_reference
    from eqhazard.stochastic.rdk.model import modulating as modulating
    from eqhazard.stochastic.rdk.model import pulse_matrix as pulse_matrix
    from eqhazard.stochastic.rdk.model import synthesize as synthesize
    from eqhazard.stochastic.rdk.predictive import COLUMNS as COLUMNS
    from eqhazard.stochastic.rdk.predictive import RDKPredictiveTable as RDKPredictiveTable
    from eqhazard.stochastic.rdk.predictive import RDKScenario as RDKScenario
    from eqhazard.stochastic.rdk.predictive import highpass_correction as highpass_correction
    from eqhazard.stochastic.rdk.predictive import load_predictive_table as load_predictive_table
    from eqhazard.stochastic.rdk.predictive import marginal_forward as marginal_forward
    from eqhazard.stochastic.rdk.predictive import marginal_inverse as marginal_inverse
    from eqhazard.stochastic.rdk.predictive import predict_standard_normal_means as predict_standard_normal_means
    from eqhazard.stochastic.rdk.predictive import sample_normal_space as sample_normal_space
    from eqhazard.stochastic.rdk.predictive import sample_parameters as sample_parameters
    from eqhazard.stochastic.rdk.predictive import table_from_array as table_from_array
    from eqhazard.stochastic.rdk.predictive import total_standard_deviation as total_standard_deviation

__all__ = [
    "COLUMNS",
    "ModulatingAlphas",
    "RDKParams",
    "RDKPredictiveTable",
    "RDKScenario",
    "RDKSimulator",
    "alphas_from_physical",
    "arias_fractions_from_reference",
    "highpass_correction",
    "load_predictive_table",
    "marginal_forward",
    "marginal_inverse",
    "modulating",
    "predict_standard_normal_means",
    "pulse_matrix",
    "sample_normal_space",
    "sample_parameters",
    "synthesize",
    "table_from_array",
    "total_standard_deviation",
]

_EXPORTS: dict[str, str] = {
    "COLUMNS": "predictive",
    "ModulatingAlphas": "model",
    "RDKParams": "model",
    "RDKPredictiveTable": "predictive",
    "RDKScenario": "predictive",
    "RDKSimulator": "model",
    "alphas_from_physical": "model",
    "arias_fractions_from_reference": "model",
    "highpass_correction": "predictive",
    "load_predictive_table": "predictive",
    "marginal_forward": "predictive",
    "marginal_inverse": "predictive",
    "modulating": "model",
    "predict_standard_normal_means": "predictive",
    "pulse_matrix": "model",
    "sample_normal_space": "predictive",
    "sample_parameters": "predictive",
    "synthesize": "model",
    "table_from_array": "predictive",
    "total_standard_deviation": "predictive",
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
