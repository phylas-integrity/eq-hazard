"""eqhazard.stochastic: stochastic ground-motion simulation (lazy re-exports).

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
    from eqhazard.stochastic._components import AbstractDuration as AbstractDuration
    from eqhazard.stochastic._components import AbstractPath as AbstractPath
    from eqhazard.stochastic._components import AbstractSite as AbstractSite
    from eqhazard.stochastic._components import AbstractSourceSpectrum as AbstractSourceSpectrum
    from eqhazard.stochastic._components import AbstractWindow as AbstractWindow
    from eqhazard.stochastic._config import ALGORITHM_VERSION as ALGORITHM_VERSION
    from eqhazard.stochastic._config import ConfigStore as ConfigStore
    from eqhazard.stochastic._config import canonical_json as canonical_json
    from eqhazard.stochastic._config import config_hash as config_hash
    from eqhazard.stochastic._config import load_store as load_store
    from eqhazard.stochastic._config import params_to_config as params_to_config
    from eqhazard.stochastic._config import record_key as record_key
    from eqhazard.stochastic.batch import K_BUF as K_BUF
    from eqhazard.stochastic.batch import BatchReport as BatchReport
    from eqhazard.stochastic.batch import BatchSpec as BatchSpec
    from eqhazard.stochastic.batch import MemoryCeilingExceeded as MemoryCeilingExceeded
    from eqhazard.stochastic.batch import estimate_peak_bytes as estimate_peak_bytes
    from eqhazard.stochastic.batch import finalize as finalize
    from eqhazard.stochastic.batch import read_record as read_record
    from eqhazard.stochastic.batch import resume_batch as resume_batch
    from eqhazard.stochastic.batch import run_batch as run_batch
    from eqhazard.stochastic.boore_point import TABLE4_KEYS as TABLE4_KEYS
    from eqhazard.stochastic.boore_point import BooreParams as BooreParams
    from eqhazard.stochastic.boore_point import BoorePointSimulator as BoorePointSimulator
    from eqhazard.stochastic.boore_point import as00_params as as00_params
    from eqhazard.stochastic.boore_point import synthesize as synthesize
    from eqhazard.stochastic.boore_point import synthesize_spectrum as synthesize_spectrum
    from eqhazard.stochastic.boore_point import target_fas as target_fas
    from eqhazard.stochastic.duration_model import BooreDuration as BooreDuration
    from eqhazard.stochastic.path import BoorePath as BoorePath
    from eqhazard.stochastic.path import PiecewiseSpreading as PiecewiseSpreading
    from eqhazard.stochastic.path import ThreeSegmentQ as ThreeSegmentQ
    from eqhazard.stochastic.path import power_law_q as power_law_q
    from eqhazard.stochastic.rvt import RmsDuration as RmsDuration
    from eqhazard.stochastic.rvt import RVTPeak as RVTPeak
    from eqhazard.stochastic.rvt import oscillator_gain2 as oscillator_gain2
    from eqhazard.stochastic.rvt import peak_factor_clh as peak_factor_clh
    from eqhazard.stochastic.rvt import spectral_moments as spectral_moments
    from eqhazard.stochastic.site_amp import DiminutionSite as DiminutionSite
    from eqhazard.stochastic.site_amp import TabulatedAmplification as TabulatedAmplification
    from eqhazard.stochastic.site_amp import generic_rock_from_reference as generic_rock_from_reference
    from eqhazard.stochastic.site_amp import unit_amplification as unit_amplification
    from eqhazard.stochastic.source_spectrum import BruneSource as BruneSource
    from eqhazard.stochastic.source_spectrum import TwoCornerSource as TwoCornerSource
    from eqhazard.stochastic.source_spectrum import acceleration_source as acceleration_source
    from eqhazard.stochastic.source_spectrum import as00_corners as as00_corners
    from eqhazard.stochastic.source_spectrum import brune_constant_from_reference as brune_constant_from_reference
    from eqhazard.stochastic.spectral import Normalization as Normalization
    from eqhazard.stochastic.spectral import energy_from_spectrum as energy_from_spectrum
    from eqhazard.stochastic.spectral import fourier_transform as fourier_transform
    from eqhazard.stochastic.spectral import fourier_transform_two_sided as fourier_transform_two_sided
    from eqhazard.stochastic.spectral import normalized_noise_spectrum as normalized_noise_spectrum
    from eqhazard.stochastic.spectral import one_sided_weights as one_sided_weights
    from eqhazard.stochastic.spectral import rfft_grid as rfft_grid
    from eqhazard.stochastic.spectral import synthesize_from_target as synthesize_from_target
    from eqhazard.stochastic.windows import BoxcarWindow as BoxcarWindow
    from eqhazard.stochastic.windows import SaragoniHart as SaragoniHart

__all__ = [
    "ALGORITHM_VERSION",
    "K_BUF",
    "TABLE4_KEYS",
    "AbstractDuration",
    "AbstractPath",
    "AbstractSite",
    "AbstractSourceSpectrum",
    "AbstractWindow",
    "BatchReport",
    "BatchSpec",
    "BooreDuration",
    "BooreParams",
    "BoorePath",
    "BoorePointSimulator",
    "BoxcarWindow",
    "BruneSource",
    "ConfigStore",
    "DiminutionSite",
    "MemoryCeilingExceeded",
    "Normalization",
    "PiecewiseSpreading",
    "RVTPeak",
    "RmsDuration",
    "SaragoniHart",
    "TabulatedAmplification",
    "ThreeSegmentQ",
    "TwoCornerSource",
    "acceleration_source",
    "as00_corners",
    "as00_params",
    "brune_constant_from_reference",
    "canonical_json",
    "config_hash",
    "energy_from_spectrum",
    "estimate_peak_bytes",
    "finalize",
    "fourier_transform",
    "fourier_transform_two_sided",
    "generic_rock_from_reference",
    "load_store",
    "normalized_noise_spectrum",
    "one_sided_weights",
    "oscillator_gain2",
    "params_to_config",
    "peak_factor_clh",
    "power_law_q",
    "read_record",
    "record_key",
    "resume_batch",
    "rfft_grid",
    "run_batch",
    "spectral_moments",
    "synthesize",
    "synthesize_from_target",
    "synthesize_spectrum",
    "target_fas",
    "unit_amplification",
]

_EXPORTS: dict[str, str] = {
    "ALGORITHM_VERSION": "_config",
    "AbstractDuration": "_components",
    "AbstractPath": "_components",
    "AbstractSite": "_components",
    "AbstractSourceSpectrum": "_components",
    "AbstractWindow": "_components",
    "BatchReport": "batch",
    "BatchSpec": "batch",
    "BooreDuration": "duration_model",
    "BooreParams": "boore_point",
    "BoorePath": "path",
    "BoorePointSimulator": "boore_point",
    "BoxcarWindow": "windows",
    "BruneSource": "source_spectrum",
    "ConfigStore": "_config",
    "DiminutionSite": "site_amp",
    "K_BUF": "batch",
    "MemoryCeilingExceeded": "batch",
    "Normalization": "spectral",
    "PiecewiseSpreading": "path",
    "RVTPeak": "rvt",
    "RmsDuration": "rvt",
    "SaragoniHart": "windows",
    "TABLE4_KEYS": "boore_point",
    "TabulatedAmplification": "site_amp",
    "ThreeSegmentQ": "path",
    "TwoCornerSource": "source_spectrum",
    "acceleration_source": "source_spectrum",
    "as00_corners": "source_spectrum",
    "as00_params": "boore_point",
    "brune_constant_from_reference": "source_spectrum",
    "canonical_json": "_config",
    "config_hash": "_config",
    "energy_from_spectrum": "spectral",
    "estimate_peak_bytes": "batch",
    "finalize": "batch",
    "fourier_transform": "spectral",
    "fourier_transform_two_sided": "spectral",
    "generic_rock_from_reference": "site_amp",
    "load_store": "_config",
    "normalized_noise_spectrum": "spectral",
    "one_sided_weights": "spectral",
    "oscillator_gain2": "rvt",
    "params_to_config": "_config",
    "peak_factor_clh": "rvt",
    "power_law_q": "path",
    "read_record": "batch",
    "record_key": "_config",
    "resume_batch": "batch",
    "rfft_grid": "spectral",
    "run_batch": "batch",
    "spectral_moments": "rvt",
    "synthesize": "boore_point",
    "synthesize_from_target": "spectral",
    "synthesize_spectrum": "boore_point",
    "target_fas": "boore_point",
    "unit_amplification": "site_amp",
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
