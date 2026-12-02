"""Explicit, immutable tuple of registered models.

Each phase appends its ``ModelEntry`` rows here as one splat line per family; there are no import-time
decorator side effects. Phase 0 registers nothing: the tuple is empty by design, and
``eqhazard.registry.select`` turns an empty selection into an error so that generated tests cannot pass
vacuously.
"""

from eqhazard.core.interfaces import ModelEntry

__all__ = ["ALL"]

ALL: tuple[ModelEntry, ...] = (
    # one splat line per family; later phases append
)
