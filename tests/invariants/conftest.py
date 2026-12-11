"""Collection hook of the generated invariants: mark GMM cases whose reference keys are not VERIFIED (R17, R27).

``pytest_collection_modifyitems`` adds ``reference_blocked`` to every collected item whose ``callspec`` holds a
``ModelEntry`` (alone or inside the ``(entry, name)`` pair of ``test_invariant``) whose ``metadata.reference_keys``
contains a key that is not VERIFIED, using the same status rule as ``eqhazard.testing.refmarks.reference_marks``.
It is a marker, never a skip (lesson 9). The logic lives in ``blocked_items`` so a unit test can drive it with
a fake entry (``test_gmm_marks.py``).
"""

from collections.abc import Iterable
from typing import Any

import pytest

from eqhazard.core.interfaces import ModelEntry
from eqhazard.testing.refmarks import reference_marks


def entry_of(param: Any) -> ModelEntry | None:
    """Return the ``ModelEntry`` held by a parameter value (the entry itself or one element of a tuple)."""
    if isinstance(param, ModelEntry):
        return param
    if isinstance(param, tuple):
        for part in param:  # pyright: ignore[reportUnknownVariableType]
            if isinstance(part, ModelEntry):
                return part
    return None


def blocked_items(items: Iterable[Any]) -> list[Any]:
    """Return the items whose entry reads a reference key that is not VERIFIED."""
    out: list[Any] = []
    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            continue
        for value in callspec.params.values():
            entry = entry_of(value)
            if entry is not None and entry.metadata.reference_keys and reference_marks(*entry.metadata.reference_keys):
                out.append(item)
                break
    return out


def pytest_collection_modifyitems(items: list[Any]) -> None:
    """Add ``reference_blocked`` (never a skip) to the blocked items."""
    for item in blocked_items(items):
        item.add_marker(pytest.mark.reference_blocked)
