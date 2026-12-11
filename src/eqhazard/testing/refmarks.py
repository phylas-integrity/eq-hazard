"""Reference-status pytest marks (contract phase-03 section 2.12, R17).

Governing equations
    None. A key is verified when it is a leaf with ``status = "VERIFIED"`` or a container with at least one
    sub-table whose leaves are all verified (the semantics of ``scripts/gate.py``).
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Not applicable.
Invariants
    ``reference_marks`` returns ``[]`` exactly when every key is verified, and never skips a test (lesson 9).
Provenance behaviour
    Not applicable.
Validity range
    Not applicable.
Known limitations
    The registry is read through ``eqhazard.testing.provenance._load()`` on every call, so patched registries
    in tests are honoured. Only the status is read (like the gate); ``reference()`` additionally checks the
    quote, locator and sha256 when a test reads the value.
"""

from typing import Any, cast

import pytest

from eqhazard.testing import provenance

__all__ = ["reference_marks"]


def _verified(node: Any) -> bool:
    """Return True for a VERIFIED leaf or a container of sub-keys whose leaves are all VERIFIED."""
    if not isinstance(node, dict):
        return False
    table = cast(dict[str, Any], node)
    if "status" in table:
        return table["status"] == "VERIFIED"
    subs: list[Any] = [v for v in table.values() if isinstance(v, dict)]
    return bool(subs) and all(_verified(v) for v in subs)


def _node(registry: dict[str, Any], key: str) -> Any:
    """Return the registry node at dotted ``key``, or None when any part is missing."""
    node: Any = registry
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = cast(dict[str, Any], node)[part]
    return node


def reference_marks(*keys: str) -> list[pytest.MarkDecorator]:
    """Return ``[pytest.mark.reference_blocked]`` if any key or any leaf under it is not VERIFIED, else ``[]``.

    Use as ``pytestmark = [pytest.mark.unit, *reference_marks("ask14")]``. The marker is registered in
    ``pyproject.toml`` and deselected by the fast-tier selector; a blocked test is never skipped.

    Parameters
    ----------
    *keys : str
        Dotted registry keys (containers or leaves) the test reads.

    Returns
    -------
    list of pytest.MarkDecorator
        One ``reference_blocked`` mark or nothing. A key absent from the registry counts as unverified.
    """
    registry = provenance._load()  # pyright: ignore[reportPrivateUsage]  # why: the module attribute, so tests can patch it
    if all(_verified(_node(registry, key)) for key in keys):
        return []
    return [pytest.mark.reference_blocked]
