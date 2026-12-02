"""Explicit, immutable model registry and selection helpers.

Governing equations
    None.
Invariants
    Keys are unique (``get`` raises otherwise); ``select`` preserves registration order and ANDs its filters.
Provenance behaviour
    Not applicable.
Known limitations
    ``select`` raises ``EmptySelectionError`` by default when nothing matches. Used in
    ``pytest.mark.parametrize`` at import time, this makes an empty selection a collection error instead of
    a silently skipped (vacuous) test. Pass ``allow_empty=True`` only where emptiness is the expected result.
"""

from collections.abc import Iterable

from eqhazard.core.interfaces import ADMode, ModelEntry
from eqhazard.registry.entries import ALL

__all__ = ["ALL", "EmptySelectionError", "get", "keys", "select"]


class EmptySelectionError(LookupError):
    """Raised by ``select`` when no registry entry matches and emptiness was not allowed."""


def keys(entries: Iterable[ModelEntry] = ALL) -> tuple[str, ...]:
    """Return the registry keys in registration order.

    Parameters
    ----------
    entries : iterable of ModelEntry, optional
        Entries to list; defaults to the full registry.

    Returns
    -------
    tuple of str
        One key per entry.
    """
    return tuple(e.metadata.key for e in entries)


def select(
    *,
    family: str | None = None,
    ad_mode: ADMode | None = None,
    invariant: str | None = None,
    dtype: str | None = None,
    allow_empty: bool = False,
    entries: Iterable[ModelEntry] = ALL,
) -> tuple[ModelEntry, ...]:
    """Return the entries matching every given filter.

    Parameters
    ----------
    family : str, optional
        Exact match on ``metadata.family``.
    ad_mode : ADMode, optional
        Entries declaring this AD mode.
    invariant : str, optional
        Entries claiming this invariant from ``eqhazard.testing.invariants.CATALOG``.
    dtype : str, optional
        Entries verified in this dtype.
    allow_empty : bool, optional
        If False (default) an empty result raises ``EmptySelectionError``.
    entries : iterable of ModelEntry, optional
        Entries to filter; defaults to the full registry.

    Returns
    -------
    tuple of ModelEntry
        Matching entries in registration order.

    Raises
    ------
    EmptySelectionError
        If nothing matches and ``allow_empty`` is False.
    """
    out: list[ModelEntry] = []
    for e in entries:
        m = e.metadata
        if family is not None and m.family != family:
            continue
        if ad_mode is not None and ad_mode not in m.ad_modes:
            continue
        if invariant is not None and invariant not in m.invariants:
            continue
        if dtype is not None and dtype not in m.dtypes_verified:
            continue
        out.append(e)
    if not out and not allow_empty:
        raise EmptySelectionError(
            f"empty registry selection (family={family!r}, ad_mode={ad_mode!r}, invariant={invariant!r}, "
            f"dtype={dtype!r}); a generated test over it would pass vacuously"
        )
    return tuple(out)


def get(key: str, entries: Iterable[ModelEntry] = ALL) -> ModelEntry:
    """Return the unique entry with ``key``.

    Parameters
    ----------
    key : str
        Registry key.
    entries : iterable of ModelEntry, optional
        Entries to search; defaults to the full registry.

    Returns
    -------
    ModelEntry
        The matching entry.

    Raises
    ------
    KeyError
        If no entry, or more than one entry, has this key.
    """
    hits = [e for e in entries if e.metadata.key == key]
    if len(hits) != 1:
        raise KeyError(f"{key}: {len(hits)} registry entries (expected exactly 1)")
    return hits[0]
