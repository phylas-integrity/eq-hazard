"""Model registry: explicit immutable tuple, select() filters, unique keys, empty selection is an error."""

import dataclasses
import subprocess
import sys

import pytest

from eqhazard import registry
from eqhazard.core.interfaces import ModelEntry
from eqhazard.registry import entries
from eqhazard.testing import fixtures as F
from eqhazard.testing.invariants import CATALOG

pytestmark = pytest.mark.unit

ROWS = F.HARNESS_ENTRIES


def test_registry_is_tuple_with_unique_keys():
    """ALL is an immutable tuple of ModelEntry (no import-time side effects) and keys are unique."""
    assert isinstance(entries.ALL, tuple)
    assert registry.ALL is entries.ALL
    assert all(isinstance(e, ModelEntry) for e in entries.ALL)
    keys = registry.keys()
    assert len(keys) == len(set(keys))


def test_registered_entries_claim_known_invariants_with_smoke_cases():
    """Every registered row names only CATALOG invariants and its smoke case covers each claim."""
    for e in registry.ALL:
        assert e.metadata.invariants <= set(CATALOG), e.metadata.key
        assert set(e.smoke_case()) >= set(e.metadata.invariants), e.metadata.key


def test_select_filters():
    """select() combines filters with AND and preserves registration order."""
    assert registry.select(entries=ROWS) == ROWS
    assert registry.keys(registry.select(family="gmm", entries=ROWS)) == ("toy.gmm",)
    assert registry.keys(registry.select(invariant="covariance_psd", entries=ROWS)) == ("toy.correlation",)
    assert registry.keys(registry.select(ad_mode="vjp", entries=ROWS)) == ("toy.scale", "toy.gmm", "toy.correlation")
    assert registry.keys(registry.select(ad_mode="vjp", family="gmm", entries=ROWS)) == ("toy.gmm",)
    assert len(registry.select(dtype="float64", entries=ROWS)) == len(ROWS)


def test_empty_selection_is_an_error_not_silent():
    """An empty selection raises EmptySelectionError so a generated test cannot pass vacuously."""
    with pytest.raises(registry.EmptySelectionError, match="empty registry selection"):
        registry.select(ad_mode="vjp_implicit", entries=ROWS)
    with pytest.raises(registry.EmptySelectionError):
        registry.select(dtype="float32", entries=ROWS)
    assert registry.select(dtype="float32", entries=ROWS, allow_empty=True) == ()


def test_empty_selection_is_a_collection_error(tmp_path):
    """Used in parametrize at import time, an empty selection fails collection (no skipped vacuous test).

    The probe mode is one that no registered model declares (vjp_implicit); a mode that real models declare
    (such as vjp) stops being empty as soon as a transform registers.
    """
    src = "\n".join(
        [
            "import pytest",
            "from eqhazard.registry import select",
            "@pytest.mark.parametrize('entry', select(ad_mode='vjp_implicit'))",
            "def test_never_runs(entry):",
            "    pass",
        ]
    )
    (tmp_path / "test_empty.py").write_text(src)
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "test_empty.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode != 0
    assert "EmptySelectionError" in r.stdout + r.stderr
    assert "skipped" not in r.stdout


def test_get_unique():
    """get() returns the single matching entry and raises on missing or duplicate keys."""
    assert registry.get("toy.im", ROWS) is ROWS[1]
    with pytest.raises(KeyError, match="0 registry entries"):
        registry.get("missing", ROWS)
    with pytest.raises(KeyError, match="2 registry entries"):
        registry.get("toy.im", (*ROWS, ROWS[1]))


def test_entries_are_frozen():
    """A ModelEntry cannot be mutated after registration."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        ROWS[0].factory = lambda: None  # type: ignore[misc]  # why: frozen row; assignment must raise
