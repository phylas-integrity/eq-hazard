"""The invariants collection hook marks blocked GMM entries and nothing else (contract phase-03 2.12, R17, R27).

Law: an item whose parameters hold a ``ModelEntry`` with a not VERIFIED key in ``metadata.reference_keys`` gets
``reference_blocked``; an entry with only VERIFIED keys, with no keys, or an item with no ``ModelEntry`` does not;
the hook adds a marker and never a skip. The registry is patched into ``eqhazard.testing.provenance._load``.
No reference key is read.
"""

import importlib.util
import pathlib
import types

import pytest

from eqhazard.core.interfaces import ModelEntry, ModelMetadata
from eqhazard.testing import provenance as prov

pytestmark = pytest.mark.invariants

_PATH = pathlib.Path(__file__).with_name("conftest.py")
_SPEC = importlib.util.spec_from_file_location("invariants_conftest_under_test", _PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
hook = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hook)

LEAF_OK = {"status": "VERIFIED", "source": "s", "locator": "l", "quote": "q"}
LEAF_BAD = {**LEAF_OK, "status": "UNVERIFIED"}
FAKE = {"ok": LEAF_OK, "bad": LEAF_BAD, "box": {"a": LEAF_OK, "b": LEAF_BAD}}


def _entry(*keys):
    meta = ModelMetadata(key="test.fake", name="fake", family="gmm", reference_keys=keys)
    return ModelEntry(metadata=meta, factory=lambda: None, smoke_case=dict)


class _Item:
    def __init__(self, **params):
        self.callspec = types.SimpleNamespace(params=params)
        self.markers = []

    def add_marker(self, mark):
        self.markers.append(mark.name)


@pytest.mark.parametrize(
    ("keys", "blocked"),
    [(("ok",), False), (("bad",), True), (("box",), True), (("ok", "bad"), True), ((), False), (("absent",), True)],
)
def test_entry_with_unverified_key_is_marked(monkeypatch, keys, blocked):
    """Both parameter shapes, a bare entry and the ``(entry, name)`` pair of ``test_invariant``, are recognised."""
    monkeypatch.setattr(prov, "_load", lambda: FAKE)
    entry = _entry(*keys)
    plain, pair = _Item(entry=entry), _Item(case=(entry, "sigma_positive"))
    hook.pytest_collection_modifyitems([plain, pair])
    expected = ["reference_blocked"] if blocked else []
    assert plain.markers == expected
    assert pair.markers == expected


def test_items_without_an_entry_are_untouched(monkeypatch):
    """An item with no callspec, no entry, or a non-entry tuple is not marked (the hook never skips)."""
    monkeypatch.setattr(prov, "_load", lambda: FAKE)
    bare = types.SimpleNamespace(add_marker=lambda m: pytest.fail("marked"))
    other = _Item(case=("text", 3))
    hook.pytest_collection_modifyitems([bare, other])
    assert other.markers == []
