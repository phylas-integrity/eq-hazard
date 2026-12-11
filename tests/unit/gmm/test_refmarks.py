"""``eqhazard.testing.refmarks.reference_marks``: marks follow registry leaf status (contract phase-03 2.12, R17).

Law: a test that reads reference keys is marked ``reference_blocked`` exactly when a key, or any leaf under a
container key, is not VERIFIED; the semantics equal ``scripts/gate.py._verified``. The mark is never a skip.
Reference key: none read; the registry is patched into ``eqhazard.testing.provenance._load``.
"""

import importlib.util
import pathlib

import pytest

from eqhazard.testing import provenance as prov
from eqhazard.testing import refmarks

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[3]


def _leaf(status):
    return {"status": status, "source": "s", "locator": "l", "quote": "q"}


FAKE = {
    "ok": _leaf("VERIFIED"),
    "bad": _leaf("UNVERIFIED"),
    "conflict": _leaf("CONFLICT"),
    "box_ok": {"source": "s", "a": _leaf("VERIFIED"), "b": _leaf("VERIFIED")},
    "box_mixed": {"source": "s", "a": _leaf("VERIFIED"), "b": _leaf("UNVERIFIED")},
    "box_deep": {"a": {"b": _leaf("VERIFIED"), "c": _leaf("UNVERIFIED")}},
    "box_empty": {"source": "s"},
}


@pytest.mark.parametrize(
    ("keys", "blocked"),
    [
        (("ok",), False),
        (("bad",), True),
        (("conflict",), True),
        (("box_ok",), False),
        (("box_mixed",), True),
        (("box_deep",), True),
        (("box_deep.a.b",), False),
        (("box_deep.a.c",), True),
        (("box_empty",), True),
        (("absent",), True),
        (("ok", "box_ok"), False),
        (("ok", "bad"), True),
        (("ok", "absent"), True),
        ((), False),
    ],
)
def test_marks_follow_leaf_status(monkeypatch, keys, blocked):
    """Marks: a VERIFIED leaf or all-VERIFIED container gives no mark; anything else gives ``reference_blocked``."""
    monkeypatch.setattr(prov, "_load", lambda: FAKE)
    marks = refmarks.reference_marks(*keys)
    if blocked:
        assert [m.name for m in marks] == ["reference_blocked"]
    else:
        assert marks == []


def test_marks_follow_a_status_change(monkeypatch):
    """Flipping one leaf from UNVERIFIED to VERIFIED in the patched registry removes the mark (no caching)."""
    registry = {"k": {"a": _leaf("VERIFIED"), "b": _leaf("UNVERIFIED")}}
    monkeypatch.setattr(prov, "_load", lambda: registry)
    assert [m.name for m in refmarks.reference_marks("k")] == ["reference_blocked"]
    registry["k"]["b"]["status"] = "VERIFIED"
    assert refmarks.reference_marks("k") == []


def test_semantics_equal_the_gate_on_the_real_registry():
    """Every top-level key of the real registry gets the mark exactly when ``scripts/gate.py`` calls it unverified."""
    spec = importlib.util.spec_from_file_location("_gate_under_test", ROOT / "scripts" / "gate.py")
    assert spec is not None
    assert spec.loader is not None
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    registry = prov._load()
    verified = 0
    for key, node in registry.items():
        expected_blocked = not (isinstance(node, dict) and gate._verified(node))
        got_blocked = bool(refmarks.reference_marks(key))
        assert got_blocked == expected_blocked, key
        verified += not got_blocked
    assert 0 < verified < len(registry), "the check needs both VERIFIED and UNVERIFIED top-level keys"
