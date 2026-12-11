"""The local fast-tier selector matches CI's (DECISIONS-03 D2: reference_blocked tests fail by design).

init.sh (P00-C01 runs it on a fresh clone) and .claude/hooks/stop-gate.sh must exclude the `reference_blocked`
marker exactly as .github/workflows/fast.yml does, or the YC85 AD test (UNVERIFIED key) fails the fresh clone.
"""

import pathlib
import re

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.private_harness]

ROOT = pathlib.Path(__file__).resolve().parents[2]
SELECTOR = re.compile(r'pytest[^\n]*?-m "([^"]+)"')


def _selectors(rel: str) -> list[str]:
    return SELECTOR.findall((ROOT / rel).read_text(encoding="utf-8"))


def _ci_selector() -> str:
    """The selector CI uses when .claude/ exists (the private repo): the first fast-tier one."""
    found = _selectors(".github/workflows/fast.yml")
    return next(s for s in found if "not slow" in s and "private_harness" not in s)


@pytest.mark.parametrize("rel", ["init.sh", ".claude/hooks/stop-gate.sh"])
def test_local_fast_tier_selector_equals_ci(rel):
    """Both local fast-tier runs use CI's selector, so `not reference_blocked` is present."""
    found = _selectors(rel)
    assert len(found) == 1, found
    assert found[0] == _ci_selector()
    assert "not reference_blocked" in found[0]
