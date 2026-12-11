"""reference() refuses anything not VERIFIED with provenance (criterion P00-C04)."""

import hashlib
import math
import tomllib

import numpy as np
import pytest

from eqhazard.testing import provenance

pytestmark = pytest.mark.unit

GOOD = """
[ok]
value = 2.5
band = 0.1
band_kind = "published"
units = "m/s"
source = "Primary source"
locator = "Table 1"
quote = "u = 2.5 m/s"
status = "VERIFIED"

[unverified]
value = 2.5
source = "Primary source"
locator = "Table 1"
quote = "u = 2.5 m/s"
status = "UNVERIFIED"

[conflict]
value = 2.5
source = "A; B"
locator = "Table 1; Table 3"
quote = "2.5; 2.6"
status = "CONFLICT"

[noquote]
value = 2.5
source = "Primary source"
locator = "Table 1"
quote = ""
status = "VERIFIED"

[nolocator]
value = 2.5
source = "Primary source"
locator = ""
quote = "u = 2.5"
status = "VERIFIED"

[nanvalue]
value = nan
source = "Primary source"
locator = "Table 1"
quote = "u = 2.5"
status = "VERIFIED"

[nested.inner]
value = 1.0
source = "Primary source"
locator = "eq. 4"
quote = "x = 1"
status = "VERIFIED"

[table]
data = "data/table.csv"
sha256 = "SHA"
source = "Primary source"
locator = "Table II"
quote = "see table"
status = "VERIFIED"

[badtable]
data = "data/table.csv"
sha256 = "0000"
source = "Primary source"
locator = "Table II"
quote = "see table"
status = "VERIFIED"
"""


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """Point provenance at a temporary registry with one CSV table."""
    (tmp_path / "references" / "data").mkdir(parents=True)
    csv = tmp_path / "references" / "data" / "table.csv"
    csv.write_bytes(b"# provenance: test\n0.0,1.0\n0.5,2.0\n")
    reg = tmp_path / "references" / "registry.toml"
    reg.write_text(GOOD.replace("SHA", hashlib.sha256(csv.read_bytes()).hexdigest()), encoding="utf-8")
    monkeypatch.setattr(provenance, "PKG", tmp_path)
    monkeypatch.setattr(provenance, "REGISTRY", reg)
    provenance._load.cache_clear()
    yield reg
    provenance._load.cache_clear()


def test_verified_scalar(registry):
    """A VERIFIED entry with quote and locator returns its value, band and provenance."""
    r = provenance.reference("ok")
    assert (r.value, r.band, r.units, r.locator, r.quote) == (2.5, 0.1, "m/s", "Table 1", "u = 2.5 m/s")


def test_dotted_key(registry):
    """Nested tables are addressed by dotted keys."""
    assert provenance.reference("nested.inner").value == 1.0


@pytest.mark.parametrize("key", ["unverified", "conflict", "noquote", "nolocator", "missing", "nested.missing"])
def test_refuses_incomplete(registry, key):
    """UNVERIFIED, CONFLICT, missing quote or locator, and missing keys all raise."""
    with pytest.raises(provenance.UnverifiedReference):
        provenance.reference(key)


def test_refuses_nan_value(registry):
    """A VERIFIED status with a nan value raises: the value was never filled."""
    with pytest.raises(provenance.UnverifiedReference, match="nan"):
        provenance.reference("nanvalue")


def test_table_sha_checked(registry):
    """Tabular data loads only when its sha256 matches the registry entry."""
    r = provenance.reference("table")
    assert isinstance(r.value, np.ndarray)
    assert r.value.shape == (2, 2)
    with pytest.raises(provenance.UnverifiedReference, match="sha256 mismatch"):
        provenance.reference("badtable")


# The leaf keys of the Phase 0 seed (KICKOFF Appendix G).
SEED_KEYS = frozenset(
    {
        "arias1970",
        "asce7_22_ch11",
        "ask14",
        "baker2011_cms",
        "baker_jayaram2008",
        "baker_lee2018",
        "boore2003_smsim",
        "boore2010_rotd",
        "boore_joyner1997",
        "bssa14",
        "cartwright_lh1956",
        "cb14",
        "cornell1968_closed_form",
        "cy14",
        "hale2018_peer_psha",
        "hanks_kanamori1979",
        "i14",
        "jayaram2011_selection",
        "kaklamanos2011",
        "konno_ohmachi1998",
        "leonard2010",
        "lin2013_exact_cs",
        "newmark1959",
        "ngaw2_developer_checks",
        "nigam_jennings1969",
        "rezaeian_adk2008",
        "rezaeian_adk2010",
        "standard_gravity",
        "thomas2010_peer_psha",
        "trifunac_brady1975",
        "wells_coppersmith1994",
        "youngs_coppersmith1985",
    }
)
# Every leaf that has left the seed state, with its verification method (docs/decisions/gates.md rules 1-2):
# "derived" (rule 1) or "tabulated" (rule 2, read in an open primary source). Phase 0 starts empty; each entry is
# added deliberately, in the same commit as the registry change, and is checked in full below.
VERIFIED_KEYS: dict[str, str] = {
    "standard_gravity": "tabulated",
    "ask14.coeffs": "tabulated",
    "cb14.coeffs": "tabulated",
    "i14.table2_1": "tabulated",
    "i14.table2_2": "tabulated",
    "cy14.coeffs": "tabulated",
    "bssa14.coeffs": "tabulated",
    "ask14.constants": "tabulated",
    "ask14.validity": "tabulated",
    "cb14.constants": "tabulated",
    "cb14.validity": "tabulated",
    "cy14.constants": "tabulated",
    "cy14.validity": "tabulated",
    "bssa14.constants": "tabulated",
    "bssa14.validity": "tabulated",
    "i14.constants": "tabulated",
    "i14.validity": "tabulated",
    "wells_coppersmith1994": "tabulated",
    "leonard2010": "tabulated",
    "baker_jayaram2008": "tabulated",
    "kaklamanos2011.estimation": "tabulated",
    "kaklamanos2011.rake_windows": "tabulated",
    "kaklamanos2011.distance_conventions": "tabulated",
    "nigam_jennings1969": "derived",
    "boore2010_rotd": "tabulated",
    "trifunac_brady1975": "tabulated",
    "hanks_kanamori1979.slope": "tabulated",
    "hanks_kanamori1979.offset": "tabulated",
    "youngs_coppersmith1985.delta_m1": "tabulated",
    "youngs_coppersmith1985.delta_m2": "tabulated",
    "boore2003_smsim.fc_constant": "tabulated",
    "boore2003_smsim.rms_duration_n": "tabulated",
    "boore2003_smsim.rms_duration_alpha": "tabulated",
    "boore2003_smsim.window_eps": "tabulated",
    "boore2003_smsim.window_eta": "tabulated",
    "boore2003_smsim.window_f_tgm": "tabulated",
    "boore2003_smsim.table3_as00": "tabulated",
    "boore2003_smsim.table4_as00": "tabulated",
    "boore_joyner1997.generic_rock": "tabulated",
    "boore_joyner1997.vs30": "tabulated",
    "rezaeian_adk2010": "tabulated",
    "rezaeian_adk2008.model": "derived",
    "rezaeian_adk2008.fraction_lo": "tabulated",
    "rezaeian_adk2008.fraction_mid": "tabulated",
    "rezaeian_adk2008.fraction_hi": "tabulated",
}
# Dotted leaf keys added after the seed (e.g. sub-keys of a split seed entry, or a substitute source).
ADDED_KEYS: frozenset[str] = frozenset(
    {
        "rezaeian_adk2008.model",
        "rezaeian_adk2008.fraction_lo",
        "rezaeian_adk2008.fraction_mid",
        "rezaeian_adk2008.fraction_hi",
        "boore_joyner1997.generic_rock",
        "boore_joyner1997.vs30",
        "boore2003_smsim.fc_constant",
        "boore2003_smsim.rms_duration_n",
        "boore2003_smsim.rms_duration_alpha",
        "boore2003_smsim.window_eps",
        "boore2003_smsim.window_eta",
        "boore2003_smsim.window_f_tgm",
        "boore2003_smsim.table3_as00",
        "boore2003_smsim.table4_as00",
        "kaklamanos2011.distance_conventions",
        "hanks_kanamori1979.slope",
        "hanks_kanamori1979.offset",
        "youngs_coppersmith1985.delta_m1",
        "youngs_coppersmith1985.delta_m2",
        "kaklamanos2011.rake_windows",
        "kaklamanos2011.estimation",
        "i14.validity",
        "i14.constants",
        "bssa14.validity",
        "bssa14.constants",
        "cy14.validity",
        "cy14.constants",
        "cb14.validity",
        "cb14.constants",
        "ask14.validity",
        "ask14.constants",
        "ask14.coeffs",
        "cb14.coeffs",
        "i14.table2_1",
        "i14.table2_2",
        "cy14.coeffs",
        "bssa14.coeffs",
    }
)
# Seed leaves that were turned into containers of sub-keys (their sub-keys are listed in ADDED_KEYS).
SPLIT_KEYS: frozenset[str] = frozenset(
    {
        "rezaeian_adk2008",
        "boore_joyner1997",
        "boore2003_smsim",
        "kaklamanos2011",
        "hanks_kanamori1979",
        "youngs_coppersmith1985",
        "ask14",
        "cb14",
        "i14",
        "cy14",
        "bssa14",
    }
)


def _leaves(node: dict, prefix: str = "") -> dict[str, dict]:
    """Registry leaves (tables with a status) by dotted key."""
    out: dict[str, dict] = {}
    for k, v in node.items():
        if isinstance(v, dict):
            key = f"{prefix}.{k}" if prefix else k
            out.update({key: v} if "status" in v else _leaves(v, key))
    return out


def test_shipped_registry_seed_is_unverified():
    """Phase 0 seed (KICKOFF Appendix G): every shipped key is UNVERIFIED with nan value and empty quote.

    Exceptions (human standing rules 1-2, docs/decisions/gates.md): the leaf key set is exactly the seed minus
    SPLIT_KEYS plus ADDED_KEYS, and only keys listed in VERIFIED_KEYS may be VERIFIED. Each listed key is checked
    in full: method, a derivation quote and finite value (derived), or a non-empty quote and a finite value or a
    sha256-checked data table (tabulated); reference() returns it. Every other leaf stays in the seed state.
    """
    provenance._load.cache_clear()
    data = _leaves(tomllib.loads(provenance.REGISTRY.read_text(encoding="utf-8")))
    assert set(data) == (SEED_KEYS - SPLIT_KEYS) | ADDED_KEYS
    assert set(VERIFIED_KEYS) <= set(data)
    for key, node in data.items():
        assert node["source"], key
        assert node["locator"], key
        method = VERIFIED_KEYS.get(key)
        if method is not None:
            assert node["status"] == "VERIFIED", key
            assert node["method"] == method, key
            assert node["quote"], key
            if method == "derived":
                assert math.isfinite(node["value"]), key
                assert "Derivation" in node["quote"], key
            else:
                assert method == "tabulated", key
                assert "data" in node or math.isfinite(node["value"]), key
            ref = provenance.reference(key)
            if "data" not in node:
                assert ref.value == node["value"], key
            continue
        assert node["status"] == "UNVERIFIED", key
        assert math.isnan(node["value"]), key
        assert node["quote"] == "", key
        with pytest.raises(provenance.UnverifiedReference):
            provenance.reference(key)
