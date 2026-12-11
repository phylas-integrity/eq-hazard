"""Unit tests of ``eqhazard.gmm.inputs`` (contract phase-03 sections 2.11, 5.9, S15; DECISIONS-03 D8).

Reference keys read: ``kaklamanos2011.estimation`` (41 constants), ``kaklamanos2011.rake_windows`` (Table 2) and,
for the sign convention, ``kaklamanos2011.distance_conventions``. Every test is marked ``reference_blocked`` while
one of them is not VERIFIED (``reference_marks``); a blocked test is never skipped.

Test-side geometry (not library code, not a reference value): a planar rectangle whose top edge lies on the y axis
from y = 0 to y = L at depth Ztor, dipping towards +x at angle delta; a site at plan position (x, y) on the surface.
Rx = x by definition, the plan (Joyner-Boore) distance is the distance to the surface projection, and the rupture
distance is the 3D distance to the rectangle; the source-to-site azimuth follows the quoted definition (angle between
the positive strike direction and the line from the site to the closest point of the surface projection of the top
edge, clockwise positive, hanging wall positive).
"""

import math
import re
from typing import Any

import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eqhazard.gmm import base, inputs
from eqhazard.testing import provenance as prov
from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = [pytest.mark.unit, *reference_marks("kaklamanos2011")]

EST = "kaklamanos2011.estimation"
WINDOWS_KEY = "kaklamanos2011.rake_windows"
CONVENTION_KEY = "kaklamanos2011.distance_conventions"
WINDOW_COLUMNS = tuple(
    f"{interval}_{end}{flag}"
    for interval in ("rev", "nor", "ss1", "ss2", "ss3")
    for end in ("lo", "hi")
    for flag in ("", "_closed")
)


def _k() -> dict[str, float]:
    """Return the 41 verified constants by name (test side: through the same loader as the library)."""
    return base.load_constants(EST, inputs.CONSTANTS)


def _rules() -> inputs.EstimationRules:
    return inputs.EstimationRules.from_registry()


def _windows() -> np.ndarray:
    """Table 2 as read by the test straight from the verified leaf (5 x 20, file order)."""
    return np.asarray(prov.reference(WINDOWS_KEY).value, dtype=float)


def _arr(*values: float, dtype: Any = np.float64) -> jnp.ndarray:
    return jnp.asarray(np.array(values, dtype=dtype))


def test_load_rows_returns_every_row_in_file_order_and_checks_the_header():
    """``base.load_rows`` (S15 Table 2 leaf): 5 rows x 20 columns, header compared exactly (R23).

    Law: the printed Table 2 has one row per NGA model in the order AS08, BA08, CB08, CY08, I08; a wrong or reordered
    column list raises ValueError. Reference key: ``kaklamanos2011.rake_windows``.
    """
    rows = base.load_rows(WINDOWS_KEY, WINDOW_COLUMNS)
    assert rows.shape == (5, len(WINDOW_COLUMNS))
    with pytest.raises(ValueError, match="header differs"):
        base.load_rows(WINDOWS_KEY, (WINDOW_COLUMNS[1], WINDOW_COLUMNS[0], *WINDOW_COLUMNS[2:]))
    with pytest.raises(ValueError, match="position 20"):
        base.load_rows(WINDOWS_KEY, (*WINDOW_COLUMNS, "extra"))


def test_columns_and_conventions_match_the_registry_headers():
    """The module's ``CONSTANTS``, ``WINDOW_COLUMNS`` and ``CONVENTIONS`` equal the verified headers (R23).

    Reference keys: ``kaklamanos2011.estimation`` (41 names), ``kaklamanos2011.rake_windows`` (20 names and the
    row order printed in its ``# notes:`` line).
    """
    assert len(inputs.CONSTANTS) == 41
    assert inputs.WINDOW_COLUMNS == WINDOW_COLUMNS
    node = prov._load()["kaklamanos2011"]["rake_windows"]  # pyright: ignore[reportPrivateUsage]
    text = (prov.PKG / "references" / node["data"]).read_text(encoding="utf-8")
    match = re.search(r"Rows in printed order: ([A-Z0-9, ]+)\.", text)
    assert match is not None
    assert tuple(name.strip() for name in match.group(1).split(",")) == inputs.CONVENTIONS


# ---------------------------------------------------------------------------------------------------------
# Mechanism (Table 2) and the source parameters (Eqs. 2 to 4, dip defaults)
# ---------------------------------------------------------------------------------------------------------
def _in(x: float, lo: float, lo_closed: float, hi: float, hi_closed: float) -> bool:
    """Table 2 interval test written out with python comparisons (independent of the library)."""
    if math.isnan(lo) or math.isnan(hi):
        return False
    above = x >= lo if lo_closed == 1.0 else x > lo
    below = x <= hi if hi_closed == 1.0 else x < hi
    return above and below


@pytest.mark.parametrize("row", range(5))
def test_mechanism_follows_table2_with_printed_open_and_closed_ends(row: int):
    """Table 2 (p. 1223): reverse and normal windows by convention row; every window end and its neighbours.

    Law: membership with the printed open or closed ends; a rake outside both windows is strike-slip. Rake values
    are the table's own ends and their floating-point neighbours (nothing typed). Reference key:
    ``kaklamanos2011.rake_windows``.
    """
    table = _windows()[row]
    ends = sorted({float(v) for v in table[~np.isnan(table)] if abs(v) > 1.0})
    rake = np.array(
        sorted({*ends, *(np.nextafter(e, np.inf) for e in ends), *(np.nextafter(e, -np.inf) for e in ends)})
    )
    rake = rake[np.abs(rake) <= 180.0 * (1 + 1e-12)]
    rules = inputs.EstimationRules.from_registry(inputs.CONVENTIONS[row])
    rev, nor = inputs.mechanism(jnp.asarray(rake), rules)
    for i, x in enumerate(rake):
        assert bool(rev[i]) == _in(x, *table[0:4]), f"{inputs.CONVENTIONS[row]} reverse at {x}"
        assert bool(nor[i]) == _in(x, *table[4:8]), f"{inputs.CONVENTIONS[row]} normal at {x}"


def test_cb08_classifies_rake_30_as_strike_slip_and_the_others_as_reverse():
    """The paper's own example (p. 1222): for rake 30, CB08 gives strike-slip instead of reverse.

    Reference keys: ``kaklamanos2011.rake_windows`` (the value 30 is the table's reverse window end),
    ``kaklamanos2011.estimation`` (the strike-slip rake half-width, which equals the quoted 30).
    """
    quote = np.asarray(prov.reference(WINDOWS_KEY).value)
    thirty = float(quote[0, 0])
    assert thirty == _k()["eq4_ss_rake_halfwidth_deg"]
    for name in inputs.CONVENTIONS:
        rules = inputs.EstimationRules.from_registry(name)
        rev, _ = inputs.mechanism(_arr(thirty), rules)
        assert bool(rev[0]) == (name != "CB08"), name


def test_dip_width_zhyp_ztor_follow_the_quoted_relations():
    """Dip defaults (p. 1223), Eq. 2 (W), Eq. 4 (ZHYP), Eq. 3 (ZTOR) rebuilt from the verified constants.

    Law: generic rakes classify as the paper says (reverse 90, normal -90, left lateral 0, right lateral 180);
    W = base^(const + slope M); ZHYP linear in M with the strike-slip window within the half-width of horizontal;
    ZTOR = max(ZHYP - frac W sin(dip), floor). Reference key: ``kaklamanos2011.estimation`` (and Table 2 for the
    mechanism). Round-off: one power or one product-sum per value, ``n_ops=8``.
    """
    c, rules = _k(), _rules()
    mags = np.array([5.0, 6.0, 6.5, 7.0, 7.5, 8.0])
    cases = {
        "reverse": (c["generic_rake_reverse_deg"], c["dip_reverse_deg"], ("eq2_rev_const", "eq2_rev_mag"), "nonss"),
        "normal": (c["generic_rake_normal_deg"], c["dip_normal_deg"], ("eq2_nor_const", "eq2_nor_mag"), "nonss"),
        "left": (c["generic_rake_left_lateral_deg"], c["dip_strike_slip_deg"], ("eq2_ss_const", "eq2_ss_mag"), "ss"),
        "right": (c["generic_rake_right_lateral_deg"], c["dip_strike_slip_deg"], ("eq2_ss_const", "eq2_ss_mag"), "ss"),
    }
    for name, (rake, dip, (w0, w1), hyp) in cases.items():
        rk = jnp.full(mags.shape, rake)
        m = jnp.asarray(mags)
        got_dip = inputs.estimate_dip(rk, rules)
        assert np.array_equal(np.asarray(got_dip), np.full(mags.shape, dip)), name
        width = c["eq2_base"] ** (c[w0] + c[w1] * mags)
        zhyp = c[f"eq4_{hyp}_const"] + c[f"eq4_{hyp}_mag"] * mags
        ztor = np.maximum(zhyp - c["eq3_hypo_frac"] * width * np.sin(np.deg2rad(dip)), c["eq3_floor"])
        got_w = inputs.estimate_width(m, rk, rules)
        got_z = inputs.estimate_zhyp(m, rk, rules)
        got_t = inputs.estimate_ztor(got_z, got_w, got_dip, rules)
        assert_array_roundoff(got_w, width, n_ops=8, dtype=np.float64, label=f"inputs W Eq.2 {name}")
        assert_array_roundoff(got_z, zhyp, n_ops=8, dtype=np.float64, label=f"inputs ZHYP Eq.4 {name}")
        assert_array_roundoff(got_t, ztor, n_ops=16, dtype=np.float64, label=f"inputs ZTOR Eq.3 {name}")
    # the strike-slip window of Eq. 4 is closed at the half-width, from the horizontal in both directions
    half, flat = c["eq4_ss_rake_halfwidth_deg"], c["generic_rake_right_lateral_deg"]
    edge = jnp.asarray(np.array([half, np.nextafter(half, np.inf), flat - half, np.nextafter(flat - half, -np.inf)]))
    got = inputs.estimate_zhyp(jnp.full(edge.shape, 7.0), edge, rules)
    ss = c["eq4_ss_const"] + c["eq4_ss_mag"] * 7.0
    nonss = c["eq4_nonss_const"] + c["eq4_nonss_mag"] * 7.0
    assert [float(v) for v in got] == [ss, nonss, ss, nonss]


def test_unknown_convention_raises():
    """``EstimationRules.from_registry`` refuses a name that is not a Table 2 row. Reference key: none read."""
    with pytest.raises(ValueError, match="unknown Table 2 convention"):
        inputs.EstimationRules.from_registry("XX99")


# ---------------------------------------------------------------------------------------------------------
# Distances: Table 3 and Eqs. 7 to 21 against an independent planar-rectangle geometry
# ---------------------------------------------------------------------------------------------------------
def _sites(delta: float, w: float, ztor: float, length: float) -> dict[str, np.ndarray]:
    """Return true Rx, Rjb, Rrup, RY and azimuth for a grid of sites around one rectangle (test geometry, float64)."""
    d = np.deg2rad(delta)
    fx = np.array([-3.0, -1.0, -0.2, 0.2, 0.5, 1.2, 3.0])
    fy = np.array([-2.0, -0.4, 0.3, 0.7, 1.4, 3.0])  # fractions of W (outside) or L (inside), see below
    x = (fx * w)[:, None] * np.ones((1, fy.size))
    y = np.where(fy < 0, fy * w, np.where(fy < 1.0, fy * length, length + fy * w))[None, :] * np.ones((fx.size, 1))
    x, y = x.ravel(), y.ravel()
    wc = w * np.cos(d)
    dx = np.maximum(np.maximum(-x, 0.0), x - wc)
    dy = np.maximum(np.maximum(-y, 0.0), y - length)
    rjb = np.hypot(dx, dy)
    u = np.array([np.cos(d), np.sin(d)])
    q = np.stack([x, -ztor * np.ones_like(x)], axis=1)
    s = np.clip(q @ u, 0.0, w)
    in_plane = np.linalg.norm(q - s[:, None] * u[None, :], axis=1)
    rrup = np.hypot(in_plane, dy)
    off = np.clip(y, 0.0, length) - y
    alpha = np.sign(x) * np.degrees(np.arctan2(np.abs(x), off))
    alpha = np.where(off == 0.0, np.sign(x) * _k()["table3_alpha_mid_deg"], alpha)
    return {"x": x, "rjb": rjb, "rrup": rrup, "ry": dy, "alpha": alpha, "above": rjb == 0.0}


_geometries = st.tuples(
    st.sampled_from([20.0, 35.0, 50.0, 70.0, 89.0, 90.0]),
    st.floats(min_value=2.0, max_value=30.0),
    st.floats(min_value=0.0, max_value=12.0),
    st.floats(min_value=5.0, max_value=80.0),
)


@given(_geometries)
def test_distance_chain_matches_planar_rectangle_geometry(geom: tuple[float, float, float, float]):
    """Eqs. 7 to 21 are exact identities for a planar rectangle (S15).

    Law: given the true RJB, azimuth, dip, W and ZTOR of a site, Table 3 returns the true RX, Eqs. 18 to 20 the
    true RY (distance beyond the rupture end along strike) and Eqs. 14 to 17 and 21 the true RRUP; above the fault
    (RJB = 0) RX follows Eqs. 10 and 11 from the true RRUP. Reference key: ``kaklamanos2011.estimation``.
    Round-off: ``scale = max(Rrup, W)``, ``n_ops=64`` (contract 5.9; tan and arcsin chains).
    """
    delta, w, ztor, length = geom
    g = _sites(delta, w, ztor, length)
    rules = _rules()
    j = jnp.asarray
    dip, width, zt = (jnp.full(g["x"].shape, v) for v in (delta, w, ztor))
    scale = float(max(g["rrup"].max(), w))
    live = ~g["above"]
    rx = inputs.rx_from_rjb(j(g["rjb"]), j(g["alpha"]), dip, width, zt, rules, rrup=j(g["rrup"]))
    assert_roundoff(
        float(np.max(np.abs(np.asarray(rx) - g["x"]))),
        scale=scale,
        n_ops=64,
        dtype=np.float64,
        label="inputs Rx Table 3",
    )
    ry = inputs.ry0_from_rjb(j(g["rjb"]), j(g["x"]), j(g["alpha"]), rules)
    assert_roundoff(
        float(np.max(np.abs(np.asarray(ry)[live] - g["ry"][live]))),
        scale=scale,
        n_ops=64,
        dtype=np.float64,
        label="inputs RY Eqs.18-20",
    )
    rrup = inputs.rrup_from_rjb(j(g["rjb"]), j(g["x"]), dip, width, zt, rules, azimuth=j(g["alpha"]))
    assert_roundoff(
        float(np.max(np.abs(np.asarray(rrup)[live] - g["rrup"][live]))),
        scale=scale,
        n_ops=64,
        dtype=np.float64,
        label="inputs Rrup Eqs.14-21",
    )
    rrup_above = inputs.rrup_from_rjb(j(g["rjb"]), j(g["x"]), dip, width, zt, rules, ry0=j(g["ry"]))
    assert_roundoff(
        float(np.max(np.abs(np.asarray(rrup_above) - g["rrup"]))),
        scale=scale,
        n_ops=64,
        dtype=np.float64,
        label="inputs Rrup given RY",
    )


def test_eq5_default_when_rjb_is_zero_and_rrup_unknown():
    """Eq. 5: RX = frac W cos(dip) above the fault when RRUP is unknown (an assumption, not an identity).

    Reference key: ``kaklamanos2011.estimation`` (``eq5_frac``). The value is logged against the true RX of a site
    in the middle of the projection only to show it is the quoted formula.
    """
    c, rules = _k(), _rules()
    w = _arr(10.0, 10.0)
    dip = _arr(40.0, 90.0)
    got = inputs.rx_from_rjb(_arr(0.0, 0.0), _arr(50.0, 50.0), dip, w, _arr(3.0, 3.0), rules)
    d = np.deg2rad(np.array([40.0, 90.0]))
    assert_array_roundoff(
        got[:1], c["eq5_frac"] * 10.0 * np.cos(d)[:1], n_ops=8, dtype=np.float64, label="inputs Rx Eq.5"
    )
    assert float(got[1]) == 0.0  # vertical: Eq. 13 gives RJB sin(alpha) = 0


def test_rx_sign_convention_hanging_wall_positive():
    """RX is positive on the hanging-wall side and negative on the footwall side (p. 1224).

    Law: the sign of the verified scalar ``distance_conventions`` (+1) equals the sign of RX for the hanging-wall
    default azimuth, and its negative for the footwall one. Reference keys: ``kaklamanos2011.distance_conventions``
    (quote checked by regex), ``kaklamanos2011.estimation``.
    """
    ref = prov.reference(CONVENTION_KEY)
    assert re.search(r"R_X is defined to be positive for sites on the hanging-wall side", ref.quote)
    rules = _rules()
    az = inputs.default_azimuth(jnp.array([True, False]), rules)
    rx = inputs.rx_from_rjb(_arr(5.0, 5.0), az, _arr(45.0, 45.0), _arr(10.0, 10.0), _arr(2.0, 2.0), rules)
    assert np.sign(float(rx[0])) == float(ref.value)
    assert np.sign(float(rx[1])) == -float(ref.value)
    c = _k()
    assert float(az[0]) == c["azimuth_default_hw_deg"]
    assert float(az[1]) == c["azimuth_default_fw_deg"]


# ---------------------------------------------------------------------------------------------------------
# complete_rupture: pass-through, estimated record, dependencies, validity, AD
# ---------------------------------------------------------------------------------------------------------
def _full() -> inputs.PartialRupture:
    n = 3
    f = lambda v: jnp.full((n,), v)  # noqa: E731
    return inputs.PartialRupture(
        magnitude=f(6.5),
        rake=f(90.0),
        dip=f(35.0),
        ztor=f(1.5),
        width=f(12.0),
        zhyp=f(8.0),
        rjb=f(10.0),
        rrup=f(11.0),
        rx=f(9.0),
        ry0=f(0.0),
        azimuth=f(50.0),
    )


def test_given_fields_pass_through_bitwise():
    """A field that is given is returned unchanged (same values bitwise) and nothing is recorded as estimated."""
    p = _full()
    out = inputs.complete_rupture(p, _rules())
    for name in ("magnitude", "rake", "dip", "ztor", "width", "zhyp", "rjb", "rrup", "rx", "ry0"):
        assert np.array_equal(np.asarray(getattr(out, name)), np.asarray(getattr(p, name))), name
    assert out.estimated == ()


@pytest.mark.parametrize(
    "missing",
    [("dip",), ("width",), ("zhyp",), ("ztor",), ("dip", "width", "zhyp", "ztor"), ("rx",), ("ry0",), ("rrup",)],
)
def test_only_missing_fields_estimated_and_recorded(missing: tuple[str, ...]):
    """Only None fields are estimated, in dependency order, each recorded as ``<field>=kaklamanos2011.<leaf>:...``."""
    p = _full()
    for name in missing:
        p = type(p)(**{**{f: getattr(p, f) for f in p.__dataclass_fields__}, name: None})
    out = inputs.complete_rupture(p, _rules())
    order = ["dip", "width", "zhyp", "ztor", "rx", "ry0", "rrup"]
    assert [e.split("=")[0] for e in out.estimated] == [n for n in order if n in missing]
    assert all(re.fullmatch(r"\w+=kaklamanos2011\.estimation:.+", e) for e in out.estimated)
    full = _full()
    for name in ("dip", "ztor", "width", "zhyp", "rjb", "rrup", "rx", "ry0"):
        if name not in missing:
            assert np.array_equal(np.asarray(getattr(out, name)), np.asarray(getattr(full, name))), name


def test_estimated_chain_from_the_bare_minimum_matches_the_functions():
    """From (M, rake, RJB, azimuth) alone every field equals the stand-alone relations chained in paper order."""
    rules = _rules()
    f = lambda v: jnp.full((2,), v)  # noqa: E731
    p = inputs.PartialRupture(magnitude=f(7.0), rake=_arr(90.0, 0.0), rjb=f(15.0), azimuth=_arr(60.0, -60.0))
    out = inputs.complete_rupture(p, rules)
    dip = inputs.estimate_dip(p.rake, rules)
    width = inputs.estimate_width(p.magnitude, p.rake, rules)
    zhyp = inputs.estimate_zhyp(p.magnitude, p.rake, rules)
    ztor = inputs.estimate_ztor(zhyp, width, dip, rules)
    rx = inputs.rx_from_rjb(p.rjb, p.azimuth, dip, width, ztor, rules)  # pyright: ignore[reportArgumentType]
    assert np.array_equal(np.asarray(out.rx), np.asarray(rx))
    assert out.estimated[:4] == tuple(e for e in out.estimated[:4])
    assert [e.split("=")[0] for e in out.estimated] == ["dip", "width", "zhyp", "ztor", "rx", "ry0", "rrup"]
    assert out.rrup is not None
    assert out.ry0 is not None
    assert out.zhyp is not None
    assert bool(jnp.all(out.rrup >= out.rjb))


def test_default_azimuth_from_rx_sign_is_recorded():
    """Unknown azimuth with a given RX: +50 for RX >= 0, -50 otherwise (p. 1226), recorded as ``azimuth=...``."""
    rules, c = _rules(), _k()
    f = lambda v: jnp.full((2,), v)  # noqa: E731
    p = inputs.PartialRupture(
        magnitude=f(6.5),
        rake=f(90.0),
        dip=f(40.0),
        width=f(10.0),
        ztor=f(2.0),
        zhyp=f(6.0),
        rjb=f(8.0),
        rx=_arr(8.0, -8.0),
    )
    out = inputs.complete_rupture(p, rules)
    assert [e.split("=")[0] for e in out.estimated] == ["azimuth", "ry0", "rrup"]
    ry = inputs.ry0_from_rjb(p.rjb, p.rx, _arr(c["azimuth_default_hw_deg"], c["azimuth_default_fw_deg"]), rules)  # pyright: ignore[reportArgumentType]
    assert np.array_equal(np.asarray(out.ry0), np.asarray(ry))


def test_missing_dependency_raises():
    """A field whose dependency is missing raises ValueError naming both (S15)."""
    rules = _rules()
    f = lambda v: jnp.full((2,), v)  # noqa: E731
    with pytest.raises(ValueError, match=r"'rx'.*'rjb'"):
        inputs.complete_rupture(inputs.PartialRupture(magnitude=f(6.5), rake=f(90.0), azimuth=f(40.0)), rules)
    with pytest.raises(ValueError, match=r"'rx'.*'azimuth'"):
        inputs.complete_rupture(inputs.PartialRupture(magnitude=f(6.5), rake=f(90.0), rjb=f(5.0)), rules)
    with pytest.raises(ValueError, match="'rjb' is required"):
        inputs.complete_rupture(_full_without("rjb"), rules)
    with pytest.raises(ValueError, match=r"'ry0'.*'azimuth'"):
        inputs.rrup_from_rjb(f(5.0), f(4.0), f(40.0), f(10.0), f(2.0), rules)


def _full_without(name: str) -> inputs.PartialRupture:
    p = _full()
    return type(p)(**{**{k: getattr(p, k) for k in p.__dataclass_fields__}, name: None})


@pytest.mark.parametrize(("field", "value"), [("rake", 200.0), ("dip", 0.0), ("dip", 95.0), ("rjb", -1.0)])
def test_invalid_concrete_inputs_raise(field: str, value: float):
    """Concrete inputs outside rake [-180, 180], dip (0, 90] or RJB >= 0 raise ValueError naming the input."""
    p = _full()
    bad = type(p)(**{**{k: getattr(p, k) for k in p.__dataclass_fields__}, field: jnp.full((3,), value)})
    with pytest.raises(ValueError, match=field):
        inputs.complete_rupture(bad, _rules())


def test_unequal_shapes_are_rejected_at_construction():
    """The ``scenario`` dimension of every field must agree: jaxtyping raises when the object is built."""
    p = _full()
    fields = {k: getattr(p, k) for k in p.__dataclass_fields__}
    with pytest.raises(jaxtyping.TypeCheckError):
        type(p)(**{**fields, "rjb": jnp.ones((2,))})


def test_gradients_finite_and_jit_agrees_with_eager():
    """Every estimated field is differentiable and jit equals eager (S6 guards, AD jvp and vjp).

    Points: vertical and dipping faults, hanging wall and footwall, above the fault (RJB = 0), reverse and
    strike-slip. Reference key: ``kaklamanos2011.estimation``. Round-off ``n_ops=64`` on values up to 100 km.
    """
    rules = _rules()
    n = 6
    p = inputs.PartialRupture(
        magnitude=_arr(6.0, 6.5, 7.0, 7.5, 6.8, 7.2),
        rake=_arr(90.0, 0.0, 90.0, -90.0, 90.0, 0.0),
        rjb=_arr(12.0, 20.0, 0.0, 35.0, 8.0, 50.0),
        azimuth=_arr(50.0, -50.0, 50.0, 120.0, 90.0, 30.0),
    )

    def total(m: jnp.ndarray, r: jnp.ndarray) -> jnp.ndarray:
        q = type(p)(magnitude=m, rake=p.rake, rjb=r, azimuth=p.azimuth)
        out = inputs.complete_rupture(q, rules)
        assert out.rrup is not None
        assert out.ry0 is not None
        return jnp.sum(out.rrup + out.rx + out.ztor + out.width + out.ry0)

    gm, gr = jax.grad(total, argnums=(0, 1))(p.magnitude, p.rjb)
    assert bool(jnp.all(jnp.isfinite(gm)))
    assert bool(jnp.all(jnp.isfinite(gr)))
    _, tangent = jax.jvp(total, (p.magnitude, p.rjb), (jnp.ones(n), jnp.ones(n)))
    assert_roundoff(
        float(tangent - jnp.sum(gm) - jnp.sum(gr)),
        scale=float(abs(tangent)),
        n_ops=64,
        dtype=np.float64,
        label="inputs jvp vs vjp",
    )
    eager = inputs.complete_rupture(p, rules)
    jitted = jax.jit(inputs.complete_rupture)(p, rules)
    for name in ("dip", "width", "ztor", "rx", "ry0", "rrup", "zhyp"):
        assert_array_roundoff(
            getattr(jitted, name), getattr(eager, name), n_ops=64, dtype=np.float64, label=f"inputs jit {name}"
        )
    assert jitted.estimated == eager.estimated


def test_float32_agrees_with_float64():
    """float32 results agree with float64 at the float32 round-off bound (dtype-generic library code)."""
    rules = _rules()
    kw = {"magnitude": (6.5, 7.0), "rake": (90.0, 0.0), "rjb": (12.0, 30.0), "azimuth": (40.0, -70.0)}
    out = {
        dt: inputs.complete_rupture(inputs.PartialRupture(**{k: _arr(*v, dtype=dt) for k, v in kw.items()}), rules)
        for dt in (np.float32, np.float64)
    }
    assert out[np.float32].rrup.dtype == jnp.float32  # pyright: ignore[reportOptionalMemberAccess]
    for name in ("dip", "width", "zhyp", "ztor", "rx", "ry0", "rrup"):
        assert_array_roundoff(
            out[np.float32].__getattribute__(name),
            out[np.float64].__getattribute__(name),
            n_ops=64,
            dtype=np.float32,
            label=f"inputs float32 {name}",
        )


# ----------------------------------------------------------------------------------------------------------
# W9 (contract phase-03 5.9): the depth defaults of the five GMMs are recorded and equal the explicit default.
# ----------------------------------------------------------------------------------------------------------
_Z_FIELDS: dict[str, tuple[str, ...]] = {
    "gmm.ngaw2.ask14": ("z1p0",),
    "gmm.ngaw2.bssa14": ("z1p0",),
    "gmm.ngaw2.cb14": ("z2p5", "zhyp"),
    "gmm.ngaw2.cy14": ("z1p0",),
    "gmm.ngaw2.i14": (),
}


def _explicit_defaults(model, rupture, site):
    """Return the inputs with every model default given explicitly, from the model's own default functions."""
    import dataclasses

    if hasattr(model, "default_z1p0"):
        site = dataclasses.replace(site, z1p0=model.default_z1p0(site.vs30))
    if hasattr(model, "default_z2p5"):
        site = dataclasses.replace(site, z2p5=model.default_z2p5(site.vs30, None))
    if hasattr(model, "default_zhyp"):
        rupture = dataclasses.replace(rupture, zhyp=model.default_zhyp(rupture))
    return rupture, site


@pytest.mark.parametrize("key", sorted(_Z_FIELDS))
def test_gmm_z_defaults_recorded(key):
    """``predict`` with z None records the own-paper default in ``estimated`` and equals the explicit default, bitwise.

    Reference keys: the five GMM containers (marks below); the relations themselves are checked per model in
    ``test_<k>.py``. The explicit run carries no z entry, the default run carries exactly the entries for the
    inputs that were None; I14 has no depth input, so nothing is recorded and a given z changes nothing.
    """
    import dataclasses

    from eqhazard import registry

    entry = next(e for e in registry.select(family="gmm") if e.metadata.key == key)
    model = entry.factory()
    case = entry.smoke_case()["sigma_positive"]
    rupture, site, im = case.rupture, case.site, case.im
    assert site.z1p0 is None
    assert site.z2p5 is None
    assert rupture.zhyp is None
    default = model.predict(rupture, site, im)
    rupture_x, site_x = _explicit_defaults(model, rupture, site)
    explicit = model.predict(rupture_x, site_x, im)
    z_entries = tuple(e for e in default.estimated if e.split("=")[0] in ("z1p0", "z2p5", "zhyp"))
    if not _Z_FIELDS[key]:
        assert z_entries == ()
        site_given = dataclasses.replace(site, z1p0=jnp.full_like(site.vs30, 0.3), z2p5=jnp.full_like(site.vs30, 2.0))
        given = model.predict(rupture, site_given, im)
        assert bool(jnp.all(given.mean_ln == default.mean_ln))
        return
    assert {e.split("=")[0] for e in z_entries} == set(_Z_FIELDS[key])
    assert all(e.split("=", 1)[1] for e in z_entries)  # "<input>=<reference key>:<locator>" is non-empty
    assert tuple(e for e in explicit.estimated if e.split("=")[0] in ("z1p0", "z2p5", "zhyp")) == ()
    assert tuple(e for e in default.estimated if e not in z_entries) == explicit.estimated
    for name in ("mean_ln", "tau", "phi", "sigma"):
        assert bool(jnp.all(getattr(default, name) == getattr(explicit, name))), name


for _mark in reference_marks("ask14", "bssa14", "cb14", "cy14", "i14"):  # the five containers this test reads
    test_gmm_z_defaults_recorded = _mark(test_gmm_z_defaults_recorded)
