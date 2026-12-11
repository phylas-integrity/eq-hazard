"""Unit tests of ``eqhazard.gmm.cb14`` (contract phase-03 section 5.1; PEER 2013/06, registry key cb14)."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core import units
from eqhazard.core.interfaces import IMSpec, RuptureContext, SiteContext
from eqhazard.gmm import cb14
from eqhazard.gmm.base import load_constants, load_table, sum_terms
from eqhazard.testing.provenance import reference
from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol

pytestmark = [pytest.mark.unit, *reference_marks("cb14")]


def test_cb14_columns_match_registry_header():
    """Contract 2.3, R23: COLUMNS equals the coeffs header (44 names); a renamed column is rejected."""
    model = cb14.CB14.from_registry()
    assert len(cb14.COLUMNS) == 44
    assert model.table.columns == cb14.COLUMNS
    assert len(cb14.CONSTANTS) == len(model.constants) == 63
    bad = (*cb14.COLUMNS[:-1], "renamed")
    with pytest.raises(ValueError, match="differs"):
        load_table("cb14.coeffs", bad, period_column="T_s")


def test_cb14_pga_pgv_rows_by_code():
    """S5, R21: PGA (code 0) and PGV (code -1) rows are split off bitwise; 21 sorted positive periods remain."""
    t = cb14.CB14.from_registry().table
    data = np.asarray(reference("cb14.coeffs").value, dtype=float)
    assert data.shape == (23, 44)
    assert np.array_equal(np.asarray(t.pga), data[data[:, 0] == 0][0])
    assert np.array_equal(np.asarray(t.pgv), data[data[:, 0] == -1][0])
    assert t.periods.shape == (21,)
    assert bool(np.all(np.diff(np.asarray(t.periods)) > 0))


# ---------------------------------------------------------------------------------------------------------
# Helpers: an independent NumPy transcription of the quoted equations (3.1) to (3.32), written from the
# docstring of eqhazard.gmm.cb14 and sharing no code with it. Coefficients and constants via the registry.
# ---------------------------------------------------------------------------------------------------------
K = load_constants("cb14.constants", cb14.CONSTANTS)
DATA = np.asarray(reference("cb14.coeffs").value, dtype=float)
ROWS = {float(r[0]): dict(zip(cb14.COLUMNS, r.tolist(), strict=True)) for r in DATA}
SHIFT = units.ln_acceleration_shift("g", "m/s^2")
DAMPING = jnp.asarray(units.convert_dimensionless(K["damping_pct"], "%", "1"))
DC20 = {"global": "Dc20_CA", "japan": "Dc20_JP", "italy": "Dc20_JP", "china": "Dc20_CH"}
PERIODS = [t for t in sorted(ROWS) if t > 0]
BASE = {
    "M": 6.5, "rake": 90.0, "dip": 45.0, "ztor": 2.0, "W": 15.0, "rjb": 10.0, "rrup": 14.0, "rx": 12.0,
    "zhyp": 9.0, "vs30": 300.0, "z25": 2.0,
}  # fmt: skip


def _core(c, p, region, a1100):
    """Return the nine terms of (3.1) (g) from the row dict ``c`` for the scenario dict ``p``."""
    m, sj = p["M"], 1.0 if region == "japan" else 0.0
    t = {}
    t["f_mag"] = (
        c["c0"]
        + c["c1"] * m
        + c["c2"] * max(m - 4.5, 0) * (m > 4.5)
        + c["c3"] * max(m - 5.5, 0)
        + c["c4"] * max(m - 6.5, 0)
    )
    t["f_dis"] = (c["c5"] + c["c6"] * m) * np.log(np.sqrt(p["rrup"] ** 2 + c["c7"] ** 2))
    frv, fnm = float(30 < p["rake"] < 150), float(-150 < p["rake"] < -30)
    t["f_flt"] = (c["c8"] * frv + c["c9"] * fnm) * min(max(m - 4.5, 0), 1)
    d = np.deg2rad(p["dip"])
    r1, r2 = p["W"] * np.cos(d), 62 * m - 350
    f1 = c["h1"] + c["h2"] * p["rx"] / r1 + c["h3"] * (p["rx"] / r1) ** 2
    u = (p["rx"] - r1) / (r2 - r1)
    f2 = c["h4"] + c["h5"] * u + c["h6"] * u**2
    frx = 0.0 if p["rx"] < 0 else (f1 if p["rx"] < r1 else max(f2, 0))
    frr = 1.0 if p["rrup"] == 0 else (p["rrup"] - p["rjb"]) / p["rrup"]
    fm = 0.0 if m <= 5.5 else ((m - 5.5) if m <= 6.5 else 1) * (1 + c["a2"] * (m - 6.5))
    fz = 1 - 0.06 * p["ztor"] if p["ztor"] < 16.66 else 0.0
    fd = (90 - p["dip"]) / 45
    t["f_hng"] = c["c10"] * frx * frr * fm * fz * fd if p["dip"] < 90 else 0.0
    k1, k2, cc, n = c["k1"], c["k2"], c["c"], c["n"]
    v = p["vs30"]
    if v <= k1:
        fs = c["c11"] * np.log(v / k1) + k2 * (np.log(a1100 + cc * (v / k1) ** n) - np.log(a1100 + cc))
    else:
        fs = (c["c11"] + k2 * n) * np.log(v / k1)
    if sj:
        fs += (
            ((c["c12"] + k2 * n) * (np.log(v / k1) - np.log(200 / k1)))
            if v <= 200
            else (c["c13"] + k2 * n) * np.log(v / k1)
        )
    t["f_site"] = fs
    z = p["z25"]
    t["f_sed"] = (
        (c["c14"] + c["c15"] * sj) * (z - 1)
        if z <= 1
        else (0.0 if z <= 3 else c["c16"] * c["k3"] * np.exp(-0.75) * (1 - np.exp(-0.25 * (z - 3))))
    )
    zh = p["zhyp"]
    fh = 0.0 if zh <= 7 else (zh - 7 if zh <= 20 else 13.0)
    fhm = c["c17"] if m <= 5.5 else (c["c17"] + (c["c18"] - c["c17"]) * (m - 5.5) if m <= 6.5 else c["c18"])
    t["f_hyp"] = fh * fhm
    t["f_dip"] = c["c19"] * p["dip"] if m <= 4.5 else (c["c19"] * (5.5 - m) * p["dip"] if m <= 5.5 else 0.0)
    t["f_atn"] = (c["c20"] + c[DC20[region]]) * (p["rrup"] - 80) if p["rrup"] > 80 else 0.0
    return t


def reference_model(T, p, region="global"):
    """Return (ln Y in g, tau, phi) of the quoted equations for period code ``T`` (0 = PGA)."""
    c, pga = ROWS[T], ROWS[0.0]
    ref = dict(
        p,
        vs30=K["A1100_vs30"],
        z25=np.exp(7.089 - 1.144 * np.log(K["A1100_vs30"]))
        if region != "japan"
        else np.exp(5.359 - 1.102 * np.log(K["A1100_vs30"])),
    )
    a1100 = np.exp(sum(_core(pga, ref, region, 1.0).values()))
    ln_y = sum(_core(c, p, region, a1100).values())
    if 0 < T < 0.25:
        ln_y = max(ln_y, sum(_core(pga, p, region, a1100).values()))
    m = p["M"]

    def spread(r, a, b):
        return r[a] if m <= 4.5 else (r[b] + (r[a] - r[b]) * (5.5 - m) if m < 5.5 else r[b])

    ty, tp, fy, fp = spread(c, "t1", "t2"), spread(pga, "t1", "t2"), spread(c, "f1", "f2"), spread(pga, "f1", "f2")
    v, k1 = p["vs30"], c["k1"]
    alpha = c["k2"] * a1100 * (1 / (a1100 + c["c"] * (v / k1) ** c["n"]) - 1 / (a1100 + c["c"])) if v < k1 else 0.0
    rho, af = c["rlnPGA_lnY"], c["flnAF"]
    fyb, fpb = np.sqrt(fy**2 - af**2), np.sqrt(fp**2 - pga["flnAF"] ** 2)
    tau = np.sqrt(ty**2 + alpha**2 * tp**2 + 2 * alpha * rho * ty * tp)
    phi = np.sqrt(fyb**2 + af**2 + alpha**2 * fpb**2 + 2 * alpha * rho * fyb * fpb)
    return ln_y, tau, phi


def make(p, dtype=jnp.float64, *, zhyp=True, z25=True, vs30=None):
    """Build (rupture, site) from the scenario dict (lists allowed)."""
    a = lambda x: jnp.atleast_1d(jnp.asarray(x, dtype=dtype))  # noqa: E731
    r = RuptureContext(
        a(p["M"]),
        a(p["rake"]),
        a(p["dip"]),
        a(p["ztor"]),
        a(p["W"]),
        a(p["rjb"]),
        a(p["rrup"]),
        a(p["rx"]),
        zhyp=a(p["zhyp"]) if zhyp else None,
    )
    s = SiteContext(a(p["vs30"] if vs30 is None else vs30), z2p5=a(p["z25"]) if z25 else None)
    return r, s


def im_of(periods):
    """Return an IMSpec at ``periods`` with the model damping."""
    return IMSpec(jnp.asarray(periods, dtype=jnp.float64), DAMPING)


SCENARIOS = [
    BASE,
    dict(BASE, M=5.0, rake=-90.0, dip=60.0, vs30=760.0, rrup=60.0, rjb=60.0, rx=-60.0),
    dict(BASE, M=7.5, rake=0.0, dip=90.0, vs30=180.0, rrup=150.0, rjb=150.0, rx=-5.0, z25=4.0, zhyp=22.0),
    dict(BASE, M=4.0, vs30=1200.0, z25=0.5, zhyp=5.0, rrup=250.0, rjb=250.0, rx=250.0),
    dict(BASE, M=6.0, vs30=150.0, rx=3.0, rjb=5.0, rrup=7.0, ztor=20.0),
]


def _scale(model, r, s, im):
    """Return ``sum |terms|`` of the model's own term dict (Higham 2002 sizing)."""
    return float(sum(jnp.max(jnp.abs(v)) for v in model.terms(r, s, im).values()))


def test_cb14_terms_sum_to_mean_ln():
    """S2: ``mean_ln - ln g shift == sum_terms(terms)`` to round-off (n_ops 4) at tabulated and interpolated periods."""
    model = cb14.CB14.from_registry()
    r, s = make({k: [v] * 3 if k != "M" else [5.0, 6.5, 7.5] for k, v in BASE.items()})
    im = im_of([0.0, 0.1, 0.17, 0.2, 0.9, 3.0])
    pred = model.predict(r, s, im)
    total = sum_terms(model.terms(r, s, im), cb14.CB14.TERM_ORDER)
    # mean_ln = total + shift is one rounded addition; subtracting the shift back is exact to one more rounding
    assert_array_roundoff(
        pred.mean_ln - SHIFT, total, n_ops=4, dtype="float64", label="cb14 mean_ln - shift vs sum_terms"
    )
    assert tuple(model.terms(r, s, im)) == (
        "f_mag",
        "f_dis",
        "f_flt",
        "f_hng",
        "f_site",
        "f_sed",
        "f_hyp",
        "f_dip",
        "f_atn",
        "f_pga_floor",
    )


@pytest.mark.parametrize("region", ["global", "japan", "china"])
def test_cb14_matches_independent_equations(region):
    """(3.1) to (3.32): ln Y, tau, phi equal the independent NumPy transcription at every tabulated period, float64."""
    model = cb14.CB14.from_registry(region)
    worst = 0.0
    periods = [0.0, *PERIODS]
    for p in SCENARIOS:
        r, s = make(p)
        im = im_of(periods)
        pred = model.predict(r, s, im)
        terms = model.terms(r, s, im)
        for j, T in enumerate(periods):
            ln_y, tau, phi = reference_model(T, p, region)
            scale = float(sum(jnp.abs(v[0, j]) for v in terms.values()))
            for got, want, lab in (
                (pred.mean_ln[0, j] - SHIFT, ln_y, "lnY"),
                (pred.tau[0, j], tau, "tau"),
                (pred.phi[0, j], phi, "phi"),
            ):
                assert_roundoff(
                    float(got) - float(want),
                    scale=scale,
                    n_ops=160,
                    dtype="float64",
                    label=f"cb14 {region} {lab} T={T}",
                )
                worst = max(worst, abs(float(got) - float(want)))
    assert worst < 1e-10


def test_cb14_exact_at_tabulated_periods():
    """S5: at a tabulated period the result is the direct row evaluation (w = 0 or 1), bitwise."""
    model = cb14.CB14.from_registry()
    r, s = make(BASE)
    for i, T in enumerate(PERIODS):
        pred = model.predict(r, s, im_of([T]))
        row = model.table.rows[i : i + 1]
        ev = model._evaluate(row, r, s, im_of([T]))  # pyright: ignore[reportPrivateUsage]
        direct = sum_terms(ev.terms, cb14.CB14.TERM_ORDER) + SHIFT
        assert np.array_equal(np.asarray(pred.mean_ln), np.asarray(direct))
        assert np.array_equal(np.asarray(pred.tau), np.asarray(ev.tau))


def _lerp_ln(model, r, s, t_lo, t_hi, t):
    """Independent ln-ln (log-period) interpolation of two direct predictions, in NumPy float64."""
    lo = np.asarray(model.predict(r, s, im_of([t_lo])).mean_ln)[:, 0]
    hi = np.asarray(model.predict(r, s, im_of([t_hi])).mean_ln)[:, 0]
    w = (np.log(t) - np.log(t_lo)) / (np.log(t_hi) - np.log(t_lo))
    w_lin = (t - t_lo) / (t_hi - t_lo)
    return (1 - w) * lo + w * hi, (1 - w_lin) * lo + w_lin * hi, max(np.abs(lo).max(), np.abs(hi).max())


def test_cb14_interpolation_matches_independent_loglog():
    """S5 and 4.2: between tabulated periods ln Y is linear in ln T of the bracketing direct predictions."""
    model = cb14.CB14.from_registry()
    r, s = make({k: [v] * 2 for k, v in BASE.items()})
    gaps = []
    for target in (0.2, 1.0, 3.0):
        i = PERIODS.index(target)
        for lo, hi in ((PERIODS[i - 1], PERIODS[i]), (PERIODS[i], PERIODS[i + 1])):
            t = float(np.sqrt(lo * hi))
            want, linear, scale = _lerp_ln(model, r, s, lo, hi, t)
            got = np.asarray(model.predict(r, s, im_of([t])).mean_ln)[:, 0]
            assert_roundoff(
                float(np.abs(got - want).max()), scale=scale, n_ops=8, dtype="float64", label=f"cb14 loglog T={t}"
            )
            gaps.append(float(np.abs(linear - want).max()) / roundoff_atol(8, scale, "float64"))
    # a linear-in-T implementation would differ by more than the tolerance on at least one period
    assert max(gaps) > 1.0


def _bump(x):
    return np.nextafter(x, np.inf)


def test_cb14_continuity_at_hinges():
    """(3.2) to (3.25): ln Y is continuous at every magnitude, distance, depth and Vs30 hinge (one ulp across)."""
    p0 = dict(BASE, rrup=60.0, rjb=55.0, rx=20.0)
    k1 = ROWS[1.0]["k1"]
    cases = [
        ("M", K["f_mag_hinge_1"], "global"), ("M", K["f_mag_hinge_2"], "global"), ("M", K["f_mag_hinge_3"], "global"),
        ("M", K["f_hyp_M_hinge_1"], "global"), ("M", K["f_hng_M_hinge_1"], "global"),
        ("rrup", K["f_atn_distance_hinge"], "global"),
        ("zhyp", K["f_hyp_Zhyp_hinge_1"], "global"), ("zhyp", K["f_hyp_Zhyp_hinge_2"], "global"),
        ("z25", K["f_sed_Z25_hinge_1"], "global"), ("z25", K["f_sed_Z25_hinge_2"], "global"),
        ("vs30", k1, "global"),
    ]  # fmt: skip
    for name, x, region in cases:
        model = cb14.CB14.from_registry(region)
        pts = []
        for v in (x, _bump(x)):
            p = dict(p0, **{name: v})
            if name == "rrup":
                p["rjb"] = v
            pts.append(make(p))
        a = model.predict(*pts[0], im_of([1.0])).mean_ln
        b = model.predict(*pts[1], im_of([1.0])).mean_ln
        scale = _scale_of(model, pts[0], 1.0)
        assert_roundoff(
            float(jnp.abs(a - b).max()), scale=scale, n_ops=160, dtype="float64", label=f"cb14 continuity {name}={x}"
        )
        kinks = model.kinks(*pts[0], im_of([1.0]))
        assert any(float(jnp.abs(v).min()) == 0.0 for v in kinks.values()), name


def _scale_of(model, rs, t):
    return float(sum(jnp.abs(v).max() for v in model.terms(*rs, im_of([t])).values()))


def test_cb14_japan_vs30_hinge_is_a_declared_jump():
    """(3.19) as the workbook evaluates it: f_site,J jumps at Vs30 = 200 (agrees with pygmm 0.9.1 on both sides)."""
    model = cb14.CB14.from_registry("japan")
    lo, hi = (make(dict(BASE, vs30=v)) for v in (K["japan_vs30_hinge"], _bump(K["japan_vs30_hinge"])))
    jump = float(jnp.abs(model.predict(*hi, im_of([1.0])).mean_ln - model.predict(*lo, im_of([1.0])).mean_ln).max())
    k1 = ROWS[1.0]["k1"]
    want = abs((ROWS[1.0]["c13"] + ROWS[1.0]["k2"] * ROWS[1.0]["n"]) * np.log(K["japan_vs30_hinge"] / k1))
    assert_roundoff(jump - want, scale=want, n_ops=160, dtype="float64", label="cb14 japan jump")
    assert any("japan_vs30_hinge" in e and "discontinuity" in e for e in cb14.CB14.metadata.non_smooth)


def test_cb14_hanging_wall_term_vanishes_where_paper_says():
    """(3.8), (3.14), (3.15), (3.16), (3.13): f_hng = 0 on the footwall, M <= 5.5, Ztor >= 16.66, dip 90, Rrup = Rjb."""
    model = cb14.CB14.from_registry()
    live = float(model.terms(*make(BASE), im_of([1.0]))["f_hng"][0, 0])
    assert live != 0.0
    for change in (
        {"rx": -1.0},
        {"M": K["f_hng_M_hinge_1"]},
        {"ztor": K["f_hng_Z_cutoff"]},
        {"dip": K["f_hng_dip_1"]},
        {"rjb": BASE["rrup"]},
    ):
        f = model.terms(*make(dict(BASE, **change)), im_of([0.2, 1.0]))["f_hng"]
        assert float(jnp.abs(f).max()) == 0.0, change


def test_cb14_z_default_follows_own_relation_and_is_recorded():
    """(6.9), (6.10), (6.12), (6.13), (6.3) to (6.5): defaults equal the test's own evaluation and are recorded."""
    for region in ("global", "japan"):
        model = cb14.CB14.from_registry(region)
        jp = region == "japan"
        r, s = make(BASE, z25=False, zhyp=False)
        pred = model.predict(r, s, im_of([1.0]))
        z25 = model.default_z2p5(s.vs30)
        zh = model.default_zhyp(r)
        a, b = (
            (K["default_Z25_vs30_JP_1"], K["default_Z25_vs30_JP_2"])
            if jp
            else (K["default_Z25_vs30_CA_1"], K["default_Z25_vs30_CA_2"])
        )
        assert_roundoff(
            float(z25[0]) - np.exp(a + b * np.log(BASE["vs30"])),
            scale=float(z25[0]),
            n_ops=8,
            dtype="float64",
            label="cb14 z2.5(vs30)",
        )
        f_m = (
            K["default_dZ_M_1"] + K["default_dZ_M_2"] * BASE["M"]
            if BASE["M"] < K["default_dZ_M_hinge"]
            else K["default_dZ_M_const"]
        )
        f_d = (
            K["default_dZ_dip_slope"] * (BASE["dip"] - K["default_dZ_dip_hinge"])
            if BASE["dip"] <= K["default_dZ_dip_hinge"]
            else 0.0
        )
        cap = np.log(K["default_dZ_frac"] * BASE["W"] * np.sin(np.deg2rad(BASE["dip"])))
        want = BASE["ztor"] + np.exp(min(f_m + f_d, cap))
        assert_roundoff(float(zh[0]) - want, scale=want, n_ops=16, dtype="float64", label="cb14 zhyp default")
        explicit = model.predict(
            *make(BASE, z25=False, zhyp=False, vs30=None)[:1], dataclasses.replace(s, z2p5=z25), im_of([1.0])
        )
        assert pred.estimated != explicit.estimated
        r2 = dataclasses.replace(r, zhyp=zh)
        s2 = dataclasses.replace(s, z2p5=z25)
        both = model.predict(r2, s2, im_of([1.0]))
        assert np.array_equal(np.asarray(pred.mean_ln), np.asarray(both.mean_ln))
        assert both.estimated == ()
        assert len(pred.estimated) == 2
        assert all("=cb14.constants:" in e for e in pred.estimated)
    # with Z1.0 given and Z2.5 unknown the Z1.0 relation (6.12, 6.13) is used and recorded
    model = cb14.CB14.from_registry()
    r, s = make(BASE, z25=False)
    s = dataclasses.replace(s, z1p0=jnp.asarray([0.3]))
    z = model.default_z2p5(s.vs30, s.z1p0)
    assert_roundoff(
        float(z[0]) - (K["default_Z25_Z10_CA_1"] + K["default_Z25_Z10_CA_2"] * 0.3),
        scale=float(z[0]),
        n_ops=4,
        dtype="float64",
        label="cb14 z2.5(z1.0)",
    )
    assert "6.12" in model.predict(r, s, im_of([1.0])).estimated[0]


def test_cb14_sigma_magnitude_dependence():
    """(3.27), (3.28): on a linear site (Vs30 >= k1) tau and phi equal the row values, linear between hinges."""
    model = cb14.CB14.from_registry()
    mags = [4.0, K["sigma_M_hinge_1"], 5.0, K["sigma_M_hinge_2"], 6.5]
    r, s = make({k: [v] * len(mags) if k != "M" else mags for k, v in BASE.items()}, vs30=[1500.0] * len(mags))
    pred = model.predict(r, s, im_of([0.0, 0.3, 3.0]))
    for j, T in enumerate((0.0, 0.3, 3.0)):
        c = ROWS[T]
        for i, m in enumerate(mags):
            want_t = c["t1"] if m <= 4.5 else (c["t2"] if m >= 5.5 else c["t2"] + (c["t1"] - c["t2"]) * (5.5 - m))
            want_f = c["f1"] if m <= 4.5 else (c["f2"] if m >= 5.5 else c["f2"] + (c["f1"] - c["f2"]) * (5.5 - m))
            assert_roundoff(
                float(pred.tau[i, j]) - want_t, scale=want_t, n_ops=8, dtype="float64", label=f"cb14 tau M={m} T={T}"
            )
            assert_roundoff(
                float(pred.phi[i, j]) - want_f, scale=want_f, n_ops=16, dtype="float64", label=f"cb14 phi M={m} T={T}"
            )


def test_cb14_reference_rock_recursion():
    """S4: the internal A1100 equals the PGA prediction at Vs30 = A1100_vs30 with the default Z2.5, bitwise."""
    for region in ("global", "japan"):
        model = cb14.CB14.from_registry(region)
        r, s = make({k: [v] * 3 for k, v in BASE.items()} | {"M": [5.0, 6.5, 7.5], "dip": [90.0, 45.0, 60.0]})
        ref_site = SiteContext(jnp.full_like(s.vs30, K["A1100_vs30"]))
        pga = im_of([0.0])
        total = sum_terms(model.terms(r, ref_site, pga), cb14.CB14.TERM_ORDER)
        assert np.array_equal(np.asarray(model.ln_rock_pga(r, s)), np.asarray(total[:, 0]))


def test_cb14_pga_floor():
    """(3.1): for 0 < T < 0.25 s PSA is never below PGA; the floor term is zero at T >= 0.25 s and where inactive."""
    model = cb14.CB14.from_registry()
    n = 40
    rrup = np.linspace(100.0, 300.0, n)
    p = {k: [v] * n for k, v in BASE.items()} | {
        "rrup": rrup,
        "rjb": rrup,
        "rx": rrup,
        "M": [4.0] * n,
        "vs30": [150.0] * n,
    }
    r, s = make(p)
    im = im_of([0.0, 0.05, 0.1, 0.25, 1.0])
    pred = model.predict(r, s, im)
    floor = np.asarray(model.terms(r, s, im)["f_pga_floor"])
    assert (floor[:, 1:3] > 0).any()
    assert (floor >= 0).all()
    assert not floor[:, [0, 3, 4]].any()
    pga = np.asarray(pred.mean_ln[:, 0])
    assert (np.asarray(pred.mean_ln[:, 1:3]) >= pga[:, None] - 1e-12).all()
    hit = floor[:, 1] > 0
    assert_array_roundoff(
        np.asarray(pred.mean_ln[:, 1])[hit], pga[hit], n_ops=160, dtype="float64", label="cb14 floor equals PGA"
    )


def test_cb14_gradients_finite_in_every_branch():
    """S6: grad of ln Y in M, Rrup and Vs30 is finite on every piecewise branch (dip 90, HW zones, defaults, floor)."""
    pts = [
        dict(BASE, dip=90.0, rx=-5.0), dict(BASE, rx=3.0), dict(BASE, rx=40.0), dict(BASE, rx=0.0),
        dict(BASE, M=4.0), dict(BASE, M=5.0), dict(BASE, M=6.0), dict(BASE, M=7.5),
        dict(BASE, ztor=20.0), dict(BASE, rrup=0.0, rjb=0.0), dict(BASE, rrup=150.0, rjb=140.0),
        dict(BASE, vs30=150.0), dict(BASE, vs30=1500.0), dict(BASE, z25=0.5), dict(BASE, z25=5.0),
        dict(BASE, zhyp=5.0), dict(BASE, zhyp=25.0), dict(BASE, M=4.0, rrup=250.0, rjb=250.0, rx=250.0, vs30=150.0),
    ]  # fmt: skip
    im = im_of([0.0, 0.05, 1.0, 10.0])
    for region in ("global", "japan"):
        model = cb14.CB14.from_registry(region)
        for p in pts:
            r, s = make(p)
            for z in (True, False):
                r, s = make(p, z25=z, zhyp=z)

                def f(m, rrup, v, r=r, s=s, model=model):
                    rr = dataclasses.replace(r, magnitude=m, rrup=rrup)
                    return model.predict(rr, dataclasses.replace(s, vs30=v), im).mean_ln.sum()

                g = jax.grad(f, argnums=(0, 1, 2))(r.magnitude, r.rrup, s.vs30)
                assert all(bool(jnp.all(jnp.isfinite(x))) for x in g), (region, p)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_cb14_dtype_jit_vmap_agree(dtype):
    """Jit equals eager and float32 equals float64 at round-off sized from the term magnitudes (n_ops 160)."""
    model = cb14.CB14.from_registry()
    r, s = make({k: [v] * 3 for k, v in BASE.items()} | {"M": [5.0, 6.5, 7.5]}, dtype)
    im = IMSpec(jnp.asarray([0.0, 0.3, 2.0], dtype=dtype), jnp.asarray(DAMPING, dtype=dtype))
    eager = model.predict(r, s, im)
    jitted = eqx.filter_jit(model.predict)(r, s, im)
    scale = float(sum(jnp.abs(v).max() for v in model.terms(r, s, im).values()))
    assert_array_roundoff(jitted.mean_ln, eager.mean_ln, n_ops=160, dtype=dtype, label="cb14 jit vs eager")
    assert eager.mean_ln.dtype == dtype
    r64, s64 = make({k: [v] * 3 for k, v in BASE.items()} | {"M": [5.0, 6.5, 7.5]})
    ref = model.predict(r64, s64, im_of([0.0, 0.3, 2.0]))
    assert_roundoff(
        float(jnp.abs(eager.mean_ln - ref.mean_ln).max()), scale=scale, n_ops=160, dtype=dtype, label="cb14 dtype"
    )
    mapped = jax.vmap(
        lambda m: model.predict(dataclasses.replace(r, magnitude=jnp.full_like(r.magnitude, m)), s, im).mean_ln
    )(jnp.asarray([5.0, 6.0], dtype=dtype))
    assert mapped.shape == (2, 3, 3)


def test_cb14_invalid_inputs_raise():
    """R2: component, IM kind, damping, period gap, region and every validity row's outside values raise ValueError."""
    model = cb14.CB14.from_registry()
    r, s = make(BASE)
    assert cb14.CB14.REQUIRED_INPUTS == ()  # zhyp and z2p5 have own-paper defaults; nothing else is optional
    with pytest.raises(ValueError, match="RotD50"):
        model.predict(r, s, IMSpec(jnp.asarray([1.0]), DAMPING, component="RotD100"))
    with pytest.raises(ValueError, match="PGV"):
        model.predict(r, s, IMSpec(jnp.asarray([0.0]), DAMPING, kind="PGV"))
    with pytest.raises(ValueError, match="damping"):
        model.predict(r, s, IMSpec(jnp.asarray([1.0]), jnp.asarray(0.1)))
    with pytest.raises(ValueError, match="period"):
        model.predict(r, s, im_of([0.005]))
    with pytest.raises(TypeError, match="region"):  # the Literal annotation is checked at call time
        cb14.CB14.from_registry("mars")  # pyright: ignore[reportArgumentType]
    names = {"magnitude": "M", "rrup": "rrup", "vs30": "vs30", "period": "T"}
    assert {v.name for v in model.metadata.validity} == set(names)
    for v in model.metadata.validity:
        d = 1e-6 * max(v.hi - v.lo, abs(v.hi))
        for x, ok in ((v.lo, True), (v.hi, True), (v.lo - d, False), (v.hi + d, False)):
            if v.name == "period":
                call = lambda x=x: model.predict(r, s, im_of([x]))  # noqa: E731
            else:
                p = dict(BASE, **{names[v.name]: x})
                if v.name == "rrup":
                    p["rjb"] = min(x, p["rjb"])
                call = lambda p=p: model.predict(*make(p), im_of([1.0]))  # noqa: E731
            if ok:
                call()
            elif (v.name == "rrup" and x < 0) or v.name != "rrup" or x > 0:
                with pytest.raises(ValueError, match=v.name):
                    call()
