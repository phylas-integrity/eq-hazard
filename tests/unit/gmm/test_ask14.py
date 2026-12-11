"""Unit tests of ``eqhazard.gmm.ask14`` (contract phase-03 5.1; report 2013/04 eqs. 4.1 to 4.24, 7.1 to 7.3).

Reference key: ``ask14`` (coefficients, constants, validity). Expected values are rebuilt from the registry
through ``load_constants`` and the table rows; nothing is typed.
"""

import dataclasses
import pathlib

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core import units
from eqhazard.core.interfaces import IMSpec, RuptureContext, SiteContext
from eqhazard.gmm import ask14 as mod
from eqhazard.gmm import base
from eqhazard.gmm.ask14 import ASK14
from eqhazard.testing import provenance as prov
from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import assert_roundoff, roundoff_atol

pytestmark = [pytest.mark.unit, *reference_marks("ask14")]

N_TERMS = len(ASK14.TERM_ORDER)
_f64 = jnp.float64


@pytest.fixture(scope="module")
def model():
    """Build the model from the registry."""
    return ASK14.from_registry()


@pytest.fixture(scope="module")
def K(model):
    """Return the constants leaf."""
    return model.constants


def scen(
    *,
    m=7.0,
    rrup=20.0,
    rx=-20.0,
    ry0=0.0,
    dip=None,
    rake=0.0,
    ztor=0.0,
    width=None,
    vs30=400.0,
    meas=True,
    z1=None,
    dtype=_f64,
    K=None,
):
    """One-scenario inputs; ``dip`` and ``width`` default to constants of the model (no typed numbers)."""
    dip = K["T1_3"] if dip is None else dip
    width = K["f6_1"] if width is None else width

    def o(x):
        return jnp.asarray([x], dtype)

    r = RuptureContext(o(m), o(rake), o(dip), o(ztor), o(width), o(abs(rx)), o(rrup), o(rx), ry0=o(ry0))
    s = SiteContext(o(vs30), None if z1 is None else o(z1), vs30_measured=jnp.asarray([meas]))
    return r, s


def im_at(periods, dtype=_f64, kind="SA"):
    """IMSpec at ``periods``."""
    return IMSpec(jnp.asarray(periods, dtype), jnp.zeros((), dtype), kind=kind)


def test_ask14_columns_match_registry_header(model):
    """Registry header: 46 names equal to COLUMNS (R23); constants header names 77 items. Key: ask14."""
    path = pathlib.Path(prov.PKG) / "references" / "data" / "ask14.coeffs.csv"
    header = next(line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("# columns:"))
    names = tuple(n.strip() for n in header[len("# columns:") :].split(","))
    assert len(names) == 46
    assert names == mod.COLUMNS == model.table.columns
    assert len(mod.CONSTANTS) == len(model.constants) == 77
    assert len(model.table.periods) == 22


def test_ask14_pga_pgv_rows_by_code(model):
    """PGA is the row coded 0 and PGV the row coded -1 (D5, R21), bitwise; positive periods sorted."""
    ref = np.asarray(prov.reference("ask14.coeffs").value, dtype=float)
    t = model.table
    code = ref[:, t.col("T_s")]
    assert np.array_equal(np.asarray(t.pga), ref[code == 0][0])
    assert np.array_equal(np.asarray(t.pgv), ref[code == -1][0])
    assert np.all(np.diff(np.asarray(t.periods)) > 0)
    assert t.pga_rule == "code_row"


def test_ask14_terms_sum_to_mean_ln(model, K):
    """S2: ``mean_ln - ln g shift`` is exactly ``sum_terms(terms, TERM_ORDER)`` at tabulated and other periods."""
    r, s = scen(m=6.5, rrup=15.0, rx=10.0, dip=K["T1_2"], rake=K["T1_3"], ztor=1.0, vs30=270.0, K=K)
    im = im_at([0.0, 0.2, 0.3, 1.0])
    p = model.predict(r, s, im)
    t = model.terms(r, s, im)
    assert set(t) == set(ASK14.TERM_ORDER)
    want = base.sum_terms(t, ASK14.TERM_ORDER) + units.ln_acceleration_shift("g", "m/s^2")
    assert np.array_equal(np.asarray(p.mean_ln), np.asarray(want))
    assert np.array_equal(np.asarray(p.sigma), np.asarray(base.total_sigma(p.tau, p.phi)))


def test_ask14_f1_f6_follow_quoted_equations(model, K):
    """Eqs. 4.2 to 4.4 and 4.16 rebuilt in NumPy from the table row at T = 1 s, three magnitude branches."""
    row = np.asarray(model.table.rows[list(np.asarray(model.table.periods)).index(1.0)])
    col = {n: row[model.table.col(n)] for n in model.table.columns}
    for mag in (K["M2"] - 1.0, 0.5 * (K["M2"] + col["M1"]), col["M1"] + 1.0):
        r, s = scen(m=mag, rrup=30.0, ztor=7.0, K=K)
        t = model.terms(r, s, im_at([1.0]))
        c4m = (
            col["c4"]
            if mag >= K["c4M_2"]
            else max(K["c4M_3"], col["c4"] - (col["c4"] - K["c4M_3"]) * (K["c4M_2"] - mag))
        )
        lnr = np.log(np.sqrt(30.0**2 + c4m**2))
        m1, m2 = col["M1"], K["M2"]
        if mag < m2:
            f1 = (
                col["a1"]
                + col["a4"] * (m2 - m1)
                + col["a8"] * (K["f1_ref"] - m2) ** 2
                + col["a6"] * (mag - m2)
                + K["a7"] * (mag - m2) ** 2
                + (col["a2"] + col["a3"] * (m2 - m1)) * lnr
                + col["a17"] * 30.0
            )
        else:
            a = col["a4"] if mag < m1 else col["a5"]
            f1 = (
                col["a1"]
                + a * (mag - m1)
                + col["a8"] * (K["f1_ref"] - mag) ** 2
                + (col["a2"] + col["a3"] * (mag - m1)) * lnr
                + col["a17"] * 30.0
            )
        assert_roundoff(float(t["f1"][0, 0]) - f1, scale=abs(f1) + 1.0, n_ops=64, dtype=_f64, label=f"ask14 f1 M={mag}")
        f6 = col["a15"] * min(7.0, K["f6_1"]) / K["f6_2"]
        assert_roundoff(float(t["f6"][0, 0]) - f6, scale=abs(f6) + 1.0, n_ops=8, dtype=_f64, label="ask14 f6")


def test_ask14_exact_at_tabulated_periods(model, K):
    """S5: at a tabulated period the result is the direct row evaluation, bitwise (w is 0 or 1)."""
    r, s = scen(m=6.0, rrup=12.0, rx=5.0, dip=K["T1_2"], rake=K["T1_3"], vs30=300.0, K=K)
    periods = np.asarray(model.table.periods)
    for i in (0, 7, 13, len(periods) - 1):
        p = model.predict(r, s, im_at([periods[i]]))
        ev = model.evaluate(model.table.rows[i : i + 1], r, s, im_at([periods[i]]))
        want = base.sum_terms(ev.terms, ASK14.TERM_ORDER) + units.ln_acceleration_shift("g", "m/s^2")
        assert np.array_equal(np.asarray(p.mean_ln), np.asarray(want))
        assert np.array_equal(np.asarray(p.tau), np.asarray(ev.tau))
    pga = model.predict(r, s, im_at([0.0]))
    ev = model.evaluate(model.table.pga[None, :], r, s, im_at([0.0]))
    assert np.array_equal(np.asarray(pga.phi), np.asarray(ev.phi))
    pgv = model.predict(r, s, im_at([1.0], kind="PGV"))
    ev = model.evaluate(model.table.pgv[None, :], r, s, im_at([1.0]))
    assert np.array_equal(np.asarray(pgv.tau), np.asarray(ev.tau))


@pytest.mark.parametrize("target", [0.2, 1.0, 3.0])
def test_ask14_interpolation_matches_independent_loglog(model, K, target):
    """S5, 4.2: geometric-mean period equals the NumPy ln-ln mix of two direct predictions; linear in T differs."""
    tp = np.asarray(model.table.periods)
    i = int(np.searchsorted(tp, target, side="left"))
    lo, hi = tp[i - 1], tp[i]
    tm = float(np.sqrt(lo * hi))
    r, s = scen(m=7.0, rrup=30.0, rx=8.0, dip=K["T1_2"], rake=K["T1_3"], ztor=1.0, vs30=270.0, K=K)
    ylo = float(model.predict(r, s, im_at([lo])).mean_ln[0, 0])
    yhi = float(model.predict(r, s, im_at([hi])).mean_ln[0, 0])
    w = (np.log(tm) - np.log(lo)) / (np.log(hi) - np.log(lo))
    want = (1 - w) * ylo + w * yhi
    got = float(model.predict(r, s, im_at([tm])).mean_ln[0, 0])
    scale = max(abs(ylo), abs(yhi))
    assert_roundoff(got - want, scale=scale, n_ops=8, dtype=_f64, label=f"ask14 loglog T={tm}")
    wl = (tm - lo) / (hi - lo)
    assert abs((1 - wl) * ylo + wl * yhi - want) > roundoff_atol(8, scale, _f64)


@pytest.mark.parametrize("hinge", ["c4M_1", "c4M_2", "f7f8_1", "f7f8_2", "T2_1", "T2_2", "M1"])
def test_ask14_continuity_at_magnitude_hinges(model, K, hinge):
    """Eqs. 4.2, 4.4 to 4.6, 4.12: the quoted forms are continuous at their magnitude hinges (defect after slope)."""
    r, s = scen(m=7.0, rrup=25.0, rx=6.0, dip=K["T1_2"], rake=K["T1_3"], ztor=1.0, vs30=300.0, K=K)
    im = im_at([1.0])
    h = (
        float(model.table.rows[list(np.asarray(model.table.periods)).index(1.0)][model.table.col("M1")])
        if hinge == "M1"
        else K[hinge]
    )
    d = 1e-6
    vals, slopes = [], []
    for sgn in (-1.0, 1.0):
        rr = dataclasses.replace(r, magnitude=jnp.asarray([h + sgn * d]))
        vals.append(float(model.predict(rr, s, im).mean_ln[0, 0]))
        slopes.append(
            float(base.mean_ln_derivative(model, rr, s, im, mode="jvp", wrt="magnitude", direction=jnp.ones(1))[0, 0])
        )
    defect = max(0.0, abs(vals[1] - vals[0]) - (abs(slopes[0]) + abs(slopes[1])) * d)
    terms = model.terms(r, s, im)
    scale = sum(float(jnp.abs(v).max()) for v in terms.values())
    assert_roundoff(defect, scale=scale, n_ops=16 * N_TERMS, dtype=_f64, label=f"ask14 continuity {hinge}")


def test_ask14_hanging_wall_term_vanishes_where_paper_says(model, K):
    """Eqs. 4.10 to 4.15: f4 vanishes where the paper says.

    Footwall, dip 90 (T1 = 0), Ztor >= T4 cutoff, M <= T2 floor, Rx >= R2,
    Ry0 beyond Ry1 + width of taper; and f4 != 0 on a plain hanging-wall case.
    """
    im = im_at([1.0])
    base_kw = {"m": 7.0, "rrup": 15.0, "rx": 8.0, "dip": K["T1_2"], "rake": K["T1_3"], "ztor": 1.0, "K": K}

    def f4(**over):
        r, s = scen(**{**base_kw, **over})
        return float(model.terms(r, s, im)["f4"][0, 0])

    assert f4() != 0.0
    assert f4(rx=-8.0) == 0.0
    assert f4(dip=K["T1_3"]) == 0.0
    assert f4(ztor=K["T4_1"]) == 0.0
    assert f4(m=K["T2_1"] - 0.5) == 0.0
    assert f4(rx=100.0 * K["f6_1"]) == 0.0
    ry1 = 8.0 * np.tan(np.deg2rad(K["Ry1_angle"]))
    assert f4(ry0=ry1 + K["T5_1"] + 1.0) == 0.0


def test_ask14_z_default_follows_own_relation_and_is_recorded(model, K):
    """Eq. 4.18 in metres through convert_length; z1p0 None equals the default given, bitwise; recorded."""
    assert K["z1_ca_5"] == float(units.convert_length(jnp.asarray(1.0), "km", "m"))
    v = np.array([200.0, 400.0, 760.0])
    zm = np.exp(
        -(K["z1_ca_1"] / K["z1_ca_2"])
        * np.log(
            (v ** K["z1_ca_2"] + K["z1_ca_3"] ** K["z1_ca_2"])
            / (K["z1_ca_4"] ** K["z1_ca_2"] + K["z1_ca_3"] ** K["z1_ca_2"])
        )
    )
    want = np.asarray(units.convert_length(jnp.asarray(zm), "m", "km"))
    got = np.asarray(model.default_z1p0(jnp.asarray(v)))
    assert_roundoff(
        float(np.max(np.abs(got - want))), scale=float(want.max()), n_ops=32, dtype=_f64, label="ask14 z1ref"
    )
    r, s = scen(m=6.0, vs30=400.0, K=K)
    im = im_at([0.5, 1.0])
    p_none = model.predict(r, s, im)
    s2 = dataclasses.replace(s, z1p0=model.default_z1p0(s.vs30))
    p_giv = model.predict(r, s2, im)
    assert np.array_equal(np.asarray(p_none.mean_ln), np.asarray(p_giv.mean_ln))
    assert len(p_none.estimated) == len(p_giv.estimated) + 1
    assert any(e.startswith("z1p0=ask14.constants:") for e in p_none.estimated)
    s3 = dataclasses.replace(s, z1p0=2.0 * model.default_z1p0(s.vs30))
    assert float(model.predict(r, s3, im).mean_ln[0, 0]) != float(p_none.mean_ln[0, 0])


def test_ask14_sigma_magnitude_dependence(model, K):
    """Eqs. 7.1, 7.2: tau and phi at the hinge magnitudes equal the row values, linear between (Vs30 >= VLIN)."""
    row = np.asarray(model.table.rows[list(np.asarray(model.table.periods)).index(1.0)])
    g = lambda n: row[model.table.col(n)]  # noqa: E731
    for meas, (n1, n2) in ((False, ("s1", "s2")), (True, ("s1_known_vs", "s2_known_vs"))):
        for mag, f in ((K["phi_M_1"], 0.0), (0.5 * (K["phi_M_1"] + K["phi_M_2"]), 0.5), (K["phi_M_2"], 1.0)):
            r, s = scen(m=mag, vs30=1000.0, meas=meas, K=K)
            p = model.predict(r, s, im_at([1.0]))
            want = g(n1) + (g(n2) - g(n1)) * f
            assert_roundoff(float(p.phi[0, 0]) - want, scale=want, n_ops=16, dtype=_f64, label="ask14 phi")
    for mag, f in ((K["tau_M_1"], 0.0), (0.5 * (K["tau_M_1"] + K["tau_M_2"]), 0.5), (K["tau_M_2"], 1.0)):
        r, s = scen(m=mag, vs30=1000.0, K=K)
        p = model.predict(r, s, im_at([1.0]))
        want = g("s3") + (g("s4") - g("s3")) * f
        assert_roundoff(float(p.tau[0, 0]) - want, scale=want, n_ops=16, dtype=_f64, label="ask14 tau")


def test_ask14_reference_rock_recursion(model, K):
    """S4: ln Sa1180 inside the call equals the model evaluated at Vs30 = Sa_ref_vs30 (global, z1 None), bitwise."""
    r, s = scen(m=6.5, rrup=15.0, rx=10.0, dip=K["T1_2"], rake=K["T1_3"], ztor=1.0, vs30=300.0, K=K)
    periods = np.asarray(model.table.periods)[[0, 6, 12, 20]]
    im = im_at(periods)
    ref_site = dataclasses.replace(s, vs30=jnp.full_like(s.vs30, K["Sa_ref_vs30"]))
    ev = base.interpolated_evaluation(model.table, r, ref_site, im, model.evaluate)
    explicit = base.sum_terms(ev.terms, ASK14.TERM_ORDER)
    assert np.array_equal(np.asarray(model.reference_rock_ln_sa(r, s, im)), np.asarray(explicit))
    assert float(jnp.abs(ev.terms["f10"]).max()) == 0.0


def test_ask14_gradients_finite_in_every_branch(model, K):
    """S6: jvp wrt magnitude, vs30 and path finite in each branch (dip 90 hanging wall, M below M2, VLIN split)."""
    im = im_at([0.0, 0.2, 1.0, 3.0])
    cases = [
        {"m": K["M2"] - 0.5, "rx": 5.0, "dip": K["T1_3"], "rake": K["T1_3"], "vs30": 250.0},
        {"m": 7.0, "rx": 5.0, "dip": K["T1_3"], "rake": K["T1_3"], "vs30": 900.0},
        {"m": 6.0, "rx": 12.0, "dip": K["T1_2"], "rake": K["T1_3"], "vs30": 250.0, "ztor": 1.0},
        {"m": 8.0, "rx": -5.0, "dip": K["T1_2"], "rake": -K["T1_3"], "vs30": 500.0},
    ]
    for kw in cases:
        r, s = scen(K=K, **kw)
        for wrt, d in (
            ("magnitude", jnp.ones(1)),
            ("vs30", jnp.ones(1)),
            ("rrup_path", {"rjb": jnp.ones(1), "rrup": jnp.ones(1), "rx": jnp.ones(1), "ry0": jnp.ones(1)}),
        ):
            g = base.mean_ln_derivative(model, r, s, im, mode="jvp", wrt=wrt, direction=d)
            assert bool(jnp.all(jnp.isfinite(g))), (kw, wrt)
        v = base.mean_ln_derivative(model, r, s, im, mode="vjp", wrt="vs30", direction=jnp.ones((1, 4)))
        assert bool(jnp.all(jnp.isfinite(v)))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_ask14_dtype_jit_vmap_agree(model, K, dtype):
    """Jit and vmap equal eager at round-off; float32 equals float64 at float32 round-off (n_ops = 16 n_terms)."""
    kw = {"m": 6.5, "rrup": 15.0, "rx": 10.0, "dip": K["T1_2"], "rake": K["T1_3"], "ztor": 1.0, "vs30": 270.0, "K": K}
    r, s = scen(dtype=dtype, **kw)
    im = im_at([0.0, 0.3, 2.0], dtype)
    eager = model.predict(r, s, im)
    assert eager.mean_ln.dtype == dtype
    scale = sum(float(jnp.abs(v).max()) for v in model.terms(r, s, im).values())
    n = 16 * N_TERMS
    jitted = eqx.filter_jit(model.predict)(r, s, im)
    assert_roundoff(
        float(jnp.max(jnp.abs(jitted.mean_ln - eager.mean_ln))), scale=scale, n_ops=n, dtype=dtype, label="ask14 jit"
    )
    f = jax.vmap(lambda m: model.predict(dataclasses.replace(r, magnitude=m[None]), s, im).mean_ln[0])
    vm = f(r.magnitude)
    assert_roundoff(float(jnp.max(jnp.abs(vm - eager.mean_ln))), scale=scale, n_ops=n, dtype=dtype, label="ask14 vmap")
    r64, s64 = scen(**kw)
    ref = model.predict(r64, s64, im_at([0.0, 0.3, 2.0]))
    assert_roundoff(
        float(jnp.max(jnp.abs(eager.mean_ln.astype(_f64) - ref.mean_ln))),
        scale=scale,
        n_ops=n,
        dtype=dtype,
        label="ask14 dtype",
    )


def test_ask14_invalid_inputs_raise(model, K):
    """Missing required inputs, wrong component, short period and values just outside each validity row raise."""
    r, s = scen(K=K)
    im = im_at([1.0])
    with pytest.raises(ValueError, match="ry0"):
        model.predict(dataclasses.replace(r, ry0=None), s, im)
    with pytest.raises(ValueError, match="vs30_measured"):
        model.predict(r, dataclasses.replace(s, vs30_measured=None), im)
    with pytest.raises(ValueError, match="RotD50"):
        model.predict(r, s, dataclasses.replace(im, component="RotD100"))
    with pytest.raises(ValueError, match="outside"):
        model.predict(r, s, im_at([0.5 * float(model.table.periods[0])]))
    for v in ASK14.metadata.validity:
        for edge, sign in ((v.lo, -1.0), (v.hi, 1.0)):
            if not np.isfinite(edge) or v.name == "period" or (v.name == "rrup" and sign < 0):
                continue
            bad = edge + sign * 1e-6 * max(abs(edge), 1.0)
            rr, ss = r, s
            if v.name == "magnitude":
                rr = dataclasses.replace(r, magnitude=jnp.asarray([bad]))
            elif v.name == "rrup":
                rr = dataclasses.replace(r, rrup=jnp.asarray([bad]))
            elif v.name == "vs30":
                ss = dataclasses.replace(s, vs30=jnp.asarray([bad]))
            with pytest.raises(ValueError, match=v.name):
                model.predict(rr, ss, im)
            ok = {"magnitude": "magnitude", "rrup": "rrup", "vs30": "vs30"}[v.name]
            assert ok  # the bounds themselves are admitted (below)
    rr = dataclasses.replace(r, magnitude=jnp.asarray([ASK14.metadata.validity[0].lo]))
    model.predict(rr, s, im)


def test_ask14_entry_registered_and_smoke_runs():
    """The registry entry builds the model and the smoke case predicts finite positive sigma."""
    (entry,) = mod.ENTRIES
    m = entry.factory()
    case = entry.smoke_case()["sigma_positive"]
    p = m.predict(case.rupture, case.site, case.im)
    assert bool(jnp.all(jnp.isfinite(p.mean_ln)))
    assert float(p.sigma.min()) > 0.0


def test_ask14_rake_windows_from_registry_inclusive(model, K):
    """Table 3.1 per erratum: windows from ``rake_*`` constants, end points inclusive (f7 and f8 switch on and off)."""
    im = im_at([1.0])
    # a11 is 0 at every period in the table, so F_RV would be invisible; give it a value in a copy of the table
    rows = model.table.rows.at[:, model.table.col("a11")].set(1.0)
    probe = eqx.tree_at(lambda m: m.table.rows, model, rows)

    def flags(rake):
        r, s = scen(m=7.0, rake=rake, K=K)
        t = probe.terms(r, s, im)
        return float(t["f7"][0, 0]) != 0.0, float(t["f8"][0, 0]) != 0.0

    rv_lo, rv_hi = K["rake_reverse_min"], K["rake_reverse_max"]
    nm_lo, nm_hi = K["rake_normal_min"], K["rake_normal_max"]
    assert flags(rv_lo) == (True, False)
    assert flags(rv_hi) == (True, False)
    assert flags(0.5 * (rv_lo + rv_hi)) == (True, False)
    assert flags(nm_lo) == (False, True)
    assert flags(nm_hi) == (False, True)
    assert flags(0.5 * (nm_lo + nm_hi)) == (False, True)
    assert flags(0.0) == (False, False)
    assert flags(rv_lo - 1.0) == (False, False)
    assert flags(rv_hi + 1.0) == (False, False)
    assert flags(nm_lo - 1.0) == (False, False)
    assert flags(nm_hi + 1.0) == (False, False)
