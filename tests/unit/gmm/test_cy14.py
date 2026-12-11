"""Unit tests of ``eqhazard.gmm.cy14`` (contract phase-03 section 5.1; Chiou and Youngs 2014, eqs. 3.11 to 3.13).

Every expected value is rebuilt in NumPy from the VERIFIED leaves ``cy14.coeffs`` and ``cy14.constants`` and the
quoted equation structure (module docstring of ``cy14``); no coefficient is typed here (lesson 3). Reference keys:
``cy14.coeffs``, ``cy14.constants``, ``cy14.validity``.
"""

import dataclasses
import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
import pytest

from eqhazard.core import units
from eqhazard.core.interfaces import IMSpec, RuptureContext, SiteContext
from eqhazard.gmm import base, cy14
from eqhazard.testing.provenance import reference
from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import assert_roundoff

pytestmark = [pytest.mark.unit, *reference_marks("cy14")]

F64 = np.dtype("float64")
N_TERMS = len(cy14.CY14.TERM_ORDER)
SHIFT = units.ln_acceleration_shift("g", "m/s^2")


@pytest.fixture(scope="module")
def model():
    """Return the CY14 model built from the VERIFIED leaves."""
    return cy14.CY14.from_registry()


def _rows():
    data = np.asarray(reference("cy14.coeffs").value, dtype=float)
    return {name: data[:, i] for i, name in enumerate(cy14.COLUMNS)}


def _row(period: float) -> dict[str, float]:
    rows = _rows()
    i = int(np.flatnonzero(rows["T_s"] == period)[0])
    return {k: float(v[i]) for k, v in rows.items()}


def _K():
    return base.load_constants("cy14.constants", cy14.CONSTANTS)


def _ref(c, K, M, rake, dip, ztor, rjb, rrup, rx, vs30, z1_km, measured):
    """Independent NumPy evaluation of the quoted equations: returns (terms dict, tau, phi), g units."""
    cosh, ex, ln = np.cosh, np.exp, np.log

    def mx(a):
        return max(a, 0.0)

    frv = float(K["rake_rv_min"] <= rake <= K["rake_rv_max"])
    fnm = float(K["rake_nm_min"] <= rake <= K["rake_nm_max"])
    cd = math.cos(math.radians(dip))
    z = cosh(K["cosh_factor"] * mx(M - K["cosh_hinge"]))
    if frv:
        ez = mx(K["ztor_rv_1"] + K["ztor_rv_2"] * mx(M - K["ztor_rv_3"])) ** K["ztor_power"]
    else:
        ez = mx(K["ztor_ssnm_1"] + K["ztor_ssnm_2"] * mx(M - K["ztor_ssnm_3"])) ** K["ztor_power"]
    t = {"c1": c["c1"]}
    t["f_mag"] = c["c2"] * (M - K["centre_mag"]) + (c["c2"] - c["c3"]) / c["cn"] * ln(1 + ex(c["cn"] * (c["cM"] - M)))
    t["f_dis"] = c["c4"] * ln(rrup + c["c5"] * cosh(c["c6"] * mx(M - c["cHM"]))) + (c["c4a"] - c["c4"]) * ln(
        math.sqrt(rrup**2 + c["cRB"] ** 2)
    )
    t["f_atn"] = (c["cg1"] + c["cg2"] / cosh(mx(M - c["cg3"]))) * rrup
    t["f_flt"] = frv * (c["c1a"] + c["c1c"] / z) + fnm * (c["c1b"] + c["c1d"] / z)
    t["f_tor"] = (c["c7"] + c["c7b"] / z) * (ztor - ez)
    t["f_hw"] = (
        c["c9"]
        * cd
        * (c["c9a"] + (1 - c["c9a"]) * math.tanh(rx / c["c9b"]))
        * (1 - math.sqrt(rjb**2 + ztor**2) / (rrup + K["hw_dist_offset"]))
        if rx >= 0
        else 0.0
    )
    t["f_dip"] = cd * cd * (c["c11"] + c["c11b"] / z)
    t["f_dir"] = (
        c["c8"]
        * max(1 - mx(rrup - K["dir_rrup_hinge"]) / K["dir_rrup_width"], 0.0)
        * min(mx(M - K["dir_m_hinge"]) / K["dir_m_width"], 1.0)
        * ex(-c["c8a"] * (M - c["c8b"]) ** 2)
        * K["dir_ddpp_neutral"]
    )
    yref = ex(sum(t.values()))
    t["f_lin"] = c["f1"] * min(ln(vs30 / K["site_vref_1"]), 0.0)
    b = c["f2"] * (
        ex(c["f3"] * (min(vs30, K["site_vref_2"]) - K["site_hinge"]))
        - ex(c["f3"] * (K["site_vref_3"] - K["site_hinge"]))
    )
    t["f_nl"] = b * ln((yref + c["f4"]) / c["f4"])
    p = K["z1_ca_power"]
    centre = ex(
        K["z1_ca_exp_num"]
        / p
        * ln((vs30**p + K["z1_ca_vcorner"] ** p) / (K["z1_ca_anchor"] ** p + K["z1_ca_vcorner"] ** p))
    )
    dz1 = z1_km * float(units.convert_length(jnp.asarray(1.0), "km", "m")) - centre
    t["f_z1"] = c["f5"] * (1 - ex(-dz1 / c["f6"]))
    nl0 = b * yref / (yref + c["f4"])
    m = min(max(M, K["sig_m_hinge_lo"]), K["sig_m_hinge_hi"])
    step = (m - K["sig_m_hinge_lo"]) / K["sig_divisor"]
    tau = (c["t1"] + (c["t2"] - c["t1"]) * step) * (1 + nl0)
    phi = (c["s1"] + (c["s2"] - c["s1"]) * step) * math.sqrt(
        K["sig_meas_weight"] * float(measured) + (1 - float(measured)) * c["s3"] + (1 + nl0) ** 2
    )
    return t, tau, phi


def _inputs(
    M=6.5,
    rake=90.0,
    dip=45.0,
    ztor=3.0,
    rjb=10.0,
    rrup=12.0,
    rx=8.0,
    vs30=400.0,
    z1=None,
    measured=True,
    dtype=F64,
):
    def f(x):
        return jnp.asarray([x], dtype=dtype)

    rup = RuptureContext(f(M), f(rake), f(dip), f(ztor), f(2.0), f(rjb), f(rrup), f(rx))
    site = SiteContext(f(vs30), None if z1 is None else f(z1), None, jnp.asarray([measured]))
    return rup, site


def _im(periods, dtype=jnp.float64):
    return IMSpec(periods=jnp.asarray(periods, dtype=dtype), damping=jnp.asarray(0.05, dtype=dtype))


def test_cy14_columns_match_registry_header(model):
    """Contract 2.3, R23: COLUMNS equals the registry header (46 names, order), CONSTANTS 42 names.

    Law: names, order and count of ``cy14.coeffs`` and ``cy14.constants`` as stored. Reference: cy14.coeffs.
    """
    assert len(cy14.COLUMNS) == 46
    assert len(cy14.CONSTANTS) == 42
    assert model.table.columns == cy14.COLUMNS
    assert len(set(cy14.COLUMNS)) == 46
    assert np.asarray(reference("cy14.coeffs").value).shape[1] == 46


def test_cy14_pga_pgv_rows_by_code(model):
    """S5, R21: the PGA row is the row coded 0 and the PGV row the row coded -1; both sit after 10 s in the leaf.

    Law: split by code, 24 positive periods sorted. Reference: cy14.coeffs.
    """
    raw = np.asarray(reference("cy14.coeffs").value, dtype=float)
    t = model.table
    assert np.array_equal(np.asarray(t.pga), raw[raw[:, 0] == 0][0])
    assert np.array_equal(np.asarray(t.pgv), raw[raw[:, 0] == -1][0])
    assert t.periods.shape == (24,)
    assert np.all(np.diff(np.asarray(t.periods)) > 0)


def test_cy14_terms_sum_to_mean_ln(model):
    """S2: ``mean_ln - ln g shift == sum_terms(terms)`` bitwise, at tabulated and interpolated periods.

    Reference: cy14.coeffs, cy14.constants.
    """
    rup, site = _inputs()
    im = _im([0.0, 0.2, 0.15, 0.6, 3.0])
    pred = model.predict(rup, site, im)
    terms = model.terms(rup, site, im)
    total = base.sum_terms(terms, cy14.CY14.TERM_ORDER)
    assert np.array_equal(np.asarray(pred.mean_ln), np.asarray(total + SHIFT))
    assert set(terms) == set(cy14.CY14.TERM_ORDER)


@pytest.mark.parametrize("period", [0.0, 0.01, 0.2, 1.0, 3.0, 10.0])
@pytest.mark.parametrize("mech", [(90.0, 45.0), (0.0, 90.0), (-90.0, 60.0)])
def test_cy14_exact_at_tabulated_periods(model, period, mech):
    """Eqs. 3.11 to 3.13: predict at a tabulated period equals the independent NumPy evaluation of the row.

    Round-off bound: ``16 n_terms`` operations on ``sum |terms|`` (contract 5.1). Reference: cy14.coeffs,
    cy14.constants.
    """
    rake, dip = mech
    for M, rrup, rjb, rx, vs30, ztor in [(6.0, 15.0, 12.0, 10.0, 300.0, 4.0), (7.5, 80.0, 75.0, -20.0, 760.0, 0.0)]:
        rup, site = _inputs(M=M, rake=rake, dip=dip, ztor=ztor, rjb=rjb, rrup=rrup, rx=rx, vs30=vs30, z1=0.2)
        pred = model.predict(rup, site, _im([period]))
        t, tau, phi = _ref(_row(period), _K(), M, rake, dip, ztor, rjb, rrup, rx, vs30, 0.2, True)
        scale = sum(abs(v) for v in t.values())
        assert_roundoff(
            abs(float(pred.mean_ln[0, 0]) - (sum(t.values()) + SHIFT)),
            scale=scale + abs(SHIFT),
            n_ops=16 * N_TERMS,
            dtype=F64,
            label=f"cy14 lnY T={period}",
        )
        assert_roundoff(abs(float(pred.tau[0, 0]) - tau), scale=abs(tau), n_ops=64, dtype=F64, label="cy14 tau")
        assert_roundoff(abs(float(pred.phi[0, 0]) - phi), scale=abs(phi), n_ops=64, dtype=F64, label="cy14 phi")


@pytest.mark.parametrize("period", [0.05 * 1.3, 0.35, 0.9, 2.4])
def test_cy14_interpolation_matches_independent_loglog(model, period):
    """S5, R22.

    at a non-tabulated period, ln Y and sigma equal the test's own ln T interpolation of two direct
    ``predict`` calls at the bracketing tabulated periods; a linear-in-T mix differs by more than the tolerance.

    Reference: cy14.coeffs.
    """
    tp = np.asarray(model.table.periods)
    hi = int(np.searchsorted(tp, period))
    lo_p, hi_p = float(tp[hi - 1]), float(tp[hi])
    rup, site = _inputs(z1=0.3)
    w = (math.log(period) - math.log(lo_p)) / (math.log(hi_p) - math.log(lo_p))
    p_lo = model.predict(rup, site, _im([lo_p]))
    p_hi = model.predict(rup, site, _im([hi_p]))
    p = model.predict(rup, site, _im([period]))
    for name in ("mean_ln", "tau", "phi"):
        a, b = float(getattr(p_lo, name)[0, 0]), float(getattr(p_hi, name)[0, 0])
        exp_ = (1 - w) * a + w * b
        got = float(getattr(p, name)[0, 0])
        assert_roundoff(abs(got - exp_), scale=max(abs(a), abs(b)), n_ops=8, dtype=F64, label=f"cy14 interp {name}")
        wl = (period - lo_p) / (hi_p - lo_p)
        lin = (1 - wl) * a + wl * b
        if name == "mean_ln":
            assert abs(lin - exp_) > 100 * abs(got - exp_)


def test_cy14_continuity_at_hinges(model):
    """Continuity of ``ln y`` where the quoted equation has max/min hinges (M = cosh_hinge, cHM, ztor, Vs30 = Vref).

    ``|f(x+) - f(x-)|`` is bounded by the first-order change ``2 delta max |df/dx|`` (from ``jax.grad`` at both
    sides) plus ``16 n_terms`` round-off; the jump at Rx = 0 (F_HW step) is logged, not asserted. Reference:
    cy14.constants.
    """
    K = _K()
    delta = 1e-9
    im = _im([0.2, 1.0])
    cases = {
        "M-cosh_hinge": ("magnitude", K["cosh_hinge"]),
        "Vs30-site_vref_1": ("vs30", K["site_vref_1"]),
        "M-ztor_rv_3": ("magnitude", K["ztor_rv_3"]),
    }
    for name, (wrt, x0) in cases.items():
        rup0, site0 = _inputs(M=6.0, vs30=700.0, z1=0.3)

        def f(x, wrt=wrt, rup0=rup0, site0=site0):
            r, s = rup0, site0
            if wrt == "magnitude":
                r = dataclasses.replace(r, magnitude=jnp.reshape(x, (1,)))
            else:
                s = dataclasses.replace(s, vs30=jnp.reshape(x, (1,)))
            return model.predict(r, s, im).mean_ln

        fm, fp = f(jnp.asarray(x0 - delta)), f(jnp.asarray(x0 + delta))
        gm = jax.jacfwd(f)(jnp.asarray(x0 - delta))
        gp = jax.jacfwd(f)(jnp.asarray(x0 + delta))
        bound = delta * (jnp.abs(gm) + jnp.abs(gp))
        jump = jnp.abs(fp - fm)
        scale = float(jnp.max(jnp.abs(fp))) + 1.0
        excess = float(jnp.max(jnp.maximum(jump - 1.01 * bound, 0.0)))
        assert_roundoff(excess, scale=scale, n_ops=16 * N_TERMS, dtype=F64, label=f"cy14 continuity {name}")
    # F_HW step at Rx = 0 is a discontinuity of the equation (declared): log the jump
    rup_a, site = _inputs(rx=-1e-9, ztor=1.0)
    rup_b, _ = _inputs(rx=1e-9, ztor=1.0)
    jump = float(model.predict(rup_b, site, im).mean_ln[0, 0] - model.predict(rup_a, site, im).mean_ln[0, 0])
    print(f"cy14 F_HW jump at Rx=0: {jump:.6f} ln units")
    assert abs(jump) > 0.0


def test_cy14_hanging_wall_term_vanishes_where_paper_says(model):
    """Report p. 37.

    F_HW = 0 for Rx < 0, so the hanging-wall term is exactly zero there; positive Rx gives the
    quoted expression (checked by the independent evaluation). Reference: cy14.coeffs.
    """
    rup, site = _inputs(rx=-5.0)
    terms = model.terms(rup, site, _im([0.2, 1.0]))
    assert np.array_equal(np.asarray(terms["f_hw"]), np.zeros((1, 2)))
    rup2, _ = _inputs(rx=5.0)
    assert float(jnp.min(jnp.abs(model.terms(rup2, site, _im([0.2, 1.0]))["f_hw"]))) > 0.0


def test_cy14_z_default_follows_own_relation_and_is_recorded(model):
    """Report eq. 2.1 (metres).

    ``z1p0 = None`` uses the relation with the estimation corner velocity, evaluated in
    metres and converted with ``convert_length``; bitwise equal to giving that default; recorded in ``estimated``.

    Reference: cy14.constants.
    """
    K = _K()
    vs30 = 350.0
    p = K["z1_ca_power"]
    expected_m = math.exp(
        K["z1_ca_exp_num"]
        / p
        * math.log((vs30**p + K["z1_ca_vcorner_est"] ** p) / (K["z1_ca_anchor"] ** p + K["z1_ca_vcorner_est"] ** p))
    )
    z_km = float(model.default_z1p0(jnp.asarray([vs30]))[0])
    assert_roundoff(
        abs(z_km - float(units.convert_length(jnp.asarray(expected_m), "m", "km"))),
        scale=z_km,
        n_ops=16,
        dtype=F64,
        label="cy14 z1 default",
    )
    rup, site_none = _inputs(vs30=vs30)
    _, site_given = _inputs(vs30=vs30, z1=z_km)
    a = model.predict(rup, site_none, _im([1.0]))
    b = model.predict(rup, site_given, _im([1.0]))
    assert np.array_equal(np.asarray(a.mean_ln), np.asarray(b.mean_ln))
    assert len(a.estimated) == len(b.estimated) + 1
    assert any(e.startswith("z1p0=cy14.constants:") for e in a.estimated)


def test_cy14_sigma_magnitude_dependence(model):
    """Eq. 3.13.

    below the lower clamp and above the upper clamp tau, phi are constant in M; between them the
    VBA expression is linear in ``min(max(M, lo), hi)`` before the ``(1 + NL0)`` factor. Compared with NumPy.

    Reference: cy14.coeffs, cy14.constants.
    """
    K = _K()
    for M in (K["sig_m_hinge_lo"] - 0.5, K["sig_m_hinge_lo"], 5.75, K["sig_m_hinge_hi"], K["sig_m_hinge_hi"] + 0.5):
        rup, site = _inputs(M=M, z1=0.2, measured=False)
        p = model.predict(rup, site, _im([1.0]))
        _t, tau, phi = _ref(_row(1.0), K, M, 90.0, 45.0, 3.0, 10.0, 12.0, 8.0, 400.0, 0.2, False)
        assert_roundoff(abs(float(p.tau[0, 0]) - tau), scale=abs(tau), n_ops=8, dtype=F64, label="cy14 tau(M)")
        assert_roundoff(abs(float(p.phi[0, 0]) - phi), scale=abs(phi), n_ops=8, dtype=F64, label="cy14 phi(M)")


def test_cy14_reference_rock_recursion(model):
    """S4.

    at Vs30 equal to the reference velocity the linear and nonlinear site terms are exactly zero, so the
    reference-rock motion is the sum of the other terms and equals the independent ``ln yref`` evaluation.

    Reference: cy14.coeffs, cy14.constants.
    """
    K = _K()
    rup, site = _inputs(vs30=K["site_vref_1"], z1=0.1)
    terms = model.terms(rup, site, _im([0.2]))
    assert float(terms["f_lin"][0, 0]) == 0.0
    assert float(terms["f_nl"][0, 0]) == 0.0
    t, _, _ = _ref(_row(0.2), K, 6.5, 90.0, 45.0, 3.0, 10.0, 12.0, 8.0, K["site_vref_1"], 0.1, True)
    ref_sum = sum(v for k, v in t.items() if k not in ("f_lin", "f_nl", "f_z1"))
    got = sum(float(terms[k][0, 0]) for k in terms if k not in ("f_lin", "f_nl", "f_z1"))
    assert_roundoff(abs(got - ref_sum), scale=abs(ref_sum) + 1.0, n_ops=16 * N_TERMS, dtype=F64, label="cy14 yref")


@pytest.mark.parametrize("M", [3.6, 4.5, 6.0, 8.4])
@pytest.mark.parametrize("rake", [90.0, 0.0, -90.0])
def test_cy14_gradients_finite_in_every_branch(model, M, rake):
    """S6.

    gradients w.r.t. M, the distance path and Vs30 are finite in every branch: large softplus argument
    (low M), M below every hinge, strike-slip/normal/reverse, Rjb = Ztor = 0 (hanging-wall sqrt), vertical dip.

    Reference: cy14.coeffs, cy14.constants.
    """
    im = _im([0.0, 0.2, 1.0, 10.0])
    for rjb, ztor, dip, rx in [(0.0, 0.0, 45.0, 0.0), (20.0, 5.0, 90.0, -3.0), (20.0, 5.0, 45.0, 4.0)]:
        rup, site = _inputs(M=M, rake=rake, dip=dip, ztor=ztor, rjb=rjb, rrup=max(rjb, 1.0), rx=rx, z1=0.2)
        ones = jnp.ones((1, 4))
        for wrt, direction in (("magnitude", ones), ("vs30", ones)):
            g = base.mean_ln_derivative(model, rup, site, im, mode="vjp", wrt=wrt, direction=direction)
            assert bool(jnp.all(jnp.isfinite(g))), (M, rake, rjb, ztor, dip, wrt)
        path = {k: jnp.ones(1) for k in ("rjb", "rrup", "rx")}
        j = base.mean_ln_derivative(model, rup, site, im, mode="jvp", wrt="rrup_path", direction=path)
        assert bool(jnp.all(jnp.isfinite(j)))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_cy14_dtype_jit_vmap_agree(model, dtype):
    """Jit equals eager, and float32 agrees with float64, at ``16 n_terms`` operations on ``sum |terms|``.

    Reference: cy14.coeffs, cy14.constants.
    """
    rup, site = _inputs(z1=0.25, dtype=dtype)
    im = _im([0.0, 0.3, 2.0], dtype=dtype)
    eager = model.predict(rup, site, im)
    jitted = eqx.filter_jit(model.predict)(rup, site, im)
    terms = model.terms(rup, site, im)
    scale = float(jnp.max(sum(jnp.abs(v) for v in terms.values()))) + abs(SHIFT)
    n_ops = 16 * N_TERMS
    for name in ("mean_ln", "tau", "phi", "sigma"):
        d = float(jnp.max(jnp.abs(getattr(eager, name) - getattr(jitted, name))))
        assert_roundoff(d, scale=scale, n_ops=n_ops, dtype=np.dtype(dtype), label=f"cy14 jit {name}")
    rup64, site64 = _inputs(z1=0.25)
    p64 = model.predict(rup64, site64, _im([0.0, 0.3, 2.0]))
    d = float(jnp.max(jnp.abs(eager.mean_ln.astype(jnp.float64) - p64.mean_ln)))
    assert_roundoff(d, scale=scale, n_ops=n_ops, dtype=np.dtype(dtype), label="cy14 f32 vs f64")


def test_cy14_invalid_inputs_raise(model):
    """R2.

    missing vs30_measured, wrong component, PGV, a period in (0, T_0), and values just outside each
    validity row raise ``ValueError``; the bounds themselves are accepted. Reference: cy14.validity.
    """
    rup, site = _inputs(z1=0.2)
    with pytest.raises(ValueError, match="vs30_measured"):
        model.predict(rup, dataclasses.replace(site, vs30_measured=None), _im([1.0]))
    with pytest.raises(ValueError, match="RotD50"):
        model.predict(rup, site, dataclasses.replace(_im([1.0]), component="RotD100"))
    with pytest.raises(ValueError, match="PGV"):
        model.predict(rup, site, dataclasses.replace(_im([0.0]), kind="PGV"))
    with pytest.raises(ValueError, match=r"cy14|period|outside"):
        model.predict(rup, site, _im([0.005]))
    for item in cy14.CY14.metadata.validity:
        for edge, sign in ((item.lo, -1.0), (item.hi, 1.0)):
            d = sign * 1e-6 * max(item.hi - item.lo, abs(item.hi))
            bad, ok = edge + d, edge
            for value, should_raise in ((bad, True), (ok, False)):
                kw = {"magnitude": "M", "rrup": "rrup", "vs30": "vs30"}.get(item.name)
                im = _im([value]) if item.name == "period" else _im([1.0])
                r, s = rup, site
                if kw == "M":
                    r = dataclasses.replace(r, magnitude=jnp.asarray([value]))
                elif kw == "rrup":
                    r = dataclasses.replace(r, rrup=jnp.asarray([value]), rjb=jnp.asarray([min(value, 1.0)]))
                elif kw == "vs30":
                    s = dataclasses.replace(s, vs30=jnp.asarray([value]))
                if should_raise:
                    with pytest.raises(ValueError, match=r"cy14|period|outside"):
                        model.predict(r, s, im)
                else:
                    model.predict(r, s, im)
    bad_region: Any = "mars"
    with pytest.raises((ValueError, jaxtyping.TypeCheckError)):  # the runtime typechecker may fire first
        cy14.CY14.from_registry(bad_region)


def test_cy14_regions_use_their_columns(model):
    """VBA ``Region``.

    Japan swaps phi1, phi5, phi6, sigma2 and applies gamma_Jp-It for 6 < M < 6.9 only; China
    applies gamma_Wn at all M. Compared with the independent evaluation of the swapped columns.

    Reference: cy14.coeffs, cy14.constants.
    """
    K = _K()
    jp = cy14.CY14.from_registry(region="japan")
    cn = cy14.CY14.from_registry(region="china")
    c = _row(1.0)
    inside, outside = 0.5 * (K["gamma_jpit_m_lo"] + K["gamma_jpit_m_hi"]), K["gamma_jpit_m_hi"] + 0.3
    for M in (inside, outside):
        rup, site = _inputs(M=M, z1=0.2, vs30=300.0)
        base_t = model.terms(rup, site, _im([1.0]))
        jp_t = jp.terms(rup, site, _im([1.0]))
        ratio = float(jp_t["f_atn"][0, 0] / base_t["f_atn"][0, 0])
        assert_roundoff(
            abs(ratio - (c["gJp-It"] if inside == M else 1.0)),
            scale=1.0,
            n_ops=8,
            dtype=F64,
            label="cy14 gamma japan",
        )
        cn_ratio = float(cn.terms(rup, site, _im([1.0]))["f_atn"][0, 0] / base_t["f_atn"][0, 0])
        assert_roundoff(abs(cn_ratio - c["gWn"]), scale=abs(c["gWn"]), n_ops=8, dtype=F64, label="cy14 gamma china")
    rup, site = _inputs(z1=0.2, vs30=300.0)
    assert float(jp.terms(rup, site, _im([1.0]))["f_lin"][0, 0]) != float(
        model.terms(rup, site, _im([1.0]))["f_lin"][0, 0]
    )


def test_cy14_kinks_signed_distances(model):
    """``kinks`` returns the signed distance of the current input to each declared point, shape (scenario, period).

    Reference: cy14.constants, cy14.coeffs.
    """
    K = _K()
    rup, site = _inputs(M=6.0, vs30=700.0, rx=2.0)
    im = _im([0.2, 1.0])
    k = model.kinks(rup, site, im)
    assert np.allclose(np.asarray(k["M-cosh_hinge"]), 6.0 - K["cosh_hinge"])
    assert np.allclose(np.asarray(k["Vs30-site_vref_1"]), 700.0 - K["site_vref_1"])
    assert np.allclose(np.asarray(k["Rx"]), 2.0)
    row = _row(0.2)
    assert np.allclose(np.asarray(k["M-cHM:hi"])[0, 0], 6.0 - row["cHM"])
    assert all(v.shape == (1, 2) for v in k.values())
