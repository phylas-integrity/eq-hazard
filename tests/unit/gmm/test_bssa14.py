"""Unit tests of ``eqhazard.gmm.bssa14`` (contract phase-03 section 5.1; BSSA14, PEER report 2013/05).

Every test reads the coefficient, constants or validity leaves of the container ``bssa14`` through the registry
(lesson 3); the independent reference implementation below rebuilds the printed equations in NumPy from the
quoted forms (lesson 2), never from a value of the library under test.
"""

import pathlib

import pytest

from eqhazard.gmm import bssa14
from eqhazard.testing import provenance as prov
from eqhazard.testing.refmarks import reference_marks

pytestmark = [pytest.mark.unit, *reference_marks("bssa14")]


def _header(key: str) -> tuple[str, ...]:
    """Return the names on the ``# columns:`` line of the data file of leaf ``key`` (parsed independently)."""
    node = prov._load()
    for part in key.split("."):
        node = node[part]
    path: pathlib.Path = prov.PKG / "references" / node["data"]
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# columns:"):
            return tuple(name.strip() for name in line[len("# columns:") :].split(","))
    raise AssertionError(f"{key}: no # columns line")


def test_bssa14_columns_match_registry_header():
    """Contract 2.3, R23: ``COLUMNS`` equals the registry header (37 names, none repeated) and the data width.

    Law: names, order and count are compared exactly; the constants header equals ``CONSTANTS``. Key: bssa14.
    """
    coeffs = prov.reference("bssa14.coeffs").value
    header = _header("bssa14.coeffs")
    assert header == bssa14.COLUMNS
    assert len(header) == len(set(header)) == coeffs.shape[1] == 37
    assert _header("bssa14.constants") == bssa14.CONSTANTS
    assert len(bssa14.CONSTANTS) == prov.reference("bssa14.constants").value.size
    validity = _header("bssa14.validity")
    for name in bssa14.VALIDITY_NAMES:
        assert f"{name}_min" in validity
        assert f"{name}_max" in validity
    model = bssa14.BSSA14.from_registry()
    assert model.table.columns == header


def test_bssa14_pga_pgv_rows_by_code():
    """S5, D5, R21: PGA is the row coded 0 and PGV the row coded -1, split off and bitwise equal to the CSV rows.

    Law: the 21 positive-period rows stay sorted and strictly increasing. Key: bssa14.coeffs.
    """
    import numpy as np

    data = np.asarray(prov.reference("bssa14.coeffs").value)
    t = bssa14.COLUMNS.index("T_s")
    model = bssa14.BSSA14.from_registry()
    table = model.table
    assert table.pga is not None
    assert table.pgv is not None
    assert np.array_equal(np.asarray(table.pga), data[data[:, t] == 0][0])
    assert np.array_equal(np.asarray(table.pgv), data[data[:, t] == -1][0])
    positive = data[data[:, t] > 0]
    assert table.periods.shape[0] == positive.shape[0] == data.shape[0] - 2
    assert np.array_equal(np.asarray(table.periods), np.sort(positive[:, t]))
    assert np.all(np.diff(np.asarray(table.periods)) > 0)
    assert table.pga_rule == "code_row"


# ---------------------------------------------------------------------------------------------------------
# Independent reference implementation (NumPy floats, scalar loops) of the quoted equations (lesson 2).
# ---------------------------------------------------------------------------------------------------------
import dataclasses  # noqa: E402
import math  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import jaxtyping  # noqa: E402
import numpy as np  # noqa: E402

from eqhazard.core import units  # noqa: E402
from eqhazard.core.interfaces import IMSpec, RuptureContext, SiteContext  # noqa: E402
from eqhazard.testing.tolerances import assert_array_roundoff, roundoff_atol  # noqa: E402

_DC3 = {
    "global": "Dc3_globalCATW",
    "china_turkey": "Dc3_ChinaTurkey",
    "italy": "Dc3_ItalyJapan",
    "japan": "Dc3_ItalyJapan",
}


def _rows() -> dict[float, dict[str, float]]:
    data = np.asarray(prov.reference("bssa14.coeffs").value)
    return {float(r[0]): dict(zip(bssa14.COLUMNS, map(float, r), strict=True)) for r in data}


def _consts() -> dict[str, float]:
    v = np.asarray(prov.reference("bssa14.constants").value).ravel()
    return dict(zip(_header("bssa14.constants"), map(float, v), strict=True))


def _flags(rake: float) -> tuple[int, int, int]:
    """Fault type from the rake windows of Kaklamanos 2011 Table 2 (BA08 row), edges excluded by the tests."""
    if 30 < rake < 150:
        return 0, 0, 1
    if -150 < rake < -30:
        return 0, 1, 0
    return 1, 0, 0


def _fe_fp(c, m, rake, rjb, region):
    ss, ns, rs = _flags(rake)
    dm = m - c["Mh"]
    shape = c["e4"] * dm + c["e5"] * dm**2 if m <= c["Mh"] else c["e6"] * dm
    fe = c["e1"] * ss + c["e2"] * ns + c["e3"] * rs + shape
    r = math.sqrt(rjb**2 + c["h_km"] ** 2)
    fp = (c["c1"] + c["c2"] * (m - c["Mref"])) * math.log(r / c["Rref_km"]) + (c["c3"] + c[_DC3[region]]) * (
        r - c["Rref_km"]
    )
    return fe, fp


def _mu_z1_km(k, vs30, region):
    p = "z1_jp" if region == "japan" else "z1_ca"
    n = k[f"{p}_power"]
    ratio = (vs30**n + k[f"{p}_corner_vs"] ** n) / (k[f"{p}_anchor_vs"] ** n + k[f"{p}_corner_vs"] ** n)
    return math.exp(k[f"{p}_coef"] / k[f"{p}_divisor"] * math.log(ratio)) / 1000.0  # metres to km: test side


def _reference(t, m, rake, rjb, vs30, z1, region, rows, k):
    """Return (ln Y in g, tau, phi) from eqs. 3.5 to 3.13 and 4.9 to 4.14 for the row of period code ``t``."""
    c = rows[t]
    fe, fp = _fe_fp(c, m, rake, rjb, region)
    pga = math.exp(sum(_fe_fp(rows[0.0], m, rake, rjb, region)))
    flin = c["c"] * math.log(min(vs30, c["Vc_m_per_s"]) / k["flin_ref_vs30"])
    f2 = c["f4"] * (
        math.exp(c["f5"] * (min(vs30, k["f2_cap"]) - k["f2_shift"]))
        - math.exp(c["f5"] * (k["f2_ref_cap"] - k["f2_ref_shift"]))
    )
    fnl = c["f1"] + f2 * math.log((pga + c["f3"]) / c["f3"])
    mu = _mu_z1_km(k, vs30, region)
    dz1 = (mu if z1 is None else z1) - mu
    if t < k["basin_period_threshold"]:
        fdz = 0.0
    else:
        fdz = c["f6_1_per_km"] * dz1 if dz1 <= c["f7"] / c["f6_1_per_km"] else c["f7"]

    def hinge(a1, a2, h1, h2, off):
        return a1 if m <= h1 else (a1 + (a2 - a1) * (m - off) if m < h2 else a2)

    tau = hinge(c["t1"], c["t2"], k["tau_hinge_1"], k["tau_hinge_2"], k["tau_offset"])
    phim = hinge(c["f1_2"], c["f2"], k["phi_hinge_1"], k["phi_hinge_2"], k["phi_offset"])
    r1, r2 = c["R1_km"], c["R2_km"]
    if rjb <= r1:
        phimr = phim
    elif rjb <= r2:
        phimr = phim + c["DfR"] * math.log(rjb / r1) / math.log(r2 / r1)
    else:
        phimr = phim + c["DfR"]
    v1, v2 = c["V1_m_per_s"], c["V2_m_per_s"]
    if vs30 >= v2:
        phi = phimr
    elif vs30 >= v1:
        phi = phimr - c["DfV"] * math.log(v2 / vs30) / math.log(v2 / v1)
    else:
        phi = phimr - c["DfV"]
    return fe + fp + flin + fnl + fdz, tau, phi


def _inputs(grid, z1):
    m, rake, rjb, vs30 = (np.array(a, dtype=float) for a in zip(*grid, strict=True))
    one = jnp.ones(len(grid))
    rupture = RuptureContext(
        jnp.asarray(m), jnp.asarray(rake), 90 * one, one, one, jnp.asarray(rjb), jnp.asarray(rjb) + 1, jnp.asarray(rjb)
    )
    site = SiteContext(jnp.asarray(vs30), None if z1 is None else jnp.asarray(z1))
    return rupture, site


_GRID = [
    (m, rake, rjb, vs)
    for m in (3.0, 4.7, 5.2, 6.1, 7.4, 8.5)
    for rake in (0.0, 70.0, -100.0)
    for rjb in (0.0, 3.0, 40.0, 150.0, 250.0, 400.0)
    for vs in (150.0, 220.0, 280.0, 500.0, 760.0, 1100.0, 1500.0)
]


@pytest.mark.parametrize("region", ["global", "japan", "china_turkey", "italy"])
@pytest.mark.parametrize("z1_given", [False, True])
def test_bssa14_matches_independent_equations(region, z1_given):
    """Eqs. 3.5 to 3.13, 4.9 to 4.14 (S0 workbook rows): mean, tau, phi, sigma at every tabulated row.

    Law: the model equals a scalar NumPy transcription of the printed equations at round-off, with
    ``n_ops = 16 n_terms``; z1 None uses mu_z1 (dz1 = 0). Key: bssa14 (coeffs, constants).
    """
    rows, k = _rows(), _consts()
    z1 = [0.01 + 0.3 * (i % 7) for i in range(len(_GRID))] if z1_given else None
    rupture, site = _inputs(_GRID, z1)
    model = bssa14.BSSA14.from_registry(region)
    codes = [0.0, *sorted(t for t in rows if t > 0)]
    shift = units.ln_acceleration_shift("g", "m/s^2")
    pred = model.predict(rupture, site, IMSpec(jnp.array(codes), jnp.asarray(0.05)))
    got_mean = (np.asarray(pred.mean_ln) - shift).T
    got_tau, got_phi, got_sig = (np.asarray(x).T for x in (pred.tau, pred.phi, pred.sigma))
    ref = np.array(
        [
            [
                _reference(t, m, r, d, v, None if z1 is None else z1[i], region, rows, k)
                for i, (m, r, d, v) in enumerate(_GRID)
            ]
            for t in codes
        ]
    )
    n_ops = 16 * 5
    assert_array_roundoff(got_mean, ref[:, :, 0], n_ops=n_ops, dtype="float64", label=f"bssa14 mean {region}")
    assert_array_roundoff(got_tau, ref[:, :, 1], n_ops=n_ops, dtype="float64", label=f"bssa14 tau {region}")
    assert_array_roundoff(got_phi, ref[:, :, 2], n_ops=n_ops, dtype="float64", label=f"bssa14 phi {region}")
    assert_array_roundoff(
        got_sig, np.hypot(ref[:, :, 1], ref[:, :, 2]), n_ops=n_ops, dtype="float64", label=f"bssa14 sigma {region}"
    )


# ---------------------------------------------------------------------------------------------------------
# Term structure, interpolation (S2, S5)
# ---------------------------------------------------------------------------------------------------------
def _point(m=6.5, rake=0.0, rjb=20.0, vs30=400.0, z1=None, dtype=jnp.float64):
    a = lambda x: jnp.asarray([x], dtype=dtype)  # noqa: E731
    rupture = RuptureContext(a(m), a(rake), a(90.0), a(1.0), a(10.0), a(rjb), a(rjb + 1.0), a(rjb))
    return rupture, SiteContext(a(vs30), None if z1 is None else a(z1))


def _im(periods, dtype=jnp.float64):
    return IMSpec(jnp.asarray(periods, dtype=dtype), jnp.asarray(0.05, dtype=dtype))


def test_bssa14_terms_sum_to_mean_ln():
    """S2: ``mean_ln - shift`` is the shared left fold of ``terms`` in TERM_ORDER, bitwise, at every row and in between.

    Key: bssa14.coeffs.
    """
    from eqhazard.gmm.base import sum_terms

    model = bssa14.BSSA14.from_registry()
    rupture, site = _point(vs30=250.0)
    periods = [0.0, 0.01, 0.2, 0.6, 1.0, 4.0]
    pred = model.predict(rupture, site, _im(periods))
    terms = model.terms(rupture, site, _im(periods))
    assert tuple(terms) == bssa14.BSSA14.TERM_ORDER
    total = sum_terms(terms, bssa14.BSSA14.TERM_ORDER) + units.ln_acceleration_shift("g", "m/s^2")
    assert np.array_equal(np.asarray(total), np.asarray(pred.mean_ln))
    assert pred.mean_ln.shape == (1, len(periods))


def test_bssa14_exact_at_tabulated_periods():
    """S5: at a tabulated period the result equals the whole-row evaluation of that row, bitwise.

    Key: bssa14.coeffs.
    """
    model = bssa14.BSSA14.from_registry()
    rupture, site = _point()
    im = _im([0.0])
    for i, t in enumerate(np.asarray(model.table.periods)):
        row = model.table.rows[i][None, :]
        direct = model._evaluate(row, rupture, site, im)
        got = model.terms(rupture, site, _im([float(t)]))
        for name in bssa14.BSSA14.TERM_ORDER:
            assert np.array_equal(np.asarray(got[name]), np.asarray(direct.terms[name])), (t, name)


def test_bssa14_interpolation_matches_independent_loglog():
    """S5, 4.2: between rows ``ln Y`` is linear in ln T of the two row evaluations (and not linear in T).

    Law: expected = NumPy ln-ln formula applied to two direct ``predict`` calls at the bracketing periods;
    ``n_ops = 8``. Key: bssa14.coeffs.
    """
    model = bssa14.BSSA14.from_registry()
    rupture, site = _point(m=7.0, rjb=30.0, vs30=300.0)
    tp = np.asarray(model.table.periods)
    differs = False
    for target in (0.2, 1.0, 3.0):
        j = int(np.searchsorted(tp, target))
        for lo, hi in ((tp[j - 1], tp[j]), (tp[j], tp[j + 1])):
            t = math.sqrt(lo * hi)
            y = lambda x: float(model.predict(rupture, site, _im([x])).mean_ln[0, 0])  # noqa: E731
            w = (math.log(t) - math.log(lo)) / (math.log(hi) - math.log(lo))
            expected = (1 - w) * y(float(lo)) + w * y(float(hi))
            got = y(t)
            assert_array_roundoff(got, expected, n_ops=8, dtype="float64", label=f"bssa14 loglog T={t:.4g}")
            lin = y(float(lo)) + (t - lo) / (hi - lo) * (y(float(hi)) - y(float(lo)))
            differs |= abs(lin - expected) > 100 * abs(expected) * np.finfo(float).eps
    assert differs, "a linear-in-T implementation would pass: the check is vacuous"


# ---------------------------------------------------------------------------------------------------------
# Continuity, z default, sigma magnitude dependence, reference rock (eqs. 3.5, 3.13, 4.9, 4.11, 4.12, S4)
# ---------------------------------------------------------------------------------------------------------
def test_bssa14_continuity_at_hinges():
    """Eq. 3.5 at Mh and eq. 3.13 at dz1 = f7/f6 are continuous: the one-sided limits differ by O(step) only.

    Law: ``|f(x+) - f(x-)| <= 2 step (|slope-|+|slope+|) + roundoff``, slopes from the coefficient row (e4, e6;
    f6). Key: bssa14.coeffs, bssa14.constants.
    """
    rows, k = _rows(), _consts()
    model = bssa14.BSSA14.from_registry()
    step = 1e-8
    for t in (0.2, 1.0, 5.0):
        c = rows[t]
        f_e = []
        for sgn in (-1, 1):
            rupture, site = _point(m=c["Mh"] + sgn * step)
            f_e.append(float(model.terms(rupture, site, _im([t]))["F_E"][0, 0]))
        slope = abs(c["e4"]) + abs(c["e6"])
        assert abs(f_e[1] - f_e[0]) <= 2 * step * slope + roundoff_atol(32, max(map(abs, f_e)) + 1.0, "float64")
    c = rows[1.0]
    mu = _mu_z1_km(k, 400.0, "global")
    edge = c["f7"] / c["f6_1_per_km"]
    f_z = []
    for sgn in (-1, 1):
        rupture, site = _point(z1=mu + edge + sgn * step)
        f_z.append(float(model.terms(rupture, site, _im([1.0]))["F_dz1"][0, 0]))
    assert abs(f_z[1] - f_z[0]) <= 2 * step * abs(c["f6_1_per_km"]) + roundoff_atol(32, abs(c["f7"]) + 1.0, "float64")


def test_bssa14_z_default_follows_own_relation_and_is_recorded():
    """Eqs. 4.9a, 4.9b (metres): z1p0 None equals the explicit ``mu_z1`` bitwise and records the relation.

    Key: bssa14.constants (relation rebuilt in the test; the metre to km step is the test's own).
    """
    k = _consts()
    for region, loc in (("global", "eq 4.9a"), ("japan", "eq 4.9b")):
        model = bssa14.BSSA14.from_registry(region)
        rupture, site = _point(vs30=300.0)
        mu = model.default_z1p0(site.vs30)
        assert_array_roundoff(
            mu, [_mu_z1_km(k, 300.0, region)], n_ops=16, dtype="float64", label=f"bssa14 mu_z1 {region}"
        )
        none = model.predict(rupture, site, _im([1.0, 3.0]))
        given = model.predict(rupture, SiteContext(site.vs30, mu), _im([1.0, 3.0]))
        assert np.array_equal(np.asarray(none.mean_ln), np.asarray(given.mean_ln))
        assert none.estimated == (f"z1p0=bssa14.constants:{loc}",)
        assert given.estimated == ()


def test_bssa14_sigma_magnitude_dependence():
    """Eqs. 4.11 and 4.12: tau and phi equal tau1, phi1 at the lower hinge, tau2, phi2 at the upper, linear between.

    Law: evaluated at Rjb <= R1 and Vs30 >= V2 so only phi(M) remains; ``n_ops = 8``. Key: bssa14.
    """
    rows, k = _rows(), _consts()
    model = bssa14.BSSA14.from_registry()
    c = rows[0.2]
    lo, hi = k["tau_hinge_1"], k["tau_hinge_2"]
    for m, wt in ((lo - 1.0, 0.0), (lo, 0.0), (0.5 * (lo + hi), 0.5), (hi, 1.0), (hi + 1.0, 1.0)):
        rupture, site = _point(m=m, rjb=1.0, vs30=c["V2_m_per_s"] + 100.0)
        p = model.predict(rupture, site, _im([0.2]))
        assert_array_roundoff(
            [float(p.tau[0, 0]), float(p.phi[0, 0])],
            [c["t1"] + wt * (c["t2"] - c["t1"]), c["f1_2"] + wt * (c["f2"] - c["f1_2"])],
            n_ops=8,
            dtype="float64",
            label=f"bssa14 sigma(M={m})",
        )


def test_bssa14_reference_rock_recursion():
    """S4, eq. 3.10: PGA_r is the model's own PGA at the reference condition, bitwise.

    Law: ``ln PGA_r`` equals the summed PGA terms at Vs30 = pgar_vs30 (F_lin = F_nl = F_dz1 = 0 there, f1 = 0 for
    PGA). Key: bssa14.constants.
    """
    from eqhazard.gmm.base import sum_terms

    k = _consts()
    model = bssa14.BSSA14.from_registry()
    for m, rake, rjb in ((4.5, 0.0, 5.0), (6.5, 70.0, 60.0), (8.0, -100.0, 0.0)):
        rupture, site = _point(m=m, rake=rake, rjb=rjb, vs30=k["pgar_vs30"])
        terms = model.terms(rupture, site, IMSpec(jnp.zeros(1), jnp.asarray(0.05), kind="PGA"))
        assert np.array_equal(
            np.asarray(sum_terms(terms, bssa14.BSSA14.TERM_ORDER))[:, 0], np.asarray(model.ln_pgar(rupture))
        )
        for name in ("F_lin", "F_nl", "F_dz1"):
            assert float(terms[name][0, 0]) == 0.0


# ---------------------------------------------------------------------------------------------------------
# Gradients, dtype, jit, vmap, invalid inputs
# ---------------------------------------------------------------------------------------------------------
def test_bssa14_gradients_finite_in_every_branch():
    """S6, S7: d mean_ln, d sigma over M, Rjb, Vs30 and z1 are finite in every piecewise branch.

    Points: M below and above Mh; Rjb = 0, below R1, between R1 and R2, beyond R2; Vs30 below V1, between V1 and V2,
    above V2; dz1 below and above its hinge; basin term inactive (0.2 s) and active (3 s). Key: bssa14.
    """
    import jax

    rows = _rows()
    model = bssa14.BSSA14.from_registry()
    c = rows[3.0]
    edge = c["f7"] / c["f6_1_per_km"]
    cases = [
        (m, d, v)
        for m in (3.2, 5.0, 7.5)
        for d in (0.0, 0.5 * c["R1_km"], 0.5 * (c["R1_km"] + c["R2_km"]), 1.2 * c["R2_km"])
        for v in (0.5 * (c["V1_m_per_s"] + 150.0), 0.5 * (c["V1_m_per_s"] + c["V2_m_per_s"]), 600.0, 1400.0)
    ]
    m0, d0, v0 = (jnp.asarray(a) for a in zip(*cases, strict=True))
    one = jnp.ones_like(m0)
    base = RuptureContext(m0, 0.0 * one, 90 * one, one, one, d0, d0 + 1, d0)
    mu = model.default_z1p0(v0)
    for t in (0.2, 3.0):
        for z1 in (None, mu + 0.5 * edge, mu + 2.0 * edge):

            def f(x, z1=z1, t=t):
                r = dataclasses.replace(base, magnitude=x[0], rjb=x[1])
                s = SiteContext(x[2], z1)
                p = model.predict(r, s, _im([t]))
                return p.mean_ln.sum() + p.sigma.sum()

            g = jax.grad(f)(jnp.stack([m0, d0, v0]))
            assert bool(jnp.all(jnp.isfinite(g))), (t, z1 is None)
            assert float(jnp.abs(g).max()) > 0


def test_bssa14_dtype_jit_vmap_agree():
    """Float32 vs float64, ``filter_jit`` vs eager and ``vmap`` vs batched agree at round-off.

    Law: ``n_ops = 16 n_terms``, scale ``max |ln Y|`` (``assert_array_roundoff``). Key: bssa14.
    """
    import equinox as eqx
    import jax

    model = bssa14.BSSA14.from_registry()
    periods = [0.0, 0.3, 2.0]
    r64, s64 = _point(m=6.8, rake=70.0, rjb=45.0, vs30=250.0, z1=0.4)
    p64 = model.predict(r64, s64, _im(periods))
    for dtype in ("float32", "float64"):
        rupture, site = _point(m=6.8, rake=70.0, rjb=45.0, vs30=250.0, z1=0.4, dtype=getattr(jnp, dtype))
        im = _im(periods, getattr(jnp, dtype))
        eager = model.predict(rupture, site, im)
        jitted = eqx.filter_jit(model.predict)(rupture, site, im)
        label = f"bssa14 {dtype}"
        for name in ("mean_ln", "tau", "phi", "sigma"):
            assert_array_roundoff(
                getattr(jitted, name), getattr(eager, name), n_ops=80, dtype=dtype, label=f"{label} jit {name}"
            )
            assert_array_roundoff(
                getattr(eager, name),
                getattr(p64, name),
                n_ops=80,
                dtype=dtype,
                label=f"{label} vs float64 {name}",
            )
    batch_r, batch_s = _inputs(_GRID[:6], None)
    batched = model.predict(batch_r, batch_s, _im(periods))

    def one(r, s):
        return model.predict(
            jax.tree_util.tree_map(lambda a: a[None], r), jax.tree_util.tree_map(lambda a: a[None], s), _im(periods)
        ).mean_ln[0]

    mapped = jax.vmap(one)(batch_r, batch_s)
    assert_array_roundoff(mapped, batched.mean_ln, n_ops=80, dtype="float64", label="bssa14 vmap")


def test_bssa14_invalid_inputs_raise():
    """R2: out-of-validity, wrong component, damping, period and region raise ``ValueError``; jit raises at run time.

    Law: one value just beyond each validity row. Key: bssa14.validity.
    """
    import equinox as eqx

    model = bssa14.BSSA14.from_registry()
    v = {i.name: i for i in bssa14.BSSA14.metadata.validity}
    ok = _point()
    model.predict(*ok, _im([1.0]))
    cases = {
        "magnitude": _point(m=v["magnitude"].hi + 0.1),
        "magnitude lo": _point(m=v["magnitude"].lo - 0.1),
        "rjb": _point(rjb=v["rjb"].hi + 1.0),
        "rjb neg": _point(rjb=-1.0),
        "vs30": _point(vs30=v["vs30"].lo - 1.0),
        "vs30 hi": _point(vs30=v["vs30"].hi + 1.0),
    }
    for name, (r, s) in cases.items():
        with pytest.raises(ValueError, match=name.split()[0]):
            model.predict(r, s, _im([1.0]))
    smallest = float(model.table.periods[0])
    for bad in (0.5 * smallest, float(model.table.periods[-1]) * 1.1):
        with pytest.raises(ValueError, match="period"):
            model.predict(*ok, _im([bad]))
    with pytest.raises(ValueError, match="RotD50"):
        model.predict(*ok, IMSpec(jnp.array([1.0]), jnp.asarray(0.05), component="GMRotI50"))
    with pytest.raises(ValueError, match="damping"):
        model.predict(*ok, IMSpec(jnp.array([1.0]), jnp.asarray(0.02)))
    with pytest.raises((ValueError, jaxtyping.TypeCheckError)):
        bssa14.BSSA14.from_registry("mars")  # type: ignore[arg-type]
    r, s = cases["rjb"]
    with pytest.raises(Exception, match="rjb"):
        eqx.filter_jit(model.predict)(r, s, _im([1.0]))
