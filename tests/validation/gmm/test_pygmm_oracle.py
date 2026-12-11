"""P03-C03: agreement of the five GMMs with pygmm 0.9.1 on grid 4.1, and of the interpolation rule on 4.2.

Reference keys read: the five model containers ``ask14``, ``bssa14``, ``cb14``, ``cy14``, ``i14`` (through the model
constructors). Oracle: pygmm 0.9.1 (MIT), used as a black box (scenario in, ln Y and ln sigma out; the one place its
published coefficient tables are read is ``test_explained_bssa14_table_digits``). Evidence recorded as ORACLE
AGREEMENT only (rule 4): pygmm is not a reference for the equations.

Laws. ``test_pygmm_agreement[<k>-<geometry>-<z>]``: on grid 4.1 (M 5 to 8, Rrup 1 to 200 km, Vs30 270 and 760 m/s,
IM PGA and SA at 0.2, 1 and 3 s, a vertical strike-slip fault and a 45 degree reverse fault with footwall and
hanging-wall sites, z1.0 and z2.5 explicit and then None) ``|ln Y_ours - ln Y_pygmm|`` and ``|sigma_ours -
sigma_pygmm|`` are within ``roundoff_atol(16 n_terms + 64, sum |terms|, float64)``, or the (model, geometry, IM) is in
``EXPLAINED`` with a cause id that appears in ``docs/decisions/references.md`` and a confirming test
``test_explained_<cause>`` that removes the cause and then agrees within the same bound (rule 4). Points outside a
model's validity: our model must raise ValueError (asserted), the oracle value is logged only. Every point is logged to
``artifacts/gmm/pygmm_<k>.csv`` with the oracle value, the difference and the explanation.

``test_pygmm_interpolated[<k>-<geometry>-<z>]``: on the 4.2 periods (geometric means of the tabulated periods that
bracket 0.2, 1 and 3 s, computed from the table at test time) the expected value is NOT pygmm's: it is the test's own
NumPy ln-ln interpolation of our model at the bracketing tabulated periods (themselves oracle-checked above); pygmm's
value at those periods is logged as a diagnostic.
"""

import csv
import dataclasses
import math
import pathlib
import re

import _oracle as O
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core import units
from eqhazard.core.interfaces import IMSpec
from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import assert_roundoff, roundoff_atol

pytestmark = [pytest.mark.validation, *reference_marks(*O.KEYS)]

ROOT = pathlib.Path(__file__).resolve().parents[3]
SHIFT = units.ln_acceleration_shift("g", "m/s^2")
ARTIFACTS = ROOT / "artifacts" / "gmm"
PYGMM_VERSION = "0.9.1"
CAUSES_DOC = ROOT / "docs" / "decisions" / "references.md"


def test_pygmm_version_and_python_are_the_pinned_ones():
    """The oracle is pygmm 0.9.1 on Python >= 3.13 (contract 5.3); anything else FAILS, it is not skipped."""
    import importlib.metadata
    import sys

    assert importlib.metadata.version("pygmm") == PYGMM_VERSION, "pygmm must be 0.9.1 (uv.lock, Python >= 3.13)"
    assert sys.version_info >= (3, 13), "the oracle runs on Python 3.13 (uv.lock resolves pygmm 0.8.0 below it)"


# (model, geometry or None for every geometry, periods affected or None for every IM, cause id). A difference is
# explained when any entry applies. Each cause id appears in docs/decisions/references.md and has a confirming test
# ``test_explained_<cause>`` below.
EXPLAINED = (
    ("ask14", "reverse_hanging_wall", None, "pygmm_hanging_wall_flag"),
    ("cy14", "reverse_hanging_wall", None, "pygmm_hanging_wall_flag"),
    ("bssa14", None, (0.2, 1.0, 3.0), "bssa14_table_digits"),
    ("cy14", None, (1.0, 3.0), "cy14_z1_reference"),
)


def _explanations(k: str, geometry: str, period: float) -> list[tuple[int, str]]:
    """Return ``(entry index, cause)`` of every EXPLAINED entry that applies to the model, geometry and IM."""
    return [
        (i, cause)
        for i, (mk, geo, periods, cause) in enumerate(EXPLAINED)
        if mk == k and geo in (None, geometry) and (periods is None or period in periods)
    ]


@pytest.fixture(scope="module", autouse=True)
def _fresh_logs():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for k in O.KEYS:
        (ARTIFACTS / f"pygmm_{k}.csv").unlink(missing_ok=True)
        (ARTIFACTS / f"pygmm_interp_{k}.csv").unlink(missing_ok=True)
    return


def _log(k: str, rows: list[list[object]]) -> None:
    path = ARTIFACTS / f"pygmm_{k}.csv"
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(
                [
                    "geometry",
                    "z",
                    "magnitude",
                    "rrup",
                    "vs30",
                    "period",
                    "ln_y_ours_g",
                    "ln_y_pygmm_g",
                    "d_ln_y",
                    "sigma_ours",
                    "sigma_pygmm",
                    "d_sigma",
                    "atol",
                    "explained_by",
                    "status",
                ]
            )
        w.writerows(rows)


def _atol(model, rupture, site, periods) -> np.ndarray:
    """Return ``roundoff_atol(16 n_terms + 64, sum |terms|, float64)`` per (scenario, period)."""
    terms = model.terms(rupture, site, IMSpec(periods=jnp.asarray(periods), damping=jnp.asarray(0.05)))
    scale = np.asarray(sum(jnp.abs(t) for t in terms.values()))
    n_ops = 16 * len(terms) + 64
    return np.vectorize(lambda s: roundoff_atol(n_ops, float(s), "float64"))(scale)


def _im_of(periods):
    return IMSpec(periods=jnp.asarray(periods), damping=jnp.asarray(0.05))


POINTS = [(k, g, z) for k in O.KEYS for g in O.GEOMETRIES for z in ("explicit", "none")]


@pytest.mark.parametrize(("k", "geometry", "z"), POINTS, ids=str)
def test_pygmm_agreement(k, geometry, z):
    """Our ln Y and sigma agree with pygmm 0.9.1 at round-off, or the difference is EXPLAINED with a confirming test."""
    explicit = z == "explicit"
    model = O.model_of(k)
    pts = [p for p in O.grid_points() if p["geometry"] == geometry]
    ok, outside = [], []
    for p in pts:
        (outside if any(O.outside_validity(model, p, t) for t in O.IM_PERIODS) else ok).append(p)
    for p in outside:  # our model must raise outside its validity; the oracle value is logged only
        with pytest.raises(ValueError, match="outside"):
            O.ours(model, [p], O.IM_PERIODS, explicit_z=explicit)
    if not ok:
        assert k == "i14", f"{k}: every grid point of {geometry} is outside the validity"
        return
    pred = O.ours(model, ok, O.IM_PERIODS, explicit_z=explicit)
    rupture, site = O.contexts(ok, explicit_z=explicit)
    atol = _atol(model, rupture, site, O.IM_PERIODS)
    rows, unexplained, hit = [], [], set()
    for i, p in enumerate(ok):
        y, s = O.pygmm_values(k, O.pygmm_scenario(p, explicit_z=explicit), O.IM_PERIODS)
        for j, t in enumerate(O.IM_PERIODS):
            mine = float(pred.mean_ln[i, j]) - SHIFT
            d_y, d_s = mine - float(y[j]), float(pred.sigma[i, j]) - float(s[j])
            differs = abs(d_y) > atol[i, j] or abs(d_s) > atol[i, j]
            applicable = _explanations(k, geometry, t) if differs else []
            cause = "+".join(c for _, c in applicable)
            if differs and not applicable:
                unexplained.append((p["magnitude"], p["target_rrup"], p["vs30"], t, d_y, d_s))
            hit.update(i for i, _ in applicable)
            status = "agree" if not differs else ("explained" if cause else "UNEXPLAINED")
            rows.append(
                [
                    *(geometry, z, p["magnitude"], p["target_rrup"], p["vs30"], t, mine, float(y[j]), d_y),
                    *(float(pred.sigma[i, j]), float(s[j]), d_s, atol[i, j], cause or "", status),
                ]
            )
    _log(k, rows)
    assert not unexplained, f"{k} {geometry} {z}: differences with no cause: {unexplained[:5]} ({len(unexplained)})"
    applicable = {i for i, (mk, geo, _, _) in enumerate(EXPLAINED) if mk == k and geo in (None, geometry)}
    assert applicable <= hit, f"{k} {geometry} {z}: stale EXPLAINED entries {[EXPLAINED[i] for i in applicable - hit]}"


def _bracket_periods(table_periods: np.ndarray) -> list[tuple[float, float, float]]:
    """Return ``(T_lo, T_hi, sqrt(T_lo T_hi))`` of the tabulated pair that brackets each of 0.2, 1 and 3 s (4.2)."""
    out = []
    for target in (0.2, 1.0, 3.0):
        hi = int(np.searchsorted(table_periods, target, side="right"))
        lo = hi - 1
        if lo < 0 or hi >= table_periods.shape[0]:
            raise AssertionError(f"no bracketing pair for {target} s in the table")
        t_lo, t_hi = float(table_periods[lo]), float(table_periods[hi])
        out.append((t_lo, t_hi, math.sqrt(t_lo * t_hi)))
    return out


@pytest.mark.parametrize(("k", "geometry", "z"), POINTS, ids=str)
def test_pygmm_interpolated(k, geometry, z):
    """Our model at a non-tabulated period equals the test's own ln-ln interpolation of our tabulated values.

    Law (S5): ``ln Y(T) = (1 - w) ln Y(T_lo) + w ln Y(T_hi)``, ``w = (ln T - ln T_lo) / (ln T_hi - ln T_lo)``, with the
    two ends from direct ``predict`` calls (oracle-checked in ``test_pygmm_agreement``). pygmm's value at ``T`` is
    logged only (its interpolation convention is the explained cause of any difference).
    """
    explicit = z == "explicit"
    model = O.model_of(k)
    table = model.table if hasattr(model, "table") else model.table_small
    pts = [p for p in O.grid_points() if p["geometry"] == geometry and not O.outside_validity(model, p, 1.0)]
    if not pts:
        assert k == "i14"
        return
    rows = []
    for t_lo, t_hi, t in _bracket_periods(np.asarray(table.periods)):
        pred_mid = O.ours(model, pts, (t,), explicit_z=explicit)
        pred_ends = O.ours(model, pts, (t_lo, t_hi), explicit_z=explicit)
        w = (math.log(t) - math.log(t_lo)) / (math.log(t_hi) - math.log(t_lo))
        ln_lo, ln_hi = np.asarray(pred_ends.mean_ln[:, 0]), np.asarray(pred_ends.mean_ln[:, 1])
        expected = (1 - w) * ln_lo + w * ln_hi
        scale = float(np.max(np.maximum(np.abs(ln_lo), np.abs(ln_hi))))
        # conditioning of w (base.py note): max|ln T| / (ln T_hi - ln T_lo) relative precision is lost in w
        cond = max(abs(math.log(t_lo)), abs(math.log(t_hi))) / (math.log(t_hi) - math.log(t_lo))
        n_ops = 8 + 8 * math.ceil(cond)
        defect = float(np.max(np.abs(np.asarray(pred_mid.mean_ln[:, 0]) - expected)))
        assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"{k} {geometry} {z} T={t:.4g}")
        # a linear-in-T interpolation would differ by more than the bound on at least some of the grid (non-vacuity)
        w_lin = (t - t_lo) / (t_hi - t_lo)
        lin = (1 - w_lin) * ln_lo + w_lin * ln_hi
        assert float(np.max(np.abs(lin - expected))) > roundoff_atol(n_ops, scale, "float64")
        for i, p in enumerate(pts[:: max(1, len(pts) // 8)]):  # diagnostic: pygmm at T (logged only)
            y, _ = O.pygmm_values(k, O.pygmm_scenario(p, explicit_z=explicit), (t,))
            idx = i * max(1, len(pts) // 8)
            rows.append([geometry, z, p["magnitude"], p["target_rrup"], p["vs30"], t, expected[idx], y[0] + SHIFT])
    path = ARTIFACTS / f"pygmm_interp_{k}.csv"
    with path.open("a", newline="") as fh:
        csv.writer(fh).writerows(rows)


def test_explained_causes_are_documented():
    """Every cause id in ``EXPLAINED`` is in docs/decisions/references.md and has a ``test_explained_`` function."""
    text = CAUSES_DOC.read_text(encoding="utf-8")
    source = pathlib.Path(__file__).read_text(encoding="utf-8")
    for *_, cause in EXPLAINED:
        assert re.search(rf"\b{cause}\b", text), f"cause {cause} is not recorded in {CAUSES_DOC.name}"
        assert f"def test_explained_{cause}(" in source, f"no confirming test for {cause}"


# ----------------------------------------------------------------------------------------------------------
# Confirming tests: remove the cause, then agree within the round-off bound (rule 4)
# ----------------------------------------------------------------------------------------------------------
def _agree_after_removal(k, pts, explicit, ours_ln_y_g, periods, rupture, site, model, label):
    """Assert ``ours_ln_y_g`` (n, period) equals pygmm's value to ``roundoff_atol(16 n + 64, sum|terms|)``."""
    atol = _atol(model, rupture, site, periods)
    for i, p in enumerate(pts):
        y, _ = O.pygmm_values(k, O.pygmm_scenario(p, explicit_z=explicit), periods)
        for j in range(len(periods)):
            assert abs(float(ours_ln_y_g[i, j]) - float(y[j])) <= atol[i, j], (label, p["magnitude"], p["target_rrup"])


@pytest.mark.parametrize("k", ["ask14", "cy14"])
def test_explained_pygmm_hanging_wall_flag(k):
    """Pygmm takes the hanging-wall indicator as an input (default False); ASK14 and CY14 define it as ``Rx >= 0``.

    Equations: ASK14 report 2013/04 eq. 4.10 and CY14 report 2013/07 (F_HW = 1 for Rx >= 0) and the models' hanging-wall
    terms ``f4`` and ``f_hw``. Removing the cause = passing ``on_hanging_wall = (Rx >= 0)``: pygmm then agrees at
    round-off (CY14 at T = 0 and 0.2 s, where its other cause is absent). With the flag left at its default pygmm
    differs, by a non-zero hanging-wall term (asserted). For ASK14 the default-flag value is also our model with the
    hanging-wall term switched off: ``T1(dip) = 0`` at ``dip = 90`` removes ``f4`` (it also enters the reference-rock
    Sa1180 of the site term, so the difference is not ``f4`` alone) and the other terms do not read the dip.
    """
    model = O.model_of(k)
    periods = O.IM_PERIODS if k == "ask14" else (0.0, 0.2)
    pts = [
        p
        for p in O.grid_points()
        if p["geometry"] == "reverse_hanging_wall" and not O.outside_validity(model, p, 3.0) and p["rx"] >= 0
    ][::7]
    assert pts
    rupture, site = O.contexts(pts, explicit_z=True)
    im = _im_of(periods)
    mine = np.asarray(model.predict(rupture, site, im).mean_ln) - SHIFT
    term = np.asarray(model.terms(rupture, site, im)["f4" if k == "ask14" else "f_hw"])
    atol = _atol(model, rupture, site, periods)
    mine_no_hw = mine
    if k == "ask14":
        flat = dataclasses.replace(rupture, dip=jnp.full_like(rupture.dip, 90.0))
        mine_no_hw = np.asarray(model.predict(flat, site, im).mean_ln) - SHIFT
    worst_default = 0.0
    for i, p in enumerate(pts):
        flagged, _ = O.pygmm_values(k, O.pygmm_scenario(p, explicit_z=True, on_hanging_wall=True), periods)
        default, _ = O.pygmm_values(k, O.pygmm_scenario(p, explicit_z=True), periods)
        for j in range(len(periods)):
            assert abs(mine[i, j] - flagged[j]) <= atol[i, j]
            worst_default = max(worst_default, abs(mine[i, j] - default[j]))
            if k == "ask14":
                assert abs(mine_no_hw[i, j] - default[j]) <= atol[i, j]
    assert float(np.max(np.abs(term))) > 1e3 * float(np.max(atol))  # the hanging-wall term is non-zero somewhere
    assert worst_default > 1e3 * float(np.max(atol))  # the default flag really changes pygmm's value


def test_explained_bssa14_table_digits():
    """Pygmm's BSSA14 coefficient table carries more digits than the registry table (the workbook v5.7 values).

    Removing the cause: inject pygmm's published ``COEFF`` columns (matched by name, at the tabulated periods) into our
    ``CoefficientTable`` through ``dataclasses.replace``; our equations then agree with pygmm at round-off at every
    IM and geometry of the grid. The cell comparison itself is ``test_table_vs_pygmm.py``.
    """
    import pygmm
    from _tables import inject_pygmm_columns

    model = O.model_of("bssa14")
    coeff = pygmm.BooreStewartSeyhanAtkinson2014.COEFF
    table = inject_pygmm_columns("bssa14", model.table, coeff)
    patched = dataclasses.replace(model, table=table)
    pts = [p for p in O.grid_points() if p["geometry"] in ("ss_vertical", "reverse_hanging_wall")][::5]
    pred = O.ours(patched, pts, O.IM_PERIODS, explicit_z=False)
    rupture, site = O.contexts(pts, explicit_z=False)
    before = O.ours(model, pts, O.IM_PERIODS, explicit_z=False)
    assert float(np.max(np.abs(np.asarray(before.mean_ln - pred.mean_ln)))) > 1e-6  # the digits matter
    _agree_after_removal(
        "bssa14", pts, False, np.asarray(pred.mean_ln) - SHIFT, O.IM_PERIODS, rupture, site, patched, "bssa14 digits"
    )


def _cy14_implied_z1_reference(model, p: dict, period: float, explicit: bool) -> tuple[float, float, float]:
    """Return ``(delta_ours, delta_pygmm)`` of the basin term at ``period``: implied from the two black boxes.

    CY14 basin term ``f_z1 = phi5 (1 - exp(-delta / phi6))`` (report 2013/07 eq. 2.1 to 2.4 as used by the model); our
    ``f_z1`` is the model's own term and pygmm's is ``ln Y_pygmm - (ln Y_ours - f_z1_ours)``. Both are inverted for
    ``delta``. Returns the two ``delta`` values in METRES (the report's unit for dZ1.0) and the scale
    ``|ln Y| / |phi5 / phi6|`` of their inversion round-off.
    """
    table = model.table
    row = int(np.argmin(np.abs(np.asarray(table.periods) - period)))
    phi5 = float(table.rows[row, table.col("f5")])
    phi6 = float(table.rows[row, table.col("f6")])
    rupture, site = O.contexts([p], explicit_z=explicit)
    im = _im_of((period,))
    f_ours = float(model.terms(rupture, site, im)["f_z1"][0, 0])
    ln_ours = float(model.predict(rupture, site, im).mean_ln[0, 0]) - SHIFT
    y, _ = O.pygmm_values("cy14", O.pygmm_scenario(p, explicit_z=explicit), (period,))
    f_pyg = float(y[0]) - (ln_ours - f_ours)

    def delta(f: float) -> float:
        return -phi6 * math.log(1.0 - f / phi5)

    sensitivity = abs(phi5 / phi6)  # |d f / d delta| at delta = 0 (per metre); the exponential only lowers it
    return delta(f_ours), delta(f_pyg), abs(ln_ours) / sensitivity


def test_explained_cy14_z1_reference():
    """The CY14 differences are the basin term: pygmm's Z1.0 reference depth differs from ours (same equation form).

    Equation: CY14 eq. for the basin term ``phi5 (1 - exp(-dZ1 / phi6))`` with ``dZ1 = Z1.0 - Z1ref(Vs30)`` (the
    constants of the reference relation are the workbook v5.7 values here, D4/D7). Method (black box): at one probe
    point per Vs30 the implied ``dZ1`` of pygmm is obtained from its ln Y; the implied reference depth ``Z1ref_pyg =
    Z1.0 - dZ1_pyg`` must be independent of the probe's magnitude, distance and period (asserted), and our model
    evaluated with ``Z1.0`` moved by ``Z1ref_ours - Z1ref_pyg`` (that is, the cause removed) agrees with pygmm at
    round-off at EVERY grid point of the strike-slip geometry for T = 1 and 3 s, for explicit z and for None.
    """
    model = O.model_of("cy14")
    pts_all = [p for p in O.grid_points() if p["geometry"] == "ss_vertical"]
    for explicit in (True, False):
        for vs30 in O.VS30S:
            sel = [p for p in pts_all if p["vs30"] == vs30]
            probes = [
                next(p for p in sel if p["magnitude"] == 6.5 and p["target_rrup"] == 20.0),
                next(p for p in sel if p["magnitude"] == 7.5 and p["target_rrup"] == 5.0),
            ]
            shifts, scales = [], []
            for probe in probes:
                for period in (1.0, 3.0):
                    d_ours, d_pyg, scale = _cy14_implied_z1_reference(model, probe, period, explicit)
                    shifts.append(d_pyg - d_ours)
                    scales.append(scale)  # dZ1_pyg - dZ1_ours = Z1ref_ours - Z1ref_pyg
            spread = max(shifts) - min(shifts)
            # inverting f for delta amplifies the round-off of ln Y by 1 / |df/ddelta| (<= |phi6 / phi5|, growth aside)
            n_ops = 4 * (16 * len(model.TERM_ORDER) + 64)
            assert_roundoff(spread, scale=max(scales), n_ops=n_ops, dtype="float64", label=f"cy14 Z1ref {vs30}")
            shift_km = float(units.convert_length(jnp.asarray(float(np.mean(shifts))), "m", "km"))
            assert abs(shift_km) > 0  # the cause is real
            for geometry in O.GEOMETRIES:  # the offset does not depend on the geometry (checked here)
                every = [p for p in O.grid_points() if p["geometry"] == geometry and p["vs30"] == vs30]
                rupture, site = O.contexts(every, explicit_z=True)
                if not explicit:  # None: our default relation, made explicit by the model's own function
                    site = dataclasses.replace(site, z1p0=model.default_z1p0(site.vs30))
                assert site.z1p0 is not None
                site = dataclasses.replace(site, z1p0=site.z1p0 + shift_km)
                pred = np.asarray(model.predict(rupture, site, _im_of((1.0, 3.0))).mean_ln) - SHIFT
                atol = _atol(model, rupture, site, (1.0, 3.0))
                for i, p in enumerate(every):
                    # the hanging-wall flag cause is removed as in test_explained_pygmm_hanging_wall_flag
                    flag = bool(p["rx"] >= 0 and p["dip"] < 90.0)
                    scenario = O.pygmm_scenario(p, explicit_z=explicit, on_hanging_wall=flag)
                    y, _ = O.pygmm_values("cy14", scenario, (1.0, 3.0))
                    for j in range(2):
                        label = (geometry, explicit, vs30, p["magnitude"], p["target_rrup"])
                        assert abs(pred[i, j] - y[j]) <= atol[i, j], label
