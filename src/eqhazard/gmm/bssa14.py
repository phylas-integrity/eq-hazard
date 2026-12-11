# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Boore, Stewart, Seyhan and Atkinson (2014) NGA-West2 ground-motion model, BSSA14 (contract phase-03 S8 to S12).

Source versions (S0, step 0)
    Coefficients and constants: developers' workbook ``NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm``
    (sha256 ``05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b``), sheet title cell A1 verbatim:
    "BOORE - STEWART - SEYHAN - ATKINSON - NGA-WEST2 MODEL COEFFICIENTS [BSSA14] (EQS 2013) & sigma updates:".
    Equations: PEER report 2013/05 (printed page = PDF page - 25), checked against the workbook VBA (module with
    ``BSSA_14``, ``BSSA14_stdev``, ``PGAr_calc``, ``dz1_calc``). No constant differs between workbook and report.

Governing equations (quoted from PEER 2013/05; ``Y`` in g)
    (3.6, p. 17) ``ln Y = F_E(M, mech) + F_P(R_JB, M, region) + F_S(V_S30, M, R_JB, z_1) + eps sigma``.
    (3.5, p. 17) ``F_E = e0 U + e1 SS + e2 NS + e3 RS + e4 (M - Mh) + e5 (M - Mh)^2`` for ``M <= Mh`` and
    ``... + e6 (M - Mh)`` for ``M > Mh``; ``U, SS, NS, RS`` are the dummy variables of Table 3.1.
    (3.3, 3.4, p. 17) ``F_P,B = [c1 + c2 (M - Mref)] ln(R / Rref) + c3 (R - Rref)``, ``R = sqrt(R_JB^2 + h^2)``;
    (3.7, p. 18) ``F_P = F_P,B + Dc3 (R - Rref)`` with the region column of Dc3.
    (3.8, p. 18) ``F_S,B = ln F_lin + ln F_nl``; (3.9, p. 18) ``ln F_lin = c ln(V_S30 / Vref)`` for ``V_S30 <= Vc``
    and ``c ln(Vc / Vref)`` above; (3.10, p. 19) ``ln F_nl = f1 + f2 ln[(PGA_r + f3) / f3]``;
    (3.11, p. 19) ``f2 = f4 [exp{f5 (min(V_S30, 760) - 360)} - exp{f5 (760 - 360)}]``; ``PGA_r`` is the median PGA
    (in g) for reference rock evaluated with (3.1) for rock conditions: the workbook ``PGAr_calc`` evaluates
    ``exp(F_E + F_P)`` with the PGA row and no site term (S4, one level).
    (3.12, 3.13, p. 19) ``F_S = F_S,B + F_dz1(dz1)``; ``F_dz1 = 0`` for ``T < 0.65``; for ``T >= 0.65``
    ``f6 dz1`` if ``dz1 <= f7 / f6`` and ``f7`` otherwise; ``dz1 = z1 - mu_z1(V_S30)``; default ``dz1 = 0``.
    (4.9a, 4.9b, p. 58) ``ln(mu_z1) = (-7.15 / 4) ln[(V^4 + 570.94^4) / (1360^4 + 570.94^4)]`` (California) and
    ``(-5.23 / 2) ln[(V^2 + 412.39^2) / (1360^2 + 412.39^2)]`` (Japan), ``mu_z1`` in METRES (the workbook
    divides by 1000; here ``units.convert_length``).
    (4.11, p. 73) ``tau(M) = tau1`` (``M <= 4.5``), ``tau1 + (tau2 - tau1)(M - 4.5)`` (``4.5 < M < 5.5``), ``tau2``
    (``M >= 5.5``); (4.12, p. 75) the same for ``phi(M)``; (4.13, p. 78) ``phi(M, R_JB) = phi(M)`` for
    ``R_JB <= R1``, ``+ dphi_R ln(R_JB / R1) / ln(R2 / R1)`` for ``R1 < R_JB <= R2``, ``+ dphi_R`` beyond;
    (4.14, p. 80) ``phi(M, R_JB, V_S30) = phi(M, R_JB)`` for ``V_S30 >= V2``, ``- dphi_V ln(V2 / V_S30) /
    ln(V2 / V1)`` for ``V1 <= V_S30 <= V2``, ``- dphi_V`` below. ``sigma = sqrt(tau^2 + phi^2)`` (3.2).
    The numbers printed above are quotes of the report; the code reads every one of them from the registry leaves
    ``bssa14.coeffs`` and ``bssa14.constants`` (``reference``), none is typed.
Design accuracy
    Round-off only: a sum of five terms of a few operations each (S2); log-period interpolation per S5.
AD modes and non-smooth points
    ``jvp`` and ``vjp`` with respect to magnitude, the distance path (``rjb``) and Vs30. Kinks: Mh (row and PGA row),
    the tau and phi magnitude hinges, R1 and R2, Vc, the Vs30 cap in f2, V1 and V2, the dz1 hinge f7 / f6, the
    basin period threshold (a discontinuity in the row period, not differentiated) and the style-of-faulting
    windows (discontinuities in rake). ``kinks`` returns the signed distances.
Invariants
    ``sigma_positive``, ``sigma_decomposition``; ``F_E`` and ``F_dz1`` are continuous at their hinges.
Provenance behaviour
    No Motion is produced or consumed.
Validity range
    Registry leaf ``bssa14.validity`` (D10: only stated applicability limits). M 3.0 to 8.5 is the envelope: the
    normal-slip upper limit 7.0 is a mechanism limit kept here, not in the leaf (D8b). ``Rjb_max``: the workbook
    sheet ``Model Applicability`` and the report abstract say 400 km, report section 5.1 p. 85 says 300 km; the
    SHEET value is stored (D10) and the disagreement is recorded here. ``z1`` 0 to 3 km is not a validity row.
Known limitations
    Fault type: the report defines the dummy variables (Table 3.1) but no rake rule. The mechanism is taken from
    the rake with the windows of the BA08 row of Kaklamanos et al. (2011) Table 2 (reverse 30 to 150 deg, normal
    -150 to -30 deg, closed; strike-slip otherwise), written as ``sin(rake) >= 1/2`` and ``<= -1/2`` so that no
    angle is typed; ``U`` (unspecified) is never selected. A rake exactly on a window edge can fall on either
    side by round-off. Aftershock terms and regions other than the Dc3 groups are out of scope. The workbook
    sentinel ``Z1 = 999`` is not implemented (``z1p0=None`` is the default). The columns ``f1_2``, ``f2``,
    ``t1``, ``t2`` are phi1, phi2, tau1, tau2 (the sheet prints Greek letters as Latin look-alikes; VBA Cof(32..35)).
"""

from collections.abc import Callable
from typing import ClassVar, Literal

import equinox as eqx
import jax.numpy as jnp
from jax.core import Tracer
from jaxtyping import Array, Float

from eqhazard.core import units
from eqhazard.core.interfaces import (
    AbstractGroundMotionModel,
    GMMPrediction,
    IMSpec,
    ModelEntry,
    ModelMetadata,
    RuptureContext,
    SiteContext,
)
from eqhazard.gmm.base import (
    CoefficientTable,
    Evaluation,
    check_static_inputs,
    flag_traced_inputs,
    interpolated_evaluation,
    load_constants,
    load_table,
    model_predict,
    safe_log,
    select_rows,
    validity_from_registry,
)

__all__ = ["BSSA14", "COLUMNS", "CONSTANTS", "ENTRIES", "REFERENCE_KEYS", "VALIDITY_NAMES", "VALIDITY_UNITS"]

# Header of the leaf ``bssa14.coeffs`` (copied verbatim from its ``# columns:`` line; 37 names).
COLUMNS: tuple[str, ...] = (
    "T_s",
    "e0",
    "e1",
    "e2",
    "e3",
    "e4",
    "e5",
    "e6",
    "Mh",
    "c1",
    "c2",
    "c3",
    "Mref",
    "Rref_km",
    "h_km",
    "Dc3_globalCATW",
    "Dc3_ChinaTurkey",
    "Dc3_ItalyJapan",
    "c",
    "Vc_m_per_s",
    "Vref_m_per_s",
    "f1",
    "f3",
    "f4",
    "f5",
    "f6_1_per_km",
    "f7",
    "R1_km",
    "R2_km",
    "DfR",
    "DfV",
    "V1_m_per_s",
    "V2_m_per_s",
    "f1_2",
    "f2",
    "t1",
    "t2",
)
# Header of the leaf ``bssa14.constants`` (24 names).
CONSTANTS: tuple[str, ...] = (
    "f2_cap",
    "f2_shift",
    "f2_ref_cap",
    "f2_ref_shift",
    "flin_ref_vs30",
    "basin_period_threshold",
    "z1_ca_coef",
    "z1_ca_divisor",
    "z1_ca_power",
    "z1_ca_corner_vs",
    "z1_ca_anchor_vs",
    "z1_jp_coef",
    "z1_jp_divisor",
    "z1_jp_power",
    "z1_jp_corner_vs",
    "z1_jp_anchor_vs",
    "pgar_vs30",
    "tau_hinge_1",
    "tau_hinge_2",
    "tau_offset",
    "phi_hinge_1",
    "phi_hinge_2",
    "phi_offset",
    "damping_percent",
)
VALIDITY_NAMES: tuple[str, ...] = ("M", "Rrup", "Rjb", "Vs30", "T")
VALIDITY_UNITS: tuple[str, ...] = ("", "km", "km", "m/s", "s")
REFERENCE_KEYS: tuple[str, ...] = ("bssa14",)
_COEFFS_KEY = "bssa14.coeffs"
_CONSTANTS_KEY = "bssa14.constants"
_VALIDITY_KEY = "bssa14.validity"

Region = Literal["global", "china_turkey", "italy", "japan"]
# structural maps (no numbers): region -> Dc3 column; the Japan relation (4.9b) applies to Japan only (VBA)
_DC3_COLUMN = {
    "global": "Dc3_globalCATW",
    "china_turkey": "Dc3_ChinaTurkey",
    "italy": "Dc3_ItalyJapan",
    "japan": "Dc3_ItalyJapan",
}
_Col = Callable[[str], Float[Array, "one row"]]


class _Constants(dict[str, float]):
    """A ``dict`` that is hashable, so that it can be a static field of an ``eqx.Module`` under ``jit``."""

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(tuple(self.items()))


def _fault_flags(
    rake: Float[Array, "..."],
) -> tuple[Float[Array, "..."], Float[Array, "..."], Float[Array, "..."]]:
    """Return the dummy variables (SS, NS, RS) of Table 3.1 from the rake [deg] (see Known limitations)."""
    s = jnp.sin(jnp.deg2rad(rake))
    rs = s >= 0.5
    ns = s <= -0.5
    one, zero = jnp.ones_like(rake), jnp.zeros_like(rake)
    return jnp.where(rs | ns, zero, one), jnp.where(ns, one, zero), jnp.where(rs, one, zero)


def _event_term(col: _Col, m: Array, ss: Array, ns: Array, rs: Array) -> Array:
    """Eq. 3.5 with U = 0: mechanism terms plus the two-branch magnitude scaling about Mh."""
    dm = m - col("Mh")
    shape = jnp.where(dm <= 0, col("e4") * dm + col("e5") * dm**2, col("e6") * dm)
    return col("e1") * ss + col("e2") * ns + col("e3") * rs + shape


def _path_term(col: _Col, m: Array, rjb: Array, dc3: str) -> Array:
    """Eqs. 3.3, 3.4 and 3.7."""
    r = jnp.sqrt(rjb**2 + col("h_km") ** 2)
    return (col("c1") + col("c2") * (m - col("Mref"))) * jnp.log(r / col("Rref_km")) + (col("c3") + col(dc3)) * (
        r - col("Rref_km")
    )


def _hinged(m: Array, h1: float, h2: float, off: float, a1: Array, a2: Array) -> Array:
    """Eqs. 4.11 and 4.12: ``a1`` below ``h1``, linear in ``m - off`` between, ``a2`` from ``h2``."""
    return jnp.where(m <= h1, a1, jnp.where(m < h2, a1 + (a2 - a1) * (m - off), a2))


class BSSA14(AbstractGroundMotionModel):
    """Final. BSSA14 median and standard deviations of RotD50 SA, PGA and PGV (registry key ``gmm.ngaw2.bssa14``).

    Parameters
    ----------
    table : CoefficientTable
        Rows of ``bssa14.coeffs``.
    constants : dict of str to float
        Leaf ``bssa14.constants`` (names in ``CONSTANTS``).
    region : ``"global"``, ``"china_turkey"``, ``"italy"`` or ``"japan"``
        Selects the Dc3 column; ``"japan"`` also selects the Japan basin relation (4.9b).
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="gmm.ngaw2.bssa14",
        name="Boore, Stewart, Seyhan and Atkinson (2014) NGA-West2",
        references=("10.1193/070113EQS184M",),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(
            "Mh magnitude hinge of F_E (row Mh and the PGA row used by PGA_r; continuous, kink)",
            "tau and phi magnitude hinges tau_hinge_1, tau_hinge_2, phi_hinge_1, phi_hinge_2 (kinks)",
            "R1 and R2 distance hinges of phi (kinks)",
            "Vc cap of F_lin, Vs30 cap f2_cap of f2, V1 and V2 of phi (kinks)",
            "dz1 hinge f7/f6 of F_dz1 (continuous, kink)",
            "basin_period_threshold of F_dz1 on the row period (discontinuity in T; periods are not differentiated)",
            "style-of-faulting windows at |sin(rake)| = 1/2 (discontinuities in rake)",
            "tabulated periods (log-period weight kinks)",
            "Rjb = 0 and the validity bounds M_min, M_max, Rjb_max, Vs30_min, Vs30_max, T_max (bssa14.validity)",
        ),
        invariants=frozenset({"sigma_positive", "sigma_decomposition"}),
        validity=validity_from_registry(_VALIDITY_KEY, VALIDITY_NAMES, VALIDITY_UNITS),
        gpl_oracles=("OpenQuake hazardlib (Docker)",),
        oracles=("pygmm 0.9.1",),
        family="gmm",
        reference_keys=REFERENCE_KEYS,
    )
    TERM_ORDER: ClassVar[tuple[str, ...]] = ("F_E", "F_P", "F_lin", "F_nl", "F_dz1")
    REQUIRED_INPUTS: ClassVar[tuple[str, ...]] = ()
    table: CoefficientTable
    constants: dict[str, float] = eqx.field(static=True)
    region: Region = eqx.field(static=True)

    @classmethod
    def from_registry(cls, region: Region = "global") -> "BSSA14":
        """Build from the VERIFIED leaves ``bssa14.coeffs`` and ``bssa14.constants``.

        Parameters
        ----------
        region : str
            One of ``Region``.

        Returns
        -------
        BSSA14
            The model.
        """
        if region not in _DC3_COLUMN:
            raise ValueError(f"bssa14: unknown region {region!r}; expected one of {tuple(_DC3_COLUMN)}")
        table = load_table(_COEFFS_KEY, COLUMNS, period_column="T_s")
        return cls(table, _Constants(load_constants(_CONSTANTS_KEY, CONSTANTS)), region)

    # ------------------------------------------------------------------------------------------------
    def _col(self, rows: Float[Array, "row col"], dtype: jnp.dtype) -> _Col:
        """Return ``col(name)`` reading a column of ``rows`` as an array of shape ``(1, row)``."""
        rows = rows.astype(dtype)
        return lambda name: rows[:, self.table.col(name)][None, :]

    def default_z1p0(self, vs30: Float[Array, " scenario"]) -> Float[Array, " scenario"]:
        """Return ``mu_z1(V_S30)`` in km: eq. 4.9a (eq. 4.9b for Japan), evaluated in metres then converted."""
        k = self.constants
        p = "z1_jp" if self.region == "japan" else "z1_ca"
        power, corner = k[f"{p}_power"], k[f"{p}_corner_vs"]
        ratio = (vs30**power + corner**power) / (k[f"{p}_anchor_vs"] ** power + corner**power)
        mu_m = jnp.exp(k[f"{p}_coef"] / k[f"{p}_divisor"] * jnp.log(ratio))
        return units.convert_length(mu_m, "m", "km")

    def _dz1(self, site: SiteContext) -> Float[Array, " scenario"]:
        mu = self.default_z1p0(site.vs30)
        return (mu if site.z1p0 is None else site.z1p0) - mu

    def ln_pgar(self, rupture: RuptureContext) -> Float[Array, " scenario"]:
        """Return ``ln PGA_r`` (g): ``F_E + F_P`` with the PGA row, no site term (S4, workbook ``PGAr_calc``)."""
        if self.table.pga is None:
            raise ValueError("bssa14: the table has no PGA row")
        dtype = rupture.magnitude.dtype
        col = self._col(self.table.pga[None, :], dtype)
        m = rupture.magnitude[:, None]
        ss, ns, rs = _fault_flags(rupture.rake[:, None])
        total = _event_term(col, m, ss, ns, rs) + _path_term(col, m, rupture.rjb[:, None], _DC3_COLUMN[self.region])
        return total[:, 0]

    def _evaluate(
        self, coef: Float[Array, "period col"], rupture: RuptureContext, site: SiteContext, im: IMSpec
    ) -> Evaluation:
        del im
        k = self.constants
        dtype = rupture.magnitude.dtype
        col = self._col(coef, dtype)
        m, rjb, vs30 = rupture.magnitude[:, None], rupture.rjb[:, None], site.vs30[:, None]
        ss, ns, rs = _fault_flags(rupture.rake[:, None])
        f_e = _event_term(col, m, ss, ns, rs)
        f_p = _path_term(col, m, rjb, _DC3_COLUMN[self.region])
        # F_lin, eq. 3.9
        f_lin = col("c") * jnp.log(jnp.where(vs30 <= col("Vc_m_per_s"), vs30, col("Vc_m_per_s")) / k["flin_ref_vs30"])
        # F_nl, eqs. 3.10 and 3.11, PGA_r in g
        pgar = jnp.exp(self.ln_pgar(rupture))[:, None]
        vmin = jnp.where(vs30 < k["f2_cap"], vs30, k["f2_cap"])
        f2 = col("f4") * (
            jnp.exp(col("f5") * (vmin - k["f2_shift"])) - jnp.exp(col("f5") * (k["f2_ref_cap"] - k["f2_ref_shift"]))
        )
        f_nl = col("f1") + f2 * jnp.log((pgar + col("f3")) / col("f3"))
        # F_dz1, eq. 3.13, tested on the period of the row (the f6, f7 columns hold a sentinel below it)
        dz1 = self._dz1(site)[:, None]
        f6, f7 = col("f6_1_per_km"), col("f7")
        active = col("T_s") >= k["basin_period_threshold"]
        f_dz1 = jnp.where(active, jnp.where(dz1 <= f7 / f6, f6 * dz1, f7), jnp.zeros_like(f7))
        # sigma, eqs. 4.11 to 4.14
        tau = _hinged(m, k["tau_hinge_1"], k["tau_hinge_2"], k["tau_offset"], col("t1"), col("t2"))
        phi_m = _hinged(m, k["phi_hinge_1"], k["phi_hinge_2"], k["phi_offset"], col("f1_2"), col("f2"))
        r1, r2 = col("R1_km"), col("R2_km")
        step_r = safe_log(rjb / r1, where=rjb > r1) / jnp.log(r2 / r1)
        phi_mr = jnp.where(rjb <= r1, phi_m, jnp.where(rjb <= r2, phi_m + col("DfR") * step_r, phi_m + col("DfR")))
        v1, v2 = col("V1_m_per_s"), col("V2_m_per_s")
        step_v = jnp.log(v2 / vs30) / jnp.log(v2 / v1)
        phi = jnp.where(vs30 >= v2, phi_mr, jnp.where(vs30 >= v1, phi_mr - col("DfV") * step_v, phi_mr - col("DfV")))
        shape = f_e.shape
        terms = {
            name: jnp.broadcast_to(v, jnp.broadcast_shapes(shape, v.shape))
            for name, v in (("F_E", f_e), ("F_P", f_p), ("F_lin", f_lin), ("F_nl", f_nl), ("F_dz1", f_dz1))
        }
        full = terms["F_E"].shape
        locator = "eq 4.9b" if self.region == "japan" else "eq 4.9a"
        estimated = (f"z1p0={_CONSTANTS_KEY}:{locator}",) if site.z1p0 is None else ()
        return Evaluation(terms, jnp.broadcast_to(tau, full), jnp.broadcast_to(phi, full), estimated)

    def _check_damping(self, im: IMSpec) -> None:
        """Raise ``ValueError`` for a concrete damping ratio other than the one the model is defined for."""
        got = im.damping
        if _is_tracer(got):
            return
        want = float(units.convert_dimensionless(self.constants["damping_percent"], "%", "1"))
        if abs(float(got) - want) > float(jnp.finfo(jnp.asarray(got).dtype).eps) * want:
            raise ValueError(f"{self.metadata.key}: defined for damping ratio {want}, got {float(got)}")

    def predict(self, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> GMMPrediction:
        """Predict ln SA (m/s^2), tau, phi and sigma, shape ``(scenario, period)``.

        Raises
        ------
        ValueError
            For an UNVERIFIED validity leaf, a component other than RotD50, a damping other than the model's, an
            input outside the validity rows or a period outside the table.
        """
        self._check_damping(im)
        return model_predict(self, rupture, site, im, self._evaluate)

    def terms(
        self, rupture: RuptureContext, site: SiteContext, im: IMSpec
    ) -> dict[str, Float[Array, "scenario period"]]:
        """Return the additive ``ln Y`` terms in g keyed ``F_E, F_P, F_lin, F_nl, F_dz1`` (S2), period-mixed."""
        self._check_damping(im)
        check_static_inputs(self.metadata, rupture, site, im, required=self.REQUIRED_INPUTS)
        rupture, site, im = flag_traced_inputs(self.metadata, rupture, site, im)
        return interpolated_evaluation(self.table, rupture, site, im, self._evaluate).terms

    def kinks(
        self, rupture: RuptureContext, site: SiteContext, im: IMSpec
    ) -> dict[str, Float[Array, "scenario period"]]:
        """Return signed distances of the inputs to the declared kinks, shape ``(scenario, period)``.

        Units: magnitude, km (Rjb, dz1) and m/s (Vs30). ``_lo`` and ``_hi`` are the bracketing rows; the dz1 hinge is
        ``inf`` where the basin term is inactive for the row. ``rjb_zero`` is the distance to Rjb = 0.
        """
        k = self.constants
        dtype = rupture.magnitude.dtype
        lo, hi, _ = select_rows(self.table, im.periods, kind=im.kind)
        m, rjb, vs30 = rupture.magnitude[:, None], rupture.rjb[:, None], site.vs30[:, None]
        dz1 = self._dz1(site)[:, None]
        out: dict[str, Array] = {}
        pga_col = self._col(self.table.pga[None, :], dtype) if self.table.pga is not None else None
        if pga_col is not None:
            out["Mh_pga"] = m - pga_col("Mh")
        for tag, rows in (("lo", lo), ("hi", hi)):
            col = self._col(rows, dtype)
            out[f"Mh_{tag}"] = m - col("Mh")
            out[f"R1_{tag}"] = rjb - col("R1_km")
            out[f"R2_{tag}"] = rjb - col("R2_km")
            out[f"Vc_{tag}"] = vs30 - col("Vc_m_per_s")
            out[f"V1_{tag}"] = vs30 - col("V1_m_per_s")
            out[f"V2_{tag}"] = vs30 - col("V2_m_per_s")
            active = col("T_s") >= k["basin_period_threshold"]
            out[f"dz1_hinge_{tag}"] = jnp.where(active, dz1 - col("f7") / col("f6_1_per_km"), jnp.inf)
        for name in ("tau_hinge_1", "tau_hinge_2", "phi_hinge_1", "phi_hinge_2"):
            out[name] = m - k[name]
        out["f2_cap"] = vs30 - k["f2_cap"]
        out["rjb_zero"] = rjb
        shape = jnp.broadcast_shapes(*(v.shape for v in out.values()))
        return {name: jnp.broadcast_to(v, shape) for name, v in out.items()}


def _is_tracer(x: object) -> bool:
    return isinstance(x, Tracer)


def _smoke() -> dict[str, object]:
    """Smoke cases for the sigma invariants, built from the validity rows at call time (contract 2.4)."""
    from eqhazard.testing.invariants import GMMCase

    model = BSSA14.from_registry()
    v = {item.name: item for item in BSSA14.metadata.validity}
    mags = jnp.array([v["magnitude"].lo, 0.5 * (v["magnitude"].lo + v["magnitude"].hi), v["magnitude"].hi])
    d = v["rjb"].hi - v["rjb"].lo
    rjbs = v["rjb"].lo + d * jnp.array([0.0, 0.5 * 0.5, 0.5, 1.0])
    vs = jnp.array([v["vs30"].lo, (v["vs30"].lo * v["vs30"].hi) ** 0.5, v["vs30"].hi])
    quarter_turn = float(jnp.rad2deg(jnp.pi / 2))
    rakes = jnp.array([0.0, quarter_turn, -quarter_turn])
    mm, rr, ss, kk = (a.ravel() for a in jnp.meshgrid(mags, rjbs, vs, rakes, indexing="ij"))
    one = jnp.ones_like(mm)
    ztor = one  # km; BSSA14 reads only M, rake, Rjb and Vs30, the rest is a consistent vertical-fault placeholder
    rupture = RuptureContext(
        magnitude=mm,
        rake=kk,
        dip=quarter_turn * one,
        ztor=ztor,
        width=2.0 * one,
        rjb=rr,
        rrup=jnp.sqrt(rr**2 + ztor**2),
        rx=rr,
        ry0=jnp.zeros_like(mm),
    )
    periods = jnp.concatenate([jnp.zeros(1), model.table.periods])
    im = IMSpec(periods, units.convert_dimensionless(model.constants["damping_percent"], "%", "1") * jnp.ones(()))
    case = GMMCase(rupture, SiteContext(ss), im)
    return {"sigma_positive": case, "sigma_decomposition": case}


def _factory() -> BSSA14:
    return BSSA14.from_registry()


ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(BSSA14.metadata, factory=_factory, smoke_case=_smoke),)
