# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Abrahamson, Silva and Kamai (2014) NGA-West2 ground-motion model, ASK14 (contract phase-03 S0 to S7, 2.4).

Coefficient source (Mandatory Step 0, item 1)
    Developers' workbook ``NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm``, sha256
    ``05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b``, sheet ``ASK14_Coeffs``, title cell A1
    verbatim: "ABRAHAMSON - SILVA - KAMAI NGA-WEST2 MODEL COEFFICIENTS [ASK14] (EQS 2014) & Dec13 Revisions (Kamai,
    pers. comm.):". Equations: PEER report 2013/04 (printed page = PDF page - 19) with its 2013-06-04 errata, checked
    against the workbook VBA ``Module3.bas`` functions ``ASK_14``, ``ASK14_Z1`` and ``ASK14_stdev``. Where the two
    differ the workbook value is stored (DECISIONS-03 D7); every difference is quoted in the notes of the registry
    leaves ``ask14.constants`` and ``ask14.validity`` and repeated below where it changes an equation.

Governing equations (report 2013/04; numbers are the report's; every constant is read from the registry)
    Eq. 4.1 p. 23: ``ln Sa(g) = f1(M, Rrup) + F_RV f7(M) + F_N f8(M) + F_AS f11(CRjb) + f5(Sa1100, Vs30) +
    F_HW f4(Rjb, Rrup, Rx, Ry0, W, dip, Ztor, M) + f6(Ztor) + f10(Z1.0, Vs30) + Regional(Vs30, Rrup)``.
    Eq. 4.2 p. 23 (``f1``, three branches ``M > M1``, ``M2 <= M < M1``, ``M < M2``; ``a1 + a5 (M - M1) +
    a8 (8.5 - M)^2 + [a2 + a3 (M - M1)] ln R + a17 Rrup`` for the first) and eq. 4.3 ``R = sqrt(Rrup^2 + c4M^2)``;
    ``M1`` is period dependent (table column), ``M2`` and the 8.5 are constants. Eq. 4.4 p. 24: ``c4M`` is the
    column ``c4`` for ``M >= 5``, ``c4 - (c4 - 1)(5 - M)`` for ``4 <= M < 5`` and 1 below 4.
    Eqs. 4.5 and 4.6 p. 24: ``f7 = a11 clip(M - 4, 0, 1)`` and ``f8 = a12 clip(M - 4, 0, 1)``.
    Eqs. 4.7 and 4.8 p. 24 (Kamai nonlinear site term): ``f5 = a10 ln(Vs30* / VLIN) - b ln(Sa + c) +
    b ln(Sa + c (Vs30* / VLIN)^n)`` for ``Vs30 < VLIN`` and ``(a10 + b n) ln(Vs30* / VLIN)`` otherwise, with
    ``Vs30* = min(Vs30, V1)`` and eq. 4.9 (errata, PDF p. 9) ``V1 = 1500`` for ``T <= 0.5`` s,
    ``exp(-0.35 ln(T / 0.5) + ln 1500)`` for ``0.5 < T < 3`` s, ``800`` for ``T >= 3`` s.
    Eqs. 4.10 to 4.15 p. 28 to 29 (hanging wall): ``f4 = a13 T1(dip) T2(M) T3(Rx, W, dip) T4(Ztor) T5(Rx, Ry0)``
    with ``R1 = W cos(dip)``, ``R2 = 3 R1``, ``Ry1 = Rx tan(20 deg)``; ``T1 = (90 - dip) / 45`` for dip > 30
    (60 / 45 otherwise); ``T2 = 1 + a2HW (M - 6.5)`` for ``M > 6.5``, ``1 + a2HW (M - 6.5) - (1 - a2HW)(M - 6.5)^2``
    for ``5.5 < M <= 6.5``, 0 below; ``T3 = h1 + h2 (Rx / R1) + h3 (Rx / R1)^2`` for ``Rx <= R1``,
    ``1 - (Rx - R1) / (R2 - R1)`` for ``Rx < R2``, 0 beyond; ``T4 = 1 - Ztor^2 / 100`` for ``Ztor < 10``, else 0;
    ``T5 = 1`` for ``Ry0 < Ry1``, ``1 - (Ry0 - Ry1) / 5`` up to 5 km beyond, else 0.
    Eq. 4.16 p. 30: ``f6 = a15 Ztor / 20`` for ``Ztor < 20`` km, ``a15`` above. Eq. 4.17 p. 30: ``f10 = a_k
    ln((Z1 + 0.01) / (Z1,ref + 0.01))``; eqs. 4.18 and 4.19 pp. 30 to 31: ``Z1,ref = exp(-(7.67 / 4)
    ln((Vs30^4 + 610^4) / (1360^4 + 610^4))) / 1000`` (California and elsewhere) and
    ``exp(-(5.23 / 2) ln((Vs30^2 + 412^2) / (1360^2 + 412^2))) / 1000`` (Japan); the exponential is in metres and the
    ``1/1000`` gives kilometres, so ``Z1`` (km, Table 3.2) and ``Z1,ref`` agree. Eqs. 4.22 to 4.24 pp. 31 to 32
    (errata: ``Vs30*`` in eq. 4.23): regional terms ``a25 Rrup`` (Taiwan), ``a28 Rrup`` (China), ``f13 + a29 Rrup``
    (Japan) and the Taiwan Vs30 slope ``a31 ln(Vs30* / VLIN)``.
    Sigma, eqs. 7.1 to 7.3 pp. 111 to 113 and VBA ``ASK14_stdev``: ``phiA`` and ``tauA`` are linear in M between
    hinges (``s1, s2``: 4 to 6; ``s3, s4``: 5 to 7), the measured-Vs30 columns replace ``s1, s2`` when Vs30 is
    measured, Japan uses ``s5, s6`` linear in Rrup (30 to 80 km); ``phiB = sqrt(phiA^2 - phi_Amp^2)``; with
    ``d = b Sa1180 (-1 / (Sa1180 + c) + 1 / (Sa1180 + c (Vs30 / VLIN)^n))`` for ``Vs30 < VLIN`` (else 0):
    ``tau = tauA (1 + d)`` and ``phi = sqrt(phiB^2 (1 + d)^2 + phi_Amp^2)``.
    Summation: the additive terms of eq. 4.1 (``f1``, ``f7``, ``f8``, ``f5``, ``f4``, ``f6``, ``f10``, regional) are
    the dict of ``terms``; ``mean_ln`` is their ``base.sum_terms`` plus ``units.ln_acceleration_shift("g", "m/s^2")``.
Reference-rock recursion (S4)
    ``Sa1180`` is the median of the same model at ``Vs30 = Sa_ref_vs30`` (workbook value; the report symbol
    ``Sa1100`` and Instructions!C25 print 1100, DIFFERS, workbook wins per D7). It is evaluated inside the same call,
    with the same coefficient row, as ``exp`` of the sum of the terms ``f1, f7, f8, f4, f6``, the linear site term at
    the reference velocity and the regional term, and ``f10`` omitted (VBA ``Sa1180``). For region ``global`` this
    equals ``predict`` at ``Vs30 = Sa_ref_vs30`` with ``z1p0`` None bitwise (``reference_rock_ln_sa``); the
    workbook's Japan and Taiwan reference terms are different closed forms and are kept as printed.
Workbook versus report (quoted from the leaf notes)
    ``a5`` -0.41 (workbook; report Table 5.2 prints -0.49); ``n`` 1.5 and ``a7`` 0 are literal overrides of the
    workbook; the ``f10`` and Japan ``f13`` Vs30 scalings interpolate between nodes in the workbook (report: step
    bins), implemented as the workbook; ``V1`` has a PGV value (workbook only); the workbook sets ``f10`` to 0 at
    ``Vs30 = 1180`` (not implemented: outside the validity range). ``T1`` uses ``dip > 30`` (report ``dip < 30`` for
    the flat branch; both continuous at 30). Boundary conventions ``M > 6.5`` and ``M <= 6.5`` in ``T2`` and
    ``Ztor < 10`` in ``T4`` follow the workbook; all are continuous.
Rake classes
    Report Table 3.1 as corrected by the 2013-06-04 erratum: ``F_RV = 1`` for rake between 30 and 150 deg and
    ``F_N = 1`` for rake between -150 and -30 deg (the printed table said -30 to -120). The four limits are the
    registry items ``rake_reverse_min``, ``rake_reverse_max``, ``rake_normal_min`` and ``rake_normal_max``. The
    report says "between" and does not state whether the end points belong to the class; they are taken as
    inclusive (closed windows) and declared non-smooth. Rakes are compared as given and must lie in [-180, 180] deg.

Hanging-wall flag
    ``F_HW = 1`` where ``Rx >= 0`` (Rx is positive over the hanging wall), 0 elsewhere; the point ``Rx = 0`` belongs
    to the hanging-wall side (S6(e)); ``T3`` takes the value ``h1`` there, so ``Rx = 0`` is a declared discontinuity.
    At ``dip = 90`` ``T1 = 0`` and ``R1 = 0``: ``T3`` is guarded (S6(b)) and ``f4 = 0``.
Design accuracy
    Round-off only: ``ln Y`` is the sum of 8 terms of a few operations each (``gamma_n sum|f_i|``, Higham 2002 3.1).
AD modes and non-smooth points
    ``jvp`` and ``vjp`` with respect to magnitude, the distance path (Rrup, Rjb, Rx, Ry0) and Vs30; not the period.
    ``metadata.non_smooth`` names every kink and step; ``kinks`` returns the signed distance to each one that depends
    on M, the distances or Vs30.
Invariants
    ``sigma_positive``, ``sigma_decomposition``; ``mean_ln - shift == sum_terms(terms)`` bitwise; exact row values at
    tabulated periods; ln-ln period interpolation (S5).
Provenance behaviour
    No Motion is produced or consumed.
Validity range
    From ``ask14.validity`` (workbook ``Model Applicability``): M 3.0 to 8.5, Rrup 0 to 300 km, Vs30 180 to 1000 m/s,
    T 0 to 10 s (PGA and PGV rows are always admitted). No Rjb bound is stated. Dip, Ztor, W and Z1 have no stated
    bound (D10). Damping: the report states none; the registry holds none; the model does not read it.
Known limitations
    Mainshock only (Class 1; aftershock term ``f11`` is out of scope and hard-disabled in the workbook). The workbook
    display-column bugs are not reproduced. ``ry0`` and ``vs30_measured`` are required inputs (eq. 4.15b, the no-Ry0
    taper, is not offered; its constants stay in the leaf). Z1.0 defaults to the paper's own ``Z1,ref(Vs30)`` and is
    recorded in ``GMMPrediction.estimated``; Ztor and W are required (the contract carries them in the rupture).
"""

import math
from typing import Any, ClassVar, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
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
    interpolated_evaluation,
    load_constants,
    load_table,
    model_predict,
    safe_log,
    safe_sqrt,
    select_rows,
    sum_terms,
    validity_from_registry,
)

__all__ = [
    "ASK14",
    "COLUMNS",
    "CONSTANTS",
    "ENTRIES",
    "REFERENCE_KEYS",
    "VALIDITY_NAMES",
    "VALIDITY_UNITS",
]

REFERENCE_KEYS = ("ask14",)

# Copied verbatim from the ``# columns:`` line of the registry leaves (R23; checked at load time).
COLUMNS: tuple[str, ...] = tuple(
    (  # noqa: SIM905
        "T_s,VLIN,b,n,M1,c,c4,a1,a2,a3,a4,a5,a6,a7,a8,a10,a11,a12,a13,a14,a15,a16,a17,a43,a44,a45,a46,a25,"
        "a28,a29,a31,a36,a37,a38,a39,a40,a41,a42,s1,s2,s3,s4,s1_known_vs,s2_known_vs,s5_Japan_Phi,"
        "s6_Japan_Phi"
    ).split(",")
)
CONSTANTS: tuple[str, ...] = tuple(
    (  # noqa: SIM905
        "f1_ref,M2,c4M_1,c4M_2,c4M_3,f7f8_1,f7f8_2,V1_flat_short,V1_flat_long,V1_slope,V1_Tref,V1_Tbreak_1,"
        "V1_Tbreak_2,V1_pgv,a2HW,h1,h2,h3,R2_over_R1,Ry1_angle,T1_1,T1_2,T1_3,T1_4,T2_1,T2_2,T4_1,T4_2,T5_1,"
        "T5_2,f6_1,f6_2,f10_1,f10_bin_1,f10_bin_2,f10_bin_3,f10_bin_4,f10_bin_5,f10_bin_6,f10_zero_vs30,"
        "z1_ca_1,z1_ca_2,z1_ca_3,z1_ca_4,z1_ca_5,z1_jp_1,z1_jp_2,z1_jp_3,z1_jp_4,z1_jp_5,f13_bin_1,f13_bin_2,"
        "f13_bin_3,f13_bin_4,f13_bin_5,f13_bin_6,f13_bin_7,f13_bin_8,f13_bin_9,Sa_ref_vs30,n,a7,a5,phi_M_1,"
        "phi_M_2,tau_M_1,tau_M_2,phi_JP_R_1,phi_JP_R_2,phi_JP_R_3,phi_Amp,CRjb_1,CRjb_2,"
        "rake_reverse_min,rake_reverse_max,rake_normal_min,rake_normal_max"
    ).split(",")
)
VALIDITY_NAMES: tuple[str, ...] = ("M", "Rrup", "Rjb", "Vs30", "T")
VALIDITY_UNITS: tuple[str, ...] = ("", "km", "km", "m/s", "s")

Region = Literal["global", "japan", "taiwan", "china"]
_ARRAY = Float[Array, "scenario period"]


class _Constants(dict[str, float]):
    """Final. A ``dict`` of constants that is hashable, so a model holding it can be a static jit argument."""

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(tuple(self.items()))


class ASK14(AbstractGroundMotionModel):
    """Final. Abrahamson, Silva and Kamai (2014) median and standard deviations of RotD50 SA, PGA and PGV.

    Parameters
    ----------
    table : CoefficientTable
        Coefficient rows of ``ask14.coeffs`` (``load_table``).
    constants : dict of str to float
        The one-row leaf ``ask14.constants`` (``load_constants``).
    region : ``"global"``, ``"japan"``, ``"taiwan"`` or ``"china"``
        Regional variant of the model (``global`` is the California-dominated base model).

    Notes
    -----
    Registry key ``gmm.ngaw2.ask14``. Output ``mean_ln`` is ln SA in m/s^2 (S1).
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="gmm.ngaw2.ask14",
        name="Abrahamson, Silva and Kamai (2014) NGA-West2",
        references=("Abrahamson, Silva and Kamai 2014, Earthquake Spectra 30(3); PEER report 2013/04",),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(
            "M = c4M_1 and M = c4M_2 (c4M hinges, continuous)",
            "M = M2 and M = M1 (f1 branches, continuous; M1 is a table column)",
            "M = f7f8_1 and M = f7f8_2 (style-of-faulting taper, continuous)",
            "rake = rake_reverse_min/max and rake_normal_min/max (F_RV, F_N steps, end points inclusive)",
            "dip = T1_1 (T1 branch, continuous)",
            "M = T2_1 and M = T2_2 (T2 branches, continuous)",
            "Rx = 0 (hanging-wall flag step, T3 = h1)",
            "Rx = R1 and Rx = R2 (T3 branches, continuous)",
            "Ry0 = Ry1 and Ry0 = Ry1 + T5_1 (T5 taper, continuous)",
            "Ztor = T4_1 (T4) and Ztor = f6_1 (f6 cap), both continuous",
            "Vs30 = V1 (Vs30* cap, continuous) and Vs30 = VLIN (f5 branches, continuous)",
            "Vs30 = f10_bin_k nodes and f13_bin_k nodes (piecewise-linear coefficient, continuous)",
            "M = phi_M_k and M = tau_M_k (sigma hinges, continuous); Rrup = phi_JP_R_1 and phi_JP_R_2 (Japan)",
            "every tabulated period and V1(T) at T = V1_Tbreak_1, V1_Tbreak_2 (not differentiated)",
            "validity bounds on M, Rrup, Vs30, T",
        ),
        invariants=frozenset({"sigma_positive", "sigma_decomposition"}),
        validity=validity_from_registry("ask14.validity", VALIDITY_NAMES, VALIDITY_UNITS),
        gpl_oracles=("OpenQuake hazardlib (Docker)",),
        oracles=("pygmm 0.9.1",),
        family="gmm",
        reference_keys=REFERENCE_KEYS,
    )
    TERM_ORDER: ClassVar[tuple[str, ...]] = ("f1", "f7", "f8", "f5", "f4", "f6", "f10", "f_reg")
    REQUIRED_INPUTS: ClassVar[tuple[str, ...]] = ("ry0", "vs30_measured")

    table: CoefficientTable
    constants: dict[str, float] = eqx.field(static=True)
    region: Region = eqx.field(static=True, default="global")

    @classmethod
    def from_registry(cls, region: Region = "global") -> "ASK14":
        """Build the model from the VERIFIED registry leaves ``ask14.coeffs`` and ``ask14.constants``.

        Parameters
        ----------
        region : ``"global"``, ``"japan"``, ``"taiwan"`` or ``"china"``
            Regional variant.

        Returns
        -------
        ASK14
            The model.

        Raises
        ------
        eqhazard.testing.provenance.UnverifiedReference
            If a leaf is not VERIFIED or its sha256 differs.
        ValueError
            For an unknown region or a header that differs from ``COLUMNS`` or ``CONSTANTS``.
        """
        if region not in ("global", "japan", "taiwan", "china"):
            raise ValueError(f"ask14: unknown region {region!r}")
        table = load_table("ask14.coeffs", COLUMNS, period_column="T_s")
        return cls(table=table, constants=_Constants(load_constants("ask14.constants", CONSTANTS)), region=region)

    # -------------------------------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------------------------------
    def predict(self, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> GMMPrediction:
        """Return ln SA [m/s^2], tau, phi and sigma at the requested periods (S1 to S5).

        Parameters
        ----------
        rupture : RuptureContext
            Scenarios; ``ry0`` is required. Distances in km, angles in degrees.
        site : SiteContext
            Sites; ``vs30_measured`` is required, ``z1p0`` (km) None selects the paper's ``Z1,ref(Vs30)``.
        im : IMSpec
            ``kind`` SA (period 0 selects PGA), PGA or PGV, component RotD50.

        Returns
        -------
        GMMPrediction
            Arrays of shape ``(scenario, period)``.

        Raises
        ------
        ValueError
            For an UNVERIFIED validity leaf, a missing required input, a period outside the table or an input
            outside the validity range.
        """
        return model_predict(self, rupture, site, im, self.evaluate)

    def terms(self, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> dict[str, _ARRAY]:
        """Return the additive ``ln Y`` terms in g, keyed ``f1, f7, f8, f5, f4, f6, f10, f_reg`` (S2)."""
        return interpolated_evaluation(self.table, rupture, site, im, self.evaluate).terms

    def default_z1p0(self, vs30: Float[Array, " scenario"]) -> Float[Array, " scenario"]:
        """Return the paper's reference depth ``Z1,ref(Vs30)`` [km], eq. 4.18 (Japan: eq. 4.19).

        The relation is evaluated in metres and converted with ``units.convert_length`` (the report writes ``1/1000``).
        """
        k = self.constants
        a, p, c1, c2 = (
            (k["z1_jp_1"], k["z1_jp_2"], k["z1_jp_3"], k["z1_jp_4"])
            if self.region == "japan"
            else (k["z1_ca_1"], k["z1_ca_2"], k["z1_ca_3"], k["z1_ca_4"])
        )
        ratio = (vs30**p + c1**p) / (c2**p + c1**p)
        z1_m = jnp.exp(-(a / p) * jnp.log(ratio))
        return units.convert_length(z1_m, "m", "km")

    def evaluate(
        self, coef: Float[Array, "period col"], rupture: RuptureContext, site: SiteContext, im: IMSpec
    ) -> Evaluation:
        """Evaluate the equations with the whole coefficient rows ``coef`` (the ``EvaluateFn`` of ``base``)."""
        core = self._core(coef, rupture, site)
        return Evaluation(core["terms"], core["tau"], core["phi"], core["estimated"])

    def reference_rock_ln_sa(
        self, rupture: RuptureContext, site: SiteContext, im: IMSpec
    ) -> Float[Array, "scenario period"]:
        """Return ``ln Sa1180`` [g], the reference-rock value used inside the nonlinear site term (S4).

        Evaluated with the rows of each requested period and mixed in ln T like every other quantity.
        """
        coef_lo, coef_hi, w = select_rows(self.table, im.periods, kind=im.kind)
        lo = self._core(coef_lo, rupture, site)["ln_sa_ref"]
        hi = self._core(coef_hi, rupture, site)["ln_sa_ref"]
        return jnp.where(w == 0, lo, jnp.where(w == 1, hi, (1 - w) * lo + w * hi))

    def kinks(self, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> dict[str, _ARRAY]:
        """Return the signed distance of the inputs to every declared non-smooth point (S7).

        Each entry is ``input - location`` in the input's units, shape ``(scenario, period)``. Magnitude entries:
        ``c4M_1``, ``c4M_2``, ``M2``, ``f7f8_1``, ``f7f8_2``, ``T2_1``, ``T2_2``, ``phi_M_1``, ``phi_M_2``,
        ``tau_M_1``, ``tau_M_2`` and the period-dependent ``M1_lo`` and ``M1_hi`` (rows below and above the period).
        Distance entries: ``rx_hw_flag`` (``Rx``), ``rx_R1``, ``rx_R2``, ``ry0_ry1`` and ``ry0_ry1_taper_end``
        (``Ry0 - Ry1 - T5_1``), and for Japan ``rrup_phi_JP_R_1`` and ``rrup_phi_JP_R_2``. Vs30 entries: ``vs30_V1_lo``,
        ``vs30_V1_hi``, ``vs30_VLIN_lo``, ``vs30_VLIN_hi``, ``vs30_f10_bin_k`` (all six), Japan: ``vs30_f13_bin_k``.
        """
        k = self.constants
        coef_lo, coef_hi, _ = select_rows(self.table, im.periods, kind=im.kind)
        dt = coef_lo.dtype
        m = rupture.magnitude.astype(dt)[:, None]
        rx = rupture.rx.astype(dt)[:, None]
        ry0 = _need(rupture.ry0, "ry0").astype(dt)[:, None]
        vs30 = site.vs30.astype(dt)[:, None]
        shape = (m.shape[0], coef_lo.shape[0])

        def full(x: Array) -> Array:
            return jnp.broadcast_to(x, shape)

        out: dict[str, Array] = {}
        for name in (
            "c4M_1",
            "c4M_2",
            "M2",
            "f7f8_1",
            "f7f8_2",
            "T2_1",
            "T2_2",
            "phi_M_1",
            "phi_M_2",
            "tau_M_1",
            "tau_M_2",
        ):
            out[name] = full(m - k[name])
        out["rx_hw_flag"] = full(rx - 0.0)
        out["ry0_ry1"] = full(ry0 - rx * _tan_deg(k["Ry1_angle"]))
        out["ry0_ry1_taper_end"] = full(ry0 - rx * _tan_deg(k["Ry1_angle"]) - k["T5_1"])
        width = rupture.width.astype(dt)[:, None]
        r1 = width * jnp.cos(jnp.deg2rad(rupture.dip.astype(dt)))[:, None]
        out["rx_R1"] = full(rx - r1)
        out["rx_R2"] = full(rx - k["R2_over_R1"] * r1)
        if self.region == "japan":
            rrup = rupture.rrup.astype(dt)[:, None]
            out["rrup_phi_JP_R_1"] = full(rrup - k["phi_JP_R_1"])
            out["rrup_phi_JP_R_2"] = full(rrup - k["phi_JP_R_2"])
            for i in range(1, 10):
                out[f"vs30_f13_bin_{i}"] = full(vs30 - k[f"f13_bin_{i}"])
        for i in range(1, 7):
            out[f"vs30_f10_bin_{i}"] = full(vs30 - k[f"f10_bin_{i}"])
        for tag, coef in (("lo", coef_lo), ("hi", coef_hi)):
            out[f"M1_{tag}"] = full(m - coef[:, self.table.col("M1")][None, :])
            out[f"vs30_VLIN_{tag}"] = full(vs30 - coef[:, self.table.col("VLIN")][None, :])
            out[f"vs30_V1_{tag}"] = full(vs30 - self._v1(coef)[None, :])
        return out

    # -------------------------------------------------------------------------------------------------
    # Equations
    # -------------------------------------------------------------------------------------------------
    def _v1(self, coef: Float[Array, "period col"]) -> Float[Array, " period"]:
        """Return ``V1(T)`` (eq. 4.9 per errata) for the period column of ``coef``; PGV rows (T < 0) use ``V1_pgv``."""
        k = self.constants
        t = coef[:, self.table.col("T_s")]
        mid = jnp.exp(
            k["V1_slope"] * safe_log(t / k["V1_Tref"], where=t > k["V1_Tbreak_1"]) + math.log(k["V1_flat_short"])
        )
        v1 = jnp.where(
            t >= k["V1_Tbreak_2"], k["V1_flat_long"], jnp.where(t > k["V1_Tbreak_1"], mid, k["V1_flat_short"])
        )
        return jnp.where(t < 0, k["V1_pgv"], v1)

    def _node_coefficient(self, vs30: Array, coef: Array, nodes: tuple[float, ...], names: tuple[str, ...]) -> Array:
        """Return the piecewise-linear coefficient of Vs30 through ``nodes`` (eqs. 4.17, 4.24), flat beyond the ends.

        ``names`` are the table columns taken at the nodes, in node order (end values repeat the first and last).
        """
        dt = coef.dtype
        xp = jnp.asarray(nodes, dtype=dt)
        vals = jnp.stack([coef[:, self.table.col(n)] for n in names])  # (node, period)
        idx = jnp.clip(jnp.searchsorted(xp, vs30[:, 0], side="right") - 1, 0, len(nodes) - 2)
        x0, x1 = xp[idx][:, None], xp[idx + 1][:, None]
        t = jnp.clip((vs30 - x0) / (x1 - x0), 0.0, 1.0)
        return (1 - t) * vals[idx] + t * vals[idx + 1]

    def _core(self, coef: Float[Array, "period col"], rupture: RuptureContext, site: SiteContext) -> dict[str, Any]:
        """Return terms, tau, phi, ``ln Sa1180`` and the estimated entries for the coefficient rows ``coef``."""
        k = self.constants
        tb = self.table
        dt = coef.dtype
        ry0_in = _need(rupture.ry0, "ry0")
        meas_in = _need(site.vs30_measured, "vs30_measured")

        def c(name: str) -> Array:
            return coef[:, tb.col(name)][None, :]

        def sc(x: Array) -> Array:
            return jnp.asarray(x).astype(dt)[:, None]

        m, rrup, rx, ry0 = sc(rupture.magnitude), sc(rupture.rrup), sc(rupture.rx), sc(ry0_in)
        ztor, width, dip, vs30 = sc(rupture.ztor), sc(rupture.width), sc(rupture.dip), sc(site.vs30)
        shape = (m.shape[0], coef.shape[0])

        def full(x: Array) -> Array:
            return jnp.broadcast_to(x, shape)

        a1, a2, a3, a4, a5, a6, a8 = (c(n) for n in ("a1", "a2", "a3", "a4", "a5", "a6", "a8"))
        a10, a11, a12, a13, a15, a17 = (c(n) for n in ("a10", "a11", "a12", "a13", "a15", "a17"))
        b, cc, vlin, m1 = c("b"), c("c"), c("VLIN"), c("M1")
        n_exp, a7 = k["n"], k["a7"]

        # style of faulting classes (see "Rake classes" in the module docstring)
        rake = sc(rupture.rake)
        f_rv = (rake >= k["rake_reverse_min"]) & (rake <= k["rake_reverse_max"])
        f_nm = (rake >= k["rake_normal_min"]) & (rake <= k["rake_normal_max"])

        # base model, eqs. 4.2 to 4.4
        c4 = c("c4")
        c4m = jnp.where(
            m >= k["c4M_2"],
            c4,
            jnp.where(
                m >= k["c4M_1"], c4 - (c4 - k["c4M_3"]) * (k["c4M_2"] - m) / (k["c4M_2"] - k["c4M_1"]), k["c4M_3"]
            ),
        )
        ln_r = jnp.log(jnp.sqrt(rrup**2 + c4m**2))
        m2 = k["M2"]
        f1_low = (
            a1
            + a4 * (m2 - m1)
            + a8 * (k["f1_ref"] - m2) ** 2
            + a6 * (m - m2)
            + a7 * (m - m2) ** 2
            + (a2 + a3 * (m2 - m1)) * ln_r
            + a17 * rrup
        )
        f1_mid = a1 + a4 * (m - m1) + a8 * (k["f1_ref"] - m) ** 2 + (a2 + a3 * (m - m1)) * ln_r + a17 * rrup
        f1_high = a1 + a5 * (m - m1) + a8 * (k["f1_ref"] - m) ** 2 + (a2 + a3 * (m - m1)) * ln_r + a17 * rrup
        f1 = jnp.where(m < m2, f1_low, jnp.where(m < m1, f1_mid, f1_high))

        # style of faulting, eqs. 4.5 and 4.6
        taper = jnp.clip((m - k["f7f8_1"]) / (k["f7f8_2"] - k["f7f8_1"]), 0.0, 1.0)
        f7 = jnp.where(f_rv, a11 * taper, 0.0)
        f8 = jnp.where(f_nm, a12 * taper, 0.0)

        # depth to top of rupture, eq. 4.16
        f6 = a15 * jnp.minimum(ztor, k["f6_1"]) / k["f6_2"]

        # hanging wall, eqs. 4.10 to 4.15
        r1 = width * jnp.cos(jnp.deg2rad(dip))
        pos = r1 > 0
        r1s = jnp.where(pos, r1, jnp.ones_like(r1))
        r2s = k["R2_over_R1"] * r1s
        t1 = jnp.where(dip > k["T1_1"], (k["T1_3"] - dip) / k["T1_2"], k["T1_4"] / k["T1_2"])
        dm = m - k["T2_2"]
        t2 = jnp.where(
            m > k["T2_2"],
            1 + k["a2HW"] * dm,
            jnp.where(m > k["T2_1"], 1 + k["a2HW"] * dm - (1 - k["a2HW"]) * dm**2, 0.0),
        )
        x = rx / r1s
        t3a = k["h1"] + k["h2"] * x + k["h3"] * x**2
        t3b = 1 - (rx - r1s) / (r2s - r1s)
        t3 = jnp.where(pos, jnp.where(rx <= r1s, t3a, jnp.where(rx < r2s, t3b, 0.0)), 0.0)
        t4 = jnp.where(ztor < k["T4_1"], 1 - ztor**2 / k["T4_2"], 0.0)
        ry1 = rx * _tan_deg(k["Ry1_angle"])
        t5 = jnp.clip(1 - (ry0 - ry1) / k["T5_1"], 0.0, 1.0)
        f4 = jnp.where(rx >= 0, a13 * t1 * t2 * t3 * t4 * t5, 0.0)

        # site response, eqs. 4.7 to 4.9, reference rock Sa1180 (S4)
        v1 = self._v1(coef)[None, :]
        vstar = jnp.minimum(vs30, v1)
        vstar_ref = jnp.minimum(k["Sa_ref_vs30"], v1)
        bq = (a10 + b * n_exp) * jnp.log(vstar_ref / vlin)
        zero = jnp.zeros(shape, dtype=dt)
        if self.region == "japan":
            f13_nodes = tuple(k[f"f13_bin_{i}"] for i in range(1, 10))
            f13_names = ("a36", "a36", "a37", "a38", "a39", "a40", "a41", "a42", "a42")
            rvs = self._node_coefficient(vs30, coef, f13_nodes, f13_names)
            by = c("a29")
            a41, a42 = c("a41"), c("a42")
            br = a41 + (k["Sa_ref_vs30"] - k["f13_bin_7"]) * (a42 - a41) / (k["f13_bin_8"] - k["f13_bin_7"])
        elif self.region == "taiwan":
            rvs = c("a31") * jnp.log(vstar / vlin)
            by = c("a25")
            br = c("a31") * jnp.log(k["Sa_ref_vs30"] / vlin)
        elif self.region == "china":
            rvs, by, br = zero, c("a28"), zero
        else:
            rvs, by, br = zero, 0.0, zero
        f_reg = full(rvs + by * rrup)
        bs = by * rrup + br
        ln_sa_ref = sum_terms(
            {
                "f1": full(f1), "f7": full(f7), "f8": full(f8), "f5": full(bq), "f4": full(f4), "f6": full(f6),
                "f10": zero, "f_reg": full(bs),
            },
            self.TERM_ORDER,
        )  # fmt: skip
        sa_ref = jnp.exp(ln_sa_ref)
        ratio_v = vstar / vlin
        f5_lin = (a10 + b * n_exp) * jnp.log(ratio_v)
        f5_nl = a10 * jnp.log(ratio_v) - b * jnp.log(sa_ref + cc) + b * jnp.log(sa_ref + cc * ratio_v**n_exp)
        f5 = jnp.where(vs30 < vlin, f5_nl, f5_lin)

        # soil depth, eq. 4.17
        z1_ref = self.default_z1p0(vs30[:, 0])[:, None]
        estimated: tuple[str, ...] = ()
        if site.z1p0 is None:
            z1 = z1_ref
            which = "z1_jp" if self.region == "japan" else "z1_ca"
            estimated = (
                f"z1p0=ask14.constants:{which}_1..4 (report 2013/04 eq. {'4.19' if which == 'z1_jp' else '4.18'})",
            )
        else:
            z1 = sc(site.z1p0)
        f10_nodes = tuple(k[f"f10_bin_{i}"] for i in range(1, 7))
        f10_coef = self._node_coefficient(vs30, coef, f10_nodes, ("a43", "a43", "a44", "a45", "a46", "a46"))
        f10 = f10_coef * jnp.log((z1 + k["f10_1"]) / (z1_ref + k["f10_1"]))

        # standard deviations, eqs. 7.1 to 7.3 and ASK14_stdev
        if self.region == "japan":
            phi_a = c("s5_Japan_Phi") + (c("s6_Japan_Phi") - c("s5_Japan_Phi")) * jnp.clip(
                (rrup - k["phi_JP_R_1"]) / k["phi_JP_R_3"], 0.0, 1.0
            )
        else:
            meas = jnp.asarray(meas_in)[:, None]
            s1 = jnp.where(meas, c("s1_known_vs"), c("s1"))
            s2 = jnp.where(meas, c("s2_known_vs"), c("s2"))
            phi_a = s1 + (s2 - s1) * jnp.clip((m - k["phi_M_1"]) / (k["phi_M_2"] - k["phi_M_1"]), 0.0, 1.0)
        tau_a = c("s3") + (c("s4") - c("s3")) * jnp.clip((m - k["tau_M_1"]) / (k["tau_M_2"] - k["tau_M_1"]), 0.0, 1.0)
        diff = phi_a**2 - k["phi_Amp"] ** 2
        phi_b = safe_sqrt(diff, where=diff > 0)
        d_amp = jnp.where(
            vs30 < vlin, b * sa_ref * (-1 / (sa_ref + cc) + 1 / (sa_ref + cc * (vs30 / vlin) ** n_exp)), 0.0
        )
        tau = tau_a * (1 + d_amp)
        phi = jnp.sqrt(phi_b**2 * (1 + d_amp) ** 2 + k["phi_Amp"] ** 2)

        terms = {
            "f1": full(f1), "f7": full(f7), "f8": full(f8), "f5": full(f5), "f4": full(f4), "f6": full(f6),
            "f10": full(f10), "f_reg": f_reg,
        }  # fmt: skip
        return {"terms": terms, "tau": full(tau), "phi": full(phi), "ln_sa_ref": ln_sa_ref, "estimated": estimated}


def _tan_deg(angle_deg: float) -> float:
    """Return ``tan`` of an angle given in degrees as a Python float (weakly typed in later array arithmetic)."""
    return float(np.tan(np.deg2rad(angle_deg)))


def _need(x: Any, name: str) -> Any:
    """Return ``x`` or raise ``ValueError`` naming the missing input."""
    if x is None:
        raise ValueError(f"gmm.ngaw2.ask14 requires {name}, which is None")
    return x


# ---------------------------------------------------------------------------------------------------------
# Registry entry
# ---------------------------------------------------------------------------------------------------------
def _smoke_case() -> dict[str, Any]:
    """Return the sigma-invariant case: magnitudes, distances and Vs30 from the validity rows (contract 2.4).

    Three geometries (a vertical strike-slip fault, a dipping reverse fault with sites on the hanging wall and on the
    footwall), every tabulated period plus PGA, ``z1p0`` None. The geometry constants are borrowed from the model
    constants as convenient round values (no physical claim); see ``tests/unit/gmm/test_ask14.py`` for the checks.
    """
    from eqhazard.testing.invariants import GMMCase

    model = ASK14.from_registry()
    k = model.constants
    bound = {r.name: r for r in ASK14.metadata.validity}
    if not bound:
        raise ValueError("gmm.ngaw2.ask14 UNVERIFIED: no validity rows")
    mags = np.array(
        [bound["magnitude"].lo, 0.5 * (bound["magnitude"].lo + bound["magnitude"].hi), bound["magnitude"].hi]
    )
    dist = np.geomspace(1.0, 0.5 * bound["rrup"].hi, len(mags) + 2)
    vlo, vhi = bound["vs30"].lo, bound["vs30"].hi
    vs_grid = np.array([vlo, np.sqrt(vlo * vhi), vhi])
    dip_v, dip_d, width, rake_r = k["T1_3"], k["T1_2"], k["f6_1"], k["T1_3"]
    # rows: (dip, rake, ztor, width, rx, rjb, rrup)
    rows: list[tuple[float, ...]] = [(dip_v, 0.0, 0.0, width, -d, d, d) for d in dist]
    ztor_d = 2.0
    cos_d, sin_d = np.cos(np.deg2rad(dip_d)), np.sin(np.deg2rad(dip_d))
    ax, az, bx, bz = 0.0, ztor_d, width * cos_d, ztor_d + width * sin_d
    for d in dist:
        for sign in (1.0, -1.0):
            x = sign * d
            px, pz = x, 0.0
            tt = np.clip(((px - ax) * (bx - ax) + (pz - az) * (bz - az)) / ((bx - ax) ** 2 + (bz - az) ** 2), 0.0, 1.0)
            rrup = float(np.hypot(px - (ax + tt * (bx - ax)), pz - (az + tt * (bz - az))))
            rjb = float(max(0.0, x - bx) if x > 0 else -x)
            rows.append((dip_d, rake_r, ztor_d, width, x, rjb, rrup))
    geo = np.array(rows)
    n_geo, n_mag = geo.shape[0], mags.shape[0]
    mag = np.repeat(mags, n_geo)
    g = np.tile(geo, (n_mag, 1))
    vs30 = np.resize(vs_grid, mag.shape[0])
    measured = np.arange(mag.shape[0]) % 2 == 0
    rupture = RuptureContext(
        magnitude=jnp.asarray(mag), rake=jnp.asarray(g[:, 1]), dip=jnp.asarray(g[:, 0]), ztor=jnp.asarray(g[:, 2]),
        width=jnp.asarray(g[:, 3]), rjb=jnp.asarray(g[:, 5]), rrup=jnp.asarray(g[:, 6]), rx=jnp.asarray(g[:, 4]),
        ry0=jnp.zeros(mag.shape[0]),
    )  # fmt: skip
    site = SiteContext(vs30=jnp.asarray(vs30), vs30_measured=jnp.asarray(measured))
    periods = jnp.concatenate([jnp.zeros(1), model.table.periods])
    # why: damping is not read by ASK14 and the registry holds no damping leaf (open item of contract Appendix B);
    # zero is a placeholder, not a physical damping ratio.
    im = IMSpec(periods=periods, damping=jnp.zeros(()))
    case = GMMCase(rupture, site, im)
    return {"sigma_positive": case, "sigma_decomposition": case}


ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(ASK14.metadata, factory=ASK14.from_registry, smoke_case=_smoke_case),)
