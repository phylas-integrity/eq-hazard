# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Campbell and Bozorgnia (2014) NGA-West2 ground-motion model (contract phase-03 sections 1 S0 to S7, 2.4 to 2.8).

Source (Mandatory Step 0, contract section 3)
    Coefficients: the developers' workbook ``NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm`` (sha256
    ``05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b``), sheet ``CB14_Coeffs``, title cell A1
    verbatim: ``CAMPBELL-BOZORGNIA NGA-WEST2 MODEL COEFFICIENTS [CB14] (EQS 2013) & c0-c6 updates:`` (the calculation
    sheet ``CB14`` A1 reads ``... & c0 updates:``). Equations: PEER Report 2013/06 (Campbell and Bozorgnia, May 2013)
    with the erratum of 2013-07-15, printed pages 9 to 15 and 61 to 64 (PDF page = printed + 16), checked against the
    workbook VBA functions ``CB_14`` and ``A1100_CB`` (Module1) and the calculation sheet ``CB14`` columns Q to Z.
    Constants and validity limits are read from the VERIFIED leaves ``cb14.constants`` and ``cb14.validity`` (no
    number is typed here); the workbook wins over the report for constants (DECISIONS-03 D7), the own-paper relation
    wins for input-estimation defaults (D8).

Governing equations (verbatim from the report; ``M`` = moment magnitude)
    (3.1)  ``ln Y = ln PGA`` for ``Y < PGA`` and ``T < 0.25`` s (PSA set to PGA); otherwise
           ``ln Y = f_mag + f_dis + f_flt + f_hng + f_site + f_sed + f_hyp + f_dip + f_atn`` (Y in g).
    (3.2)  ``f_mag = c0 + c1 M`` (``M <= 4.5``); ``+ c2 (M - 4.5)`` (``4.5 < M <= 5.5``); ``+ c3 (M - 5.5)``
           (``5.5 < M <= 6.5``); ``+ c4 (M - 6.5)`` (``M > 6.5``), each line adding to the previous one.
    (3.3)  ``f_dis = (c5 + c6 M) ln( sqrt(R_RUP^2 + c7^2) )``.
    (3.4)  ``f_flt = f_flt,F f_flt,M``; (3.5) ``f_flt,F = c8 F_RV + c9 F_NM``; (3.6) ``f_flt,M = 0`` (``M <= 4.5``),
           ``M - 4.5`` (``4.5 < M <= 5.5``), ``1`` (``M > 5.5``). ``F_RV = 1`` for ``30 < lambda < 150``, ``F_NM = 1``
           for ``-150 < lambda < -30`` (p. 12 and 13).
    (3.7)  ``f_hng = c10 f_hng,Rx f_hng,Rrup f_hng,M f_hng,Z f_hng,delta``.
    (3.8)  ``f_hng,Rx = 0`` (``Rx < 0``); ``f1(Rx)`` (``0 <= Rx < R1``); ``max[f2(Rx), 0]`` (``Rx >= R1``).
    (3.9)  ``f1 = h1 + h2 (Rx/R1) + h3 (Rx/R1)^2``; (3.10) ``f2 = h4 + h5 (Rx - R1)/(R2 - R1) + h6 ((Rx - R1)/
           (R2 - R1))^2``; (3.11) ``R1 = W cos(delta)``; (3.12) ``R2 = 62 M - 350``.
    (3.13) ``f_hng,Rrup = 1`` (``Rrup = 0``), ``(Rrup - Rjb)/Rrup`` (``Rrup > 0``); (3.14) ``f_hng,M = 0``
           (``M <= 5.5``), ``(M - 5.5)[1 + a2 (M - 6.5)]`` (``5.5 < M <= 6.5``), ``1 + a2 (M - 6.5)`` (``M > 6.5``);
           (3.15) ``f_hng,Z = 1 - 0.06 Ztor`` (``Ztor <= 16.66``), ``0`` (``Ztor > 16.66``); (3.16) ``f_hng,delta =
           (90 - delta)/45``.
    (3.17) ``f_site = f_site,G + S_J f_site,J``.
    (3.18) ``f_site,G = c11 ln(Vs30/k1) + k2 { ln[A1100 + c (Vs30/k1)^n] - ln[A1100 + c] }`` (``Vs30 <= k1``);
           ``(c11 + k2 n) ln(Vs30/k1)`` (``Vs30 > k1``).
    (3.19, discontinuous at Vs30 = 200 as evaluated by the workbook and pygmm)
           ``f_site,J = (c12 + k2 n)[ln(Vs30/k1) - ln(200/k1)]`` (``Vs30 <= 200``); ``(c13 + k2 n) ln(Vs30/k1)``
           (``Vs30 > 200``).
    (3.20) ``f_sed = (c14 + c15 S_J)(Z2.5 - 1)`` (``Z2.5 <= 1``); ``0`` (``1 < Z2.5 <= 3``); ``c16 k3 e^-0.75
           [1 - exp(-0.25 (Z2.5 - 3))]`` (``Z2.5 > 3``).
    (3.21) ``f_hyp = f_hyp,H f_hyp,M``; (3.22) ``f_hyp,H = 0`` (``Zhyp <= 7``), ``Zhyp - 7`` (``7 < Zhyp <= 20``),
           ``13`` (``Zhyp > 20``); ``f_hyp,M = c17`` (``M <= 5.5``), ``c17 + (c18 - c17)(M - 5.5)`` (``5.5 < M <=
           6.5``), ``c18`` (``M > 6.5``).
    (3.24) ``f_dip = c19 delta`` (``M <= 4.5``), ``c19 (5.5 - M) delta`` (``4.5 < M <= 5.5``), ``0`` (``M > 5.5``).
    (3.25) ``f_atn = (c20 + Dc20)(Rrup - 80)`` (``Rrup > 80``), ``0`` (``Rrup <= 80``).
    (3.27, 3.28) ``tau_lnY = tau1`` (``M <= 4.5``), ``tau2 + (tau1 - tau2)(5.5 - M)`` (``4.5 < M < 5.5``), ``tau2``
           (``M >= 5.5``); ``phi_lnY`` the same with ``phi1``, ``phi2``.
    (3.29) ``tau = sqrt(tau_lnYB^2 + alpha^2 tau_lnPGAB^2 + 2 alpha rho tau_lnYB tau_lnPGAB)``; (3.30) ``phi =
           sqrt(phi_lnYB^2 + phi_lnAF^2 + alpha^2 phi_lnPGAB^2 + 2 alpha rho phi_lnYB phi_lnPGAB)`` with
           ``tau_lnYB = tau_lnY``, ``tau_lnPGAB = tau_lnPGA``, ``phi_lnYB = (phi_lnY^2 - phi_lnAF^2)^(1/2)``,
           ``phi_lnPGAB = (phi_lnPGA^2 - phi_lnAF^2)^(1/2)``; (3.31) ``alpha = k2 A1100 { [A1100 + c (Vs30/k1)^n]^-1
           - [A1100 + c]^-1 }`` (``Vs30 < k1``), ``0`` (``Vs30 >= k1``); (3.32) ``sigma = sqrt(tau^2 + phi^2)``.
    (6.3 to 6.5, p. 62) ``ln dZ = min( f_dZ,M + f_dZ,delta, ln[0.9 (Zbor - Ztor)] )``, ``f_dZ,M = -4.317 + 0.984 M``
           (``M < 6.75``), ``2.325`` (``M >= 6.75``), ``f_dZ,delta = 0.0445 (delta - 40)`` (``delta <= 40``), ``0``;
           ``dZ = Zhyp - Ztor``, ``Zbor = Ztor + W sin(delta)``. (6.9, 6.10, p. 63) ``ln Z2.5 = 7.089 - 1.144 ln Vs30``
           (California), ``5.359 - 1.102 ln Vs30`` (Japan). (6.12, 6.13, p. 64) ``Z2.5 = 1.392 + 1.798 Z1.0``
           (California), ``0.408 + 1.745 Z1.0`` (Japan). Z2.5 and Z1.0 in km, Vs30 in m/s.
    The numbers above are quoted from the report; the code reads every one of them from the registry leaves.
Workbook differences (DECISIONS-03 D7, D8; logged in ``docs/decisions/references.md``)
    * VBA ``CB_14``: ``Select Case Ztor: Case Is < 16.66`` (report: ``<= 16.66``); the code follows the workbook,
      the two differ only at ``Ztor = 16.66`` exactly (a declared discontinuity).
    * VBA ``A1100_CB`` evaluates the basin term of rock PGA at the default Z2.5 of a 1100 m/s site (``Z25r``) and the
      site term as ``(c11 + k2 n) ln(1100/k1) + S_J (c13 + k2 n) ln(1100/k1)``; the report (sec. 5.2, p. 49) says rock
      PGA uses only the linear term of (3.18). The code follows the workbook for the basin term (the report names
      no Z2.5 for rock): ``A1100`` is the PGA row at ``Vs30 = A1100_vs30`` with the region default Z2.5.
    * VBA ``CB_14`` sets ``Zhyp = 9`` whenever ``W`` is unknown and the calculator default Ztor is a function of M and
      F_RV; neither is used. Unknown ``Zhyp`` follows (6.3) to (6.5) (own paper), W and Ztor are model inputs here.
    * VBA applies the PGA floor with ``T < 0.25 And T <> 0``, which also floors PGV (T = -1, cm/s against g); the
      code applies (3.1) to spectral periods ``0 < T < 0.25`` only. The ``fC`` column (erratum deleted sec. 3.4.2) is
      never used.
Design accuracy
    Round-off only: ``ln Y`` is a sum of nine terms of a few operations each plus the floor term; tests size
    ``n_ops = 16 n_terms`` on ``scale = sum |terms|`` (Higham 2002, sec. 3.1).
AD modes and non-smooth points
    ``jvp`` and ``vjp`` in magnitude, the distance path and Vs30 (not in the period). Every ``jnp.where`` branch is
    finite in its dead lane: ``R1 = W cos(delta)`` is replaced by 1 where ``delta`` reaches the dip anchor (the HW
    term is then zero by ``f_hng,delta``), ``Rrup`` and ``R2 - R1`` divisors are guarded, ``exp`` and ``log`` of the
    basin term and the sigma square roots use ``safe_exp``, ``safe_log``, ``safe_sqrt``. Non-smooth points are listed
    in ``metadata.non_smooth``; ``kinks`` returns the signed distance of the current input to each of them (the PGA
    floor switch is in ln Y units and is read from ``terms()['f_pga_floor'] > 0``).
Invariants
    ``sigma_positive`` and ``sigma_decomposition``; ``mean_ln - ln_acceleration_shift(g, m/s^2) == sum_terms(terms)``
    bitwise; at a tabulated period the result is the direct row evaluation, bitwise.
Provenance behaviour
    No Motion is produced or consumed.
Validity range
    Registry leaf ``cb14.validity`` (magnitude, Rrup, Vs30, period; Rjb has no stated bound). Mechanism dependent
    maximum magnitudes (strike-slip 8.5, reverse 8.0, normal 7.5) and the limits on Z2.5 (0 to 20 km are not
    stored), Zhyp, Ztor and dip (15 to 90 degrees) are in the leaf notes only (D10, D8 (b)); they are not enforced.
    The model is defined for 5 % damping only; other damping raises ``ValueError``.
Known limitations
    Aftershock, directivity beyond the model (none) and the arbitrary horizontal component are out of scope.
    PGV (cm/s) is not offered: ``GMMPrediction.mean_ln`` is ln SA in m/s^2 and ``base.assemble_prediction`` applies
    the acceleration shift to every IM kind (cross-file need reported to the conductor). ``Rjb = 0`` is allowed.
    The Z2.5 default for ``region != "japan"`` is the California relation (6.9), as in the workbook; the combined
    relations (6.8, 6.11) are stored but unused. When ``z2p5`` is None and ``z1p0`` is given the (6.12, 6.13)
    relation is used and recorded.
"""

from typing import ClassVar, Literal, NamedTuple

import equinox as eqx
import jax.numpy as jnp
from jax.core import Tracer
from jaxtyping import Array, Bool, Float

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
    safe_exp,
    safe_log,
    safe_sqrt,
    select_rows,
    sum_terms,
    validity_from_registry,
)

__all__ = [
    "CB14",
    "COLUMNS",
    "CONSTANTS",
    "ENTRIES",
    "REFERENCE_KEYS",
    "VALIDITY_NAMES",
    "VALIDITY_UNITS",
]

COLUMNS: tuple[str, ...] = (
    "T_s", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11", "c12", "c13", "c14",
    "c15", "c16", "c17", "c18", "c19", "c20", "Dc20_CA", "Dc20_JP", "Dc20_CH", "a2", "h1", "h2", "h3", "h4",
    "h5", "h6", "k1", "k2", "k3", "c", "n", "f1", "f2", "t1", "t2", "flnAF", "fC", "rlnPGA_lnY",
)  # fmt: skip
CONSTANTS: tuple[str, ...] = (
    "pga_floor_period_threshold", "f_mag_hinge_1", "f_mag_hinge_2", "f_mag_hinge_3", "f_flt_M_hinge_1",
    "f_flt_M_hinge_2", "R2_slope", "R2_intercept", "f_hng_M_hinge_1", "f_hng_M_hinge_2", "f_hng_M_shift",
    "f_hng_Z_slope", "f_hng_Z_cutoff", "f_hng_dip_1", "f_hng_dip_2", "japan_vs30_hinge",
    "f_sed_Z25_hinge_1", "f_sed_Z25_hinge_2", "f_sed_exp_factor", "f_sed_decay_rate", "f_hyp_Zhyp_hinge_1",
    "f_hyp_Zhyp_hinge_2", "f_hyp_Zhyp_cap", "f_hyp_M_hinge_1", "f_hyp_M_hinge_2", "f_dip_M_hinge_1",
    "f_dip_M_hinge_2", "f_dip_anchor", "f_atn_distance_hinge", "F_RV_rake_min", "F_RV_rake_max",
    "F_NM_rake_min", "F_NM_rake_max", "A1100_vs30", "sigma_M_hinge_1", "sigma_M_hinge_2",
    "default_p_slip_1", "default_p_slip_2", "default_dZ_M_1", "default_dZ_M_2", "default_dZ_M_hinge",
    "default_dZ_M_const", "default_dZ_dip_slope", "default_dZ_dip_hinge", "default_dZ_frac",
    "default_Ztor_from_Zhyp_frac", "default_W_1", "default_W_2", "default_W_3", "default_fallback_Zhyp",
    "default_Z25_vs30_CA_1", "default_Z25_vs30_CA_2", "default_Z25_vs30_JP_1", "default_Z25_vs30_JP_2",
    "default_Z25_vs30_comb_1", "default_Z25_vs30_comb_2", "default_Z25_Z10_comb_1",
    "default_Z25_Z10_comb_2", "default_Z25_Z10_CA_1", "default_Z25_Z10_CA_2", "default_Z25_Z10_JP_1",
    "default_Z25_Z10_JP_2", "damping_pct",
)  # fmt: skip
VALIDITY_NAMES: tuple[str, ...] = ("M", "Rrup", "Rjb", "Vs30", "T")
VALIDITY_UNITS: tuple[str, ...] = ("", "km", "km", "m/s", "s")
REFERENCE_KEYS: tuple[str, ...] = ("cb14.coeffs", "cb14.constants", "cb14.validity")

Region = Literal["global", "california", "new_zealand", "taiwan", "japan", "italy", "china"]
# Structural region mapping (VBA ``CB_14``, report p. 16): which Delta c20 column a region uses.
_DC20_COLUMN: dict[str, str] = {
    "global": "Dc20_CA",
    "california": "Dc20_CA",
    "new_zealand": "Dc20_CA",
    "taiwan": "Dc20_CA",
    "japan": "Dc20_JP",
    "italy": "Dc20_JP",
    "china": "Dc20_CH",
}

# The nine additive terms of (3.1) plus the PGA floor of (3.1) as a separate non-negative correction term.
_CORE_ORDER: tuple[str, ...] = (
    "f_mag",
    "f_dis",
    "f_flt",
    "f_hng",
    "f_site",
    "f_sed",
    "f_hyp",
    "f_dip",
    "f_atn",
)
_TERM_ORDER: tuple[str, ...] = (*_CORE_ORDER, "f_pga_floor")

_NON_SMOOTH: tuple[str, ...] = (
    "f_mag hinges f_mag_hinge_1..3 (M, continuous, kink)",
    "f_flt,M hinges f_flt_M_hinge_1..2 (M, continuous, kink)",
    "f_hng,M hinges f_hng_M_hinge_1..2 (M, continuous, kink)",
    "f_hng,Rx: jump from 0 to f1 at Rx = 0 (discontinuity); Rx = R1 = W cos(dip) switch f1 to max(f2, 0)",
    "f_hng,Rx: max(f2, 0) zero crossing; R2 - R1 = 0 (guarded)",
    "f_hng,Rrup: Rrup = 0 case switch",
    "f_hng,Z: jump at Ztor = f_hng_Z_cutoff (discontinuity)",
    "f_hng,delta: dip = f_hng_dip_1 (HW term identically zero, R1 guard)",
    "f_site,G: Vs30 = k1 switch (continuous, kink)",
    "f_site,J: Vs30 = japan_vs30_hinge jump (discontinuity, Japan only; the workbook and pygmm agree)",
    "f_sed: Z2.5 = f_sed_Z25_hinge_1 and f_sed_Z25_hinge_2 (continuous, kink)",
    "f_hyp,H: Zhyp = f_hyp_Zhyp_hinge_1 and f_hyp_Zhyp_hinge_2 (continuous, kink)",
    "f_hyp,M hinges f_hyp_M_hinge_1..2 (M, continuous, kink)",
    "f_dip: M hinges f_dip_M_hinge_1..2 (continuous, kink)",
    "f_atn: Rrup = f_atn_distance_hinge (continuous, kink)",
    "F_RV and F_NM rake windows F_RV_rake_min..max, F_NM_rake_min..max (discontinuities in rake)",
    "PGA floor (3.1): ln Y = ln PGA switch (kink) for 0 < T < pga_floor_period_threshold; T = threshold (jump)",
    "alpha: Vs30 = k1 (continuous, kink); sigma magnitude hinges sigma_M_hinge_1..2",
    "default Zhyp (6.3 to 6.5): default_dZ_M_hinge, default_dZ_dip_hinge, min switch",
    "every tabulated period (log-period weight kink); validity bounds M, Rrup, Vs30, T",
)

_ESTIMATED_ZHYP = "zhyp=cb14.constants:PEER 2013/06 eqs 6.3 to 6.5 p. 62"
_ESTIMATED_Z25_VS30 = "z2p5=cb14.constants:PEER 2013/06 eqs 6.9, 6.10 p. 63"
_ESTIMATED_Z25_Z10 = "z2p5=cb14.constants:PEER 2013/06 eqs 6.12, 6.13 p. 64"


class _Constants(dict[str, float]):
    """Hashable ``dict`` of the model constants, so an ``eqx.Module`` holding it as a static field can be jitted."""

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(tuple(self.items()))


class _X(NamedTuple):
    """Scenario inputs as ``(scenario, 1)`` arrays (angles in degrees, distances and depths in km)."""

    magnitude: Array
    rake: Array
    dip: Array
    ztor: Array
    width: Array
    rjb: Array
    rrup: Array
    rx: Array
    zhyp: Array
    vs30: Array
    z2p5: Array


def _col(table: CoefficientTable, coef: Array, name: str) -> Array:
    """Return column ``name`` of the coefficient rows ``coef`` as an array of shape ``(1, period)``."""
    return coef[:, table.col(name)][None, :]


class CB14(AbstractGroundMotionModel):
    """Final. Campbell and Bozorgnia (2014) GMPE for the RotD50 component of PGA and 5 %-damped PSA.

    Parameters
    ----------
    table : CoefficientTable
        Rows of ``cb14.coeffs`` (21 spectral periods plus the PGA row; PGV is stored but not offered).
    constants : mapping of str to float
        The one-row leaf ``cb14.constants`` keyed by ``CONSTANTS``.
    region : str
        ``"global"`` (also California, New Zealand, Taiwan), ``"japan"``, ``"italy"`` or ``"china"``: selects
        Delta c20 and, for Japan, the Japan site and basin terms (``S_J = 1``) and the Japan Z2.5 default.

    Notes
    -----
    Output: ``mean_ln`` is ln SA in m/s^2, ``tau``, ``phi`` and ``sigma`` natural-log standard deviations of the
    RotD50 component. Required inputs: magnitude, rake, dip, ztor, width, rjb, rrup, rx, vs30. ``zhyp`` and
    ``z2p5`` are optional: when None the own-paper relation is applied and recorded in ``estimated``.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="gmm.ngaw2.cb14",
        name="Campbell and Bozorgnia (2014) NGA-West2 GMPE",
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=_NON_SMOOTH,
        invariants=frozenset({"sigma_positive", "sigma_decomposition"}),
        validity=validity_from_registry("cb14.validity", VALIDITY_NAMES, VALIDITY_UNITS),
        gpl_oracles=("OpenQuake hazardlib (Docker)",),
        oracles=("pygmm 0.9.1",),
        family="gmm",
        reference_keys=REFERENCE_KEYS,
    )
    TERM_ORDER: ClassVar[tuple[str, ...]] = _TERM_ORDER
    REQUIRED_INPUTS: ClassVar[tuple[str, ...]] = ()

    table: CoefficientTable
    constants: dict[str, float] = eqx.field(static=True)
    region: Region = eqx.field(static=True)

    @classmethod
    def from_registry(cls, region: Region = "global") -> "CB14":
        """Build the model from the VERIFIED registry leaves ``cb14.coeffs`` and ``cb14.constants``.

        Parameters
        ----------
        region : str
            One of the keys of the Delta c20 region mapping.

        Returns
        -------
        CB14
            The model.

        Raises
        ------
        ValueError
            For an unknown region, or a table or constants header that differs from ``COLUMNS`` or ``CONSTANTS``.
        eqhazard.testing.provenance.UnverifiedReference
            If a leaf is not VERIFIED.
        """
        if region not in _DC20_COLUMN:
            raise ValueError(f"cb14: unknown region {region!r}; expected one of {tuple(_DC20_COLUMN)}")
        table = load_table("cb14.coeffs", COLUMNS, period_column="T_s")
        return cls(table, _Constants(load_constants("cb14.constants", CONSTANTS)), region)

    # ------------------------------------------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------------------------------------------
    def predict(self, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> GMMPrediction:
        """Predict ln SA (m/s^2) and the standard deviations of the RotD50 component.

        Parameters
        ----------
        rupture : RuptureContext
            Scenarios; ``zhyp`` None applies (6.3) to (6.5).
        site : SiteContext
            Sites; ``z2p5`` None applies (6.9, 6.10) or, with ``z1p0`` given, (6.12, 6.13).
        im : IMSpec
            ``kind`` ``"SA"`` (period 0 is PGA) or ``"PGA"``; 5 % damping.

        Returns
        -------
        GMMPrediction
            Arrays of shape ``(scenario, period)``.

        Raises
        ------
        ValueError
            For PGV, a damping other than the model's, an unverified validity leaf, a period in ``(0, T_0)`` or an
            input outside its validity range.
        """
        self._check_im(im)
        return model_predict(self, rupture, site, im, self._evaluate)

    def terms(
        self, rupture: RuptureContext, site: SiteContext, im: IMSpec
    ) -> dict[str, Float[Array, "scenario period"]]:
        """Return the additive ``ln Y`` terms in g (S2), keyed by the paper's symbols, after S5 mixing.

        ``sum_terms(terms, TERM_ORDER) + ln_acceleration_shift("g", "m/s^2") == predict(...).mean_ln`` bitwise.
        """
        self._check_im(im)
        check_static_inputs(self.metadata, rupture, site, im, required=self.REQUIRED_INPUTS)
        rupture, site, im = flag_traced_inputs(self.metadata, rupture, site, im)
        return interpolated_evaluation(self.table, rupture, site, im, self._evaluate).terms

    def default_zhyp(self, rupture: RuptureContext) -> Float[Array, " scenario"]:
        """Return the hypocentral depth [km] estimated from the rupture geometry by (6.3) to (6.5), p. 62."""
        k = self.constants
        m, dip = rupture.magnitude, rupture.dip
        f_m = jnp.where(
            m < k["default_dZ_M_hinge"], k["default_dZ_M_1"] + k["default_dZ_M_2"] * m, k["default_dZ_M_const"]
        )
        f_dip = jnp.where(
            dip <= k["default_dZ_dip_hinge"], k["default_dZ_dip_slope"] * (dip - k["default_dZ_dip_hinge"]), 0.0
        )
        extent = k["default_dZ_frac"] * rupture.width * jnp.sin(jnp.deg2rad(dip))  # 0.9 (Zbor - Ztor)
        ln_cap = safe_log(extent, where=extent > 0)
        return rupture.ztor + jnp.exp(jnp.minimum(f_m + f_dip, ln_cap))

    def default_z2p5(
        self, vs30: Float[Array, " scenario"], z1p0: Float[Array, " scenario"] | None = None
    ) -> Float[Array, " scenario"]:
        """Return Z2.5 [km] from Z1.0 (6.12, 6.13) when ``z1p0`` is given, else from Vs30 (6.9, 6.10), p. 63 and 64."""
        k = self.constants
        japan = self.region == "japan"
        if z1p0 is not None:
            a, b = (
                (k["default_Z25_Z10_JP_1"], k["default_Z25_Z10_JP_2"])
                if japan
                else (k["default_Z25_Z10_CA_1"], k["default_Z25_Z10_CA_2"])
            )
            return a + b * z1p0
        a, b = (
            (k["default_Z25_vs30_JP_1"], k["default_Z25_vs30_JP_2"])
            if japan
            else (k["default_Z25_vs30_CA_1"], k["default_Z25_vs30_CA_2"])
        )
        return jnp.exp(a + b * jnp.log(vs30))

    def ln_rock_pga(self, rupture: RuptureContext, site: SiteContext) -> Float[Array, " scenario"]:
        """Return ``ln A1100`` (g): PGA on rock at ``Vs30 = A1100_vs30`` per scenario (S4, one level, linear branch)."""
        x = self._inputs(rupture, site)[0]
        pga = self._pga_rows(self.table.rows[:1])
        return self._ln_rock_pga(pga, x)[:, 0]

    def kinks(
        self, rupture: RuptureContext, site: SiteContext, im: IMSpec
    ) -> dict[str, Float[Array, "scenario period"]]:
        """Return the signed distance of each input to its declared non-smooth point (in the input's units, S7).

        Keys: ``M-<hinge>`` for the magnitude hinges, ``Rrup-f_atn_distance_hinge``, ``Rrup``, ``Rx``,
        ``Rx-R1``, ``Ztor-f_hng_Z_cutoff``, ``Zhyp-<hinge>``, ``Z2.5-<hinge>``, ``Vs30-k1`` (at the lower
        and upper tabulated period of each requested period) and, for Japan, ``Vs30-japan_vs30_hinge``.
        Each is an array of shape ``(scenario, period)``.
        """
        k = self.constants
        x = self._inputs(rupture, site)[0]
        shape = (x.magnitude.shape[0], im.periods.shape[0])

        def full(v: Array) -> Array:
            return jnp.broadcast_to(v, shape)

        out: dict[str, Array] = {}
        for name in (
            "f_mag_hinge_1",
            "f_mag_hinge_2",
            "f_mag_hinge_3",
            "f_hng_M_hinge_1",
            "f_hng_M_hinge_2",
            "f_hyp_M_hinge_1",
            "f_hyp_M_hinge_2",
            "f_dip_M_hinge_1",
            "f_dip_M_hinge_2",
            "sigma_M_hinge_1",
            "sigma_M_hinge_2",
        ):
            out[f"M-{name}"] = full(x.magnitude - k[name])
        out["Rrup-f_atn_distance_hinge"] = full(x.rrup - k["f_atn_distance_hinge"])
        out["Rrup"] = full(x.rrup)
        out["Rx"] = full(x.rx)
        out["Rx-R1"] = full(x.rx - x.width * jnp.cos(jnp.deg2rad(x.dip)))
        out["Ztor-f_hng_Z_cutoff"] = full(x.ztor - k["f_hng_Z_cutoff"])
        out["Zhyp-f_hyp_Zhyp_hinge_1"] = full(x.zhyp - k["f_hyp_Zhyp_hinge_1"])
        out["Zhyp-f_hyp_Zhyp_hinge_2"] = full(x.zhyp - k["f_hyp_Zhyp_hinge_2"])
        out["Z2.5-f_sed_Z25_hinge_1"] = full(x.z2p5 - k["f_sed_Z25_hinge_1"])
        out["Z2.5-f_sed_Z25_hinge_2"] = full(x.z2p5 - k["f_sed_Z25_hinge_2"])
        if self.region == "japan":
            out["Vs30-japan_vs30_hinge"] = full(x.vs30 - k["japan_vs30_hinge"])
        # the Vs30 = k1 switch depends on the row: report both bracketing rows
        coef_lo, coef_hi, _ = select_rows(self.table, im.periods, kind=im.kind)
        out["Vs30-k1_lo"] = x.vs30 - _col(self.table, coef_lo, "k1")
        out["Vs30-k1_hi"] = x.vs30 - _col(self.table, coef_hi, "k1")
        return out

    # ------------------------------------------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------------------------------------------
    def _check_im(self, im: IMSpec) -> None:
        """Reject PGV (cm/s, no velocity path in the output contract) and a damping other than the model's."""
        if im.kind == "PGV":
            raise ValueError(
                "gmm.ngaw2.cb14: PGV is in cm/s and GMMPrediction.mean_ln is ln SA in m/s^2; PGV is not offered"
            )
        if isinstance(im.damping, Tracer):
            return
        want = float(units.convert_dimensionless(self.constants["damping_pct"], "%", "1"))
        if not bool(jnp.isclose(im.damping, want)):
            raise ValueError(f"gmm.ngaw2.cb14: defined for damping ratio {want} only, got {float(im.damping)}")

    def _pga_rows(self, like: Array) -> Array:
        """Return the PGA row broadcast to the shape and dtype of ``like`` (rows of shape ``(period, col)``)."""
        if self.table.pga is None:
            raise ValueError("cb14.coeffs: the table has no PGA row")
        return jnp.broadcast_to(self.table.pga.astype(like.dtype), like.shape)

    def _inputs(self, rupture: RuptureContext, site: SiteContext) -> tuple[_X, tuple[str, ...]]:
        """Return the inputs as ``(scenario, 1)`` arrays, with defaults applied, and the ``estimated`` entries."""
        estimated: list[str] = []
        zhyp = rupture.zhyp
        if zhyp is None:
            zhyp = self.default_zhyp(rupture)
            estimated.append(_ESTIMATED_ZHYP)
        z2p5 = site.z2p5
        if z2p5 is None:
            z2p5 = self.default_z2p5(site.vs30, site.z1p0)
            estimated.append(_ESTIMATED_Z25_Z10 if site.z1p0 is not None else _ESTIMATED_Z25_VS30)

        def c(v: Array) -> Array:
            return v[:, None]

        x = _X(
            c(rupture.magnitude),
            c(rupture.rake),
            c(rupture.dip),
            c(rupture.ztor),
            c(rupture.width),
            c(rupture.rjb),
            c(rupture.rrup),
            c(rupture.rx),
            c(zhyp),
            c(site.vs30),
            c(z2p5),
        )
        return x, tuple(estimated)

    def _terms(self, coef: Array, x: _X, a1100: Array) -> dict[str, Array]:
        """Return the nine additive terms of (3.1) in g for the coefficient rows ``coef`` (shape ``(period, col)``)."""
        k, tab = self.constants, self.table

        def col(name: str) -> Array:
            return _col(tab, coef, name)

        m = x.magnitude
        # (3.2) magnitude term
        f_mag = (
            col("c0")
            + col("c1") * m
            + jnp.where(m > k["f_mag_hinge_1"], col("c2") * (m - k["f_mag_hinge_1"]), 0.0)
            + jnp.where(m > k["f_mag_hinge_2"], col("c3") * (m - k["f_mag_hinge_2"]), 0.0)
            + jnp.where(m > k["f_mag_hinge_3"], col("c4") * (m - k["f_mag_hinge_3"]), 0.0)
        )
        # (3.3) geometric attenuation
        f_dis = (col("c5") + col("c6") * m) * jnp.log(jnp.sqrt(x.rrup**2 + col("c7") ** 2))
        # (3.4) to (3.6) style of faulting
        f_rv = ((x.rake > k["F_RV_rake_min"]) & (x.rake < k["F_RV_rake_max"])).astype(m.dtype)
        f_nm = ((x.rake > k["F_NM_rake_min"]) & (x.rake < k["F_NM_rake_max"])).astype(m.dtype)
        f_flt_m = jnp.where(
            m <= k["f_flt_M_hinge_1"], 0.0, jnp.where(m <= k["f_flt_M_hinge_2"], m - k["f_flt_M_hinge_1"], 1.0)
        )
        f_flt = (col("c8") * f_rv + col("c9") * f_nm) * f_flt_m
        # (3.7) to (3.16) hanging wall
        live = x.dip < k["f_hng_dip_1"]
        r1 = jnp.where(live, x.width * jnp.cos(jnp.deg2rad(x.dip)), 1.0)
        r2 = k["R2_slope"] * m + k["R2_intercept"]
        gap = r2 - r1
        gap = jnp.where(gap != 0, gap, 1.0)
        u1 = x.rx / r1
        f1 = col("h1") + col("h2") * u1 + col("h3") * u1**2
        u2 = (x.rx - r1) / gap
        f2 = col("h4") + col("h5") * u2 + col("h6") * u2**2
        f_rx = jnp.where(x.rx < 0, 0.0, jnp.where(x.rx < r1, f1, jnp.where(f2 > 0, f2, 0.0)))
        pos = x.rrup > 0
        f_rrup = jnp.where(pos, (x.rrup - x.rjb) / jnp.where(pos, x.rrup, 1.0), 1.0)
        shifted = 1.0 + col("a2") * (m - k["f_hng_M_shift"])
        f_hng_m = jnp.where(
            m <= k["f_hng_M_hinge_1"],
            0.0,
            jnp.where(m <= k["f_hng_M_hinge_2"], (m - k["f_hng_M_hinge_1"]) * shifted, shifted),
        )
        f_hng_z = jnp.where(x.ztor < k["f_hng_Z_cutoff"], 1.0 + k["f_hng_Z_slope"] * x.ztor, 0.0)
        f_hng_d = (k["f_hng_dip_1"] - x.dip) / k["f_hng_dip_2"]
        f_hng = jnp.where(live, col("c10") * f_rx * f_rrup * f_hng_m * f_hng_z * f_hng_d, 0.0)
        # (3.17) to (3.19) shallow site response
        k1, k2, c, n = col("k1"), col("k2"), col("c"), col("n")
        ratio = x.vs30 / k1
        ln_ratio = jnp.log(ratio)
        nonlinear = col("c11") * ln_ratio + k2 * (jnp.log(a1100 + c * ratio**n) - jnp.log(a1100 + c))
        linear = (col("c11") + k2 * n) * ln_ratio
        f_site = jnp.where(x.vs30 <= k1, nonlinear, linear)
        if self.region == "japan":
            hinge = k["japan_vs30_hinge"]
            f_site = f_site + jnp.where(
                x.vs30 <= hinge,
                (col("c12") + k2 * n) * (ln_ratio - jnp.log(hinge / k1)),
                (col("c13") + k2 * n) * ln_ratio,
            )
        # (3.20) basin response
        z = x.z2p5
        s_j = 1.0 if self.region == "japan" else 0.0
        far = z > k["f_sed_Z25_hinge_2"]
        f_sed = jnp.where(
            z <= k["f_sed_Z25_hinge_1"],
            (col("c14") + s_j * col("c15")) * (z - k["f_sed_Z25_hinge_1"]),
            jnp.where(
                far,
                col("c16")
                * col("k3")
                * jnp.exp(k["f_sed_exp_factor"])
                * (1.0 - safe_exp(k["f_sed_decay_rate"] * (z - k["f_sed_Z25_hinge_2"]), where=far)),
                0.0,
            ),
        )
        # (3.21) to (3.23) hypocentral depth
        zh = x.zhyp
        f_hyp_h = jnp.where(
            zh <= k["f_hyp_Zhyp_hinge_1"],
            0.0,
            jnp.where(zh <= k["f_hyp_Zhyp_hinge_2"], zh - k["f_hyp_Zhyp_hinge_1"], k["f_hyp_Zhyp_cap"]),
        )
        f_hyp_m = jnp.where(
            m <= k["f_hyp_M_hinge_1"],
            col("c17"),
            jnp.where(
                m <= k["f_hyp_M_hinge_2"],
                col("c17") + (col("c18") - col("c17")) * (m - k["f_hyp_M_hinge_1"]),
                col("c18"),
            ),
        )
        f_hyp = f_hyp_h * f_hyp_m
        # (3.24) rupture dip (degrees)
        f_dip = jnp.where(
            m <= k["f_dip_M_hinge_1"],
            col("c19") * x.dip,
            jnp.where(m <= k["f_dip_M_hinge_2"], col("c19") * (k["f_dip_anchor"] - m) * x.dip, 0.0),
        )
        # (3.25) anelastic attenuation
        dc20 = col(_DC20_COLUMN[self.region])
        f_atn = jnp.where(
            x.rrup > k["f_atn_distance_hinge"], (col("c20") + dc20) * (x.rrup - k["f_atn_distance_hinge"]), 0.0
        )
        return {
            "f_mag": f_mag,
            "f_dis": f_dis,
            "f_flt": f_flt,
            "f_hng": f_hng,
            "f_site": f_site,
            "f_sed": f_sed,
            "f_hyp": f_hyp,
            "f_dip": f_dip,
            "f_atn": f_atn,
        }

    def _ln_rock_pga(self, pga: Array, x: _X) -> Array:
        """Return ``ln A1100`` for the PGA rows ``pga``: S4, the PGA row at the reference rock condition."""
        k = self.constants
        vs30_ref = jnp.full_like(x.vs30, k["A1100_vs30"])
        z25_ref = self.default_z2p5(vs30_ref[:, 0])[:, None]
        ref = x._replace(vs30=vs30_ref, z2p5=z25_ref)
        # the nonlinear branch of (3.18) is dead at the reference Vs30 (k1 <= A1100_vs30 in every row)
        dead = jnp.ones((x.magnitude.shape[0], pga.shape[0]), dtype=pga.dtype)
        return sum_terms(self._terms(pga, ref, dead), _CORE_ORDER)

    def _sigma(self, coef: Array, pga: Array, x: _X, a1100: Array) -> tuple[Array, Array]:
        """Return ``tau`` and ``phi`` of (3.29) and (3.30) for the rows ``coef`` and the PGA rows ``pga``."""
        k, tab = self.constants, self.table
        m = x.magnitude

        def spread(rows: Array, first: str, second: str) -> Array:
            lo, hi = _col(tab, rows, first), _col(tab, rows, second)
            return jnp.where(
                m <= k["sigma_M_hinge_1"],
                lo,
                jnp.where(m < k["sigma_M_hinge_2"], hi + (lo - hi) * (k["sigma_M_hinge_2"] - m), hi),
            )

        tau_y, tau_p = spread(coef, "t1", "t2"), spread(pga, "t1", "t2")
        phi_y, phi_p = spread(coef, "f1", "f2"), spread(pga, "f1", "f2")
        phi_af, phi_af_p = _col(tab, coef, "flnAF"), _col(tab, pga, "flnAF")
        rho = _col(tab, coef, "rlnPGA_lnY")
        k1, k2, c, n = _col(tab, coef, "k1"), _col(tab, coef, "k2"), _col(tab, coef, "c"), _col(tab, coef, "n")
        below = x.vs30 < k1
        alpha = jnp.where(below, k2 * a1100 * (1.0 / (a1100 + c * (x.vs30 / k1) ** n) - 1.0 / (a1100 + c)), 0.0)
        tau2 = tau_y**2 + alpha**2 * tau_p**2 + 2.0 * alpha * rho * tau_y * tau_p
        phi_yb2, phi_pb2 = phi_y**2 - phi_af**2, phi_p**2 - phi_af_p**2
        phi_yb = safe_sqrt(phi_yb2, where=phi_yb2 > 0)
        phi_pb = safe_sqrt(phi_pb2, where=phi_pb2 > 0)
        phi2 = phi_yb**2 + phi_af**2 + alpha**2 * phi_pb**2 + 2.0 * alpha * rho * phi_yb * phi_pb
        return safe_sqrt(tau2, where=tau2 > 0), safe_sqrt(phi2, where=phi2 > 0)

    def _evaluate(self, coef: Array, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> Evaluation:
        """Evaluate (3.1) to (3.32) for the whole coefficient rows ``coef`` (``base.EvaluateFn``)."""
        del im
        x, estimated = self._inputs(rupture, site)
        pga = self._pga_rows(coef)
        ln_a1100 = self._ln_rock_pga(pga, x)
        a1100 = jnp.exp(ln_a1100)
        terms = self._terms(coef, x, a1100)
        ln_y = sum_terms(terms, _CORE_ORDER)
        ln_pga = sum_terms(self._terms(pga, x, a1100), _CORE_ORDER)
        period = _col(self.table, coef, "T_s")
        floor_on: Bool[Array, "scenario period"] = (
            (period > 0) & (period < self.constants["pga_floor_period_threshold"]) & (ln_pga > ln_y)
        )
        terms["f_pga_floor"] = jnp.where(floor_on, ln_pga - ln_y, 0.0)
        tau, phi = self._sigma(coef, pga, x, a1100)
        return Evaluation(terms, tau, phi, estimated)


def _smoke_case() -> dict[str, object]:
    """Build the sigma-invariant case from the validity rows (contract 2.4): corners, middles and both HW sides."""
    import itertools

    import numpy as np

    from eqhazard.testing.invariants import GMMCase

    model = CB14.from_registry()
    k = model.constants
    bounds = {v.name: (v.lo, v.hi) for v in CB14.metadata.validity}

    def grid(name: str) -> list[float]:
        lo, hi = bounds[name]
        return [lo, 0.5 * (lo + hi), hi]

    rows = []
    for m, rrup, vs30, hw in itertools.product(grid("magnitude"), grid("rrup"), grid("vs30"), (False, True)):
        rows.append((m, rrup, vs30, hw))
    arr = np.asarray(rows, dtype=float)
    mag, rrup, vs30, hw = (arr[:, i] for i in range(4))
    width = np.exp(0.5 * mag)  # smoke-case width [km], a plausible smooth function of M (not the model default)
    reverse = hw > 0
    rupture = RuptureContext(
        magnitude=jnp.asarray(mag),
        rake=jnp.asarray(np.where(reverse, k["F_RV_rake_min"] + k["F_RV_rake_max"], 0.0) * 0.5),
        dip=jnp.asarray(np.where(reverse, k["f_hng_dip_2"], k["f_hng_dip_1"])),
        ztor=jnp.zeros_like(jnp.asarray(mag)),
        width=jnp.asarray(width),
        rjb=jnp.asarray(rrup),
        rrup=jnp.asarray(rrup),
        rx=jnp.asarray(np.where(reverse, rrup, -rrup)),
    )
    site = SiteContext(vs30=jnp.asarray(vs30))  # z2p5 and zhyp None: the own-paper defaults are exercised
    periods = jnp.concatenate([jnp.zeros(1), model.table.periods])
    damping = jnp.asarray(units.convert_dimensionless(k["damping_pct"], "%", "1"))
    case = GMMCase(rupture, site, IMSpec(periods, damping))
    return {"sigma_positive": case, "sigma_decomposition": case}


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(metadata=CB14.metadata, factory=CB14.from_registry, smoke_case=_smoke_case),
)
