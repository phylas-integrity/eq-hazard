# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Chiou and Youngs (2014) NGA-West2 ground-motion model, CY14 (contract phase-03 sections 1 S0 to S7, 2.4 to 2.8).

Step 0 quotes (contract section 3; DECISIONS-03 D4 and D7)
    Coefficient source, workbook sheet ``CY14_Coeffs`` of
    ``NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm`` (sha256
    ``05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b``), title cell A1:
    ``CHIOU - YOUNGS NGA-WEST2 MODEL COEFFICIENTS [CY14] (DEC 2014, EQS):``. The final equations are the workbook
    VBA functions ``CY_14`` and ``CY14_stdev`` (D4); the PEER report 2013/07 with the errata of 2013-07-10 is the
    witness of the superseded version. Where they differ the workbook constant is stored in ``cy14.constants`` (D7)
    and the report value is recorded in that file's ``# notes`` (sigma hinge 7.25 and divisor 2.25 in the report
    against 6.5 and 1.5 in the workbook; corner velocities 571 and 412 against 570.94 and 412.39).

Governing equations (report 2013/07 errata p. 1 and 2, eqs. 3.11 and 3.12, PDF page = printed + 18; VBA ``CY_14``)
    Errata text, eq. (3.11): ``ln yref = c1 + {c1a + c1c / cosh(2 max(M - 4.5, 0))} F_RV + {c1b + c1d /
    cosh(2 max(M - 4.5, 0))} F_NM + {c7 + c7b / cosh(2 max(M - 4.5, 0))} dZtor + {c11 + c11b / cosh(2 max(M - 4.5,
    0))} (cos dip)^2 + c2 (M - 6) + (c2 - c3) / cn ln(1 + exp(cn (cM - M))) + c4 ln(Rrup + c5 cosh(c6 max(M - cHM,
    0))) + (c4a - c4) ln sqrt(Rrup^2 + cRB^2) + {cg1 + cg2 / cosh(max(M - cg3, 0))} Rrup + c8 max(1 - max(Rrup - 40,
    0) / 30, 0) min(max(M - 5.5, 0) / 0.8, 1) exp(-c8a (M - c8b)^2) dDPP + c9 F_HW cos(dip) {c9a + (1 - c9a) tanh(Rx
    / c9b)} {1 - sqrt(Rjb^2 + Ztor^2) / (Rrup + 1)}``. Eq. (3.12): ``ln y = ln yref + phi1 min(ln(Vs30 / 1130), 0) +
    phi2 {exp(phi3 (min(Vs30, 1130) - 360)) - exp(phi3 (1130 - 360))} ln((yref + phi4) / phi4) + phi5 (1 -
    exp(-dZ1.0 / phi6)) + eta + eps``. Predictor definitions (report p. 37): ``F_HW = 1 for Rx >= 0``, ``F_RV = 1
    for 30 <= rake <= 150``, ``F_NM = 1 for -120 <= rake <= -60``, ``Z1.0`` in metres, ``dZ1.0 = Z1.0 -`` the
    Z1-Vs30 relation (2.1) (``-7.15/4 ln((Vs30^4 + V0^4) / (1360^4 + V0^4))``); Japan uses (2.2). Errata item 2:
    ``gamma_Jp-It`` multiplies the anelastic term ``(cg1 + cg2 / cosh(...)) Rrup`` for Japan and Italy.
    VBA lines relied on: ``fmag = c2 * (M - 6) + (c2 - c3) / Cn * Log(1 + Exp(Cn * (CM - M)))``; ``fdis = C4 *
    Log(Rrup + C5 * (Exp(x) + Exp(-x)) / 2) + (C4a - C4) * Log(Sqr(Rrup ^ 2 + CRB ^ 2)) + fatn``;
    ``If (Region = 1 Or Region = 4) And (6 < M And M < 6.9)`` selects ``gJPit`` in ``fatn``, ``Region = 3`` selects
    ``gWn``; ``mz1 = Z1 * 1000 - Exp(-7.15 / 4 * Log((Vs30 ^ 4 + 570.94 ^ 4) / (1360 ^ 4 + 570.94 ^ 4)))``;
    ``fsite = f1 * minoftwo + f2 * (Exp(f3 * (minoftwo2 - 360)) - Exp(f3 * (1130 - 360))) * Log((Yref + f4) /
    f4)``; ``rkdepth = f5 * (1 - Exp(-deltaZ1 / f6))``; ``E[Ztor]`` reverse ``max(2.704 - 1.226 (M - 5.849), 0)^2``,
    otherwise ``max(2.673 - 1.136 (M - 4.97), 0)^2`` (report eqs. 2.4 and 2.5).
    Sigma (VBA ``CY14_stdev``; report eq. 3.13): ``NL0 = b yref / (yref + f4)`` with ``b = f2 {exp(f3 (min(Vs30,
    1130) - 360)) - exp(f3 (1130 - 360))}``; ``m = min(max(M, 5), 6.5)``; ``tau = (t1 + (t2 - t1) / 1.5 (m - 5)) (1
    + NL0)``; ``phi = (s1 + (s2 - s1) / 1.5 (m - 5)) sqrt(0.7 F_measured + s3 F_inferred + (1 + NL0)^2)``;
    ``sigma = sqrt(tau^2 + phi^2)``. Every number above is quoted for the reader; the code reads them only through
    ``load_constants`` and ``load_table`` (symbol names in ``CONSTANTS`` and ``COLUMNS``).
Design accuracy
    Round-off only: ``ln y`` is a sum of 12 terms of a few operations each (contract 5.1 sizing: ``n_ops = 16
    n_terms`` on ``sum |terms|``); the log-period mix adds the S5 weight.
AD modes and non-smooth points
    ``jvp`` and ``vjp`` with respect to magnitude, ``rrup_path`` and Vs30 (period not differentiable). Non-smooth
    points are listed in ``metadata.non_smooth`` and located by ``CY14.kinks``.
Invariants
    ``sigma_positive``; ``sigma_decomposition`` (sigma formed once by ``base.total_sigma``); ``mean_ln - ln g shift
    == sum_terms`` bitwise.
Provenance behaviour
    No Motion is produced or consumed.
Validity range
    ``cy14.validity`` (workbook ``Model Applicability``): M, Rrup, Vs30 and T; mechanism-dependent magnitude limits
    (strike-slip 8.5, reverse 8.0, normal 8.0) are in that leaf's notes. Not stored: Ztor, dip, width, Z1.0.
Known limitations
    Out of scope: aftershock terms, directivity beyond the neutral value ``dir_ddpp_neutral`` (the term is
    evaluated and is zero), the workbook PGA floor for short periods via the global ``YPGA`` and the workbook rule
    that forces dZ1.0 to 0 when Z1.0 equals the default (both are workbook-only, logged in the constants notes).
    PGV is refused: the table row is in cm/s and ``base.assemble_prediction`` shifts from g (cross-file need,
    reported to the conductor). ``tau`` is the signed ``tau (1 + NL0)`` of the VBA (only its square enters sigma).
    Z1.0 unit trap: ``SiteContext.z1p0`` is in km, the equations use metres (``convert_length``).

References: Chiou and Youngs, Earthquake Spectra 30(3), 2014; PEER Report 2013/07 (errata 2013-07-10).
"""

from typing import Any, ClassVar, Literal

import equinox as eqx
import jax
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
from eqhazard.gmm import base

__all__ = ["COLUMNS", "CONSTANTS", "CY14", "ENTRIES", "REFERENCE_KEYS", "VALIDITY_NAMES", "VALIDITY_UNITS"]

COLUMNS: tuple[str, ...] = (
    "T_s",
    "c2",
    "c4",
    "c4a",
    "cRB",
    "c8",
    "c8a",
    "c1",
    "c1a",
    "c1b",
    "c1c",
    "c1d",
    "cn",
    "cM",
    "c3",
    "c5",
    "cHM",
    "c6",
    "c7",
    "c7b",
    "c8b",
    "c9",
    "c9a",
    "c9b",
    "c11",
    "c11b",
    "cg1",
    "cg2",
    "cg3",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "t1",
    "t2",
    "s1",
    "s2",
    "s3",
    "s2JP",
    "gJp-It",
    "gWn",
    "f1Jp",
    "f5JP",
    "f6JP",
)
CONSTANTS: tuple[str, ...] = (
    "cosh_factor",
    "cosh_hinge",
    "centre_mag",
    "dir_rrup_hinge",
    "dir_rrup_width",
    "dir_m_hinge",
    "dir_m_width",
    "dir_ddpp_neutral",
    "hw_dist_offset",
    "site_vref_1",
    "site_vref_2",
    "site_vref_3",
    "site_hinge",
    "ztor_rv_1",
    "ztor_rv_2",
    "ztor_rv_3",
    "ztor_ssnm_1",
    "ztor_ssnm_2",
    "ztor_ssnm_3",
    "ztor_power",
    "z1_ca_exp_num",
    "z1_ca_power",
    "z1_ca_vcorner",
    "z1_ca_anchor",
    "z1_jp_exp_num",
    "z1_jp_power",
    "z1_jp_vcorner",
    "z1_jp_anchor",
    "z1_ca_vcorner_est",
    "z1_jp_vcorner_est",
    "z1_m_per_km",
    "rake_rv_min",
    "rake_rv_max",
    "rake_nm_min",
    "rake_nm_max",
    "sig_m_hinge_lo",
    "sig_m_hinge_hi",
    "sig_divisor",
    "sig_meas_weight",
    "gamma_jpit_m_lo",
    "gamma_jpit_m_hi",
    "damping_pct",
)
VALIDITY_NAMES: tuple[str, ...] = ("M", "Rrup", "Rjb", "Vs30", "T")
VALIDITY_UNITS: tuple[str, ...] = ("", "km", "km", "m/s", "s")
REFERENCE_KEYS: tuple[str, ...] = ("cy14.coeffs", "cy14.constants", "cy14.validity")

Region = Literal["global", "japan", "italy", "china"]
_REGIONS = ("global", "japan", "italy", "china")


def _cosh(x: Array) -> Array:
    return jnp.cosh(x)


class CY14(AbstractGroundMotionModel):
    """Final. Chiou and Youngs (2014) median and aleatory variability for RotD50 PGA and SA (S0 to S7).

    Parameters
    ----------
    table : CoefficientTable
        ``cy14.coeffs`` (26 rows x 46 columns; PGA code 0, PGV code -1).
    constants : dict of str to float
        ``cy14.constants`` by name (static).
    region : ``"global"``, ``"japan"``, ``"italy"`` or ``"china"``
        Regional coefficient set (VBA ``Region`` 0, 1, 4, 3); ``global`` is California and the other global data.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="gmm.ngaw2.cy14",
        name="Chiou and Youngs 2014 NGA-West2",
        references=("Chiou and Youngs, Earthquake Spectra 30(3), 2014", "PEER Report 2013/07"),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(
            "M = cosh_hinge: max(M - cosh_hinge, 0) in the four cosh(...) magnitude factors",
            "M = cHM and M = cg3 (table columns): max(M - cHM, 0) and max(M - cg3, 0)",
            "M = ztor_rv_3 and M = ztor_ssnm_3: E[Ztor] hinge, and where its bracket reaches zero",
            "M = dir_m_hinge and dir_m_hinge + dir_m_width, Rrup = dir_rrup_hinge and dir_rrup_hinge + "
            "dir_rrup_width: directivity tapers (term zero at the neutral DPP)",
            "Vs30 = site_vref_1 and site_vref_2: min(ln(Vs30 / Vref), 0) and min(Vs30, Vref)",
            "M = sig_m_hinge_lo and sig_m_hinge_hi: sigma magnitude clamps",
            "Rx = 0: the F_HW step (a discontinuity)",
            "Rjb = 0 and Ztor = 0: sqrt(Rjb^2 + Ztor^2) in the hanging-wall taper",
            "rake at the F_RV and F_NM window edges (discontinuities; rake is not differentiated)",
            "M = gamma_jpit_m_lo and gamma_jpit_m_hi for japan and italy (discontinuities)",
            "every tabulated period (log-period weight kink; the period is not differentiated)",
            "every validity bound of cy14.validity",
        ),
        invariants=frozenset({"sigma_positive", "sigma_decomposition"}),
        validity=base.validity_from_registry("cy14.validity", VALIDITY_NAMES, VALIDITY_UNITS),
        gpl_oracles=("OpenQuake hazardlib (Docker)",),
        oracles=("pygmm 0.9.1",),
        family="gmm",
        reference_keys=REFERENCE_KEYS,
    )
    TERM_ORDER: ClassVar[tuple[str, ...]] = (
        "c1",
        "f_mag",
        "f_dis",
        "f_atn",
        "f_flt",
        "f_tor",
        "f_hw",
        "f_dip",
        "f_dir",
        "f_lin",
        "f_nl",
        "f_z1",
    )
    REQUIRED_INPUTS: ClassVar[tuple[str, ...]] = ("vs30_measured",)

    table: base.CoefficientTable
    constants: dict[str, float] = eqx.field(static=True)
    region: Region = eqx.field(static=True, default="global")

    @classmethod
    def from_registry(cls, region: Region = "global") -> "CY14":
        """Build the model from the VERIFIED registry leaves ``cy14.coeffs`` and ``cy14.constants`` (R1).

        Raises
        ------
        ValueError
            For an unknown ``region``.
        eqhazard.testing.provenance.UnverifiedReference
            If a leaf is not VERIFIED.
        """
        if region not in _REGIONS:
            raise ValueError(f"cy14: region must be one of {_REGIONS}, got {region!r}")
        table = base.load_table("cy14.coeffs", COLUMNS, period_column="T_s")
        return cls(table=table, constants=base.load_constants("cy14.constants", CONSTANTS), region=region)

    # ------------------------------------------------------------------ Z1.0 relations (metres inside)
    def _z1_ln_ratio(self, vs30: Array, *, estimation: bool) -> Array:
        """Return the exponent factor times ln of the Vs30 ratio of eq. (2.1) or (2.2) for the model's region."""
        k = self.constants
        tag = "jp" if self.region == "japan" else "ca"
        corner = k[f"z1_{tag}_vcorner_est"] if estimation else k[f"z1_{tag}_vcorner"]
        power = k[f"z1_{tag}_power"]
        anchor = k[f"z1_{tag}_anchor"]
        ratio = (jnp.power(vs30, power) + corner**power) / (anchor**power + corner**power)
        return k[f"z1_{tag}_exp_num"] / power * jnp.log(ratio)

    def default_z1p0(self, vs30: Float[Array, " scenario"]) -> Float[Array, " scenario"]:
        """Return the paper's own Z1.0 estimate from Vs30 [km] (report eqs. 2.1 and 2.2, D8).

        The relation is evaluated in metres and converted with ``convert_length``.
        """
        z1_m = jnp.exp(self._z1_ln_ratio(vs30, estimation=True))
        return units.convert_length(z1_m, "m", "km")

    # ------------------------------------------------------------------ evaluation of one set of rows
    def _flags(self, rupture: RuptureContext) -> tuple[Array, Array]:
        k = self.constants
        rake = rupture.rake
        one, zero = jnp.ones_like(rake), jnp.zeros_like(rake)
        f_rv = jnp.where((rake >= k["rake_rv_min"]) & (rake <= k["rake_rv_max"]), one, zero)
        f_nm = jnp.where((rake >= k["rake_nm_min"]) & (rake <= k["rake_nm_max"]), one, zero)
        return f_rv, f_nm

    def _ztor_expected(self, magnitude: Array, f_rv: Array) -> Array:
        """Return E[Ztor] (report eqs. 2.4 and 2.5): reverse and reverse-oblique use (2.4), all others (2.5)."""
        k = self.constants
        zero = jnp.zeros_like(magnitude)

        def branch(a: float, b: float, c: float) -> Array:
            e = magnitude - c
            e = jnp.where(e > 0, e, zero)
            lin = a + b * e
            return jnp.power(jnp.where(lin > 0, lin, zero), k["ztor_power"])

        rv = branch(k["ztor_rv_1"], k["ztor_rv_2"], k["ztor_rv_3"])
        other = branch(k["ztor_ssnm_1"], k["ztor_ssnm_2"], k["ztor_ssnm_3"])
        return jnp.where(f_rv > 0, rv, other)

    def _evaluate(
        self, coef: Float[Array, "period col"], rupture: RuptureContext, site: SiteContext, im: IMSpec
    ) -> base.Evaluation:
        """Evaluate the model for whole coefficient rows ``coef`` (one row per requested period)."""
        k, col = self.constants, self.table.col
        shape = (rupture.magnitude.shape[0], coef.shape[0])

        def c(name: str) -> Array:
            return coef[:, col(name)][None, :]

        def s(x: Array) -> Array:  # (scenario,) -> (scenario, 1)
            return x[:, None]

        jp = self.region == "japan"
        m, rrup, rjb, rx = s(rupture.magnitude), s(rupture.rrup), s(rupture.rjb), s(rupture.rx)
        ztor, vs30 = s(rupture.ztor), s(site.vs30)
        zero = jnp.zeros_like(m)
        f_rv_v, f_nm_v = self._flags(rupture)
        f_rv, f_nm = s(f_rv_v), s(f_nm_v)
        cos_dip = jnp.cos(jnp.deg2rad(s(rupture.dip)))

        # basin depth: Z1.0 [km] given, or the paper's own relation (recorded)
        estimated: tuple[str, ...] = ()
        if site.z1p0 is None:
            z1_km = self.default_z1p0(site.vs30)
            tag = "eq 2.2" if jp else "eq 2.1"
            estimated = (f"z1p0=cy14.constants:z1_{'jp' if jp else 'ca'}_vcorner_est (report 2013/07 {tag})",)
        else:
            z1_km = site.z1p0
        z1_m = units.convert_length(s(z1_km), "km", "m")
        dz1 = z1_m - jnp.exp(self._z1_ln_ratio(vs30, estimation=False))

        # magnitude factors
        e45 = m - k["cosh_hinge"]
        e45 = jnp.where(e45 > 0, e45, zero)
        cosh_z = _cosh(k["cosh_factor"] * e45)
        e_hm = m - c("cHM")
        e_hm = jnp.where(e_hm > 0, e_hm, zero)
        e_g3 = m - c("cg3")
        e_g3 = jnp.where(e_g3 > 0, e_g3, zero)

        c1 = c("c1") + zero
        f_mag = c("c2") * (m - k["centre_mag"]) + (c("c2") - c("c3")) / c("cn") * jax.nn.softplus(
            c("cn") * (c("cM") - m)
        )
        f_dis = c("c4") * jnp.log(rrup + c("c5") * _cosh(c("c6") * e_hm)) + (c("c4a") - c("c4")) * jnp.log(
            jnp.sqrt(rrup * rrup + c("cRB") * c("cRB"))
        )
        if self.region in ("japan", "italy"):
            gamma = jnp.where((m > k["gamma_jpit_m_lo"]) & (m < k["gamma_jpit_m_hi"]), c("gJp-It"), jnp.ones_like(m))
        elif self.region == "china":
            gamma = c("gWn")
        else:
            gamma = jnp.ones_like(m)
        f_atn = gamma * (c("cg1") + c("cg2") / _cosh(e_g3)) * rrup
        f_flt = f_rv * (c("c1a") + c("c1c") / cosh_z) + f_nm * (c("c1b") + c("c1d") / cosh_z)
        dz_tor = ztor - s(self._ztor_expected(rupture.magnitude, f_rv_v))
        f_tor = (c("c7") + c("c7b") / cosh_z) * dz_tor
        hw = rx >= 0
        sq_arg = rjb * rjb + ztor * ztor
        sq = base.safe_sqrt(sq_arg, where=sq_arg > 0)
        f_hw_live = (
            c("c9")
            * cos_dip
            * (c("c9a") + (1 - c("c9a")) * jnp.tanh(rx / c("c9b")))
            * (1 - sq / (rrup + k["hw_dist_offset"]))
        )
        f_hw = jnp.where(hw, f_hw_live, zero)
        f_dip = cos_dip * cos_dip * (c("c11") + c("c11b") / cosh_z)
        r_ex = rrup - k["dir_rrup_hinge"]
        r_ex = jnp.where(r_ex > 0, r_ex, zero)
        taper_r = 1 - r_ex / k["dir_rrup_width"]
        taper_r = jnp.where(taper_r > 0, taper_r, zero)
        m_ex = m - k["dir_m_hinge"]
        m_ex = jnp.where(m_ex > 0, m_ex, zero) / k["dir_m_width"]
        taper_m = jnp.where(m_ex < 1, m_ex, jnp.ones_like(m_ex))
        f_dir = c("c8") * taper_r * taper_m * jnp.exp(-c("c8a") * (m - c("c8b")) ** 2) * k["dir_ddpp_neutral"]

        ref_terms = (c1, f_mag, f_dis, f_atn, f_flt, f_tor, f_hw, f_dip, f_dir)
        ln_yref = ref_terms[0]
        for t in ref_terms[1:]:
            ln_yref = ln_yref + t
        yref = jnp.exp(ln_yref)  # g, reference rock (Vs30 = 1130 m/s)

        # site response (eq. 3.12) with the regional phi1, phi5, phi6
        phi1 = c("f1Jp") if jp else c("f1")
        phi5 = c("f5JP") if jp else c("f5")
        phi6 = c("f6JP") if jp else c("f6")
        ln_v = jnp.log(vs30 / k["site_vref_1"])
        f_lin = phi1 * jnp.where(ln_v < 0, ln_v, zero)
        v_min = jnp.where(vs30 < k["site_vref_2"], vs30, zero + k["site_vref_2"])
        b = c("f2") * (
            jnp.exp(c("f3") * (v_min - k["site_hinge"])) - jnp.exp(c("f3") * (k["site_vref_3"] - k["site_hinge"]))
        )
        f_nl = b * jnp.log((yref + c("f4")) / c("f4"))
        f_z1 = phi5 * (1 - jnp.exp(-dz1 / phi6))

        # aleatory variability (VBA CY14_stdev; WB hinge and divisor, D7)
        mt = jnp.where(m >= k["sig_m_hinge_lo"], m, zero + k["sig_m_hinge_lo"])
        mint = jnp.where(mt < k["sig_m_hinge_hi"], mt, zero + k["sig_m_hinge_hi"])
        step = (mint - k["sig_m_hinge_lo"]) / k["sig_divisor"]
        nl0 = b * (yref / (yref + c("f4")))
        measured = jnp.where(s(jnp.asarray(site.vs30_measured)), jnp.ones_like(m), zero)
        s2 = c("s2JP") if jp else c("s2")
        sig_base = c("s1") + (s2 - c("s1")) * step
        tau_base = c("t1") + (c("t2") - c("t1")) * step
        phi = sig_base * jnp.sqrt(k["sig_meas_weight"] * measured + (1 - measured) * c("s3") + (1 + nl0) ** 2)
        tau = tau_base * (1 + nl0)

        terms = {
            "c1": c1,
            "f_mag": f_mag,
            "f_dis": f_dis,
            "f_atn": f_atn,
            "f_flt": f_flt,
            "f_tor": f_tor,
            "f_hw": f_hw,
            "f_dip": f_dip,
            "f_dir": f_dir,
            "f_lin": f_lin,
            "f_nl": f_nl,
            "f_z1": f_z1,
        }
        full = {name: jnp.broadcast_to(v, shape) for name, v in terms.items()}
        return base.Evaluation(full, jnp.broadcast_to(tau, shape), jnp.broadcast_to(phi, shape), estimated)

    # ------------------------------------------------------------------ public API
    def _check_im(self, im: IMSpec) -> None:
        if im.kind == "PGV":
            raise ValueError("gmm.ngaw2.cy14: PGV is not offered (table row in cm/s; the base assembly shifts from g)")

    def predict(self, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> GMMPrediction:
        """Predict ln RotD50 SA or PGA [m/s^2] and tau, phi, sigma (S1 to S5).

        Parameters
        ----------
        rupture : RuptureContext
            Scenarios; ``magnitude``, ``rake``, ``dip`` [deg], ``ztor``, ``rjb``, ``rrup``, ``rx`` [km] are used.
        site : SiteContext
            ``vs30`` [m/s] and ``vs30_measured`` (required); ``z1p0`` [km] or None (own relation, recorded).
        im : IMSpec
            Periods [s] in ``[T_0, T_max]`` or 0 (PGA); component RotD50.

        Returns
        -------
        GMMPrediction
            Arrays of shape ``(scenario, period)``; ``estimated`` records the Z1.0 default when used.

        Raises
        ------
        ValueError
            For inputs outside ``cy14.validity``, a missing ``vs30_measured``, PGV, or an UNVERIFIED validity leaf.
        """
        self._check_im(im)
        return base.model_predict(self, rupture, site, im, self._evaluate)

    def terms(
        self, rupture: RuptureContext, site: SiteContext, im: IMSpec
    ) -> dict[str, Float[Array, "scenario period"]]:
        """Return the additive ``ln y`` terms in g keyed by the paper's symbols (S2).

        Their sum is ``mean_ln`` minus the ln g shift, bitwise.
        """
        self._check_im(im)
        base.check_static_inputs(self.metadata, rupture, site, im, required=self.REQUIRED_INPUTS)
        rupture, site, im = base.flag_traced_inputs(self.metadata, rupture, site, im)
        return base.interpolated_evaluation(self.table, rupture, site, im, self._evaluate).terms

    def kinks(
        self, rupture: RuptureContext, site: SiteContext, im: IMSpec
    ) -> dict[str, Float[Array, "scenario period"]]:
        """Return the signed distance of the inputs to each declared non-smooth point they locate.

        Shapes are ``(scenario, period)`` in the input's units. Keys ending ``:lo`` and ``:hi`` are the
        table-column hinges of the two bracketing rows.
        """
        k = self.constants
        coef_lo, coef_hi, _ = base.select_rows(self.table, im.periods, kind=im.kind)
        shape = (rupture.magnitude.shape[0], im.periods.shape[0])
        m = rupture.magnitude[:, None]

        def full(x: Array) -> Array:
            return jnp.broadcast_to(x, shape)

        out: dict[str, Array] = {
            "M-cosh_hinge": full(m - k["cosh_hinge"]),
            "M-ztor_rv_3": full(m - k["ztor_rv_3"]),
            "M-ztor_ssnm_3": full(m - k["ztor_ssnm_3"]),
            "M-ztor_rv_zero": full(m - (k["ztor_rv_3"] - k["ztor_rv_1"] / k["ztor_rv_2"])),
            "M-ztor_ssnm_zero": full(m - (k["ztor_ssnm_3"] - k["ztor_ssnm_1"] / k["ztor_ssnm_2"])),
            "M-dir_m_hinge": full(m - k["dir_m_hinge"]),
            "M-dir_m_upper": full(m - (k["dir_m_hinge"] + k["dir_m_width"])),
            "Rrup-dir_rrup_hinge": full(rupture.rrup[:, None] - k["dir_rrup_hinge"]),
            "Rrup-dir_rrup_upper": full(rupture.rrup[:, None] - (k["dir_rrup_hinge"] + k["dir_rrup_width"])),
            "Vs30-site_vref_1": full(site.vs30[:, None] - k["site_vref_1"]),
            "Vs30-site_vref_2": full(site.vs30[:, None] - k["site_vref_2"]),
            "M-sig_m_hinge_lo": full(m - k["sig_m_hinge_lo"]),
            "M-sig_m_hinge_hi": full(m - k["sig_m_hinge_hi"]),
            "Rx": full(rupture.rx[:, None]),
            "sqrt(Rjb^2+Ztor^2)": full(jnp.sqrt(rupture.rjb**2 + rupture.ztor**2)[:, None]),
        }
        if self.region in ("japan", "italy"):
            out["M-gamma_jpit_m_lo"] = full(m - k["gamma_jpit_m_lo"])
            out["M-gamma_jpit_m_hi"] = full(m - k["gamma_jpit_m_hi"])
        for tag, coef in (("lo", coef_lo), ("hi", coef_hi)):
            for name in ("cHM", "cg3"):
                out[f"M-{name}:{tag}"] = m - coef[:, self.table.col(name)][None, :]
        return out


def _smoke_case(*, given_z1: bool) -> Any:
    """Build a sigma smoke case from the validity rows, the tabulated periods and the 4.0-style geometry."""
    from eqhazard.testing.invariants import GMMCase  # lazy: testing imports the registry (lesson 4)

    model = CY14.from_registry()
    rows = {v.name: v for v in CY14.metadata.validity}
    mv, rv, vv = rows["magnitude"], rows["rrup"], rows["vs30"]
    mags = np.asarray([mv.lo, mv.hi, 0.5 * (mv.lo + mv.hi)])
    dists = np.asarray([rv.lo + (rv.hi - rv.lo) * 0.5**j for j in range(3)])
    vs = np.asarray([vv.lo, vv.hi, np.sqrt(vv.lo * vv.hi)])
    mm, dd, ss = (a.ravel() for a in np.meshgrid(mags, dists, vs, indexing="ij"))
    n = mm.shape[0]
    idx = np.arange(n)
    dip = float(units.convert_angle(jnp.asarray(np.pi / 2), "rad", "deg"))
    mech = np.asarray([0.0, dip, -dip])
    rake = mech[idx % mech.shape[0]]
    sign = np.where(idx % 2 == 0, 1.0, -1.0)
    rupture = RuptureContext(
        magnitude=jnp.asarray(mm),
        rake=jnp.asarray(rake),
        dip=jnp.full(n, dip),
        ztor=jnp.asarray((idx % mags.shape[0]).astype(float)),
        width=jnp.full(n, 2.0),
        rjb=jnp.asarray(dd),
        rrup=jnp.asarray(dd),
        rx=jnp.asarray(sign * dd),
    )
    vs30 = jnp.asarray(ss)
    site = SiteContext(
        vs30=vs30,
        z1p0=model.default_z1p0(vs30) if given_z1 else None,
        vs30_measured=jnp.asarray(idx % 2 == 0),
    )
    damping = units.convert_dimensionless(jnp.asarray(model.constants["damping_pct"]), "%", "1")
    periods = jnp.concatenate([jnp.zeros(1), model.table.periods])
    return GMMCase(rupture=rupture, site=site, im=IMSpec(periods=periods, damping=jnp.asarray(damping)))


def _smoke() -> dict[str, Any]:
    return {"sigma_positive": _smoke_case(given_z1=False), "sigma_decomposition": _smoke_case(given_z1=True)}


ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(metadata=CY14.metadata, factory=CY14.from_registry, smoke_case=_smoke),)
