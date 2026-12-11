# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Estimation of unknown rupture inputs (contract phase-03 sections 1 S15 and 2.11; DECISIONS-03 D8).

Governing equations
    Kaklamanos, Baise and Boore (2011), Earthquake Spectra 27(4), 1219-1235 (registry key ``kaklamanos2011``,
    text read from the Internet Archive snapshot of the author file; printed page numbers below). Verbatim, in
    ASCII, with ``lambda`` the rake, ``delta`` the dip, ``alpha`` the source-to-site azimuth::

        Table 2 (p. 1223): NGA style-of-faulting classifications, rake in degrees. Rows AS08, BA08, CB08, CY08,
        I08; columns Reverse, Normal, Strike-slip; open and closed ends as printed (stored in
        ``kaklamanos2011.rake_windows``). Text p. 1222: "If the style of faulting is known but the value of
        lambda is not, the user may assume generic rake angles of 90 for reverse events, -90 for normal events, 0
        for left-lateral strike-slip events, and 180 for right-lateral strike-slip events".
        Dip (p. 1223): "strike-slip faults are assumed to be vertical (delta = 90). Average values are
        recommended for normal faulting events (delta = 50) and reverse faulting events (delta = 40)".
        Eq. 2 (p. 1223): W = 10^(-0.76 + 0.27 M) strike-slip, 10^(-1.61 + 0.41 M) reverse, 10^(-1.14 + 0.35 M)
            normal (Wells and Coppersmith 1994 Table 2A).
        Eq. 3 (p. 1223): ZTOR = max[(ZHYP - 0.6 W sin delta), 0].
        Eq. 4 (p. 1224): ZHYP = 5.63 + 0.68 M strike-slip, 11.24 - 0.2 M non-strike-slip, 7.08 + 0.61 M general;
            "We assume strike-slip events to have rake angles within 30 degrees of horizontal".
        Eq. 5 (p. 1226): RX = (1/2) W cos delta (site in the middle of the surface projection, RJB = 0, RX and
            RRUP both unknown). Unknown azimuth (p. 1226): alpha = +50 for hanging-wall sites (FHW = 1) and
            -50 for footwall sites (FHW = 0).
        Table 3 (p. 1228), nonvertical faults, RX:
            (7)  0 <= alpha < 90 or 90 < alpha <= 180, RJB |tan alpha| <= W cos delta:  RX = RJB |tan alpha|
            (8)  same alpha, RJB |tan alpha| > W cos delta:
                 RX = RJB tan alpha cos[alpha - asin(W cos delta cos alpha / RJB)]
            (9)  alpha = 90, RJB > 0:  RX = RJB + W cos delta
            (10) alpha = 90, RJB = 0, RRUP < ZTOR sec delta:  RX = sqrt(RRUP^2 - ZTOR^2)
            (11) alpha = 90, RJB = 0, RRUP >= ZTOR sec delta:  RX = RRUP csc delta - ZTOR cot delta
            (12) -180 <= alpha < 0:  RX = RJB sin alpha
        Eq. 13 (p. 1228): RX = RJB sin alpha (for delta = 90).
        Eq. 14 (p. 1228): RRUP = sqrt((RRUP')^2 + RY^2), where
        Eq. 15: RRUP' = sqrt(RX^2 + ZTOR^2)                          for RX < ZTOR tan delta
        Eq. 16: RRUP' = RX sin delta + ZTOR cos delta                for ZTOR tan delta <= RX <= ZTOR tan delta
                + W sec delta
        Eq. 17: RRUP' = sqrt((RX - W cos delta)^2 + (ZTOR + W sin delta)^2)   for RX > ZTOR tan delta + W sec
                delta
        Eqs. 18 to 20 (p. 1229): RY = 0 for alpha = +-90; RY = RJB for alpha = 0 or +-180; RY = |RX cot alpha|
            otherwise.
        Eq. 21 (p. 1229): RRUP = sqrt(RJB^2 + ZTOR^2) (for delta = 90).
        Sign convention (p. 1224, ``kaklamanos2011.distance_conventions``): "RX is defined to be positive for
        sites on the hanging-wall side of the fault and negative for sites on the footwall side".

    Every numeric constant is read from ``kaklamanos2011.estimation`` (41 columns, ``CONSTANTS``) and
    ``kaklamanos2011.rake_windows`` (Table 2); none is typed here.
Design accuracy
    Eqs. 7 to 21 are exact identities for a planar rectangular rupture (checked against an independent
    point-to-rectangle geometry in ``tests/unit/gmm/test_inputs.py``); Eqs. 2 to 5 and the azimuth defaults are
    empirical or conventional (logged by the tests, not checked as identities).
AD modes and non-smooth points
    ``jvp`` and ``vjp`` (``AD_MODES``). Non-smooth (``NON_SMOOTH``): the Table 2 mechanism switch at every rake
    window end; the strike-slip window of Eq. 4 at its half-width; the ``max`` of Eq. 3 at ZTOR = 0; the azimuth
    case boundaries (alpha = 0, +-90, +-180); the Eq. 7 to Eq. 8 boundary RJB |tan alpha| = W cos delta
    (continuous); RJB = 0; delta = 90 (Eqs. 13 and 21); the Eq. 15, 16, 17 zone boundaries (continuous);
    ``sqrt`` at 0.
Invariants
    A given field is returned bitwise unchanged; only fields that are None are estimated, in the dependency
    order dip, width, zhyp, ztor, azimuth, rx, ry0, rrup; each estimate appends
    ``"<field>=kaklamanos2011.<leaf>:<locator>"`` to ``RuptureContext.estimated``.
Provenance behaviour
    No Motion is produced or consumed.
Validity range
    Rake in [-180, 180] deg (the extreme generic rakes), dip in (0, 90] deg, RJB >= 0 (concrete inputs raise
    ``ValueError``). Magnitude is not limited here (the models limit it).
Known limitations
    * Table 2 has one row per NGA model; ``EstimationRules.convention`` selects it (default ``"AS08"``, which
      CY08 shares); for I08 (no normal window) normal events are classified strike-slip.
    * Estimation uses ``RJB`` as the primary distance (the paper's framework); an unknown ``RJB`` is not
      back-solved from ``RRUP`` (out of scope), it raises.
    * RJB = 0 puts the site above the rupture: the paper tabulates it only under alpha = 90 (Table 3), where RY
      = 0 (Eq. 18); here RJB = 0 means RX from Eqs. 10 and 11 (given RRUP) or Eq. 5, and RY = 0, whatever azimuth is
      supplied (the azimuth is geometrically undefined above the rupture).
    * ``ry0`` is the paper's RY (distance off the end of the rupture, parallel to strike, Fig. 5), identified
      with the NGA-West2 ``Ry0`` by definition; the paper does not print the identification.
    * An unknown azimuth is taken as +50 or -50 degrees by the sign of a given ``rx`` (``rx >= 0`` is hanging
      wall); with neither azimuth nor ``rx`` the hanging-wall flag is unknown and estimating ``rx`` raises.
    * z1.0 and z2.5 are estimated by each GMM (R8), never here. Station elevation (Eq. 6) is not used.
"""

import dataclasses
from typing import final

import equinox as eqx
import jax.numpy as jnp
from jax.core import Tracer
from jaxtyping import Array, Bool, Float

from eqhazard.core.interfaces import RuptureContext
from eqhazard.gmm.base import load_constants, load_rows, safe_sqrt

__all__ = [
    "EstimationRules",
    "PartialRupture",
    "complete_rupture",
    "default_azimuth",
    "estimate_dip",
    "estimate_width",
    "estimate_zhyp",
    "estimate_ztor",
    "mechanism",
    "rrup_from_rjb",
    "rx_from_rjb",
    "ry0_from_rjb",
]

ESTIMATION_KEY = "kaklamanos2011.estimation"
WINDOWS_KEY = "kaklamanos2011.rake_windows"
# Copied verbatim from the ``# columns:`` header lines of the two leaves (R23); counts 41 and 20.
CONSTANTS: tuple[str, ...] = (
    "dip_strike_slip_deg",
    "dip_normal_deg",
    "dip_reverse_deg",
    "generic_rake_reverse_deg",
    "generic_rake_normal_deg",
    "generic_rake_left_lateral_deg",
    "generic_rake_right_lateral_deg",
    "eq2_base",
    "eq2_ss_const",
    "eq2_ss_mag",
    "eq2_rev_const",
    "eq2_rev_mag",
    "eq2_nor_const",
    "eq2_nor_mag",
    "eq3_hypo_frac",
    "eq3_floor",
    "eq4_ss_const",
    "eq4_ss_mag",
    "eq4_nonss_const",
    "eq4_nonss_mag",
    "eq4_gen_const",
    "eq4_gen_mag",
    "eq4_ss_rake_halfwidth_deg",
    "eq5_frac",
    "azimuth_default_hw_deg",
    "azimuth_default_fw_deg",
    "flatfile_mean_azimuth_hw_deg",
    "flatfile_mean_azimuth_fw_deg",
    "vertical_dip_deg",
    "sq_exp",
    "sqrt_exp",
    "table3_alpha_lo_deg",
    "table3_alpha_mid_deg",
    "table3_alpha_hi_deg",
    "eq19_alpha_zero_deg",
    "eq19_alpha_flat_deg",
    "eq16_wsec_coeff",
    "ssc04_rmse_km",
    "kbb11_rmse_km",
    "ssc04_rjb_limit_km",
    "rmse_n_records",
)
WINDOW_COLUMNS: tuple[str, ...] = tuple(
    f"{interval}_{end}{flag}"
    for interval in ("rev", "nor", "ss1", "ss2", "ss3")
    for end in ("lo", "hi")
    for flag in ("", "_closed")
)
# Row order of ``kaklamanos2011.rake_windows`` (its ``# notes:`` line: "Rows in printed order").
CONVENTIONS: tuple[str, ...] = ("AS08", "BA08", "CB08", "CY08", "I08")
AD_MODES = frozenset({"jvp", "vjp"})
NON_SMOOTH: tuple[str, ...] = (
    "Table 2 rake window ends (mechanism switch: dip, width, zhyp)",
    "Eq. 4 strike-slip rake half-width",
    "Eq. 3 max at ZTOR = 0",
    "azimuth case boundaries alpha = 0, +-90, +-180",
    "RJB |tan alpha| = W cos delta (Eq. 7 to Eq. 8, continuous)",
    "RJB = 0",
    "delta = 90 (Eqs. 13 and 21)",
    "Eq. 15 to 16 to 17 zone boundaries (continuous)",
    "sqrt at 0",
)

_WHERE = "kaklamanos2011.estimation"
_LOCATORS = {
    "dip": f"{_WHERE}:p. 1223 default dip, mechanism from Table 2 ({WINDOWS_KEY})",
    "width": f"{_WHERE}:Eq. 2 p. 1223",
    "zhyp": f"{_WHERE}:Eq. 4 p. 1224",
    "ztor": f"{_WHERE}:Eq. 3 p. 1223",
    "azimuth": f"{_WHERE}:p. 1226 default azimuth",
    "rx": f"{_WHERE}:Eq. 5 p. 1226, Table 3 Eqs. 7 to 13 p. 1228",
    "ry0": f"{_WHERE}:Eqs. 18 to 20 p. 1229 (RY)",
    "rrup": f"{_WHERE}:Eqs. 14 to 17 p. 1228, Eq. 21 p. 1229",
}


@final
class EstimationRules(eqx.Module):
    """The verified constants and the Table 2 row of one NGA convention, by dependency injection (R1).

    Parameters
    ----------
    windows : Array of shape ``(model, col)``
        ``kaklamanos2011.rake_windows`` in file order (``WINDOW_COLUMNS``, ``CONVENTIONS``).
    values : tuple of float
        The 41 constants of ``kaklamanos2011.estimation`` in the order of ``CONSTANTS``.
    convention : str
        Which Table 2 row classifies the mechanism.
    """

    windows: Float[Array, "model col"]
    values: tuple[float, ...] = eqx.field(static=True)
    convention: str = eqx.field(static=True, default="AS08")

    @classmethod
    def from_registry(cls, convention: str = "AS08") -> "EstimationRules":
        """Load both VERIFIED leaves; raises ``UnverifiedReference`` while either is unverified."""
        if convention not in CONVENTIONS:
            raise ValueError(f"unknown Table 2 convention {convention!r}; expected one of {CONVENTIONS}")
        constants = load_constants(ESTIMATION_KEY, CONSTANTS)
        return cls(
            windows=load_rows(WINDOWS_KEY, WINDOW_COLUMNS),
            values=tuple(constants[name] for name in CONSTANTS),
            convention=convention,
        )

    def c(self, name: str) -> float:
        """Return the constant ``name`` (a column of ``kaklamanos2011.estimation``)."""
        return self.values[CONSTANTS.index(name)]

    def window(self, name: str) -> Float[Array, ""]:
        """Return the Table 2 cell ``name`` (a ``WINDOW_COLUMNS`` entry) of the selected convention."""
        return self.windows[CONVENTIONS.index(self.convention), WINDOW_COLUMNS.index(name)]


@final
class PartialRupture(eqx.Module):
    """Rupture inputs with unknowns as None (units: deg, km). Magnitude and rake are required.

    ``azimuth`` is the source-to-site azimuth alpha (clockwise from the strike direction, hanging wall positive).
    """

    magnitude: Float[Array, " scenario"]
    rake: Float[Array, " scenario"]
    dip: Float[Array, " scenario"] | None = None
    ztor: Float[Array, " scenario"] | None = None
    width: Float[Array, " scenario"] | None = None
    zhyp: Float[Array, " scenario"] | None = None
    rjb: Float[Array, " scenario"] | None = None
    rrup: Float[Array, " scenario"] | None = None
    rx: Float[Array, " scenario"] | None = None
    ry0: Float[Array, " scenario"] | None = None
    azimuth: Float[Array, " scenario"] | None = None


def _interval(x: Float[Array, " scenario"], rules: EstimationRules, name: str) -> Bool[Array, " scenario"]:
    """Membership of ``x`` in the Table 2 interval ``name`` with its printed open or closed ends (NaN: empty)."""
    lo, lo_closed = rules.window(f"{name}_lo"), rules.window(f"{name}_lo_closed")
    hi, hi_closed = rules.window(f"{name}_hi"), rules.window(f"{name}_hi_closed")
    above = jnp.where(lo_closed > 0.5, x >= lo, x > lo)
    below = jnp.where(hi_closed > 0.5, x <= hi, x < hi)
    return above & below


def mechanism(
    rake: Float[Array, " scenario"], rules: EstimationRules
) -> tuple[Bool[Array, " scenario"], Bool[Array, " scenario"]]:
    """Classify rake by Table 2: returns ``(is_reverse, is_normal)``; everything else is strike-slip (S15)."""
    return _interval(rake, rules, "rev"), _interval(rake, rules, "nor")


def estimate_dip(rake: Float[Array, " scenario"], rules: EstimationRules) -> Float[Array, " scenario"]:
    """Default dip [deg] from the Table 2 mechanism: strike-slip vertical, normal and reverse averages (p. 1223)."""
    reverse, normal = mechanism(rake, rules)
    return jnp.where(
        reverse,
        rules.c("dip_reverse_deg"),
        jnp.where(normal, rules.c("dip_normal_deg"), rules.c("dip_strike_slip_deg")),
    ).astype(rake.dtype)


def estimate_width(
    magnitude: Float[Array, " scenario"], rake: Float[Array, " scenario"], rules: EstimationRules
) -> Float[Array, " scenario"]:
    """Down-dip width [km] from Eq. 2: ``W = base^(const + slope M)`` by Table 2 mechanism."""
    reverse, normal = mechanism(rake, rules)
    exponent = jnp.where(
        reverse,
        rules.c("eq2_rev_const") + rules.c("eq2_rev_mag") * magnitude,
        jnp.where(
            normal,
            rules.c("eq2_nor_const") + rules.c("eq2_nor_mag") * magnitude,
            rules.c("eq2_ss_const") + rules.c("eq2_ss_mag") * magnitude,
        ),
    )
    return rules.c("eq2_base") ** exponent


def estimate_zhyp(
    magnitude: Float[Array, " scenario"], rake: Float[Array, " scenario"], rules: EstimationRules
) -> Float[Array, " scenario"]:
    """Hypocentral depth [km] from Eq. 4; strike-slip when the rake is within the half-width of horizontal.

    The distance of the rake from horizontal (0 or +-180) is ``min(|rake|, 180 - |rake|)``; a borderline value
    (equal to the half-width) is strike-slip.
    """
    flat = rules.c("generic_rake_right_lateral_deg")
    off_horizontal = jnp.minimum(jnp.abs(rake), flat - jnp.abs(rake))
    strike_slip = off_horizontal <= rules.c("eq4_ss_rake_halfwidth_deg")
    return jnp.where(
        strike_slip,
        rules.c("eq4_ss_const") + rules.c("eq4_ss_mag") * magnitude,
        rules.c("eq4_nonss_const") + rules.c("eq4_nonss_mag") * magnitude,
    )


def estimate_ztor(
    zhyp: Float[Array, " scenario"],
    width: Float[Array, " scenario"],
    dip: Float[Array, " scenario"],
    rules: EstimationRules,
) -> Float[Array, " scenario"]:
    """Depth to the top of rupture [km] from Eq. 3: ``max(zhyp - frac W sin(dip), floor)``."""
    top = zhyp - rules.c("eq3_hypo_frac") * width * jnp.sin(jnp.deg2rad(dip))
    floor = rules.c("eq3_floor")
    return jnp.where(top > floor, top, floor)


def default_azimuth(hanging_wall: Bool[Array, " scenario"], rules: EstimationRules) -> Float[Array, " scenario"]:
    """Azimuth [deg] recommended when unknown (p. 1226): the hanging-wall value if True, else the footwall one."""
    return jnp.where(hanging_wall, rules.c("azimuth_default_hw_deg"), rules.c("azimuth_default_fw_deg"))


def _dip_trig(
    dip: Float[Array, " scenario"], rules: EstimationRules
) -> tuple[Bool[Array, " scenario"], Float[Array, " scenario"], Float[Array, " scenario"]]:
    """Return ``(vertical, sin, cos)`` of the dip with both set to 1 where the fault is vertical (Eqs. 13, 21)."""
    vertical = dip == rules.c("vertical_dip_deg")
    d = jnp.deg2rad(dip)
    return vertical, jnp.where(vertical, 1.0, jnp.sin(d)), jnp.where(vertical, 1.0, jnp.cos(d))


def rx_from_rjb(
    rjb: Float[Array, " scenario"],
    azimuth: Float[Array, " scenario"],
    dip: Float[Array, " scenario"],
    width: Float[Array, " scenario"],
    ztor: Float[Array, " scenario"],
    rules: EstimationRules,
    *,
    rrup: Float[Array, " scenario"] | None = None,
) -> Float[Array, " scenario"]:
    """Site coordinate RX [km] from Table 3 Eqs. 7 to 12 (nonvertical) or Eq. 13 (vertical); Eq. 5 above the fault.

    For RJB = 0 (site above the rupture) RX is Eq. 10 or 11 when ``rrup`` is given, else Eq. 5.
    """
    vertical, sin_d, cos_d = _dip_trig(dip, rules)
    a = jnp.deg2rad(azimuth)
    perpendicular = azimuth == rules.c("table3_alpha_mid_deg")
    positive = rjb > 0
    rjb_safe = jnp.where(positive, rjb, 1.0)
    w_cos = width * cos_d
    tan_a = jnp.tan(jnp.where(perpendicular, 0.0, a))
    reach = rjb * jnp.abs(tan_a)  # RJB |tan alpha|
    live8 = positive & ~perpendicular & (reach > w_cos)
    arg = jnp.where(live8, w_cos * jnp.cos(a) / rjb_safe, 0.0)
    eq8 = rjb * tan_a * jnp.cos(a - jnp.arcsin(arg))
    eq9 = rjb + w_cos
    eq12 = rjb * jnp.sin(a)  # also Eq. 13
    if rrup is None:
        above = rules.c("eq5_frac") * width * cos_d
    else:
        zone_a = rrup < ztor / cos_d
        eq10 = safe_sqrt(rrup**2 - ztor**2, where=zone_a & (rrup**2 > ztor**2))
        eq11 = rrup / sin_d - ztor * cos_d / sin_d
        above = jnp.where(zone_a, eq10, eq11)
    nonvertical = jnp.where(azimuth < 0.0, eq12, jnp.where(perpendicular, eq9, jnp.where(reach <= w_cos, reach, eq8)))
    return jnp.where(vertical, eq12, jnp.where(positive, nonvertical, above))


def ry0_from_rjb(
    rjb: Float[Array, " scenario"],
    rx: Float[Array, " scenario"],
    azimuth: Float[Array, " scenario"],
    rules: EstimationRules,
) -> Float[Array, " scenario"]:
    """Distance off the end of the rupture RY [km] from Eqs. 18 to 20; 0 where RJB = 0 (site above the rupture)."""
    flat = jnp.abs(azimuth) == rules.c("eq19_alpha_flat_deg")
    along = (azimuth == rules.c("eq19_alpha_zero_deg")) | flat
    perpendicular = jnp.abs(azimuth) == rules.c("table3_alpha_mid_deg")
    tan_a = jnp.tan(jnp.where(along | perpendicular, jnp.ones_like(azimuth), jnp.deg2rad(azimuth)))
    other = jnp.abs(rx / tan_a)
    ry = jnp.where(perpendicular, 0.0, jnp.where(along, rjb, other))
    return jnp.where(rjb > 0, ry, 0.0)


def rrup_from_rjb(
    rjb: Float[Array, " scenario"],
    rx: Float[Array, " scenario"],
    dip: Float[Array, " scenario"],
    width: Float[Array, " scenario"],
    ztor: Float[Array, " scenario"],
    rules: EstimationRules,
    *,
    azimuth: Float[Array, " scenario"] | None = None,
    ry0: Float[Array, " scenario"] | None = None,
) -> Float[Array, " scenario"]:
    """Rupture distance RRUP [km] from Eqs. 14 to 17 (nonvertical) or Eq. 21 (vertical).

    RY is ``ry0`` when given, else Eqs. 18 to 20 from ``azimuth`` (one of the two is required).
    """
    if ry0 is None:
        if azimuth is None:
            raise ValueError("rrup cannot be estimated: neither 'ry0' nor 'azimuth' is given (RY is unknown)")
        ry0 = ry0_from_rjb(rjb, rx, azimuth, rules)
    vertical, sin_d, cos_d = _dip_trig(dip, rules)
    tan_d = sin_d / cos_d
    in_plane_a = rx < ztor * tan_d
    in_plane_c = rx > ztor * tan_d + rules.c("eq16_wsec_coeff") * width / cos_d
    eq15 = safe_sqrt(rx**2 + ztor**2, where=rx**2 + ztor**2 > 0)
    eq16 = rx * sin_d + ztor * cos_d
    sq17 = (rx - width * cos_d) ** 2 + (ztor + width * sin_d) ** 2
    eq17 = safe_sqrt(sq17, where=sq17 > 0)
    in_plane = jnp.where(in_plane_a, eq15, jnp.where(in_plane_c, eq17, eq16))
    sq14 = in_plane**2 + ry0**2
    eq14 = safe_sqrt(sq14, where=sq14 > 0)
    sq21 = rjb**2 + ztor**2
    eq21 = safe_sqrt(sq21, where=sq21 > 0)
    return jnp.where(vertical, eq21, eq14)


def _check_static(p: PartialRupture, rules: EstimationRules) -> None:
    """Raise ValueError for concrete inputs outside the validity range or of unequal shape (never traced)."""
    fields = {f.name: getattr(p, f.name) for f in dataclasses.fields(p) if getattr(p, f.name) is not None}
    shapes = {k: v.shape for k, v in fields.items()}
    if len(set(shapes.values())) > 1:
        raise ValueError(f"PartialRupture fields have different shapes: {shapes}")
    if any(isinstance(v, Tracer) for v in fields.values()):
        return
    half = rules.c("generic_rake_right_lateral_deg")
    if bool(jnp.any(jnp.abs(p.rake) > half)):
        raise ValueError(f"rake must lie in [-{half}, {half}] deg")
    if p.dip is not None and bool(jnp.any((p.dip <= 0) | (p.dip > rules.c("vertical_dip_deg")))):
        raise ValueError(f"dip must lie in (0, {rules.c('vertical_dip_deg')}] deg")
    if p.rjb is not None and bool(jnp.any(p.rjb < 0)):
        raise ValueError("rjb must be >= 0 km")


def _need(estimated: str, **needed: object) -> None:
    """Raise ValueError naming ``estimated`` and the first dependency in ``needed`` that is None."""
    for name, value in needed.items():
        if value is None:
            raise ValueError(f"cannot estimate {estimated!r}: {name!r} is missing")


def complete_rupture(p: PartialRupture, rules: EstimationRules | None = None) -> RuptureContext:
    """Fill the unknown fields of ``p`` (S15) and return a ``RuptureContext`` whose ``estimated`` lists them.

    Parameters
    ----------
    p : PartialRupture
        Inputs with unknowns as None. ``rjb`` is required (the primary distance).
    rules : EstimationRules, optional
        The verified constants; loaded from the registry (convention AS08) when None.

    Returns
    -------
    RuptureContext
        Given fields bitwise unchanged; estimated fields in the order dip, width, zhyp, ztor, rx, ry0, rrup,
        each recorded as ``"<field>=kaklamanos2011.<leaf>:<locator>"``. A default azimuth is recorded as
        ``azimuth=...`` although the context carries no azimuth.

    Raises
    ------
    ValueError
        For concrete inputs outside the validity range, and for a field that cannot be estimated because
        a dependency is missing (the message names both).
    """
    rules = EstimationRules.from_registry() if rules is None else rules
    _check_static(p, rules)
    done: list[str] = []

    def fill(name: str) -> None:
        done.append(f"{name}={_LOCATORS[name]}")

    dip = p.dip
    if dip is None:
        dip = estimate_dip(p.rake, rules)
        fill("dip")
    width = p.width
    if width is None:
        width = estimate_width(p.magnitude, p.rake, rules)
        fill("width")
    zhyp = p.zhyp
    if zhyp is None:
        zhyp = estimate_zhyp(p.magnitude, p.rake, rules)
        fill("zhyp")
    ztor = p.ztor
    if ztor is None:
        ztor = estimate_ztor(zhyp, width, dip, rules)
        fill("ztor")
    rjb, rx, ry0, rrup, azimuth = p.rjb, p.rx, p.ry0, p.rrup, p.azimuth
    if rjb is None:
        first = next((n for n, v in (("rx", rx), ("ry0", ry0), ("rrup", rrup)) if v is None), None)
        if first is None:
            raise ValueError("'rjb' is required (the primary distance); it is not back-solved from the others")
        raise ValueError(f"cannot estimate {first!r}: 'rjb' is missing")
    if azimuth is None and (rx is None or ry0 is None):
        if rx is None:
            raise ValueError(
                "cannot estimate 'rx': 'azimuth' is missing and no 'rx' is given to fix the hanging-wall flag"
            )
        azimuth = default_azimuth(rx >= 0, rules)
        fill("azimuth")
    if rx is None:
        assert azimuth is not None
        rx = rx_from_rjb(rjb, azimuth, dip, width, ztor, rules, rrup=rrup)
        fill("rx")
    if ry0 is None:
        assert azimuth is not None
        ry0 = ry0_from_rjb(rjb, rx, azimuth, rules)
        fill("ry0")
    if rrup is None:
        rrup = rrup_from_rjb(rjb, rx, dip, width, ztor, rules, ry0=ry0)
        fill("rrup")
    return RuptureContext(
        magnitude=p.magnitude,
        rake=p.rake,
        dip=dip,
        ztor=ztor,
        width=width,
        rjb=rjb,
        rrup=rrup,
        rx=rx,
        ry0=ry0,
        zhyp=zhyp,
        estimated=tuple(done),
    )
