# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Magnitude scaling: Wells and Coppersmith (1994), Leonard (2010) and a user-supplied log-linear law.

Governing equations (contract phase-04 E10, CSV schema S1)
    A table row has the columns ``relation, mech, form, a, sa, b, sb, s, x_lo, x_hi, n, r``. Form 0 is
    ``log10 X = a + b M`` (X given M); form 1 is ``M = a + b log10 X`` used through its exact inverse
    ``log10 X = (M - a) / b``. ``sigma_ln = ln(10) s`` for form 0. For form 1 the published ``s`` is the scatter of
    M, which does not transform into a scatter of X, so ``sigma_ln = NaN`` (R7). Form 2 (``log10 Y = a + b log10 X``
    with X a length or an area, not M) is a width-from-length power law handled by ``power_law_segments``.
    A row is selected by ``(relation, mech)`` with form 0 preferred over form 1; a missing combination raises
    ``ValueError`` for concrete inputs. ``classify_rake`` maps rake [deg] to a mechanism code.

First-step source reading (lesson 6; page images read, not the OCR text layer). Both PDFs were re-downloaded and their
sha256 equal the registry values (Wells and Coppersmith 37e8030d..., Leonard 82073334...).
    Wells and Coppersmith (1994), BSSA 84(4):974-1002, pdf page 17 = printed p. 990, "Table 2A: Regressions of
    Rupture Length, Rupture Width, Rupture Area, and Moment Magnitude (M)". Column headers as printed: "Equation*",
    "Slip Type" (SS, R, N, All), "Number of Events", "Coefficients and Standard Errors a(sa) b(sb)", "Standard
    Deviation s", "Correlation Coefficient r", "Magnitude Range", "Length/Width Range (km)". Equation labels as
    printed: ``M = a + b * log (SRL)``, ``log (SRL) = a + b * M``, and likewise for RLD, RW and RA. Footnotes:
    "*SRL: surface rupture length (km); RLD: subsurface rupture length (km); RW: downdip rupture width (km); RA:
    rupture area (km^2). SS: strike slip; R: reverse; N: normal." Printed rows read here: "M = a + b * log (SRL) SS 43
    5.16(0.13) 1.12(0.08) 0.28 0.91 5.6 to 8.1 1.3 to 432" and "log (RA) = a + b * M All 148 -3.49(0.16) 0.91(0.03)
    0.24 0.95 4.8 to 7.9 2.2 to 5,184". The text (p. 990) states "log" is the common logarithm ("regression of M and
    log10 of surface rupture length ..."), distances in km, areas in km^2. Slip type is assigned from the ratio of
    horizontal to vertical slip (strike slip if the ratio exceeds 1:1, otherwise normal or reverse); the paper states
    NO rake rule, so ``rake_classes`` stays required configuration (R8). For a magnitude-given prediction the paper's
    form is ``log (X) = a + b * M`` (the second equation of each pair); the table gives its own validity in the
    "Magnitude Range" column of those rows. Tables 2B and 2C (displacement relations, p. 991 and 992) are in the data
    file but not used by this interface.
    Leonard (2010), BSSA 100(5A):1971-1988, doi 10.1785/0120090189. Table 5 (printed p. 1983) "Summary of Constants
    for the More Common Fault-Scaling Relations, in Meters and Newtons": columns "a*", "b*", "S(b)", "Range A (m^2),
    L (m)"; blocks DS, SS, SCR; rows such as "log(W) = a x log(L) + b : 0.667 1.24 1.15-1.40 > 5,500" (DS) and
    "log(M0) = a x log(L) + b : 3.0 6.09 0-3,400; 2.5 7.85 3,400-45,000; 1.5 12.50 > 45,000" (SS). Footnote "*The value
    of a and b in each row is the value applicable to the algebraic equation in the first column of that row": a is
    the SLOPE and b the INTERCEPT, the REVERSE of E10's symbols. Table 6 (p. 1984) "The Most Commonly Used Mw, A, L,
    and Dav Relations": "Mw = a log A + b (in km^2): DS 1.0 4.00; SS 1.0 3.99; SCR 1.0 4.19", "Mw = a log L + b (L in
    km): DS 1.67 4.24; SS 1.67 4.17; SCR 1.67 4.32", "Mw = a log SRL + b (L in km): DS 1.52 4.40; SS 1.52 4.33; SCR
    1.67 4.32" (SRL footnotes: derived by SRL = 1.1 log RLD - 0.275; for SCR SRL = RLD). Leonard states that for
    practical use the M0-based Table 5 relations "in meters" are preferred ("I suggest practitioners use the M0 and
    meter-based relations given in Table 5") because of unit mixing; Table 6 is "primarily given to allow ready
    comparison". "Log" is the common logarithm (the text writes ``9 (= log 1000^1.5)``). The mechanism classes DS
    (interplate dip-slip), SS (interplate strike slip) and SCR (stable continental region, a TECTONIC class) are not
    determined by rake alone and the paper states no rake rule. Standard deviations are not published (S(b) is a range
    of b). Segment boundaries (A or L) are printed as ranges, ">" strict; they are applied here as ``lo <= X < hi``.
    The text states that below the first width segment faults are circular cracks, ``L = W`` for L = 5.5 (2-15) km
    (DS), 3.4 (1.3-8.0) km (SS), 2.5 (1.1-5.0) km (SCR); these thresholds equal the first segment limits of Table 5
    and are used for ``width`` below the printed range. The Figure 2 caption adds a constant 17 km width above 45 km
    for strike slip; that is a figure value, not a table entry, and is NOT implemented: ``width`` above the printed
    range raises. The BSSA erratum (102(6), 2797, equations 9, 10 and 13) was NOT checked (publisher site refused
    access), so these Leonard coefficients are as printed in the original article only.
    Disagreements with schema S1 and E10 found by this reading (all handled in this module, none changes the CSV):
    (1) WC94 relation codes are the printed block order 1..16, not E10's (1 L, 2 W, 3 A, 4 SRL); each quantity has two
    codes (form 1 then form 0): SRL 1,2; RLD 3,4; RW 5,6; RA 7,8. Used here: RLD 4 (length), RW 6 (width), RA 8 (area).
    (2) Form-1 rows of WC94 carry the LENGTH or AREA range in ``x_lo, x_hi`` and form-0 rows the MAGNITUDE range; only
    form-0 rows give a magnitude validity. (3) Leonard stores a = slope and b = intercept;
    ``Leonard2010.from_reference`` swaps the (a, sa) and (b, sb) column pairs into E10 order so that
    ``evaluate_rows`` is uniform. (4) Leonard Table 5 rows are form 2 (log-log in metres), with X = L or A, never M,
    and are multi-segment; Table 6 rows are form 1 and give area and length from M directly with sigma NaN. Width
    needs the form-2 relation 1 (W from L) applied to the length of relation 8, which E10 had only anticipated. (5)
    Leonard classes are tectonic: DS, SS, SCR = mech 5, 6, 7; an SCR instance is built with a single rake class of
    code 7. (6) A rake map is not published by either paper.
Design accuracy
    A few operations on coefficients of size O(10); round-off error O(u_mach) in log10 X, relative error of X
    about ``ln(10) * u * |log10 X|``. No quadrature.
AD modes and non-smooth points
    ``{"jvp", "vjp"}`` in M (smooth: the coefficient table is wrapped in ``lax.stop_gradient`` and the rake enters only
    through the integer class code, so the derivative in rake is exactly 0). Non-smooth: rake class boundaries
    (piecewise constant in rake) and, for ``Leonard2010.width``, the segment boundaries in L (the value may jump
    because the printed coefficients are rounded; the jump is logged by P04-C02). No loops.
Invariants
    None claimed from the CATALOG.
Provenance behaviour
    Rupture dimensions are not motions. Each class exposes ``provenance_record(quantity)``: the registry key, its
    locator and source, the relation code, units and the sigma status of the returned quantity. The returned
    arrays are plain values; synthetic user laws (``LogLinearScaling``) record ``reference_key = None``.
Validity range
    Per selected row, the published magnitude range of form-0 rows (WC94); concrete out-of-range magnitudes raise
    ``ValueError``, traced ones go through ``eqx.error_if``. Leonard Table 6 rows publish no range.
Known limitations
    Median values only; a published sigma exists only for form-0 rows. The Leonard erratum is unchecked (above).
    ``rake_classes`` has no default. Magnitude scaling relations are for the dimensions of the whole rupture of a
    single-segment earthquake. ``width`` of Leonard rejects L above the printed SS range.

References: Wells and Coppersmith, BSSA 84(4), 1994 (doi 10.1785/BSSA0840040974); Leonard, BSSA 100(5A), 2010
(doi 10.1785/0120090189).
"""

import dataclasses
import itertools
import math
from typing import Any, ClassVar, cast

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.core import Tracer
from jaxtyping import Array, Bool, Float, Int

from eqhazard.core.interfaces import AbstractMagnitudeScaling, ModelEntry, ModelMetadata, ValidityRange
from eqhazard.core.units import convert_length
from eqhazard.testing.provenance import UnverifiedReference, reference

__all__ = [
    "ENTRIES",
    "Leonard2010",
    "LogLinearScaling",
    "RakeClass",
    "WellsCoppersmith1994",
    "classify_rake",
    "evaluate_rows",
    "magnitude_in_validity",
    "power_law_segments",
]

# Column indices of schema S1 (structural).
_REL, _MECH, _FORM, _A, _SA, _B, _SB, _S, _XLO, _XHI, _N, _R = range(12)
_N_COLS = 12
_LN10 = math.log(10.0)  # structural: natural log of the base of the table logarithms
_WC94_KEY = "source.msr.wells_coppersmith1994"
_LEONARD_KEY = "source.msr.leonard2010"
_LOGLINEAR_KEY = "source.msr.loglinear"
_WC94_REF = "wells_coppersmith1994"
_LEONARD_REF = "leonard2010"
# Relation codes of the stored tables (printed block order, see the module docstring).
_WC94_RELATIONS = {"length": 4, "width": 6, "area": 8}  # log RLD, log RW, log RA on M (form 0)
_LEONARD_RELATIONS = {"area": 7, "length": 8}  # Mw on log A, Mw on log L (form 1, Table 6)
_LEONARD_WIDTH_RELATION = 1  # log W on log L in metres (form 2, Table 5)
_CIRCULAR_CRACK_NOTE = "L = W below the first printed segment (Leonard 2010 text)"
_ROW_FORMS = (0, 1)
_HALF_TURN = 180.0  # structural: rake range is [-180, 180] deg


def _concrete(*xs: Any) -> bool:
    return not any(isinstance(x, Tracer) for x in xs)


@dataclasses.dataclass(frozen=True, slots=True)
class RakeClass:
    """Final. One half-open rake interval ``lo <= rake < hi`` [deg] and its mechanism code.

    Parameters
    ----------
    lo, hi : float
        Interval bounds [deg]; the last interval of a tiling is closed at ``hi = 180``.
    code : int
        Mechanism code of the table in use.
    """

    lo: float
    hi: float
    code: int


def _check_tiling(classes: tuple[RakeClass, ...]) -> None:
    if not classes:
        raise ValueError("rake classes must be non-empty")
    ordered = sorted(classes, key=lambda c: c.lo)
    if ordered[0].lo != -_HALF_TURN or ordered[-1].hi != _HALF_TURN:
        raise ValueError(f"rake classes must tile [-180, 180]; got [{ordered[0].lo}, {ordered[-1].hi}]")
    for c in ordered:
        if not c.lo < c.hi:
            raise ValueError(f"rake class with lo >= hi: {c}")
    for prev, nxt in itertools.pairwise(ordered):
        if prev.hi != nxt.lo:
            raise ValueError(f"rake classes leave a gap or overlap between {prev.hi} and {nxt.lo}")


def classify_rake(rake: Float[Array, "*b"], classes: tuple[RakeClass, ...]) -> Int[Array, "*b"]:
    """Map rake to a mechanism code by half-open intervals.

    Parameters
    ----------
    rake : Array
        Rake [deg].
    classes : tuple of RakeClass
        Intervals that tile ``[-180, 180]``; the last is closed at 180.

    Returns
    -------
    Array
        Integer mechanism code per element.

    Raises
    ------
    ValueError
        If the classes do not tile ``[-180, 180]`` or a concrete rake lies outside it.
    """
    _check_tiling(classes)
    ordered = sorted(classes, key=lambda c: c.lo)
    rake = jnp.asarray(rake)
    code = jnp.zeros(rake.shape, dtype=int)
    for k, c in enumerate(ordered):
        last = k == len(ordered) - 1
        inside = (rake >= c.lo) & ((rake <= c.hi) if last else (rake < c.hi))
        code = jnp.where(inside, c.code, code)
    outside = (rake < -_HALF_TURN) | (rake > _HALF_TURN) | jnp.isnan(rake)
    if _concrete(rake):
        if bool(jnp.any(outside)):
            raise ValueError("rake outside [-180, 180] deg or NaN is unclassified")
        return code
    return cast(Array, eqx.error_if(code, jnp.any(outside), "rake outside [-180, 180] deg is unclassified"))


def _select(
    table: Float[Array, "row col"], relation: int, mech: Int[Array, "*b"]
) -> tuple[Bool[Array, "*b row"], Bool[Array, "*b"]]:
    """Return the one-hot row selection (form 0 preferred over 1) and whether a row was found."""
    t = jnp.asarray(table)
    mech = jnp.asarray(mech)
    base = (t[:, _REL] == relation) & (mech[..., None] == t[:, _MECH])
    m0 = base & (t[:, _FORM] == 0)
    m1 = base & (t[:, _FORM] == 1)
    sel = jnp.where(jnp.any(m0, axis=-1, keepdims=True), m0, m1)
    found = jnp.any(sel, axis=-1)
    if _concrete(table, mech):
        if not bool(jnp.all(found)):
            raise ValueError(f"no row of form 0 or 1 for relation {relation} and every mechanism code requested")
        if bool(jnp.any(jnp.sum(sel, axis=-1) > 1)):
            raise ValueError(f"ambiguous rows for relation {relation}: more than one row per mechanism")
    return sel, found


def evaluate_rows(
    table: Float[Array, "row col"], relation: int, mech: Int[Array, "*b"], M: Float[Array, "*b"]
) -> tuple[Float[Array, "*b"], Float[Array, "*b"]]:
    """Evaluate a magnitude-scaling relation of the table (E10).

    Parameters
    ----------
    table : Array of shape ``(row, 12)``
        Schema S1 table; wrapped in ``lax.stop_gradient``.
    relation : int
        Static relation code; the row is chosen by ``(relation, mech)`` with form 0 preferred, else form 1.
    mech : Array of int
        Mechanism code per element.
    M : Array
        Moment magnitude.

    Returns
    -------
    median : Array
        ``10 ** (a + b M)`` (form 0) or ``10 ** ((M - a) / b)`` (form 1), in the units of the relation.
    sigma_ln : Array
        ``ln(10) s`` for form 0; NaN for form 1 (R7) and for combinations that are not found (traced input).

    Raises
    ------
    ValueError
        For concrete input with a missing or ambiguous ``(relation, mech)`` row.
    """
    M = jnp.asarray(M)
    t = lax.stop_gradient(jnp.asarray(table)).astype(M.dtype)
    sel, found = _select(t, relation, mech)

    def pick(col: int) -> Array:
        return jnp.sum(jnp.where(sel, t[:, col], 0.0), axis=-1)

    a, b, s = pick(_A), pick(_B), pick(_S)
    is1 = jnp.any(sel & (t[:, _FORM] == 1), axis=-1)
    b_safe = jnp.where(b == 0.0, 1.0, b)
    log10x = jnp.where(is1, (M - a) / b_safe, a + b * M)
    nan = jnp.asarray(jnp.nan, dtype=M.dtype)
    median = jnp.where(found, jnp.power(10.0, log10x), nan)
    sigma = jnp.where(found & ~is1, _LN10 * s, nan)
    return median, sigma


def magnitude_in_validity(
    table: Float[Array, "row col"], relation: int, mech: Int[Array, "*b"], M: Float[Array, "*b"]
) -> Bool[Array, "*b"]:
    """Return whether ``M`` lies in the published magnitude range of the selected row.

    Parameters
    ----------
    table, relation, mech, M
        As in ``evaluate_rows``.

    Returns
    -------
    Array of bool
        True where the selected row is of form 0 and ``x_lo <= M <= x_hi``, or where no finite range is published
        (form 1 rows hold a length or area range, not a magnitude range).
    """
    M = jnp.asarray(M)
    t = lax.stop_gradient(jnp.asarray(table)).astype(M.dtype)
    sel, _ = _select(t, relation, mech)
    lo = jnp.sum(jnp.where(sel, t[:, _XLO], 0.0), axis=-1)
    hi = jnp.sum(jnp.where(sel, t[:, _XHI], 0.0), axis=-1)
    is0 = jnp.any(sel & (t[:, _FORM] == 0), axis=-1)
    published = is0 & jnp.isfinite(lo) & jnp.isfinite(hi)
    return ~published | ((lo <= M) & (hi >= M))


def power_law_segments(
    table: Float[Array, "row col"], relation: int, mech: Int[Array, "*b"], X: Float[Array, "*b"]
) -> tuple[Float[Array, "*b"], Bool[Array, "*b"], Bool[Array, "*b"]]:
    """Evaluate a segmented form-2 relation ``log10 Y = a + b log10 X`` (Leonard Table 5, E10 extension).

    Parameters
    ----------
    table : Array of shape ``(row, 12)``
        Schema S1 table in E10 order (a = intercept, b = slope).
    relation : int
        Static relation code of form-2 rows.
    mech : Array of int
        Mechanism code per element.
    X : Array
        Independent variable in the units of the table (metres for Leonard Table 5); must be positive.

    Returns
    -------
    Y : Array
        ``10 ** (a + b log10 X)`` on the segment ``x_lo <= X < x_hi`` (NaN ``x_hi`` is open); NaN elsewhere.
    below : Array of bool
        True where X is under the lowest printed ``x_lo`` of the relation for that mechanism.
    above : Array of bool
        True where X is at or over the highest printed ``x_hi`` and no open segment exists.

    Raises
    ------
    ValueError
        For concrete input without any form-2 row of the combination.
    """
    X = jnp.asarray(X)
    t = lax.stop_gradient(jnp.asarray(table)).astype(X.dtype)
    mech = jnp.asarray(mech)
    rows = (t[:, _REL] == relation) & (t[:, _FORM] == 2) & (mech[..., None] == t[:, _MECH])
    if _concrete(table, mech) and not bool(jnp.all(jnp.any(rows, axis=-1))):
        raise ValueError(f"no form-2 row for relation {relation} and every mechanism code requested")
    lo = jnp.where(jnp.isnan(t[:, _XLO]), -jnp.inf, t[:, _XLO])
    hi = jnp.where(jnp.isnan(t[:, _XHI]), jnp.inf, t[:, _XHI])
    inside = rows & (X[..., None] >= lo) & (X[..., None] < hi)
    x_safe = jnp.where(X > 0.0, X, 1.0)
    logy = t[:, _A] + t[:, _B] * jnp.log10(x_safe)[..., None]
    y = jnp.sum(jnp.where(inside, jnp.power(10.0, jnp.where(inside, logy, 0.0)), 0.0), axis=-1)
    hit = jnp.any(inside, axis=-1)
    min_lo = jnp.min(jnp.where(rows, lo, jnp.inf), axis=-1)
    max_hi = jnp.max(jnp.where(rows, hi, -jnp.inf), axis=-1)
    below = min_lo > X
    above = max_hi <= X
    nan = jnp.asarray(jnp.nan, dtype=X.dtype)
    return jnp.where(hit, y, nan), below, above


def _guard_magnitude(M: Array, ok: Array, label: str) -> Array:
    """Raise ``ValueError`` (concrete) or ``eqx.error_if`` (traced) where ``ok`` is False."""
    if _concrete(M, ok):
        if not bool(jnp.all(ok)):
            raise ValueError(f"{label}: magnitude outside the published validity range of the selected row")
        return M
    return cast(Array, eqx.error_if(M, ~jnp.all(ok), f"{label}: magnitude outside the published validity range"))


def _check_combinations(
    table: Array, relations: tuple[int, ...], codes: tuple[int, ...], forms: tuple[int, ...]
) -> None:
    """Check at construction that every (relation, code) the interface needs has a row of an allowed form."""
    if not _concrete(table):
        return
    t = np.asarray(table)
    if t.ndim != 2 or t.shape[1] != _N_COLS:
        raise ValueError(f"table must have shape (row, {_N_COLS}); got {t.shape}")
    for rel in relations:
        for code in codes:
            ok = (t[:, _REL] == rel) & (t[:, _MECH] == code) & np.isin(t[:, _FORM], forms)
            if not ok.any():
                raise ValueError(f"table has no row of form in {forms} for relation {rel}, mechanism code {code}")


def _record(key: str | None, quantity: str, relation: int, units: str, sigma: str) -> dict[str, str | int | None]:
    out: dict[str, str | int | None] = {
        "quantity": quantity,
        "reference_key": key,
        "relation": relation,
        "units": units,
        "sigma_ln": sigma,
    }
    if key is not None:
        ref = reference(key)
        out["source"] = ref.source
        out["locator"] = ref.locator
    return out


def _table_magnitude_validity(key: str, relations: tuple[int, ...]) -> tuple[ValidityRange, ...]:
    try:
        t = np.asarray(reference(key).value)
    except UnverifiedReference:
        return ()
    rows = np.isin(t[:, _REL], relations) & (t[:, _FORM] == 0) & np.isfinite(t[:, _XLO]) & np.isfinite(t[:, _XHI])
    if not rows.any():
        return ()
    return (ValidityRange("magnitude", float(t[rows, _XLO].min()), float(t[rows, _XHI].max()), ""),)


class WellsCoppersmith1994(AbstractMagnitudeScaling):
    """Final. Wells and Coppersmith (1994) Table 2A: area, subsurface length and downdip width from M.

    Parameters
    ----------
    table : Array of shape ``(row, 12)``
        Schema S1 table (leaf; ``lax.stop_gradient`` on use).
    rake_classes : tuple of RakeClass
        Static rake to mechanism map (codes 1 SS, 2 R, 3 N, 4 All); the paper states no rake rule, so no default.

    Notes
    -----
    Form 0 rows: ``log (RA) = a + b M`` (relation 8), ``log (RLD)`` (4) and ``log (RW)`` (6); sigma_ln = ln(10) s.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_WC94_KEY,
        name="Wells and Coppersmith (1994) magnitude scaling",
        references=("10.1785/BSSA0840040974",),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=("rake class boundaries (piecewise constant in rake)",),
        validity=_table_magnitude_validity(_WC94_REF, tuple(_WC94_RELATIONS.values())),
        family="msr",
    )
    table: Float[Array, "row col"]
    rake_classes: tuple[RakeClass, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the rake tiling and that every class code has a row for each quantity."""
        _check_tiling(self.rake_classes)
        _check_combinations(self.table, tuple(_WC94_RELATIONS.values()), tuple(c.code for c in self.rake_classes), (0,))

    @classmethod
    def from_reference(cls, rake_classes: tuple[RakeClass, ...]) -> "WellsCoppersmith1994":
        """Build from the verified registry table.

        Parameters
        ----------
        rake_classes : tuple of RakeClass
            Static rake map with WC94 mechanism codes.

        Returns
        -------
        WellsCoppersmith1994
            Instance holding ``reference("wells_coppersmith1994").value``.

        Raises
        ------
        UnverifiedReference
            If the registry key is not VERIFIED.
        """
        return cls(table=jnp.asarray(reference(_WC94_REF).value), rake_classes=rake_classes)

    def _eval(self, M: Array, rake: Array, quantity: str) -> tuple[Array, Array]:
        relation = _WC94_RELATIONS[quantity]
        mech = classify_rake(rake, self.rake_classes)
        M = jnp.asarray(M)
        M = _guard_magnitude(M, magnitude_in_validity(self.table, relation, mech, M), f"WC94 {quantity}")
        return evaluate_rows(self.table, relation, mech, M)

    def area(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return the median rupture area [km^2] and sigma_ln (WC94 Table 2A, ``log (RA) = a + b M``)."""
        return self._eval(M, rake, "area")

    def length(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return the median subsurface rupture length [km] and sigma_ln (``log (RLD) = a + b M``)."""
        return self._eval(M, rake, "length")

    def width(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return the median downdip rupture width [km] and sigma_ln (``log (RW) = a + b M``)."""
        return self._eval(M, rake, "width")

    @staticmethod
    def provenance_record(quantity: str) -> dict[str, str | int | None]:
        """Return the static source record of ``"area"``, ``"length"`` or ``"width"`` (key, locator, units, sigma)."""
        units = "km^2" if quantity == "area" else "km"
        return _record(_WC94_REF, quantity, _WC94_RELATIONS[quantity], units, "ln(10) * published s (form 0)")


class Leonard2010(AbstractMagnitudeScaling):
    """Final. Leonard (2010): area and length from Table 6 (form 1), width from Table 5 relation 1 (form 2).

    Parameters
    ----------
    table : Array of shape ``(row, 12)``
        Schema S1 table in E10 order (a = intercept, b = slope); ``from_reference`` swaps Leonard's printed order.
    rake_classes : tuple of RakeClass
        Static rake to class map with Leonard codes 5 DS, 6 SS, 7 SCR; the classes are tectonic and the paper states
        no rake rule, so no default (an SCR model uses one class of code 7).

    Notes
    -----
    ``area`` and ``length``: ``M = a + b log10 X`` inverted exactly, sigma_ln = NaN (R7). ``width``: the length of
    ``length`` is converted to metres, the segment of Table 5 relation 1 is chosen by L, and W is returned in km;
    below the first printed segment ``W = L`` (Leonard's text), above the last printed range an error is raised.
    sigma_ln is NaN (no standard deviation is published).
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_LEONARD_KEY,
        name="Leonard (2010) magnitude scaling",
        references=("10.1785/0120090189",),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(
            "rake class boundaries (piecewise constant in rake)",
            "width: segment boundaries in L (printed coefficients are rounded, so the value may jump)",
            "width: switch to W = L below the first segment",
        ),
        family="msr",
    )
    table: Float[Array, "row col"]
    rake_classes: tuple[RakeClass, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the rake tiling and that every class code has rows for area, length and width."""
        _check_tiling(self.rake_classes)
        codes = tuple(c.code for c in self.rake_classes)
        _check_combinations(self.table, tuple(_LEONARD_RELATIONS.values()), codes, (1,))
        _check_combinations(self.table, (_LEONARD_WIDTH_RELATION,), codes, (2,))

    @classmethod
    def from_reference(cls, rake_classes: tuple[RakeClass, ...]) -> "Leonard2010":
        """Build from the verified registry table, converting Leonard's (slope, intercept) to E10 order.

        Parameters
        ----------
        rake_classes : tuple of RakeClass
            Static rake map with Leonard codes 5, 6, 7.

        Returns
        -------
        Leonard2010
            Instance whose table has the (a, sa) and (b, sb) column pairs of the printed table exchanged.

        Raises
        ------
        UnverifiedReference
            If the registry key is not VERIFIED.
        """
        raw = np.array(reference(_LEONARD_REF).value, dtype=float)
        swapped = raw[:, [_REL, _MECH, _FORM, _B, _SB, _A, _SA, _S, _XLO, _XHI, _N, _R]]
        return cls(table=jnp.asarray(swapped), rake_classes=rake_classes)

    def _table_eval(self, M: Array, rake: Array, quantity: str) -> tuple[Array, Array]:
        mech = classify_rake(rake, self.rake_classes)
        return evaluate_rows(self.table, _LEONARD_RELATIONS[quantity], mech, jnp.asarray(M))

    def area(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return the median rupture area [km^2] (Table 6 ``Mw = a log A + b``, inverted) and NaN sigma_ln."""
        return self._table_eval(M, rake, "area")

    def length(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return the median rupture length [km] (Table 6 ``Mw = a log L + b``, inverted) and NaN sigma_ln."""
        return self._table_eval(M, rake, "length")

    def width(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return the median downdip width [km] from Table 5 ``log(W) = a log(L) + b`` and NaN sigma_ln.

        Raises
        ------
        ValueError
            If the length is above the highest printed segment of the mechanism (concrete input), or
            ``EquinoxRuntimeError`` for traced input.
        """
        mech = classify_rake(rake, self.rake_classes)
        length_km, _ = self._table_eval(M, rake, "length")
        length_m = convert_length(length_km, "km", "m")
        w_m, below, above = power_law_segments(self.table, _LEONARD_WIDTH_RELATION, mech, length_m)
        w_m = jnp.where(below, length_m, w_m)
        if _concrete(w_m, above):
            if bool(jnp.any(above)):
                raise ValueError("Leonard width: length above the highest printed segment of Table 5")
        else:
            w_m = cast(Array, eqx.error_if(w_m, jnp.any(above), "Leonard width: length above the printed range"))
        return convert_length(w_m, "m", "km"), jnp.full_like(w_m, jnp.nan)

    @staticmethod
    def provenance_record(quantity: str) -> dict[str, str | int | None]:
        """Return the static source record of ``"area"``, ``"length"`` or ``"width"``."""
        if quantity == "width":
            return _record(
                _LEONARD_REF, quantity, _LEONARD_WIDTH_RELATION, "km", "NaN: no s published; " + _CIRCULAR_CRACK_NOTE
            )
        units = "km^2" if quantity == "area" else "km"
        return _record(_LEONARD_REF, quantity, _LEONARD_RELATIONS[quantity], units, "NaN: form 1 scatter is of M (R7)")


class LogLinearScaling(AbstractMagnitudeScaling):
    """Final. User-supplied law ``log10 A = a + b M`` with a fixed aspect ratio; for synthetic studies and smoke cases.

    Parameters
    ----------
    a, b : scalar Array
        Intercept and slope of ``log10 A`` on M (A in km^2).
    sigma_log10 : scalar Array
        Standard deviation of ``log10 A``.
    aspect_ratio : scalar Array
        ``rho = L / W`` (no default).

    Notes
    -----
    ``L = sqrt(A rho)`` and ``W = sqrt(A / rho)`` so ``L W = A``; ``sigma_ln(A) = ln(10) sigma_log10`` and
    ``sigma_ln(L) = sigma_ln(W) = sigma_ln(A) / 2`` (``ln L = (ln A + ln rho) / 2`` with rho fixed).
    The coefficients are the user's own and carry no registry reference.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_LOGLINEAR_KEY,
        name="User-supplied log-linear magnitude scaling",
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(),
        family="msr",
    )
    a: Float[Array, ""]
    b: Float[Array, ""]
    sigma_log10: Float[Array, ""]
    aspect_ratio: Float[Array, ""]

    def __check_init__(self) -> None:
        """Reject a non-positive aspect ratio or a negative sigma (concrete values only)."""
        if _concrete(self.aspect_ratio, self.sigma_log10):
            if not float(self.aspect_ratio) > 0.0:
                raise ValueError(f"aspect_ratio must be positive, got {float(self.aspect_ratio)}")
            if float(self.sigma_log10) < 0.0:
                raise ValueError(f"sigma_log10 must be >= 0, got {float(self.sigma_log10)}")

    def _area(self, M: Array) -> tuple[Array, Array]:
        M = jnp.asarray(M)
        area = jnp.power(10.0, self.a + self.b * M)
        return area, jnp.full_like(area, _LN10 * self.sigma_log10)

    def area(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return ``10 ** (a + b M)`` [km^2] and ``ln(10) sigma_log10`` (rake is ignored)."""
        del rake
        return self._area(M)

    def length(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return ``sqrt(A rho)`` [km] and half the area sigma_ln."""
        del rake
        area, sig = self._area(M)
        return jnp.sqrt(area * self.aspect_ratio), sig / 2.0

    def width(
        self, M: Float[Array, "..."], rake: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Return ``sqrt(A / rho)`` [km] and half the area sigma_ln."""
        del rake
        area, sig = self._area(M)
        return jnp.sqrt(area / self.aspect_ratio), sig / 2.0

    @staticmethod
    def provenance_record(quantity: str) -> dict[str, str | int | None]:
        """Return the record of a user-supplied law (``reference_key`` is None)."""
        units = "km^2" if quantity == "area" else "km"
        return _record(None, quantity, 0, units, "ln(10) * sigma_log10 (area), half of it for L and W")


def _smoke() -> dict[str, Any]:
    return {}


def _wc94() -> WellsCoppersmith1994:
    # smoke configuration only: one class mapped to the published "All" row (code 4); not a rake rule
    return WellsCoppersmith1994.from_reference((RakeClass(-_HALF_TURN, _HALF_TURN, 4),))


def _leonard() -> Leonard2010:
    # smoke configuration only: one class mapped to the published DS rows (code 5); not a rake rule
    return Leonard2010.from_reference((RakeClass(-_HALF_TURN, _HALF_TURN, 5),))


def _loglinear() -> LogLinearScaling:
    # design values of a synthetic law (not published coefficients)
    one = jnp.asarray(1.0)
    return LogLinearScaling(a=-3.0 * one, b=0.9 * one, sigma_log10=0.25 * one, aspect_ratio=2.0 * one)


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(WellsCoppersmith1994.metadata, factory=_wc94, smoke_case=_smoke),
    ModelEntry(Leonard2010.metadata, factory=_leonard, smoke_case=_smoke),
    ModelEntry(LogLinearScaling.metadata, factory=_loglinear, smoke_case=_smoke),
)
