# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Shared machinery of the ground-motion models (contract phase-03 sections 1 S1 to S7 and 2.3).

Governing equations
    S5, period interpolation: for ``T_lo <= T <= T_hi`` bracketing rows, ``w = (ln T - ln T_lo) / (ln T_hi -
    ln T_lo)`` and ``q(T) = (1 - w) q(T_lo) + w q(T_hi)`` with ``q`` evaluated from the WHOLE coefficient row
    (coefficients are never interpolated). S3: ``sigma = sqrt(tau^2 + phi^2)`` formed only by ``total_sigma``.
    S1: ``ln Y[m/s^2] = ln Y[g] + units.ln_acceleration_shift("g", "m/s^2")``.
Design accuracy
    Round-off only: one weight evaluation (two logs, one division) and one convex combination per period.
AD modes and non-smooth points
    ``jvp`` and ``vjp`` with respect to magnitude, the distance path and Vs30. The period is not differentiable:
    ``no_period_tangent`` raises for any tangent. The weight ``w`` is piecewise smooth in ``T`` with kinks at
    every tabulated period (not differentiated).
Invariants
    At a tabulated period ``w`` is exactly 0 or 1 and the result equals the direct row evaluation bitwise.
Provenance behaviour
    No Motion is produced or consumed.
Validity range
    Tabulated periods ``[T_0, T_max]`` plus the PGA and PGV rows; the input validity comes from registry leaves.
Known limitations
    ``eqhazard.testing`` is imported lazily inside the loaders, never at module level (lesson 4).

Conventions every model module (ASK14, BSSA14, CB14, CY14, I14) follows
    * The class is an ``eqx.Module`` implementing ``AbstractGroundMotionModel`` with ``metadata: ClassVar``,
      ``TERM_ORDER: ClassVar[tuple[str, ...]]`` (the paper's term symbols in summation order),
      ``REQUIRED_INPUTS: ClassVar[tuple[str, ...]]`` (optional inputs it cannot do without, for example
      ``("rx", "ry0", "vs30_measured")``) and a field ``table: CoefficientTable`` from ``load_table``.
    * ``predict`` is ``model_predict(self, rupture, site, im, evaluate)``; ``terms`` returns
      ``interpolated_evaluation(...).terms``. ``evaluate(coef, rupture, site, im) -> Evaluation`` receives the
      whole coefficient rows ``coef`` of shape ``(period, col)`` (read columns with ``table.col(name)``), returns
      the additive ``ln Y`` terms in g, tau, phi and the ``estimated`` entries, all of shape
      ``(scenario, period)``. The summation and the m/s^2 shift happen only in ``assemble_prediction``.
    * Interpolation (S5) mixes each TERM, tau and phi with the log-period weight, not ``ln Y`` as one number:
      the two are equal in exact arithmetic (the mix is linear), and per-term mixing is what makes
      ``mean_ln - shift == sum_terms(terms, TERM_ORDER)`` hold bitwise at every period. At a tabulated period
      the weight is exactly 0 or 1. A conditioning note for tests: ``w`` loses about
      ``max|ln T| / (ln T_hi - ln T_lo)`` in relative precision, so bracket tests size ``n_ops`` from it.
    * ``ModelMetadata.validity`` comes from ``validity_from_registry`` (leaf columns ``<item>_min`` and
      ``<item>_max`` with items ``M``, ``Rrup``, ``Rjb``, ``Vs30``, ``T``, mapped to the inputs ``magnitude``,
      ``rrup``, ``rjb``, ``vs30``, ``period``; a missing side is an infinite bound, a fully open item is
      omitted). The period item limits SA periods above 0; PGA (0) and PGV are always admitted when the table
      has the coded row.
    * Dead lanes: ``safe_log``, ``safe_sqrt`` and ``safe_exp`` return 0 where ``where`` is False, so a piecewise
      term is ``jnp.where(live, f(safe_*(x, where=live)), other)``.
    * AD: ``mean_ln_derivative`` serves ``"jvp"`` (``direction`` is the input tangent) and ``"vjp"``
      (``direction`` is the ``(scenario, period)`` cotangent and the result has the input's shape); ``wrt`` is
      ``"magnitude"``, ``"vs30"`` or ``"rrup_path"`` (a dict of tangents for the distance fields the rupture
      carries: ``rjb``, ``rrup``, ``rx``, ``ry0``).
    * A model with two tables (I14) calls ``interpolated_evaluation`` per table and ``assemble_prediction``
      itself; ``select_rows`` and ``bracket`` are the lower-level pieces.
"""

import dataclasses
import pathlib
from collections.abc import Callable
from types import ModuleType
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.custom_derivatives import SymbolicZero
from jaxtyping import Array, Bool, Float, Int

from eqhazard.core import units
from eqhazard.core.interfaces import (
    ADMode,
    GMMPrediction,
    IMSpec,
    ModelMetadata,
    RuptureContext,
    SiteContext,
    ValidityRange,
)

__all__ = [
    "CoefficientTable",
    "Evaluation",
    "assemble_prediction",
    "bracket",
    "check_static_inputs",
    "flag_traced_inputs",
    "interp_log_period",
    "interpolated_evaluation",
    "load_constants",
    "load_rows",
    "load_table",
    "mean_ln_derivative",
    "model_predict",
    "no_period_tangent",
    "safe_exp",
    "safe_log",
    "safe_sqrt",
    "select_rows",
    "sum_terms",
    "total_sigma",
    "validity_from_registry",
]


class CoefficientTable(eqx.Module):
    """Final. A coefficient table split into positive-period rows and the coded PGA and PGV rows (S5).

    Parameters
    ----------
    periods : Array of shape ``(row,)``
        Positive periods [s], sorted, strictly increasing.
    rows : Array of shape ``(row, col)``
        Whole coefficient rows (the period column included), in the order of ``periods``.
    pga, pgv : Array of shape ``(col,)`` or None
        The row with code 0 (PGA) and the row with code -1 (PGV), or None when the table has none.
    columns : tuple of str
        Column names, copied from the ``# columns:`` header.
    key, sha256 : str
        Registry key and data digest the table was loaded from.
    pga_rule : ``"code_row"`` or ``"shortest_row"``
        Where the PGA row comes from (the I14 report states PGA is its shortest-period row).
    """

    periods: Float[Array, " row"]
    rows: Float[Array, "row col"]
    pga: Float[Array, " col"] | None
    pgv: Float[Array, " col"] | None
    columns: tuple[str, ...] = eqx.field(static=True)
    key: str = eqx.field(static=True)
    sha256: str = eqx.field(static=True)
    pga_rule: Literal["code_row", "shortest_row"] = eqx.field(static=True)

    def col(self, name: str) -> int:
        """Return the index of column ``name``; raise ``ValueError`` naming the table for an unknown column."""
        try:
            return self.columns.index(name)
        except ValueError:
            raise ValueError(f"{self.key}: no column {name!r}; columns are {self.columns}") from None


def bracket(
    table: CoefficientTable, periods: Float[Array, " period"]
) -> tuple[Int[Array, " period"], Int[Array, " period"], Float[Array, " period"], Bool[Array, " period"]]:
    """Return the bracketing rows and the log-period weight of each requested period (S5).

    Parameters
    ----------
    table : CoefficientTable
        Table whose positive-period rows are bracketed.
    periods : Array of shape ``(period,)``
        Requested periods [s].

    Returns
    -------
    lo, hi : Int Array of shape ``(period,)``
        Row indices with ``hi = lo + 1`` and ``T_lo <= T <= T_hi`` where the period is in range.
    w : Array of shape ``(period,)``
        ``(ln T - ln T_lo) / (ln T_hi - ln T_lo)``; exactly 0 at ``T_lo = T_0`` and exactly 1 at a tabulated
        ``T_hi``. Zero where the period is out of range.
    in_range : Bool Array of shape ``(period,)``
        True where ``T_0 <= T <= T_max``. Out-of-range handling is the caller's (``select_rows``).
    """
    tp = table.periods.astype(periods.dtype)
    n = tp.shape[0]
    in_range = (periods >= tp[0]) & (periods <= tp[n - 1])
    safe = jnp.where(in_range, periods, tp[0])
    hi = jnp.clip(jnp.searchsorted(tp, safe, side="left"), 1, n - 1)
    lo = hi - 1
    ln_lo, ln_hi = jnp.log(tp[lo]), jnp.log(tp[hi])
    w = (jnp.log(safe) - ln_lo) / (ln_hi - ln_lo)
    return lo, hi, jnp.where(in_range, w, jnp.zeros_like(w)), in_range


def interp_log_period(
    q_lo: Float[Array, "scenario period"], q_hi: Float[Array, "scenario period"], w: Float[Array, " period"]
) -> Float[Array, "scenario period"]:
    """Return ``(1 - w) q_lo + w q_hi``, exactly ``q_lo`` at ``w = 0`` and ``q_hi`` at ``w = 1`` (S5)."""
    mixed = (1 - w) * q_lo + w * q_hi
    return jnp.where(w == 0, q_lo, jnp.where(w == 1, q_hi, mixed))


def _coded_row(table: CoefficientTable, which: Literal["pga", "pgv"], dtype: jnp.dtype) -> Float[Array, " col"]:
    """Return the PGA or PGV row of ``table`` cast to ``dtype``; ``ValueError`` if the table has none."""
    row = table.pga if which == "pga" else table.pgv
    if row is None:
        raise ValueError(f"{table.key}: no {which.upper()} row in this table")
    return row.astype(dtype)


def select_rows(
    table: CoefficientTable, periods: Float[Array, " period"], *, kind: str = "SA"
) -> tuple[Float[Array, "period col"], Float[Array, "period col"], Float[Array, " period"]]:
    """Return the whole coefficient rows at both ends of each requested period and the weight (S5).

    A model evaluates its equations once with the ``lo`` rows and once with the ``hi`` rows and mixes the
    results with ``w`` (``interp_log_period``); coefficients are never interpolated.

    Parameters
    ----------
    table : CoefficientTable
        The coefficient table of the model.
    periods : Array of shape ``(period,)``
        Requested periods [s]; for ``kind="SA"`` a period of 0 selects the PGA row.
    kind : ``"SA"``, ``"PGA"`` or ``"PGV"``
        Intensity-measure kind; ``"PGA"`` and ``"PGV"`` select the coded row for every entry.

    Returns
    -------
    coef_lo, coef_hi : Array of shape ``(period, col)``
        Rows at ``T_lo`` and ``T_hi`` (identical, with ``w = 0``, for the coded rows).
    w : Array of shape ``(period,)``
        Log-period weight.

    Raises
    ------
    ValueError
        For a concrete period above ``T_max``, in ``(0, T_0)`` or negative, a request for a coded row the table
        lacks, or an unknown ``kind``. A traced period raises through ``eqx.error_if``.
    """
    dtype = periods.dtype
    if kind in ("PGA", "PGV"):
        row = _coded_row(table, "pga" if kind == "PGA" else "pgv", dtype)
        coef = jnp.broadcast_to(row, (periods.shape[0], row.shape[0]))
        return coef, coef, jnp.zeros_like(periods)
    if kind != "SA":
        raise ValueError(f"unknown IM kind {kind!r}; expected 'SA', 'PGA' or 'PGV'")
    lo, hi, w, inside = bracket(table, periods)
    is_pga = periods == 0
    ok = inside | is_pga
    if isinstance(table.periods, Tracer):  # a model passed through jit carries a traced table
        span = "[T_0, T_max] s"
    else:
        tp = np.asarray(table.periods)  # NumPy: a jnp op on the table would be traced under an enclosing jit
        span = f"[{float(tp[0])}, {float(tp[tp.shape[0] - 1])}] s"
    if isinstance(periods, Tracer):
        w = eqx.error_if(w, ~ok, f"{table.key}: period outside the tabulated range {span}")
        if table.pga is None:
            w = eqx.error_if(w, is_pga, f"{table.key}: no PGA row in this table")
    else:
        if not bool(jnp.all(ok)):
            raise ValueError(f"{table.key}: period(s) {periods[~ok].tolist()} s outside {span} (0 selects PGA)")
        if bool(jnp.any(is_pga)) and table.pga is None:
            raise ValueError(f"{table.key}: no PGA row in this table, period 0 is not available")
    rows = table.rows.astype(dtype)
    pga_row = rows[0] if table.pga is None else table.pga.astype(dtype)
    coef_lo = jnp.where(is_pga[:, None], pga_row[None, :], rows[lo])
    coef_hi = jnp.where(is_pga[:, None], pga_row[None, :], rows[hi])
    return coef_lo, coef_hi, w


def total_sigma(
    tau: Float[Array, "scenario period"], phi: Float[Array, "scenario period"]
) -> Float[Array, "scenario period"]:
    """Return ``sqrt(tau^2 + phi^2)``, the only place a total sigma is formed (S3); inputs are already interpolated."""
    return jnp.sqrt(tau * tau + phi * phi)


def sum_terms(
    terms: dict[str, Float[Array, "scenario period"]], order: tuple[str, ...]
) -> Float[Array, "scenario period"]:
    """Return the left fold of ``terms`` in ``order`` (S2), the one summation shared by ``predict`` and ``terms``.

    Raises
    ------
    ValueError
        For an empty or duplicated ``order``, or a ``terms`` mapping whose keys differ from ``order``.
    """
    if not order:
        raise ValueError("sum_terms: empty term order")
    if len(set(order)) != len(order):
        raise ValueError(f"sum_terms: duplicate term names in {order}")
    missing = [k for k in order if k not in terms]
    extra = [k for k in terms if k not in order]
    if missing:
        raise ValueError(f"sum_terms: missing terms {missing}")
    if extra:
        raise ValueError(f"sum_terms: unexpected terms {extra}")
    total = terms[order[0]]
    for name in order[1:]:
        total = total + terms[name]
    return total


@jax.custom_jvp
def no_period_tangent(periods: Float[Array, " period"]) -> Float[Array, " period"]:
    """Return ``periods`` unchanged; any tangent in the periods raises ``ValueError`` at trace time (S7, R4).

    The log-period weight is piecewise smooth in ``T`` with kinks at every tabulated period, and the period
    selects table rows, so a derivative with respect to it is not offered. A zero (symbolic) tangent, as in
    differentiation with respect to magnitude, distance or Vs30, passes through untouched.
    """
    return periods


def _no_period_tangent_jvp(
    primals: tuple[Float[Array, " period"]], tangents: tuple[Float[Array, " period"] | SymbolicZero]
) -> tuple[Float[Array, " period"], Float[Array, " period"]]:
    (periods,) = primals
    (tangent,) = tangents
    if not isinstance(tangent, SymbolicZero):
        raise ValueError("the oscillator period is not differentiable (jvp and vjp declare magnitude, rrup_path, vs30)")
    return periods, jnp.zeros_like(periods)


no_period_tangent.defjvp(_no_period_tangent_jvp, symbolic_zeros=True)


def safe_log(x: Float[Array, "..."], *, where: Bool[Array, "..."]) -> Float[Array, "..."]:
    """Return ``ln x`` where ``where`` holds and 0 elsewhere, with finite gradients in the dead lanes (S6(a)).

    ``x`` may be zero or negative in a lane where ``where`` is False (the unused branch of a piecewise term); the
    argument of the log is replaced by 1 there before the call, so neither the value nor its derivative is NaN.
    """
    live = jnp.where(where, x, jnp.ones_like(x))
    return jnp.where(where, jnp.log(live), jnp.zeros_like(x))


def safe_sqrt(x: Float[Array, "..."], *, where: Bool[Array, "..."]) -> Float[Array, "..."]:
    """Return ``sqrt(x)`` where ``where`` holds and 0 elsewhere, with finite gradients in the dead lanes (S6(c)).

    The derivative of ``sqrt`` is infinite at 0, so ``where`` must also be False wherever ``x`` can reach 0 and the
    derivative is not wanted (a declared non-smooth point).
    """
    live = jnp.where(where, x, jnp.ones_like(x))
    return jnp.where(where, jnp.sqrt(live), jnp.zeros_like(x))


def safe_exp(x: Float[Array, "..."], *, where: Bool[Array, "..."]) -> Float[Array, "..."]:
    """Return ``exp(x)`` where ``where`` holds and 0 elsewhere, never overflowing in the dead lanes (S6(d)).

    The argument is replaced by 0 in dead lanes before the call, so an argument far past the overflow point of
    the dtype gives neither ``inf`` nor a NaN gradient.
    """
    live = jnp.where(where, x, jnp.zeros_like(x))
    return jnp.where(where, jnp.exp(live), jnp.zeros_like(x))


# ---------------------------------------------------------------------------------------------------------
# Registry loaders. ``reference`` is called by exactly these three functions (``tests/unit/gmm/
# test_sources_policy.py`` enforces it); ``eqhazard.testing`` is imported lazily (lesson 4).
# ---------------------------------------------------------------------------------------------------------
_PGA_CODE = 0.0
_PGV_CODE = -1.0


def _provenance() -> ModuleType:
    """Import ``eqhazard.testing.provenance`` on first use (never at module level)."""
    import eqhazard.testing.provenance as provenance

    return provenance


def _leaf_file(provenance: ModuleType, key: str) -> tuple[pathlib.Path, str]:
    """Return the data file and the registered sha256 of leaf ``key`` (the leaf is already known VERIFIED)."""
    node: Any = provenance._load()  # why: the registry dict is the only source of the file path
    for part in key.split("."):
        node = node[part]
    return provenance.PKG / "references" / node["data"], str(node["sha256"])


def _header_columns(path: pathlib.Path, key: str) -> tuple[str, ...]:
    """Return the names on the ``# columns:`` line of ``path``, split on commas and stripped."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# columns:"):
            return tuple(name.strip() for name in line[len("# columns:") :].split(","))
        if not line.startswith("#"):
            break
    raise ValueError(f"{key}: the data file {path.name} has no '# columns:' header line")


def _check_columns(key: str, header: tuple[str, ...], expected: tuple[str, ...], n_data: int) -> None:
    """Require no duplicate names, one name per data column and a header equal to ``expected`` (R23)."""
    seen: dict[str, int] = {}
    for i, name in enumerate(header):
        if name in seen:
            raise ValueError(f"{key}: duplicate column name {name!r} at positions {seen[name]} and {i}")
        seen[name] = i
    if len(header) != n_data:
        raise ValueError(f"{key}: header names {len(header)} columns but the data has {n_data}")
    if header != expected:
        first = next(
            (i for i, (a, b) in enumerate(zip(header, expected, strict=False)) if a != b),
            min(len(header), len(expected)),
        )
        got = header[first] if first < len(header) else "(none)"
        want = expected[first] if first < len(expected) else "(none)"
        raise ValueError(f"{key}: header differs from the module's COLUMNS at position {first}: {got!r} vs {want!r}")


def load_table(
    key: str,
    columns: tuple[str, ...],
    *,
    period_column: str,
    pga_rule: Literal["code_row", "shortest_row"] = "code_row",
) -> CoefficientTable:
    """Load a VERIFIED coefficient leaf as a ``CoefficientTable`` (S5, R21, R23).

    Parameters
    ----------
    key : str
        Registry key of a leaf with a ``data`` CSV; ``reference(key)`` checks VERIFIED status and the sha256.
    columns : tuple of str
        The module's ``COLUMNS``: must equal the ``# columns:`` header of the file exactly (names, order, count).
    period_column : str
        Name of the period column (positive periods in seconds; code 0 is PGA and code -1 is PGV).
    pga_rule : ``"code_row"`` or ``"shortest_row"``
        ``"code_row"``: PGA is the row coded 0 (None when absent). ``"shortest_row"``: the table has no coded rows
        and PGA is its shortest-period row (report 2013/08 for I14).

    Returns
    -------
    CoefficientTable
        Positive-period rows sorted by period, PGA and PGV rows split off.

    Raises
    ------
    eqhazard.testing.provenance.UnverifiedReference
        If the leaf is not VERIFIED or its data file does not match the registered sha256.
    ValueError
        For a header that is duplicated, of the wrong length, or different from ``columns``; for a second PGA or
        PGV row, any other non-positive code, a duplicate period, or fewer than two positive-period rows.
    """
    provenance = _provenance()
    ref = provenance.reference(key)
    path, digest = _leaf_file(provenance, key)
    data = np.atleast_2d(np.asarray(ref.value, dtype=float))
    _check_columns(key, _header_columns(path, key), columns, data.shape[1])
    if period_column not in columns:
        raise ValueError(f"{key}: period column {period_column!r} is not among the columns")
    if pga_rule not in ("code_row", "shortest_row"):
        raise ValueError(f"{key}: pga_rule must be 'code_row' or 'shortest_row', got {pga_rule!r}")
    codes = data[:, columns.index(period_column)]
    pga_rows = data[codes == _PGA_CODE]
    pgv_rows = data[codes == _PGV_CODE]
    unknown = codes[(codes <= 0) & (codes != _PGA_CODE) & (codes != _PGV_CODE)]
    if unknown.size:
        raise ValueError(f"{key}: unknown period code(s) {unknown.tolist()} (only 0 for PGA and -1 for PGV are coded)")
    if pga_rows.shape[0] > 1:
        raise ValueError(f"{key}: {pga_rows.shape[0]} PGA rows (code 0); exactly one is allowed")
    if pgv_rows.shape[0] > 1:
        raise ValueError(f"{key}: {pgv_rows.shape[0]} PGV rows (code -1); exactly one is allowed")
    if pga_rule == "shortest_row" and (pga_rows.shape[0] or pgv_rows.shape[0]):
        raise ValueError(f"{key}: pga_rule='shortest_row' forbids coded rows")
    positive = data[codes > 0]
    positive = positive[np.argsort(positive[:, columns.index(period_column)], kind="stable")]
    periods = positive[:, columns.index(period_column)]
    if periods.shape[0] < 2:
        raise ValueError(f"{key}: need at least two positive-period rows, found {periods.shape[0]}")
    if np.any(np.diff(periods) <= 0):
        raise ValueError(f"{key}: duplicate period {periods[np.argmax(np.diff(periods) <= 0)]} s")
    if pga_rule == "shortest_row":
        pga: Float[Array, " col"] | None = jnp.asarray(positive[0])
    else:
        pga = jnp.asarray(pga_rows[0]) if pga_rows.shape[0] else None
    pgv = jnp.asarray(pgv_rows[0]) if pgv_rows.shape[0] else None
    return CoefficientTable(
        periods=jnp.asarray(periods),
        rows=jnp.asarray(positive),
        pga=pga,
        pgv=pgv,
        columns=columns,
        key=key,
        sha256=digest,
        pga_rule=pga_rule,
    )


def load_rows(key: str, columns: tuple[str, ...]) -> Float[Array, "row col"]:
    """Load a VERIFIED multi-row leaf as an array in file order, header compared exactly (R23).

    For a printed table whose rows are not periods (for example Kaklamanos et al. 2011 Table 2, one row per NGA
    model), so ``load_table`` (period rows, sorted) does not apply and ``load_constants`` (one row) refuses it.

    Parameters
    ----------
    key : str
        Registry key of a leaf with a ``data`` CSV.
    columns : tuple of str
        The caller's column names: must equal the ``# columns:`` header exactly (names, order, count).

    Returns
    -------
    Array of shape ``(row, col)``
        The data rows in file order (missing cells are NaN).

    Raises
    ------
    eqhazard.testing.provenance.UnverifiedReference
        If the leaf is not VERIFIED or its sha256 does not match.
    ValueError
        For a header that is duplicated, of the wrong length or different from ``columns``.
    """
    provenance = _provenance()
    ref = provenance.reference(key)
    path, _ = _leaf_file(provenance, key)
    data = np.atleast_2d(np.asarray(ref.value, dtype=float))
    _check_columns(key, _header_columns(path, key), columns, data.shape[1])
    return jnp.asarray(data)


def load_constants(key: str, names: tuple[str, ...]) -> dict[str, float]:
    """Load a VERIFIED one-row constants leaf as ``{name: value}`` (2.3, D7, D9).

    Parameters
    ----------
    key : str
        Registry key of a leaf whose CSV holds exactly one data row (the model constants).
    names : tuple of str
        The module's ``CONSTANTS``: must equal the ``# columns:`` header exactly (names, order, count).

    Returns
    -------
    dict of str to float
        One entry per constant, in the order of ``names``.

    Raises
    ------
    eqhazard.testing.provenance.UnverifiedReference
        If the leaf is not VERIFIED or its sha256 does not match.
    ValueError
        For a header different from ``names`` or a leaf with more than one data row.
    """
    provenance = _provenance()
    ref = provenance.reference(key)
    path, _ = _leaf_file(provenance, key)
    data = np.atleast_2d(np.asarray(ref.value, dtype=float))
    if data.shape[0] != 1:
        raise ValueError(f"{key}: a constants leaf holds exactly one data row, found {data.shape[0]}")
    _check_columns(key, _header_columns(path, key), names, data.shape[1])
    return {name: float(v) for name, v in zip(names, data[0].tolist(), strict=True)}


# Validity items in the leaf header (``<item>_min``, ``<item>_max``) and the input each one limits (R2, D10).
_VALIDITY_INPUT = {"M": "magnitude", "Rrup": "rrup", "Rjb": "rjb", "Vs30": "vs30", "T": "period"}


def validity_from_registry(key: str, names: tuple[str, ...], units: tuple[str, ...]) -> tuple[ValidityRange, ...]:
    """Build ``ModelMetadata.validity`` from a validity leaf; ``()`` while the leaf is not VERIFIED (R2).

    The leaf holds one row with columns ``<item>_min`` and ``<item>_max`` (D10: only limits the source states).
    A missing side (nan) becomes an infinite bound; an item with both sides missing is omitted. The item name
    ``M``, ``Rrup``, ``Rjb``, ``Vs30`` or ``T`` becomes the input name ``magnitude``, ``rrup``, ``rjb``, ``vs30``
    or ``period`` (``check_static_inputs`` reads these); other names are kept.

    Parameters
    ----------
    key : str
        Registry key of the validity leaf.
    names : tuple of str
        Items to read, in the order of the module's ``VALIDITY_NAMES``.
    units : tuple of str
        Units of each item (same length as ``names``).

    Returns
    -------
    tuple of ValidityRange
        Empty when ``reference(key)`` raises ``UnverifiedReference`` (unverified, sha mismatch or absent leaf); a
        model with empty validity refuses to predict.

    Raises
    ------
    ValueError
        For ``names`` and ``units`` of different length, an item with no column, or ``lo > hi``.
    """
    from eqhazard.testing.provenance import UnverifiedReference

    if len(names) != len(units):
        raise ValueError(f"{key}: one unit per item is required, got {len(names)} names and {len(units)} units")
    provenance = _provenance()
    try:
        ref = provenance.reference(key)
    except UnverifiedReference:
        return ()
    path, _ = _leaf_file(provenance, key)
    header = _header_columns(path, key)
    data = np.atleast_2d(np.asarray(ref.value, dtype=float))
    _check_columns(key, header, header, data.shape[1])
    out: list[ValidityRange] = []
    for name, unit in zip(names, units, strict=True):
        bounds: list[float] = []
        for side in ("min", "max"):
            column = f"{name}_{side}"
            if column not in header:
                raise ValueError(f"{key}: no column {column!r} in the header {header}")
            bounds.append(float(data[0, header.index(column)]))
        lo, hi = bounds
        if np.isnan(lo) and np.isnan(hi):
            continue
        out.append(
            ValidityRange(
                _VALIDITY_INPUT.get(name, name),
                -np.inf if np.isnan(lo) else lo,
                np.inf if np.isnan(hi) else hi,
                unit,
            )
        )
    return tuple(out)


# ---------------------------------------------------------------------------------------------------------
# Input checks (R2; rules/hazard.md: out-of-range static input raises ValueError, traced input uses error_if)
# ---------------------------------------------------------------------------------------------------------
_IM_KINDS = ("SA", "PGA", "PGV")
_REQUIRED_OWNER = {
    "ry0": "rupture",
    "zhyp": "rupture",
    "rx": "rupture",
    "z1p0": "site",
    "z2p5": "site",
    "vs30_measured": "site",
}
# validity item name (see ``validity_from_registry``) -> (owner, field) of the checked array
_VALIDITY_FIELD = {
    "magnitude": ("rupture", "magnitude"),
    "rrup": ("rupture", "rrup"),
    "rjb": ("rupture", "rjb"),
    "vs30": ("site", "vs30"),
    "period": ("im", "periods"),
}


def _checked_values(
    item: ValidityRange, rupture: RuptureContext, site: SiteContext, im: IMSpec
) -> tuple[Array, tuple[str, str]] | None:
    """Return the array a validity item limits and its (owner, field); None when the IM kind skips the item."""
    if item.name not in _VALIDITY_FIELD:
        raise ValueError(f"validity item {item.name!r} names no input; expected one of {tuple(_VALIDITY_FIELD)}")
    owner, field = _VALIDITY_FIELD[item.name]
    if item.name == "period" and im.kind != "SA":
        return None  # PGA and PGV carry no oscillator period
    return getattr({"rupture": rupture, "site": site, "im": im}[owner], field), (owner, field)


def _outside(item: ValidityRange, values: Array) -> Bool[Array, "..."]:
    """Return True where ``values`` leave ``[lo, hi]`` (NaN counts as outside); a period of 0 (PGA) is exempt."""
    bad = ~((values >= item.lo) & (values <= item.hi))
    return bad & (values > 0) if item.name == "period" else bad


def check_static_inputs(
    metadata: ModelMetadata,
    rupture: RuptureContext,
    site: SiteContext,
    im: IMSpec,
    *,
    required: tuple[str, ...],
) -> None:
    """Raise ``ValueError`` for concrete inputs a model cannot accept (R2).

    Checks, in order: validity is not empty (an UNVERIFIED leaf refuses to predict), the IM is RotD50 of kind
    SA, PGA or PGV, every name in ``required`` is not None, and every concrete array lies inside its
    ``ValidityRange`` (traced arrays are skipped here; see ``flag_traced_inputs``).

    Parameters
    ----------
    metadata : ModelMetadata
        Model metadata; ``validity`` names the limited inputs.
    rupture, site, im : RuptureContext, SiteContext, IMSpec
        The ``predict`` arguments.
    required : tuple of str
        Optional inputs (``ry0``, ``zhyp``, ``rx``, ``z1p0``, ``z2p5``, ``vs30_measured``) the model cannot do
        without; each missing one is named in the error.

    Raises
    ------
    ValueError
        With the model key, the input name and its bounds.
    """
    key = metadata.key
    if not metadata.validity:
        raise ValueError(f"{key} UNVERIFIED: the validity leaf is not VERIFIED, so the model refuses to predict")
    if im.component != "RotD50":
        raise ValueError(f"{key}: only the RotD50 component is defined, got {im.component!r}")
    if im.kind not in _IM_KINDS:
        raise ValueError(f"{key}: unsupported IM kind {im.kind!r}; expected one of {_IM_KINDS}")
    missing = []
    for name in required:
        if name not in _REQUIRED_OWNER:
            raise ValueError(f"{key}: unknown required input {name!r}; expected one of {tuple(_REQUIRED_OWNER)}")
        if getattr(rupture if _REQUIRED_OWNER[name] == "rupture" else site, name) is None:
            missing.append(name)
    if missing:
        raise ValueError(f"{key} requires {', '.join(missing)}, which are None")
    for item in metadata.validity:
        picked = _checked_values(item, rupture, site, im)
        if picked is None or isinstance(picked[0], Tracer):
            continue
        values = np.asarray(picked[0])
        bad = np.asarray(_outside(item, jnp.asarray(values)))
        if bad.any():
            raise ValueError(
                f"{key}: {item.name} outside [{item.lo}, {item.hi}] {item.units}: "
                f"min {np.min(values)}, max {np.max(values)} (nan counts as outside)"
            )


def flag_traced_inputs(
    metadata: ModelMetadata, rupture: RuptureContext, site: SiteContext, im: IMSpec
) -> tuple[RuptureContext, SiteContext, IMSpec]:
    """Attach ``eqx.error_if`` range checks to every traced validity input and return the inputs (R2).

    Concrete arrays are returned untouched (``check_static_inputs`` raises for them). Inside ``jit`` an input
    outside its ``ValidityRange`` raises at run time, naming the input and its bounds.
    """
    owners: dict[str, Any] = {"rupture": rupture, "site": site, "im": im}
    for item in metadata.validity:
        picked = _checked_values(item, rupture, site, im)
        if picked is None or not isinstance(picked[0], Tracer):
            continue
        (values, (owner, field)) = picked
        checked = eqx.error_if(
            values,
            _outside(item, values),
            f"{metadata.key}: {item.name} outside [{item.lo}, {item.hi}] {item.units}",
        )
        owners[owner] = dataclasses.replace(owners[owner], **{field: checked})
    return owners["rupture"], owners["site"], owners["im"]


# ---------------------------------------------------------------------------------------------------------
# The single assembly path (S1 to S5)
# ---------------------------------------------------------------------------------------------------------
class Evaluation(eqx.Module):
    """Final. One whole-row evaluation of a model: its additive terms, tau, phi and the inputs it estimated.

    Parameters
    ----------
    terms : dict of str to Array of shape ``(scenario, period)``
        ``ln Y`` terms in g, keyed by the paper's symbols (S2).
    tau, phi : Array of shape ``(scenario, period)``
        Between-event and within-event standard deviations at the evaluated rows.
    estimated : tuple of str
        Inputs the evaluation estimated, entries ``"<input>=<reference key>:<locator>"`` (static).
    """

    terms: dict[str, Float[Array, "scenario period"]]
    tau: Float[Array, "scenario period"]
    phi: Float[Array, "scenario period"]
    estimated: tuple[str, ...] = eqx.field(static=True, default=())


EvaluateFn = Callable[[Float[Array, "period col"], RuptureContext, SiteContext, IMSpec], Evaluation]


def interpolated_evaluation(
    table: CoefficientTable, rupture: RuptureContext, site: SiteContext, im: IMSpec, evaluate: EvaluateFn
) -> Evaluation:
    """Evaluate ``evaluate`` at the rows below and above each period and mix in ln T (S5).

    Every term, tau and phi is mixed with ``interp_log_period``; the coefficient rows are never mixed. At a
    tabulated period the weight is exactly 0 or 1 and the result is the direct row evaluation, bitwise. The
    mixing is per term (linear, so equal to mixing ``ln Y``) so that the sum of the returned terms is the mean.

    Parameters
    ----------
    table : CoefficientTable
        The model's table.
    rupture, site, im : RuptureContext, SiteContext, IMSpec
        The ``predict`` arguments (``im.kind`` selects SA, PGA or PGV rows).
    evaluate : callable
        ``evaluate(coef, rupture, site, im) -> Evaluation`` for coefficient rows ``coef`` of shape
        ``(period, col)``; must return the same term names for the lower and upper rows.

    Returns
    -------
    Evaluation
        Mixed terms, tau and phi; ``estimated`` is the union of the two evaluations' entries.

    Raises
    ------
    ValueError
        For a period outside the table (see ``select_rows``) or terms that differ between the two rows.
    """
    im = dataclasses.replace(im, periods=no_period_tangent(im.periods))
    coef_lo, coef_hi, w = select_rows(table, im.periods, kind=im.kind)
    lo = evaluate(coef_lo, rupture, site, im)
    hi = lo if im.kind != "SA" else evaluate(coef_hi, rupture, site, im)
    if set(lo.terms) != set(hi.terms):
        raise ValueError(f"{table.key}: the term names differ between rows: {sorted(lo.terms)} vs {sorted(hi.terms)}")
    terms = {name: interp_log_period(lo.terms[name], hi.terms[name], w) for name in lo.terms}
    return Evaluation(
        terms,
        interp_log_period(lo.tau, hi.tau, w),
        interp_log_period(lo.phi, hi.phi, w),
        _union(lo.estimated, hi.estimated),
    )


def _union(*groups: tuple[str, ...]) -> tuple[str, ...]:
    """Return the entries of ``groups`` in first-seen order without duplicates."""
    return tuple(dict.fromkeys(entry for group in groups for entry in group))


def assemble_prediction(
    order: tuple[str, ...], evaluation: Evaluation, rupture: RuptureContext, site: SiteContext
) -> GMMPrediction:
    """Return the ``GMMPrediction`` of an interpolated evaluation (S1, S2, S3).

    ``mean_ln = sum_terms(terms, order) + ln_acceleration_shift("g", "m/s^2")``, ``sigma = total_sigma(tau, phi)``
    and ``estimated`` is the ordered union of the evaluation, rupture and site entries.
    """
    ln_y_g = sum_terms(evaluation.terms, order)
    mean_ln = ln_y_g + units.ln_acceleration_shift("g", "m/s^2")
    sigma = total_sigma(evaluation.tau, evaluation.phi)
    estimated = _union(evaluation.estimated, rupture.estimated, site.estimated)
    return GMMPrediction(mean_ln, evaluation.tau, evaluation.phi, sigma, estimated=estimated)


def model_predict(
    model: Any, rupture: RuptureContext, site: SiteContext, im: IMSpec, evaluate: EvaluateFn
) -> GMMPrediction:
    """Return ``model.predict`` for any model with one ``CoefficientTable``: the single assembly path.

    Order: static input checks (``check_static_inputs`` with ``model.REQUIRED_INPUTS``), traced input flags,
    whole-row evaluation at the bracketing rows and log-period mixing (``interpolated_evaluation`` on
    ``model.table``), then ``assemble_prediction`` with ``model.TERM_ORDER``. A model with two tables (I14)
    calls the pieces itself.

    Parameters
    ----------
    model : object
        Provides ``metadata``, ``table``, ``TERM_ORDER`` and optionally ``REQUIRED_INPUTS`` (default ``()``).
    rupture, site, im : RuptureContext, SiteContext, IMSpec
        The ``predict`` arguments.
    evaluate : callable
        See ``interpolated_evaluation``.

    Returns
    -------
    GMMPrediction
        ``mean_ln`` is ln SA in m/s^2, ``tau``, ``phi``, ``sigma`` natural-log standard deviations.
    """
    required = tuple(getattr(model, "REQUIRED_INPUTS", ()))
    check_static_inputs(model.metadata, rupture, site, im, required=required)
    rupture, site, im = flag_traced_inputs(model.metadata, rupture, site, im)
    evaluation = interpolated_evaluation(model.table, rupture, site, im, evaluate)
    return assemble_prediction(model.TERM_ORDER, evaluation, rupture, site)


# ---------------------------------------------------------------------------------------------------------
# Derivatives (S7, R5, R9)
# ---------------------------------------------------------------------------------------------------------
_DISTANCE_FIELDS = ("rjb", "rrup", "rx", "ry0")
_DERIVATIVE_WRT = ("magnitude", "rrup_path", "vs30")


def mean_ln_derivative(
    model: Any,
    rupture: RuptureContext,
    site: SiteContext,
    im: IMSpec,
    *,
    mode: ADMode,
    wrt: str,
    direction: Any,
) -> Any:
    """Return the forward or reverse derivative of ``mean_ln`` for a declared mode and a declared input (S7).

    Parameters
    ----------
    model : AbstractGroundMotionModel
        Model whose ``metadata.ad_modes`` lists the supported modes.
    rupture, site, im : RuptureContext, SiteContext, IMSpec
        The base point.
    mode : ``"jvp"`` or ``"vjp"``
        Must be in ``model.metadata.ad_modes``; any other mode raises.
    wrt : ``"magnitude"``, ``"rrup_path"`` or ``"vs30"``
        Input to differentiate. ``"rrup_path"`` moves every distance the rupture carries (``rjb``, ``rrup``,
        ``rx``, ``ry0``) together; the caller supplies the consistent tangent (R9).
    direction : Array or dict
        ``mode="jvp"``: the input tangent, an Array of shape ``(scenario,)`` (``"rrup_path"``: a dict with one
        such tangent per distance field the rupture carries). ``mode="vjp"``: the output cotangent, an Array of
        shape ``(scenario, period)``.

    Returns
    -------
    Array or dict
        ``jvp``: ``J direction``, shape ``(scenario, period)``. ``vjp``: ``J^T direction`` shaped like the input
        (``"rrup_path"``: a dict keyed like the tangent).

    Raises
    ------
    ValueError
        For an undeclared or unsupported mode, an unknown ``wrt``, or a path tangent whose keys differ from the
        rupture's distance fields. A tangent in ``im.periods`` is not offered (``no_period_tangent``).
    """
    key = model.metadata.key
    declared = sorted(model.metadata.ad_modes)
    if mode not in model.metadata.ad_modes:
        raise ValueError(f"{key}: AD mode {mode!r} is not declared; declared modes are {declared}")
    if mode not in ("jvp", "vjp"):
        raise ValueError(f"{key}: mean_ln_derivative serves 'jvp' and 'vjp', not {mode!r}")
    if wrt not in _DERIVATIVE_WRT:
        raise ValueError(f"{key}: wrt must be one of {_DERIVATIVE_WRT}, got {wrt!r}")
    if wrt == "magnitude":
        x0: Any = rupture.magnitude

        def rebuild(x: Any) -> tuple[RuptureContext, SiteContext]:
            return dataclasses.replace(rupture, magnitude=x), site

    elif wrt == "vs30":
        x0 = site.vs30

        def rebuild(x: Any) -> tuple[RuptureContext, SiteContext]:
            return rupture, dataclasses.replace(site, vs30=x)

    else:
        x0 = {k: getattr(rupture, k) for k in _DISTANCE_FIELDS if getattr(rupture, k) is not None}
        if mode == "jvp" and (not isinstance(direction, dict) or set(direction) != set(x0)):
            raise ValueError(f"{key}: the rrup_path direction must be a dict with keys {sorted(x0)}")

        def rebuild(x: Any) -> tuple[RuptureContext, SiteContext]:
            return dataclasses.replace(rupture, **x), site

    def mean_ln(x: Any) -> Float[Array, "scenario period"]:
        r, s = rebuild(x)
        return model.predict(r, s, im).mean_ln

    if mode == "jvp":
        return jax.jvp(mean_ln, (x0,), (direction,))[1]
    _, pullback = jax.vjp(mean_ln, x0)
    return pullback(direction)[0]
