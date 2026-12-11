"""Column matching between our coefficient tables and pygmm 0.9.1's ``COEFF`` record arrays (rule-6 helpers).

Names are matched after lower-casing and removing non-alphanumerics (``VLIN`` ~ ``v_lin``, ``c1a`` ~ ``c_1a``); the
``ALIAS`` entries map the remaining registry names to pygmm's names where the two sources spell a symbol differently
(a naming map, not a value). Registry columns with no pygmm counterpart are reported as unmatched, never hidden.
pygmm's ``COEFF`` is pygmm's published data; it is read here only to compare cells, never by library code.
"""

import dataclasses
import re
from typing import Any

import jax.numpy as jnp
import numpy as np

from eqhazard.gmm.base import CoefficientTable
from eqhazard.testing.tolerances import roundoff_atol

ALIAS: dict[str, dict[str, str]] = {
    "cy14": {
        "cg1": "c_gamma1",
        "cg2": "c_gamma2",
        "cg3": "c_gamma3",
        "f1": "phi_1",
        "f2": "phi_2",
        "f3": "phi_3",
        "f4": "phi_4",
        "f5": "phi_5",
        "f6": "phi_6",
        "t1": "tau_1",
        "t2": "tau_2",
        "s1": "sigma_1",
        "s2": "sigma_2",
        "s3": "sigma_3",
        "s2JP": "sigma_2jp",
        "f1Jp": "phi_1jp",
        "f5JP": "phi_5jp",
        "f6JP": "phi_6jp",
    },
    "bssa14": {
        "Rref_km": "R_ref",
        "h_km": "h",
        "Dc3_globalCATW": "dc_3global",
        "Dc3_ChinaTurkey": "dc_3ct",
        "Dc3_ItalyJapan": "dc_3ij",
        "Vc_m_per_s": "V_c",
        "Vref_m_per_s": "V_ref",
        "f6_1_per_km": "f_6",
        "R1_km": "R_1",
        "R2_km": "R_2",
        "DfR": "dphi_R",
        "DfV": "dphi_V",
        "V1_m_per_s": "V_1",
        "V2_m_per_s": "V_2",
        "t1": "tau_1",
        "t2": "tau_2",
    },
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def pygmm_period_column(coeff: Any) -> str:
    return "period" if "period" in coeff.dtype.names else coeff.dtype.names[0]


def match_columns(k: str, columns: tuple[str, ...], coeff: Any) -> tuple[dict[str, str], list[str]]:
    """Return ``({our column: pygmm column}, [unmatched our columns])`` (the period column is excluded)."""
    pyg = {_norm(n): n for n in coeff.dtype.names}
    alias = ALIAS.get(k, {})
    matched: dict[str, str] = {}
    unmatched: list[str] = []
    for c in columns[1:]:
        target = pyg.get(_norm(alias.get(c, c)))
        if target is None:
            unmatched.append(c)
        else:
            matched[c] = target
    return matched, unmatched


def pygmm_value(coeff: Any, column: str, period_code: float) -> float | None:
    """Return pygmm's value of ``column`` at the period (0 = PGA, -1 = PGV); None if pygmm has no such row."""
    periods = np.asarray(coeff[pygmm_period_column(coeff)], float)
    idx = np.flatnonzero(np.abs(periods - period_code) <= roundoff_atol(2, max(1.0, abs(period_code)), "float64"))
    return float(coeff[column][idx[0]]) if idx.size == 1 else None


def inject_pygmm_columns(k: str, table: CoefficientTable, coeff: Any) -> CoefficientTable:
    """Return ``table`` with every matched column replaced by pygmm's value at the same period (rows, PGA, PGV)."""
    matched, _ = match_columns(k, table.columns, coeff)
    rows = np.array(table.rows)
    pga = None if table.pga is None else np.array(table.pga)
    pgv = None if table.pgv is None else np.array(table.pgv)
    for ours, theirs in matched.items():
        j = table.columns.index(ours)
        for i, t in enumerate(np.asarray(table.periods)):
            v = pygmm_value(coeff, theirs, float(t))
            if v is not None:
                rows[i, j] = v
        if pga is not None and (v := pygmm_value(coeff, theirs, 0.0)) is not None:
            pga[j] = v
        if pgv is not None and (v := pygmm_value(coeff, theirs, -1.0)) is not None:
            pgv[j] = v
    return dataclasses.replace(
        table,
        rows=jnp.asarray(rows),
        pga=None if pga is None else jnp.asarray(pga),
        pgv=None if pgv is None else jnp.asarray(pgv),
    )
