"""Band machinery for the developers' check values (contract phase-03 5.2, R13). Test-side helpers, no reference value.

The printed coefficient tables carry a finite number of digits, so a model evaluated with them reproduces a printed
check value only to the first-order propagation of that rounding. Per check value ``i``::

    band_i = h(y_i) / y_i + sum_j |d ln Y_i / d c_j| h(c_j) + roundoff_atol(16 n_terms, sum |terms|, dtype)

``h(x)`` is half a unit in the last printed digit, read from the CELL TEXT of the data file (never from the parsed
float), and ``d ln Y / d c_j`` is the ``jax.grad`` of ``mean_ln`` with respect to the table leaf (all rows, the PGA
and PGV rows included). The first part is in ln space because the checks are printed as Y.
"""

import dataclasses
import pathlib
import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from eqhazard.gmm.base import CoefficientTable
from eqhazard.testing import provenance

_NUMBER = re.compile(r"^\s*[-+]?(\d+\.?\d*|\.\d+)([eE]([-+]?\d+))?\s*$")


def half_unit(text: str) -> float:
    """Return half a unit in the last printed digit of the number written in ``text`` (``nan``/empty give 0)."""
    m = _NUMBER.match(text)
    if m is None:
        return 0.0
    mantissa = text.strip().lower().split("e")[0].lstrip("+-")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    exponent = int(m.group(3)) if m.group(3) else 0
    return 0.5 * 10.0 ** (exponent - decimals)


def leaf_text_rows(key: str) -> list[list[str]]:
    """Return the data rows of the leaf ``key`` as lists of cell texts, in file order (comment lines dropped)."""
    node: Any = provenance._load()  # pyright: ignore[reportPrivateUsage]
    for part in key.split("."):
        node = node[part]
    path: pathlib.Path = provenance.PKG / "references" / node["data"]
    rows = [
        [c.strip() for c in line.split(",")]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return rows


def table_half_units(table: CoefficientTable) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return ``h(c)`` for ``table.rows``, ``table.pga`` and ``table.pgv`` from the cell texts of ``table.key``.

    The rows are split and ordered exactly as ``load_table`` does (positive periods sorted by period, stable; the
    row coded 0 is PGA, the row coded -1 is PGV; for the ``shortest_row`` rule PGA is the first positive row).
    """
    texts = leaf_text_rows(table.key)
    h = np.array([[half_unit(c) for c in row] for row in texts])
    values = np.array([[float(c) for c in row] for row in texts])
    codes = values[:, 0]  # the period column is the first one in every coefficient leaf
    pos = np.flatnonzero(codes > 0)
    pos = pos[np.argsort(codes[pos], kind="stable")]
    pga = h[codes == 0][0] if np.any(codes == 0) else (h[pos[0]] if table.pga_rule == "shortest_row" else None)
    pgv = h[codes == -1][0] if np.any(codes == -1) else None
    return h[pos], pga, pgv


def _tables(model: Any) -> dict[str, CoefficientTable]:
    return {
        f.name: getattr(model, f.name)
        for f in dataclasses.fields(model)
        if isinstance(getattr(model, f.name), CoefficientTable)
    }


def with_tables(model: Any, replaced: dict[str, CoefficientTable]) -> Any:
    """Return ``model`` with the named table fields replaced."""
    return dataclasses.replace(model, **replaced)


def coefficient_sensitivity_band(model: Any, mean_ln_fn: Any) -> tuple[float, dict[str, tuple[Any, Any, Any]]]:
    """Return ``sum_j |d mean_ln / d c_j| h(c_j)`` and the gradients ``(rows, pga, pgv)`` per table field.

    ``mean_ln_fn(model)`` returns the scalar ``mean_ln`` of one scenario and period. The gradient is taken with
    respect to every table leaf (rows, PGA, PGV); the half units come from the cell texts.
    """
    tables = _tables(model)

    def f(arrays: dict[str, tuple[Any, Any, Any]]) -> Any:
        rebuilt = {
            n: dataclasses.replace(t, rows=arrays[n][0], pga=arrays[n][1], pgv=arrays[n][2]) for n, t in tables.items()
        }
        return mean_ln_fn(with_tables(model, rebuilt))

    arrays = {n: (t.rows, t.pga, t.pgv) for n, t in tables.items()}
    grads = jax.grad(f)(arrays)
    total = 0.0
    for name, table in tables.items():
        for g, h in zip(grads[name], table_half_units(table), strict=True):
            if g is not None and h is not None:
                total += float(np.sum(np.abs(np.asarray(g)) * h))
    return total, grads


def shifted_by_half_units(model: Any, grads: dict[str, tuple[Any, Any, Any]], t: float = 1.0) -> Any:
    """Return ``model`` with every coefficient (rows, PGA, PGV) moved by ``t h(c) sign(d lnY / dc)``."""
    replaced: dict[str, CoefficientTable] = {}
    for name, table in _tables(model).items():
        h_rows, h_pga, h_pgv = table_half_units(table)
        g_rows, g_pga, g_pgv = grads[name]
        replaced[name] = dataclasses.replace(
            table,
            rows=table.rows + t * jnp.asarray(h_rows * np.sign(np.asarray(g_rows))),
            pga=None if table.pga is None else table.pga + t * jnp.asarray(h_pga * np.sign(np.asarray(g_pga))),
            pgv=None if table.pgv is None else table.pgv + t * jnp.asarray(h_pgv * np.sign(np.asarray(g_pgv))),
        )
    return with_tables(model, replaced)
