"""Rule-6 cell comparison of the registry coefficient tables with pygmm 0.9.1's published ``COEFF`` (contract 5.3).

Reference keys read: the five model containers (through the model constructors). For every column that has a pygmm
counterpart (``_tables.match_columns``: names matched after lower-casing, plus a naming map) and every tabulated period
and the PGA and PGV rows, the cell is compared; every difference is logged to ``artifacts/gmm/table_vs_pygmm_<k>.csv``
and classified:

* ``noise``: at most ``roundoff_atol(2, |c|)``: the stored cell carries floating-point representation noise (for
  example ``0.6649999999999999`` for the printed ``0.665``), not a different number;
* ``digits``: within half a unit of the last printed digit of OUR cell text: pygmm carries more digits;
* otherwise the cell must be listed in ``EXPLAINED_CELLS`` with a cause id recorded in docs/decisions/references.md.

The registry columns with no pygmm counterpart are asserted equal to ``UNMATCHED`` (a listed, not a hidden, gap).
Oracle comparison only: pygmm is not a reference (rule 4).
"""

import csv
import pathlib
import re

import _checks
import _oracle as O
import _tables
import numpy as np
import pytest

from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import roundoff_atol

pytestmark = [pytest.mark.validation, *reference_marks(*O.KEYS)]

ROOT = pathlib.Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "artifacts" / "gmm"

# registry columns with no pygmm column (period columns excluded); names are the registry's
UNMATCHED = {
    "ask14": ("a16", "s1", "s2", "s1_known_vs", "s2_known_vs", "s5_Japan_Phi", "s6_Japan_Phi"),
    "bssa14": ("f1_2", "f2"),
    "cb14": ("c", "n", "f1", "f2", "t1", "t2", "flnAF", "fC", "rlnPGA_lnY"),
    "cy14": ("gJp-It", "gWn"),
    "i14": ("xi",),
}
# (model, column, period) -> cause id: cells that differ beyond the printed digits of our table
EXPLAINED_CELLS = {
    ("bssa14", "f4", 0.03): "bssa14_table_digits",
    ("bssa14", "f4", 0.05): "bssa14_table_digits",
    ("bssa14", "f4", 0.075): "bssa14_table_digits",
    ("bssa14", "f4", 0.5): "bssa14_table_digits",
    ("bssa14", "f4", 1.5): "bssa14_table_digits",
    ("cy14", "s2", -1.0): "cy14_table_digits",
}


def _tables_of(model):
    if hasattr(model, "table"):
        return [("table", model.table)]
    return [("small", model.table_small), ("large", model.table_large)]


def _pygmm_coeff(k, name):
    import pygmm

    coeff = getattr(pygmm, O.PYGMM_CLASS[k]).COEFF
    return coeff[name] if isinstance(coeff, dict) else coeff


def _classify(ours, theirs, half):
    if ours == theirs:
        return "equal"
    if abs(ours - theirs) <= roundoff_atol(2, abs(theirs), "float64"):
        return "noise"
    if abs(ours - theirs) <= half:
        return "digits"
    return "beyond"


@pytest.mark.parametrize("k", O.KEYS)
def test_table_cells_vs_pygmm(k):
    """Every cell with a pygmm counterpart is equal, noise, within the printed digits, or an EXPLAINED cell."""
    model = O.model_of(k)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    out = ARTIFACTS / f"table_vs_pygmm_{k}.csv"
    rows, beyond, unmatched_seen, compared = [], set(), set(), 0
    for name, table in _tables_of(model):
        coeff = _pygmm_coeff(k, name)
        matched, unmatched = _tables.match_columns(k, table.columns, coeff)
        unmatched_seen.update(unmatched)
        h_rows, h_pga, h_pgv = _checks.table_half_units(table)
        for ours, theirs in matched.items():
            j = table.columns.index(ours)
            cells = [(float(t), float(table.rows[i, j]), float(h_rows[i, j])) for i, t in enumerate(table.periods)]
            if table.pga is not None and table.pga_rule == "code_row" and h_pga is not None:
                cells.append((0.0, float(table.pga[j]), float(h_pga[j])))
            if table.pgv is not None and h_pgv is not None:
                cells.append((-1.0, float(table.pgv[j]), float(h_pgv[j])))
            for period, mine, half in cells:
                value = _tables.pygmm_value(coeff, theirs, period)
                if value is None:
                    continue
                if np.isnan(mine) and np.isnan(value):
                    continue
                compared += 1
                kind = _classify(mine, value, half)
                if kind != "equal":
                    rows.append([name, ours, period, mine, value, mine - value, half, kind])
                if kind == "beyond":
                    beyond.add((k, ours, period))
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["table", "column", "period", "ours", "pygmm", "difference", "half_unit", "class"])
        w.writerows(rows)
    assert compared > 0
    assert tuple(sorted(unmatched_seen)) == tuple(sorted(UNMATCHED[k])), "unmatched columns changed"
    listed = {key for key in EXPLAINED_CELLS if key[0] == k}
    assert beyond == listed, f"cells beyond the printed digits {sorted(beyond ^ listed)} differ from EXPLAINED_CELLS"
    text = (ROOT / "docs" / "decisions" / "references.md").read_text(encoding="utf-8")
    for key in listed:
        assert re.search(rf"\b{EXPLAINED_CELLS[key]}\b", text)


def test_pygmm_has_no_baker_jayaram_correlation():
    """Pygmm 0.9.1 ships no Baker and Jayaram (2008) correlation model, so ``test_bj08_pygmm.py`` has no oracle to read.

    Observation, asserted so a later pygmm that adds one is noticed: no public attribute of ``pygmm`` and no module name
    in the package mentions correlation or Baker. The BJ08 cross-check therefore stays with the paper's own constants
    (``tests/verification/gmm/test_bj08.py``) and the OpenQuake oracle (``test_openquake_oracle.py``).
    """
    import pkgutil

    import pygmm

    names = [n.lower() for n in dir(pygmm)] + [m.name.lower() for m in pkgutil.iter_modules(pygmm.__path__)]
    assert not [n for n in names if "baker" in n or "correl" in n]
