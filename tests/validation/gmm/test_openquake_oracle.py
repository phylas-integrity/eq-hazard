"""P03-C04: agreement of the five GMMs with OpenQuake hazardlib on grid 4.1 (contract phase-03 5.4).

Markers: ``validation`` and ``oracle`` (needs the Docker OpenQuake oracle). Reference keys read: the five model
containers. The test reads only ``artifacts/oracle/gmm_ngaw2.csv`` written by ``scripts/oracle/run_openquake.sh
gmm_ngaw2`` (case ``scripts/oracle/cases/gmm_ngaw2``); no OpenQuake object crosses. OpenQuake is AGPL-3.0 (Docker only).

Law, as in ``test_pygmm_oracle.py``: ``|ln Y_ours - ln Y_oq|`` and ``|sigma_ours - sigma_oq|`` are within
``roundoff_atol(16 n_terms + 64, sum |terms|, float64)``, or the (model, geometry, IM, z mode) is in
``EXPLAINED_OQ`` with a cause id in docs/decisions/references.md and a confirming test. ``EXPLAINED_OQ`` is EMPTY:
no OpenQuake run exists yet (no Docker and no pinned digest in the build environment), so nothing is explained; any
difference found by the first run is a finding, not a tolerance to widen. Points outside our validity must raise; the
oracle value there is logged only.

The test FAILS (it is not skipped) while ``artifacts/oracle/gmm_ngaw2.csv`` is missing: the message names the command.
"""

import csv
import pathlib

import _oracle as O
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core import units
from eqhazard.core.interfaces import IMSpec
from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import roundoff_atol

pytestmark = [pytest.mark.validation, pytest.mark.oracle, *reference_marks(*O.KEYS)]

ROOT = pathlib.Path(__file__).resolve().parents[3]
OQ_CSV = ROOT / "artifacts" / "oracle" / "gmm_ngaw2.csv"
INPUTS = ROOT / "scripts" / "oracle" / "cases" / "gmm_ngaw2" / "inputs.csv"
SHIFT = units.ln_acceleration_shift("g", "m/s^2")
# (model, geometry or None, z mode or None, period or None) -> cause id; empty until a first run exists
EXPLAINED_OQ: dict[tuple[str, str | None, str | None, float | None], str] = {}


def _oq_rows() -> dict[tuple[int, str, float], dict[str, str]]:
    if not OQ_CSV.exists():
        pytest.fail(
            f"{OQ_CSV} does not exist: run `python scripts/oracle/cases/gmm_ngaw2/make_inputs.py && "
            "scripts/oracle/run_openquake.sh gmm_ngaw2` (needs Docker and the pinned digest in docs/decisions/deps.md)"
        )
    with OQ_CSV.open(newline="") as fh:
        return {(int(r["id"]), r["gsim"], float(r["period"])): r for r in csv.DictReader(fh)}


@pytest.mark.parametrize("k", O.KEYS)
def test_openquake_agreement(k):
    """Our ln Y (g) and sigma equal OpenQuake's within round-off on grid 4.1, or the difference is EXPLAINED_OQ."""
    oq = _oq_rows()
    model = O.model_of(k)
    with INPUTS.open(newline="") as fh:
        inputs = list(csv.DictReader(fh))
    grid = {(p["geometry"], p["magnitude"], p["target_rrup"], p["vs30"]): p for p in O.grid_points()}
    unexplained, compared, outside = [], 0, 0
    for z_mode in ("explicit", "none"):
        for geometry in O.GEOMETRIES:
            rows = [r for r in inputs if r["z_mode"] == z_mode and r["geometry"] == geometry]
            pts = [grid[(geometry, float(r["mag"]), float(r["rrup"]), float(r["vs30"]))] for r in rows]
            ok = [i for i, p in enumerate(pts) if not any(O.outside_validity(model, p, t) for t in O.IM_PERIODS)]
            for i, p in enumerate(pts):
                if i not in ok:
                    outside += 1
                    with pytest.raises(ValueError, match="outside"):
                        O.ours(model, [p], O.IM_PERIODS, explicit_z=z_mode == "explicit")
            if not ok:
                continue
            sel = [pts[i] for i in ok]
            pred = O.ours(model, sel, O.IM_PERIODS, explicit_z=z_mode == "explicit")
            rupture, site = O.contexts(sel, explicit_z=z_mode == "explicit")
            terms = model.terms(rupture, site, IMSpec(periods=jnp.asarray(O.IM_PERIODS), damping=jnp.asarray(0.05)))
            scale = np.asarray(sum(jnp.abs(t) for t in terms.values()))
            n_ops = 16 * len(terms) + 64
            for a, i in enumerate(ok):
                for j, t in enumerate(O.IM_PERIODS):
                    row = oq[(int(rows[i]["id"]), k, float(t))]
                    if row["status"] != "ok":
                        unexplained.append((rows[i]["id"], t, row["status"]))
                        continue
                    atol = roundoff_atol(n_ops, float(scale[a, j]), "float64")
                    d_y = float(pred.mean_ln[a, j]) - SHIFT - float(row["mean_ln_g"])
                    d_s = float(pred.sigma[a, j]) - float(row["sigma_total"])
                    compared += 1
                    if (abs(d_y) > atol or abs(d_s) > atol) and not any(
                        key[0] == k and key[1] in (None, geometry) and key[2] in (None, z_mode) and key[3] in (None, t)
                        for key in EXPLAINED_OQ
                    ):
                        unexplained.append((rows[i]["id"], t, d_y, d_s))
    assert compared > 0
    assert not unexplained, (
        f"{k}: {len(unexplained)} differences with no cause, first: {unexplained[:5]} (outside: {outside})"
    )
