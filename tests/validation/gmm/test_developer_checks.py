"""P03-C02: the five GMMs reproduce the NGA-West2 developers' printed check values (contract phase-03 5.2, R13).

Reference keys read: ``ngaw2_developer_checks`` (and the model container ``<k>``). The check table of the developers
does not exist in the registry: ``ngaw2_developer_checks`` is UNVERIFIED (value nan, no data file; DECISIONS-03 D1,
BLOCKERS.md: no open check table exists, and recalculating the locked workbook would produce oracle outputs, not
check values, R15). The test is therefore ``reference_blocked`` and fails by design at ``reference(...)`` until a
check table is transcribed and verified; it is written, not skipped.

Assumed layout of the future leaf ``ngaw2_developer_checks.<k>`` (one CSV per model, names compared exactly by the
conductor when it is written): columns ``period_s`` (0 = PGA), ``magnitude``, ``rake``, ``dip``, ``ztor``, ``width``,
``rjb``, ``rrup``, ``rx``, ``ry0``, ``zhyp``, ``vs30``, ``vs30_measured``, ``z1p0``, ``z2p5`` (``nan`` where the
developers' sheet left it to the model default) and ``y_g`` (the printed median in g); optional ``sigma_ln``.

Law: ``ln Y_model - ln Y_printed`` is within ``band_i = h(y_i) / y_i + sum_j |d ln Y_i / d c_j| h(c_j) +
roundoff_atol(16 n_terms, sum |terms|, dtype)`` (the rounding of the printed value, first-order propagation of the
rounding of the printed coefficients, floating-point round-off); each part is logged. A second check shifts every
coefficient by ``+h(c_j) sign(d/dc_j)`` and requires the shifted model to stay within ``2 band_i`` of the printed value
(linearization holds). Band half-units are read from the cell text (``_checks.half_unit``).
"""

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from _checks import coefficient_sensitivity_band, half_unit, leaf_text_rows, shifted_by_half_units

from eqhazard import registry
from eqhazard.core import units
from eqhazard.core.interfaces import IMSpec, RuptureContext, SiteContext
from eqhazard.testing.provenance import UnverifiedReference, reference
from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import assert_within_band, roundoff_atol

KEYS = ("ask14", "bssa14", "cb14", "cy14", "i14")
CHECKS = "ngaw2_developer_checks"
_COLUMNS = (
    "period_s",
    "magnitude",
    "rake",
    "dip",
    "ztor",
    "width",
    "rjb",
    "rrup",
    "rx",
    "ry0",
    "zhyp",
    "vs30",
    "vs30_measured",
    "z1p0",
    "z2p5",
    "y_g",
)


def _row_ids(k: str) -> list[int]:
    """Return the row numbers of the check table of model ``k``; one placeholder row while the leaf is blocked."""
    try:
        reference(f"{CHECKS}.{k}")
    except UnverifiedReference:
        return [0]
    return list(range(len(leaf_text_rows(f"{CHECKS}.{k}"))))


def _cases() -> list[Any]:
    out = []
    for k in KEYS:
        marks = reference_marks(CHECKS, k)
        out.extend(pytest.param(k, i, id=f"{k}-{i}", marks=marks) for i in _row_ids(k))
    return out


def _opt(x: float) -> jnp.ndarray | None:
    return None if np.isnan(x) else jnp.asarray([x])


@pytest.mark.validation
@pytest.mark.parametrize(("k", "row"), _cases())
def test_developer_check_values(k, row):
    """Model ln Y at the printed scenario is within the derived band of the printed check value (R13).

    Equations: the model's own (``eqhazard.gmm.<k>``); reference keys ``ngaw2_developer_checks`` and ``<k>``.
    """
    ref = reference(f"{CHECKS}.{k}")  # raises UnverifiedReference while the check table is not VERIFIED
    texts = leaf_text_rows(f"{CHECKS}.{k}")[row]
    values = np.atleast_2d(np.asarray(ref.value))[row]
    cell = dict(zip(_COLUMNS, values.tolist(), strict=False))
    entry = next(e for e in registry.select(family="gmm") if e.metadata.key == f"gmm.ngaw2.{k}")
    model = entry.factory()
    rupture = RuptureContext(
        magnitude=jnp.asarray([cell["magnitude"]]),
        rake=jnp.asarray([cell["rake"]]),
        dip=jnp.asarray([cell["dip"]]),
        ztor=jnp.asarray([cell["ztor"]]),
        width=jnp.asarray([cell["width"]]),
        rjb=jnp.asarray([cell["rjb"]]),
        rrup=jnp.asarray([cell["rrup"]]),
        rx=jnp.asarray([cell["rx"]]),
        ry0=_opt(cell["ry0"]),
        zhyp=_opt(cell["zhyp"]),
    )
    site = SiteContext(
        vs30=jnp.asarray([cell["vs30"]]),
        z1p0=_opt(cell["z1p0"]),
        z2p5=_opt(cell["z2p5"]),
        vs30_measured=jnp.asarray([bool(cell["vs30_measured"])]),
    )
    im = IMSpec(periods=jnp.asarray([cell["period_s"]]), damping=jnp.asarray(0.05))
    shift = units.ln_acceleration_shift("g", "m/s^2")

    def ln_y_g(m):
        return m.predict(rupture, site, im).mean_ln[0, 0] - shift

    value = float(ln_y_g(model))
    y_text = texts[_COLUMNS.index("y_g")]
    printed = cell["y_g"]
    printed_part = half_unit(y_text) / printed
    sens_part, grads = coefficient_sensitivity_band(model, ln_y_g)
    terms = model.terms(rupture, site, im)
    n_terms = len(terms)
    scale = float(sum(jnp.sum(jnp.abs(t)) for t in terms.values()))
    round_part = roundoff_atol(16 * n_terms, scale, "float64")
    band = printed_part + sens_part + round_part
    print(f"{k} row {row}: printed {printed_part:.3e} + coefficients {sens_part:.3e} + roundoff {round_part:.3e}")
    assert_within_band(
        value, ref=float(np.log(printed)), band=band, label=f"{k} check row {row}", band_kind=ref.band_kind
    )
    shifted = float(ln_y_g(shifted_by_half_units(model, grads)))
    assert abs(shifted - np.log(printed)) <= 2 * band, f"{k} row {row}: linearization of the band fails"
