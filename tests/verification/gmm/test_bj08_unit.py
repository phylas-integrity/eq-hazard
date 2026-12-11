"""Shape, broadcasting, dtype and jit behaviour of ``BakerJayaram2008`` (contract phase-03 5.6, moved from unit).

Reference key: baker_jayaram2008 (periods and constants come from the leaf through ``load_constants``).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.gmm.base import load_constants
from eqhazard.gmm.correlation.bj08 import CONSTANTS, BakerJayaram2008
from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import assert_roundoff

pytestmark = [pytest.mark.verification, *reference_marks("baker_jayaram2008")]

KEY = "baker_jayaram2008"


def _periods(n: int) -> np.ndarray:
    c = load_constants(KEY, CONSTANTS)
    return np.geomspace(c["valid_period_min"], c["valid_period_max"], n)


def test_rho_shape_and_broadcasting():
    """``rho`` broadcasts its two periods; ``matrix`` is square in the period count (eq. 6)."""
    model = BakerJayaram2008.from_registry()
    t = jnp.asarray(_periods(7))
    assert model.rho(t[3], t[5]).shape == ()
    assert model.rho(t[:, None], t[None, :]).shape == (7, 7)
    assert model.rho(t[:, None], t[2]).shape == (7, 1)
    assert model.rho(t, t[::-1]).shape == (7,)
    assert model.matrix(t).shape == (7, 7)
    expected = model.rho(t[:, None], t[None, :])
    assert np.array_equal(np.asarray(model.matrix(t)), np.asarray(expected))


def test_rho_dtype_follows_input_and_float32_agrees():
    """float32 in gives float32 out and agrees with float64 to ``gamma_64`` float32 (one exp, log, sqrt, cos, cos)."""
    model = BakerJayaram2008.from_registry()
    t64 = _periods(40)[1:-1]  # float32 rounds the printed limits themselves just outside [0.01, 10]
    r64 = np.asarray(model.matrix(jnp.asarray(t64, dtype=jnp.float64)))
    r32 = model.matrix(jnp.asarray(t64, dtype=jnp.float32))
    assert r32.dtype == jnp.float32
    assert r64.dtype == np.float64
    # same float32-rounded periods in float64, so the defect is the evaluation error alone
    r_ref = np.asarray(model.matrix(jnp.asarray(np.asarray(jnp.asarray(t64, dtype=jnp.float32)), dtype=jnp.float64)))
    defect = float(np.max(np.abs(np.asarray(r32, dtype=np.float64) - r_ref)))
    assert_roundoff(defect, scale=1.0, n_ops=64, dtype=np.float32, label="bj08 float32 vs float64")


def test_rho_jit_matches_eager():
    """``jit`` (model as an argument and closed over) equals eager evaluation to round-off."""
    model = BakerJayaram2008.from_registry()
    t = jnp.asarray(_periods(30))
    eager = np.asarray(model.matrix(t))
    jitted = np.asarray(eqx.filter_jit(lambda m, x: m.matrix(x))(model, t))
    closed = np.asarray(jax.jit(model.matrix)(t))
    assert_roundoff(float(np.max(np.abs(jitted - eager))), scale=1.0, n_ops=8, dtype=np.float64, label="bj08 jit arg")
    assert_roundoff(
        float(np.max(np.abs(closed - eager))), scale=1.0, n_ops=8, dtype=np.float64, label="bj08 jit closure"
    )


def test_rho_rejects_periods_outside_validity():
    """Periods outside the printed range (p. 305) raise ``ValueError`` (concrete) or an Equinox error (traced)."""
    c = load_constants(KEY, CONSTANTS)
    model = BakerJayaram2008.from_registry()
    lo, hi = c["valid_period_min"], c["valid_period_max"]
    inside = jnp.asarray(0.5 * (lo + hi))
    model.rho(jnp.asarray(lo), jnp.asarray(hi))  # both limits are inside
    for bad in (np.nextafter(lo, 0.0), np.nextafter(hi, np.inf), np.nan):
        with pytest.raises(ValueError, match="period"):
            model.rho(jnp.asarray(bad), inside)
        with pytest.raises(ValueError, match="period"):
            model.rho(inside, jnp.asarray(bad))
    with pytest.raises(ValueError, match="period"):
        model.matrix(jnp.asarray([lo, hi * 2.0]))
    traced = eqx.filter_jit(lambda m, a, b: m.rho(a, b))
    with pytest.raises(Exception, match="period"):
        traced(model, jnp.asarray(hi * 2.0), inside)
