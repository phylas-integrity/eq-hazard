"""Unit tests of ``eqhazard.motion.baseline`` (criterion P01-C01, W2 part; contract equation E2).

Laws checked: the Legendre-QR least-squares polynomial trend of E2 on a hand-computable case, dtype preservation,
jit, eager and vmap agreement on a batched record with NaN padding, static and traced validation, exact zeros on
padding with ``n_valid`` unchanged, provenance through ``combine``. No reference key.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core.interfaces import Motion
from eqhazard.motion.baseline import PolynomialBaseline, polynomial_trend
from eqhazard.motion.provenance import Provenance, combine
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

CAP = 512
NV = (512, 300, 17)
DT = 0.01


def _batched(seed: int = 0, dtype: type = np.float64) -> Motion:
    """Batched Motion (3, 2, 512), n_valid (512, 300, 17), NaN padding."""
    rng = np.random.default_rng(seed)
    acc = rng.normal(size=(3, 2, CAP))
    nv = np.asarray(NV)
    acc[np.broadcast_to(np.arange(CAP)[None, None, :] >= nv[:, None, None], acc.shape)] = np.nan
    return Motion.create(
        jnp.asarray(acc.astype(dtype)),
        DT,
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:test",
        n_valid=jnp.asarray(nv, dtype=jnp.int32),
        components=("H1", "H2"),
        config_hash="h0",
    )


def _single(values: list[float], n_valid: int | None = None, capacity: int | None = None) -> Motion:
    n = len(values) if capacity is None else capacity
    acc = np.zeros((1, n))
    acc[0, : len(values)] = values
    return Motion.create(
        jnp.asarray(acc),
        DT,
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:hand",
        n_valid=jnp.asarray(len(values) if n_valid is None else n_valid, dtype=jnp.int32),
    )


def test_polynomial_baseline_hand_case(request):
    """E2 on three samples: degree 0 removes the mean; degree 1 of x^2 on x = -1, 0, 1 removes the mean 2/3."""
    out0 = PolynomialBaseline(degree=0)(_single([1.0, 2.0, 3.0, 4.0]))
    assert_array_roundoff(
        out0.acc[0], np.asarray([-1.5, -0.5, 0.5, 1.5]), n_ops=16, dtype=np.float64, label=f"{request.node.name} mean"
    )
    out1 = PolynomialBaseline(degree=1)(_single([1.0, 0.0, 1.0]))
    third = 1.0 / 3.0
    assert_array_roundoff(
        out1.acc[0],
        np.asarray([third, -2.0 * third, third]),
        n_ops=16,
        dtype=np.float64,
        label=f"{request.node.name} x^2 degree 1",
    )
    # a line is removed exactly; degree 1 on two samples is an exact interpolation
    out2 = PolynomialBaseline(degree=1)(_single([5.0, 7.0]))
    assert_roundoff(
        float(jnp.max(jnp.abs(out2.acc[0]))),
        scale=7.0,
        n_ops=16,
        dtype=np.float64,
        label=f"{request.node.name} two points",
    )


def test_polynomial_trend_is_projection_of_masked_input(request):
    """The trend ignores NaN padding and equals the masked least-squares polynomial fit of E2 (NumPy cross-check)."""
    m = _batched()
    trend = polynomial_trend(m.acc, m.n_valid, 2)
    assert trend.shape == m.acc.shape
    assert bool(jnp.all(jnp.isfinite(trend)))
    # independent NumPy least squares on the valid samples with x_k of E2
    for b, n in enumerate(NV):
        x = 2.0 * np.arange(n) / (n - 1) - 1.0
        v = np.polynomial.legendre.legvander(x, 2)
        for c in range(2):
            coef, *_ = np.linalg.lstsq(v, np.asarray(m.acc[b, c, :n]), rcond=None)
            assert_array_roundoff(
                np.asarray(trend[b, c, :n]),
                v @ coef,
                n_ops=4 * 3 * n,
                dtype=np.float64,
                label=f"{request.node.name} b={b} c={c} n={n}",
            )
        assert bool(jnp.all(trend[b, :, n:] == 0.0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_polynomial_baseline_dtype_preserved(dtype):
    """float32 stays float32 and float64 stays float64 through the trend and the transform."""
    m = _batched(dtype=dtype)
    assert PolynomialBaseline(degree=2)(m).acc.dtype == dtype
    assert polynomial_trend(m.acc, m.n_valid, 2).dtype == dtype


def test_polynomial_baseline_jit_eager_vmap_agree(request):
    """jit, eager and vmap over records agree at round-off (n_ops = time + 16) on (3, 2, 512), NaN padding."""
    m = _batched()
    t = PolynomialBaseline(degree=2)
    eager = t(m).acc
    jitted = eqx.filter_jit(t)(m).acc

    def one(acc, n_valid):
        rec = Motion.create(
            acc, m.dt, provenance=m.provenance, source=m.source, n_valid=n_valid, components=m.components
        )
        return t(rec).acc

    mapped = jax.vmap(one)(m.acc, m.n_valid)
    assert bool(jnp.all(jnp.isfinite(eager)))
    assert_array_roundoff(jitted, eager, n_ops=CAP + 16, dtype=m.acc.dtype, label=f"{request.node.name} jit vs eager")
    assert_array_roundoff(mapped, eager, n_ops=CAP + 16, dtype=m.acc.dtype, label=f"{request.node.name} vmap vs eager")


def test_polynomial_baseline_invalid_config_raises():
    """Degree outside [0, 10], a non-integer degree, and n_valid < degree + 1 (traced check) raise."""
    for bad in (-1, 11):
        with pytest.raises(ValueError, match="degree"):
            PolynomialBaseline(degree=bad)
    with pytest.raises(ValueError, match="degree"):
        PolynomialBaseline(degree=True)
    with pytest.raises(TypeError):
        PolynomialBaseline(degree=1.5)  # pyright: ignore[reportArgumentType]  # why: runtime guard test
    PolynomialBaseline(degree=0)
    PolynomialBaseline(degree=10)
    short = _single([1.0, 2.0, 3.0, 4.0], n_valid=2, capacity=8)
    with pytest.raises(Exception, match="n_valid"):
        PolynomialBaseline(degree=2)(short)
    with pytest.raises(Exception, match="n_valid"):
        eqx.filter_jit(PolynomialBaseline(degree=2))(short)
    PolynomialBaseline(degree=1)(short)  # two samples determine a line: allowed


def test_polynomial_baseline_padding_zero_and_n_valid():
    """Padding is exactly 0 (also from NaN input); n_valid, dt, scale and names are unchanged; provenance combine."""
    m = _batched()
    out = PolynomialBaseline(degree=2)(m)
    pad = ~np.asarray(m.mask)[:, None, :] & np.ones((1, 2, 1), dtype=bool)
    assert bool(np.all(np.asarray(out.acc)[pad] == 0.0))
    assert bool(jnp.array_equal(out.n_valid, m.n_valid))
    assert out.dt == m.dt
    assert out.components == m.components
    assert out.units == m.units
    assert out.provenance is combine(m.provenance)
    assert out.source == f"{m.source}|motion.baseline.polynomial"
    assert out.config_hash == m.config_hash
    for tag in Provenance:
        assert PolynomialBaseline(degree=1)(dataclasses.replace(m, provenance=tag)).provenance is tag
