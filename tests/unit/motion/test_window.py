"""Unit tests of ``eqhazard.motion.window`` (criterion P01-C01, W2 part; contract equation E4).

Laws checked: the cosine-taper weights of E4 rebuilt independently with ``math.cos``, exact selection by ``TimeWindow``
and ``ZeroPad`` on hand cases, dtype preservation, jit, eager and vmap agreement on a batched record with NaN padding,
static and traced validation, exact zeros on padding with the documented ``n_valid`` rules, provenance through
``combine``. No reference key.
"""

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core.interfaces import Motion
from eqhazard.motion.provenance import Provenance, combine
from eqhazard.motion.window import CosineTaper, TimeWindow, ZeroPad, cosine_taper_weights
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

CAP = 512
NV = (512, 300, 17)
DT = 0.01
TAG = Provenance.SYNTHETIC_STOCHASTIC


def _batched(dtype: type = np.float64) -> Motion:
    """Batched Motion (3, 2, 512), n_valid (512, 300, 17), NaN padding."""
    rng = np.random.default_rng(0)
    acc = rng.normal(size=(3, 2, CAP))
    nv = np.asarray(NV)
    acc[np.broadcast_to(np.arange(CAP)[None, None, :] >= nv[:, None, None], acc.shape)] = np.nan
    return Motion.create(
        jnp.asarray(acc.astype(dtype)),
        DT,
        provenance=TAG,
        source="analytic:test",
        n_valid=jnp.asarray(nv, dtype=jnp.int32),
        components=("H1", "H2"),
        config_hash="h0",
    )


def _row(values: list[float], n_valid: int) -> Motion:
    """Single-component record holding ``values`` (padding included); the first ``n_valid`` samples are valid."""
    return Motion.create(
        jnp.asarray([values]),
        DT,
        provenance=TAG,
        source="analytic:hand",
        n_valid=jnp.asarray(n_valid, dtype=jnp.int32),
    )


def _agree(t: CosineTaper | TimeWindow | ZeroPad, label: str) -> None:
    """jit, eager and vmap over records agree at round-off (n_ops = time + 16) on the batched record."""
    m = _batched()
    eager = t(m)
    jitted = eqx.filter_jit(t)(m)

    def one(acc, n_valid):
        rec = Motion.create(
            acc, m.dt, provenance=m.provenance, source=m.source, n_valid=n_valid, components=m.components
        )
        return t(rec).acc

    mapped = jax.vmap(one)(m.acc, m.n_valid)
    assert bool(jnp.all(jnp.isfinite(eager.acc)))
    assert jitted.acc.shape == eager.acc.shape == mapped.shape
    assert bool(jnp.array_equal(jitted.n_valid, eager.n_valid))
    assert_array_roundoff(jitted.acc, eager.acc, n_ops=CAP + 16, dtype=m.acc.dtype, label=f"{label} jit vs eager")
    assert_array_roundoff(mapped, eager.acc, n_ops=CAP + 16, dtype=m.acc.dtype, label=f"{label} vmap vs eager")


def _padding_zero_and_metadata(t: CosineTaper | TimeWindow | ZeroPad, key: str) -> Motion:
    m = _batched()
    out = t(m)
    mask = np.asarray(out.mask)[:, None, :]
    assert bool(np.all(np.asarray(out.acc)[np.broadcast_to(~mask, out.acc.shape)] == 0.0))
    assert out.dt == m.dt
    assert out.components == m.components
    assert out.units == m.units
    assert out.provenance is combine(m.provenance)
    assert out.source == f"{m.source}|{key}"
    assert out.config_hash == m.config_hash
    for tag in Provenance:
        assert t(dataclasses.replace(m, provenance=tag)).provenance is tag
    return out


# ---------------------------------------------------------------------------------------------------------
# CosineTaper
# ---------------------------------------------------------------------------------------------------------
def test_cosine_taper_hand_case(request):
    """E4 rebuilt with ``math.cos``: ramps at both ends, ones between, zeros on padding; a record is multiplied by w."""
    n_start, n_end, n, cap = 4, 3, 12, 15
    expected = np.zeros(cap)
    expected[:n] = 1.0
    for k in range(n_start):
        expected[k] = 0.5 * (1.0 - math.cos(math.pi * k / n_start))
    for j in range(n_end):
        expected[n - 1 - j] = 0.5 * (1.0 - math.cos(math.pi * j / n_end))
    w = cosine_taper_weights(jnp.asarray(n, dtype=jnp.int32), cap, n_start, n_end, jnp.float64)
    assert_array_roundoff(w, expected, n_ops=16, dtype=np.float64, label=f"{request.node.name} weights")
    assert float(w[0]) == 0.0
    assert float(w[n - 1]) == 0.0
    assert float(w[n_start]) == 1.0
    values = [float(v) for v in np.linspace(1.0, 2.0, cap)]
    out = CosineTaper(n_start=n_start, n_end=n_end)(_row(values, n))
    assert_array_roundoff(
        out.acc[0], expected * np.asarray(values), n_ops=16, dtype=np.float64, label=f"{request.node.name} output"
    )
    # zero-length ramps are the identity on the valid region
    same = CosineTaper(n_start=0, n_end=0)(_row(values, n))
    assert_array_roundoff(
        same.acc[0, :n], np.asarray(values[:n]), n_ops=16, dtype=np.float64, label=f"{request.node.name} identity"
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cosine_taper_dtype_preserved(dtype):
    """float32 stays float32 and float64 stays float64."""
    m = _batched(dtype=dtype)
    assert CosineTaper(n_start=8, n_end=8)(m).acc.dtype == dtype
    assert cosine_taper_weights(m.n_valid, CAP, 8, 8, dtype).dtype == dtype


def test_cosine_taper_jit_eager_vmap_agree(request):
    """jit, eager and vmap agree on (3, 2, 512) with NaN padding."""
    _agree(CosineTaper(n_start=8, n_end=8), request.node.name)


def test_cosine_taper_invalid_config_raises():
    """Negative or non-integer ramps raise at construction; n_start + n_end > n_valid raises at call (traced check)."""
    with pytest.raises(ValueError, match="n_start"):
        CosineTaper(n_start=-1, n_end=0)
    with pytest.raises(ValueError, match="n_start"):
        CosineTaper(n_start=0, n_end=-2)
    with pytest.raises(TypeError):
        CosineTaper(n_start=1.5, n_end=0)  # pyright: ignore[reportArgumentType]  # why: runtime guard test
    with pytest.raises(Exception, match="n_start"):
        CosineTaper(n_start=10, n_end=10)(_batched())  # n_valid = 17 < 20 for the last record
    CosineTaper(n_start=9, n_end=8)(_batched())  # exactly n_valid = 17: allowed


def test_cosine_taper_padding_zero_and_n_valid():
    """Padding exactly 0, n_valid unchanged, provenance by combine, source step recorded."""
    m = _batched()
    out = _padding_zero_and_metadata(CosineTaper(n_start=8, n_end=8), "motion.window.cosine_taper")
    assert bool(jnp.array_equal(out.n_valid, m.n_valid))


# ---------------------------------------------------------------------------------------------------------
# TimeWindow
# ---------------------------------------------------------------------------------------------------------
def test_time_window_hand_case():
    """Samples start .. start + length - 1 are kept; n_valid' = clip(n_valid - start, 0, length)."""
    values = [float(v) for v in range(10)]
    out = TimeWindow(start=2, length=5)(_row(values, 8))
    assert out.acc.shape == (1, 5)
    assert np.array_equal(np.asarray(out.acc[0]), np.asarray([2.0, 3.0, 4.0, 5.0, 6.0]))
    assert int(out.n_valid) == 5
    cut = TimeWindow(start=6, length=4)(_row(values, 8))
    assert np.array_equal(np.asarray(cut.acc[0]), np.asarray([6.0, 7.0, 0.0, 0.0]))
    assert int(cut.n_valid) == 2
    beyond = TimeWindow(start=9, length=1)(_row(values, 8))
    assert np.array_equal(np.asarray(beyond.acc[0]), np.asarray([0.0]))
    assert int(beyond.n_valid) == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_time_window_dtype_preserved(dtype):
    """float32 stays float32 and float64 stays float64; n_valid keeps its integer dtype."""
    m = _batched(dtype=dtype)
    out = TimeWindow(start=5, length=100)(m)
    assert out.acc.dtype == dtype
    assert out.n_valid.dtype == m.n_valid.dtype


def test_time_window_jit_eager_vmap_agree(request):
    """jit, eager and vmap agree on (3, 2, 512) with NaN padding."""
    _agree(TimeWindow(start=5, length=100), request.node.name)


def test_time_window_invalid_config_raises():
    """Start < 0, length < 1, non-integers raise at construction; start + length > capacity raises at call."""
    with pytest.raises(ValueError, match="start"):
        TimeWindow(start=-1, length=4)
    with pytest.raises(ValueError, match="length"):
        TimeWindow(start=0, length=0)
    with pytest.raises(TypeError):
        TimeWindow(start=0.5, length=4)  # pyright: ignore[reportArgumentType]  # why: runtime guard test
    with pytest.raises(ValueError, match="capacity"):
        TimeWindow(start=500, length=13)(_batched())
    with pytest.raises(ValueError, match="capacity"):
        eqx.filter_jit(TimeWindow(start=500, length=13))(_batched())
    TimeWindow(start=500, length=12)(_batched())


def test_time_window_padding_zero_and_n_valid():
    """Padding exactly 0; n_valid' = clip(n_valid - start, 0, length) per record (100, 100, 12)."""
    out = _padding_zero_and_metadata(TimeWindow(start=5, length=100), "motion.window.time_window")
    assert out.acc.shape == (3, 2, 100)
    assert np.array_equal(np.asarray(out.n_valid), np.asarray([100, 100, 12]))


# ---------------------------------------------------------------------------------------------------------
# ZeroPad
# ---------------------------------------------------------------------------------------------------------
def test_zero_pad_hand_case():
    """Before zeros are prepended, after zeros appended after the valid samples; garbage padding is discarded."""
    out = ZeroPad(before=2, after=1)(_row([1.0, 2.0, 3.0, 99.0, 99.0], 3))
    assert out.acc.shape == (1, 8)
    assert np.array_equal(np.asarray(out.acc[0]), np.asarray([0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0]))
    assert int(out.n_valid) == 6
    same = ZeroPad(before=0, after=0)(_row([1.0, 2.0, 3.0, 99.0], 3))
    assert np.array_equal(np.asarray(same.acc[0]), np.asarray([1.0, 2.0, 3.0, 0.0]))
    assert int(same.n_valid) == 3


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_pad_dtype_preserved(dtype):
    """float32 stays float32 and float64 stays float64; n_valid keeps its integer dtype."""
    m = _batched(dtype=dtype)
    out = ZeroPad(before=3, after=5)(m)
    assert out.acc.dtype == dtype
    assert out.n_valid.dtype == m.n_valid.dtype


def test_zero_pad_jit_eager_vmap_agree(request):
    """jit, eager and vmap agree on (3, 2, 512) with NaN padding."""
    _agree(ZeroPad(before=3, after=5), request.node.name)


def test_zero_pad_invalid_config_raises():
    """Negative or non-integer pad lengths raise at construction."""
    with pytest.raises(ValueError, match="before"):
        ZeroPad(before=-1, after=0)
    with pytest.raises(ValueError, match="before"):
        ZeroPad(before=0, after=-1)
    with pytest.raises(TypeError):
        ZeroPad(before=1.5, after=0)  # pyright: ignore[reportArgumentType]  # why: runtime guard test
    ZeroPad(before=0, after=0)


def test_zero_pad_padding_zero_and_n_valid(request):
    """Capacity grows by before + after, n_valid by the same; valid samples are shifted by ``before`` unchanged."""
    m = _batched()
    out = _padding_zero_and_metadata(ZeroPad(before=3, after=5), "motion.window.zero_pad")
    assert out.acc.shape == (3, 2, CAP + 8)
    assert np.array_equal(np.asarray(out.n_valid), np.asarray(NV) + 8)
    for b, n in enumerate(NV):
        assert_roundoff(
            float(jnp.max(jnp.abs(out.acc[b, :, 3 : 3 + n] - m.acc[b, :, :n]))),
            scale=float(jnp.max(jnp.abs(m.acc[b, :, :n]))),
            n_ops=2,
            dtype=np.float64,
            label=f"{request.node.name} shifted samples b={b}",
        )
