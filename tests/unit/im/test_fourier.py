"""Unit tests of ``eqhazard.im.fourier`` (contract phase-02, E16 to E18). No reference key is read.

Laws: E16 (rectangle-rule Fourier transform ``X_k = dt sum_n a_n exp(-2 pi i k n / N)``, zero padded to ``N``).
Every expected value is rebuilt here from the equation with an explicit NumPy DFT matrix, not from ``numpy.fft``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.core import units
from eqhazard.im import _common
from eqhazard.im.fourier import (
    SmoothedFAS,
    fourier_amplitude,
    fourier_transform,
    konno_ohmachi_smooth,
    konno_ohmachi_weights,
)
from eqhazard.testing.motions import harmonic
from eqhazard.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

DT = 0.01


def _dft_reference(acc: np.ndarray, dt: float, n_fft: int) -> np.ndarray:
    """E16 as written: explicit matrix sum over the zero-padded record, O(N^2)."""
    padded = np.zeros((*acc.shape[:-1], n_fft))
    padded[..., : acc.shape[-1]] = acc
    k = np.arange(n_fft)[:, None]
    n = np.arange(n_fft)[None, :]
    return dt * np.einsum("...n,kn->...k", padded, np.exp(-2j * np.pi * k * n / n_fft))


@pytest.mark.parametrize("n_fft", [32, 64])
def test_fourier_transform_matches_e16_matrix_sum(n_fft):
    """E16: two-sided length-N transform, zero padded, scaled by dt; leading batch and component axes kept."""
    rng = np.random.default_rng(3)
    acc = rng.standard_normal((2, 3, 24))
    out = fourier_transform(jnp.asarray(acc), DT, n_fft)
    ref = _dft_reference(acc, DT, n_fft)
    assert out.shape == (2, 3, n_fft)
    assert_array_roundoff(np.real(out), np.real(ref), n_ops=n_fft + 16, dtype=np.float64, label=f"E16 real N={n_fft}")
    assert_array_roundoff(np.imag(out), np.imag(ref), n_ops=n_fft + 16, dtype=np.float64, label=f"E16 imag N={n_fft}")


def test_fourier_transform_rejects_short_n_fft():
    """n_fft below the record capacity is refused (the record would be truncated)."""
    with pytest.raises(ValueError, match="n_fft"):
        fourier_transform(jnp.zeros((1, 40)), DT, 32)


def test_fourier_amplitude_ignores_nan_padding_and_matches_shorter_record():
    """Samples at index >= n_valid are masked (NaN cannot leak); the result equals that of the truncated record."""
    rng = np.random.default_rng(5)
    valid = rng.standard_normal((2, 20))
    padded = np.concatenate([valid, np.full((2, 12), np.nan)], axis=-1)
    f, fas = fourier_amplitude(jnp.asarray(padded), jnp.asarray(20), DT, 64)
    ref = np.abs(_dft_reference(valid, DT, 64))[..., :33]
    assert f.shape == (33,)
    assert fas.shape == (2, 33)
    assert bool(jnp.all(jnp.isfinite(fas)))
    assert_array_roundoff(fas, ref, n_ops=64 + 16, dtype=np.float64, label="FAS NaN-padded vs truncated")
    assert_array_roundoff(f, np.arange(33) / (64 * DT), n_ops=4, dtype=np.float64, label="FAS frequency axis")


def test_fourier_amplitude_batches_use_their_own_n_valid():
    """Each record of a batch is cut at its own ``n_valid``."""
    rng = np.random.default_rng(6)
    acc = rng.standard_normal((2, 1, 30))
    n_valid = np.asarray([12, 30])
    _, fas = fourier_amplitude(jnp.asarray(acc), jnp.asarray(n_valid), DT, 32)
    for i in range(2):
        ref = np.abs(_dft_reference(acc[i, :, : n_valid[i]], DT, 32))[..., :17]
        assert_array_roundoff(fas[i], ref, n_ops=32 + 16, dtype=np.float64, label=f"FAS batch record {i}")


def test_konno_ohmachi_weights_shape_zero_bin_and_center():
    """E17: shape ``(center, freq)``, weight 0 in the ``f = 0`` column, ``W = 1`` at ``f = f_c``, values in [0, 1]."""
    freqs = jnp.asarray([0.0, 0.5, 1.0, 2.0, 4.0])
    centers = jnp.asarray([1.0, 2.0])
    w = np.asarray(konno_ohmachi_weights(freqs, centers, 20.0))
    assert w.shape == (2, 5)
    assert np.all(w[:, 0] == 0.0)
    assert w[0, 2] == 1.0
    assert w[1, 3] == 1.0
    assert np.all((w >= 0.0) & (w <= 1.0))


def test_konno_ohmachi_weights_gradient_is_finite_at_zero_bin_and_center():
    """The window is differentiable in ``f_c`` and ``b`` at ``f = f_c`` and the ``f = 0`` bin never makes NaN."""
    freqs = jnp.asarray([0.0, 1.0, 2.0])

    def total(f_c, b):
        return jnp.sum(konno_ohmachi_weights(freqs, f_c[None], b))

    g = jax.grad(total, argnums=(0, 1))(jnp.asarray(1.0), jnp.asarray(25.0))
    assert all(bool(jnp.isfinite(x)) for x in g)


def test_konno_ohmachi_smooth_is_linear_in_the_spectrum():
    """``S(alpha x + beta y) = alpha S(x) + beta S(y)`` (E17, weights independent of the spectrum)."""
    rng = np.random.default_rng(8)
    freqs = jnp.arange(65) / (128 * DT)
    centers = jnp.asarray([0.9, 3.3, 20.0])
    x = jnp.asarray(rng.random((2, 65)))
    y = jnp.asarray(rng.random((2, 65)))
    lhs = konno_ohmachi_smooth(freqs, 2.0 * x - 0.5 * y, centers, 30.0)
    rhs = 2.0 * konno_ohmachi_smooth(freqs, x, centers, 30.0) - 0.5 * konno_ohmachi_smooth(freqs, y, centers, 30.0)
    assert lhs.shape == (2, 3)
    assert_array_roundoff(lhs, rhs, n_ops=2 * 65 + 16, dtype=np.float64, label="KO linearity")


KEY = "im.fourier.konno_ohmachi"


def test_smoothed_fas_is_registered_with_declared_modes():
    """The class registers under its contract key in the im family with the declared AD modes and invariants."""
    entry = registry.get(KEY)
    meta = entry.metadata
    assert meta is SmoothedFAS.metadata
    assert meta.family == "im"
    assert meta.ad_modes == frozenset({"jvp", "vjp"})
    assert meta.invariants == frozenset({"amplitude_linearity", "time_shift_invariance", "parseval"})
    assert isinstance(entry.factory(), SmoothedFAS)
    assert set(entry.smoke_case()) == set(meta.invariants)


def test_smoothed_fas_matches_the_functional_chain_and_layout():
    """Entries are ``FAS_KO:<comp>`` per period at ``f_c = 1 / T`` in m/s, degree 1, component-major then period."""
    motion, periods, damping = _common.smoke_pair()
    im = SmoothedFAS(n_fft=1024, bandwidth=30.0)
    out = im(motion, periods=periods, damping=damping)
    freqs, fas = fourier_amplitude(motion.acc, motion.n_valid, motion.dt, 1024)
    expected = konno_ohmachi_smooth(freqs, fas, 1.0 / periods, 30.0).reshape(-1)
    assert out.names == tuple(f"FAS_KO:{c}" for c in motion.components for _ in range(4))
    assert out.units == (units.VELOCITY_UNITS[0],) * 8
    assert out.degrees == (1,) * 8
    assert_array_roundoff(
        out.periods, np.tile(np.asarray(periods), 2), n_ops=4, dtype=np.float64, label="FAS_KO periods"
    )
    assert_array_roundoff(out.values, expected, n_ops=1024 + 16, dtype=np.float64, label="FAS_KO values")


def test_smoothed_fas_ignores_damping_and_nan_padding():
    """Damping does not enter; NaN in the padding cannot leak into the entries."""
    motion, periods, _ = _common.smoke_pair()
    im = SmoothedFAS(n_fft=1024, bandwidth=30.0)
    short = harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=200)
    dirty = short.__class__.create(
        short.acc.at[..., 150:].set(jnp.nan),
        0.01,
        provenance=short.provenance,
        source=short.source,
        n_valid=jnp.asarray(150),
    )
    clean = short.__class__.create(
        short.acc.at[..., 150:].set(0.0),
        0.01,
        provenance=short.provenance,
        source=short.source,
        n_valid=jnp.asarray(150),
    )
    a = im(dirty, periods=periods, damping=0.05)
    b = im(clean, periods=periods, damping=0.3)
    assert bool(jnp.all(jnp.isfinite(a.values)))
    assert_array_roundoff(a.values, b.values, n_ops=1024 + 16, dtype=np.float64, label="FAS_KO NaN padding")
    assert im(motion, periods=periods, damping=0.01).values.shape == (8,)


def test_smoothed_fas_validation():
    """Static design errors raise ValueError; centers beyond Nyquist or non-positive periods raise at call time."""
    with pytest.raises(ValueError, match="bandwidth"):
        SmoothedFAS(n_fft=1024, bandwidth=0.0)
    motion, periods, damping = _common.smoke_pair()
    with pytest.raises(ValueError, match="n_fft"):
        SmoothedFAS(n_fft=512, bandwidth=30.0)(motion, periods=periods, damping=damping)
    im = SmoothedFAS(n_fft=1024, bandwidth=30.0)
    with pytest.raises(Exception, match="period"):
        im(motion, periods=jnp.asarray([0.0, 1.0]), damping=damping)
    with pytest.raises(Exception, match="period"):
        im(motion, periods=jnp.asarray([0.01, 1.0]), damping=damping)  # 100 Hz > Nyquist 50 Hz
    bad = motion.__class__.create(motion.acc, 0.01, provenance=motion.provenance, source=motion.source, units="g")
    with pytest.raises(ValueError, match="m/s"):
        im(bad, periods=periods, damping=damping)
