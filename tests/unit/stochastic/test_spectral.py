"""Unit tests of ``eqhazard.stochastic.spectral`` (contract phase-08 E1 to E3, E14 to E17; owner W0b).

Reference key: none read. Every number is a test design parameter (grid sizes, sample intervals, keys, windows) or a
structural integer. Every expected quantity is rebuilt here with NumPy from the cited equation, never from the library.
"""

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from eqhazard.core import interfaces as I
from eqhazard.motion.provenance import Provenance
from eqhazard.stochastic import spectral as S
from eqhazard.testing import invariants as inv
from eqhazard.testing.tolerances import (
    ToleranceError,
    assert_array_roundoff,
    assert_positive,
    assert_roundoff,
    assert_statistical,
    assert_taylor_slopes,
)

pytestmark = pytest.mark.unit

DT = 0.0125  # test design parameter [s]
N = 64  # capacity (even, structural)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_rfft_grid_is_k_over_n_dt(dtype):
    """E1: f_k = k df, df = 1 / (N dt), k = 0 .. N / 2 (``rfftfreq``), rebuilt with ``np.arange``; dtype preserved."""
    f = S.rfft_grid(N, jnp.asarray(DT, dtype))
    expected = np.arange(N // 2 + 1) / (N * DT)
    assert f.shape == (N // 2 + 1,)
    assert f.dtype == dtype
    assert_array_roundoff(f, expected, n_ops=4, dtype=dtype, label=f"E1 rfft_grid {np.dtype(dtype)}")
    assert float(f[0]) == 0.0


def test_rfft_grid_rejects_odd_capacity():
    """E1: N is even; an odd capacity is a ``ValueError`` (the Nyquist bin would not exist)."""
    with pytest.raises(ValueError, match="even"):
        S.rfft_grid(63, DT)


def _signal(n: int = N, seed: int = 3) -> np.ndarray:
    """Test design signal: a fixed pseudo-random record (NumPy generator with an explicit seed, test side only)."""
    return np.random.default_rng(seed).standard_normal(n)


def _direct_dft(a: np.ndarray, dt: float) -> np.ndarray:
    """E2 rebuilt from its definition: X_k = dt sum_n a_n exp(-2 pi i k n / N) for every k = 0 .. N - 1."""
    n = a.size
    k = np.arange(n)[:, None]
    m = np.arange(n)[None, :]
    return dt * (np.exp(-2j * np.pi * k * m / n) @ a)


def test_fourier_transform_matches_the_direct_dft_sum():
    """E2: ``fourier_transform`` equals ``dt sum_n a_n exp(-2 pi i k n / N)`` for k = 0 .. N / 2 (not doubled)."""
    a = _signal()
    x = S.fourier_transform(jnp.asarray(a), DT)
    expected = _direct_dft(a, DT)[: N // 2 + 1]
    assert x.shape == (N // 2 + 1,)
    assert_array_roundoff(
        np.abs(np.asarray(x)), np.abs(expected), n_ops=4 * N, dtype="float64", label="E2 |fourier_transform| vs DFT"
    )
    assert_array_roundoff(np.asarray(x), expected, n_ops=4 * N, dtype="float64", label="E2 fourier_transform vs DFT")


def test_fourier_transform_preserves_dtype_and_batches():
    """E2: float32 in gives complex64 out; leading batch axes are kept and each row is transformed independently."""
    a = jnp.asarray(np.stack([_signal(seed=s) for s in (1, 2, 3)]).reshape(3, N), dtype=jnp.float32)
    x = S.fourier_transform(a, jnp.asarray(DT, jnp.float32))
    assert x.dtype == jnp.complex64
    assert x.shape == (3, N // 2 + 1)
    row = S.fourier_transform(a[1], jnp.asarray(DT, jnp.float32))
    assert_array_roundoff(np.asarray(x[1]), np.asarray(row), n_ops=4 * N, dtype="float32", label="E2 batched row")


def test_two_sided_transform_matches_dft_and_one_sided_modulus():
    """E2: the two-sided transform is the full N-bin DFT; its first N / 2 + 1 bins have the one-sided moduli."""
    a = _signal()
    two = S.fourier_transform_two_sided(jnp.asarray(a), DT)
    one = S.fourier_transform(jnp.asarray(a), DT)
    assert two.shape == (N,)
    assert_array_roundoff(
        np.asarray(two), _direct_dft(a, DT), n_ops=4 * N, dtype="float64", label="E2 two-sided vs DFT"
    )
    assert_array_roundoff(
        np.abs(np.asarray(one)),
        np.abs(np.asarray(two[: N // 2 + 1])),
        n_ops=4 * N,
        dtype="float64",
        label="E2 |one-sided| = |two-sided[:N/2+1]|",
    )


@pytest.mark.parametrize("capacity", [2, 8, 64])
def test_one_sided_weights_are_one_at_dc_and_nyquist_else_two(capacity):
    """E3: c_0 = c_{N/2} = 1 and c_k = 2 otherwise; the weights sum to N (the number of two-sided bins)."""
    c = S.one_sided_weights(capacity, jnp.float64)
    expected = np.full(capacity // 2 + 1, 2.0)
    expected[0] = expected[-1] = 1.0
    assert c.shape == (capacity // 2 + 1,)
    assert c.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(c), expected)
    assert float(jnp.sum(c)) == float(capacity)
    assert S.one_sided_weights(capacity, jnp.float32).dtype == jnp.float32


def _motion() -> I.Motion:
    """Test record (SYNTHETIC_STOCHASTIC, fixed-seed noise) for the Parseval checker; a design parameter set."""
    return I.Motion.create(
        jnp.asarray(_signal())[None, :],
        DT,
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:test-noise",
        components=("H1",),
        config_hash=hashlib.sha256(b"test_spectral").hexdigest(),
    )


def _stub_entry() -> I.ModelEntry:
    return I.ModelEntry(
        I.ModelMetadata(key="stochastic.spectral", name="spectral"), factory=lambda: None, smoke_case=dict
    )


def test_energy_from_spectrum_is_parseval_with_one_sided_weights():
    """E3: ``df sum_{k=0}^{N/2} c_k |X_k|^2`` equals ``dt sum a_n^2``; rebuilt from the time record in NumPy."""
    a = _signal()
    x = S.fourier_transform(jnp.asarray(a), DT)
    e_t = DT * float(np.sum(a**2))
    e_f = float(S.energy_from_spectrum(x, N, DT))
    assert_roundoff(e_f - e_t, scale=e_t, n_ops=N + 16, dtype="float64", label="E3 energy_from_spectrum")
    batch = S.energy_from_spectrum(jnp.stack([x, 2.0 * x]), N, DT)
    assert batch.shape == (2,)
    assert_roundoff(float(batch[1]) - 4.0 * e_t, scale=4.0 * e_t, n_ops=N + 16, dtype="float64", label="E3 batched")


def test_parseval_catalog_accepts_the_two_sided_adapter_and_rejects_the_unweighted_one_sided_sum():
    """E3 against ``CATALOG["parseval"]``: the two-sided adapter passes; the one-sided transform (unweighted) fails."""
    m = _motion()
    out = inv.CATALOG["parseval"](_stub_entry(), inv.ParsevalCase(m, fft=S.fourier_transform_two_sided))
    assert out["energy_time"] > 0.0
    with pytest.raises(ToleranceError):
        inv.CATALOG["parseval"](_stub_entry(), inv.ParsevalCase(m, fft=S.fourier_transform))


def _window(n: int = N) -> np.ndarray:
    """Test design window: a skewed bump that is exactly zero on the first 5 samples and beyond 3/4 of the record."""
    t = np.arange(n) / n
    w = 7.0 * t * np.exp(-6.0 * t)
    w[:5] = 0.0
    w[(3 * n) // 4 :] = 0.0
    return w


@pytest.mark.parametrize("normalization", ["realization", "expected"])
def test_normalized_noise_spectrum_matches_the_numpy_rebuild(normalization: S.Normalization):
    """E14 and E15 rebuilt in NumPy from the same normal draws: V_k = rfft(w xi), S = sum nu^2 or sum w^2."""
    key = jax.random.key(5)
    w = _window()
    got = S.normalized_noise_spectrum(key, jnp.asarray(w), normalization)
    xi = np.asarray(jax.random.normal(key, (N,), dtype=jnp.float64))
    nu = w * xi
    s = np.sum(nu**2) if normalization == "realization" else np.sum(w**2)
    expected = np.fft.rfft(nu) / np.sqrt(s)
    assert got.shape == (N // 2 + 1,)
    assert_array_roundoff(
        np.asarray(got), expected, n_ops=4 * N, dtype="float64", label=f"E14 E15 rebuild {normalization}"
    )


def test_realization_normalization_has_unit_mean_square_over_all_two_sided_bins():
    """E15 by Parseval: (1 / N) sum_{k=0}^{N-1} |N~_k|^2 = 1 exactly, i.e. (1 / N) sum_k c_k |N~_k|^2 over one side."""
    for seed in (1, 2, 3):
        x = S.normalized_noise_spectrum(jax.random.key(seed), jnp.asarray(_window()), "realization")
        c = np.asarray(S.one_sided_weights(N, jnp.float64))
        mean_sq = float(np.sum(c * np.abs(np.asarray(x)) ** 2)) / N
        assert_roundoff(
            mean_sq - 1.0, scale=1.0, n_ops=4 * N, dtype="float64", label=f"E15 unit mean square seed {seed}"
        )


def _band_means(capacity: int, normalization: S.Normalization, n_real: int, wrong: bool = False) -> np.ndarray:
    """Per-realization means of |N~_k|^2 over DC, Nyquist and consecutive interior bands of 5 bins (n_real, n_bands)."""
    w = jnp.asarray(_window(capacity))
    keys = jax.random.split(jax.random.key(11), n_real)
    if wrong:  # deliberately wrong E15: the mean over the ONE-SIDED bins instead of the full two-sided set

        def one(k):
            xi = jax.random.normal(k, (capacity,), dtype=w.dtype)
            v = jnp.fft.rfft(w * xi)
            return v / jnp.sqrt(jnp.mean(jnp.abs(v) ** 2))
    else:

        def one(k):
            return S.normalized_noise_spectrum(k, w, normalization)

    p = np.asarray(jnp.abs(jax.vmap(one)(keys)) ** 2)
    interior = list(range(1, capacity // 2))
    bands = [p[:, [0]], p[:, [capacity // 2]]]
    bands += [p[:, interior[i : i + 5]] for i in range(0, len(interior) - 4, 5)]
    return np.stack([b.mean(axis=1) for b in bands], axis=1)


DELTA_BIAS = 0.1  # test design parameter: smallest relative bias of E|N~_k|^2 the test is built to resolve


@pytest.mark.parametrize("capacity", [16, 64])
@pytest.mark.parametrize("normalization", ["realization", "expected"])
def test_noise_spectrum_is_unbiased_in_every_band(capacity: int, normalization: S.Normalization):
    """E17: E|N~_k|^2 = 1 at every bin for both normalizations; band means over 20000 keys within 5 standard errors."""
    bands = _band_means(capacity, normalization, 20000)
    for j in range(bands.shape[1]):
        label = f"E17 {normalization} N={capacity} band {j}"
        assert_statistical(bands[:, j], target=1.0, label=label)
        se = float(bands[:, j].std(ddof=1) / np.sqrt(bands.shape[0]))
        assert_positive([DELTA_BIAS * 1.0 - 5.0 * se], scale=1.0, label=f"E31 precision guard {label}")


def test_unbiasedness_test_detects_a_one_sided_mean_normalization():
    """The E17 check can fail: normalizing by the mean over one-sided bins (not E15) biases the DC bin at N = 16."""
    bands = _band_means(16, "realization", 20000, wrong=True)
    failures = 0
    for j in range(bands.shape[1]):
        try:
            assert_statistical(bands[:, j], target=1.0, label=f"E17 wrong normalization band {j}")
        except ToleranceError:
            failures += 1
    assert failures >= 1


def test_normalized_noise_spectrum_rejects_a_zero_window_and_unknown_normalization():
    """E17 needs S > 0: an all-zero window raises (``eqx.error_if``); an unknown normalization is a ValueError."""
    with pytest.raises(Exception, match="S > 0"):  # why: eqx.error_if raises a backend-specific error type
        S.normalized_noise_spectrum(jax.random.key(0), jnp.zeros(N), "realization")
    with pytest.raises((ValueError, TypeCheckError)):  # the runtime type check and the explicit check both refuse it
        S.normalized_noise_spectrum(jax.random.key(0), jnp.asarray(_window()), "bogus")  # type: ignore[arg-type]  # why: deliberate bad literal


def test_synthesis_inverts_the_transform_for_a_unit_target():
    """E2 and E16: ``synthesize_from_target(1, fourier_transform(a))`` returns ``a`` (inverse round trip, n_ops=4N)."""
    a = _signal()
    x = S.fourier_transform(jnp.asarray(a), DT)
    back = S.synthesize_from_target(jnp.ones(N // 2 + 1), x, N, DT)
    assert back.shape == (N,)
    assert_array_roundoff(np.asarray(back), a, n_ops=4 * N, dtype="float64", label="E2 inverse round trip")


def test_synthesis_reproduces_target_times_noise_and_its_energy():
    """E16 and E3: ``dt DFT(a)_k = A_k N~_k`` and ``dt sum a^2 = df sum c_k A_k^2 |N~_k|^2``, rebuilt in NumPy."""
    f = np.asarray(S.rfft_grid(N, DT))
    target = 3.0 * f / (1.0 + (f / 4.0) ** 2) * np.exp(-0.2 * f)  # test design target [m/s], zero at DC
    noise = S.normalized_noise_spectrum(jax.random.key(9), jnp.asarray(_window()), "realization")
    a = np.asarray(S.synthesize_from_target(jnp.asarray(target), noise, N, DT))
    x = np.asarray(target) * np.asarray(noise)
    assert_array_roundoff(DT * np.fft.rfft(a), x, n_ops=4 * N, dtype="float64", label="E16 dt DFT(a) equals A N~")
    c = np.full(N // 2 + 1, 2.0)
    c[0] = c[-1] = 1.0
    e_t = DT * float(np.sum(a**2))
    e_f = float(np.sum(c * np.abs(x) ** 2)) / (N * DT)
    assert_roundoff(e_t - e_f, scale=e_f, n_ops=N + 16, dtype="float64", label="E3 on the synthesized record")


def test_synthesis_broadcasts_a_target_over_batched_noise():
    """E16: noise of shape (batch, freq) with a (freq,) target gives (batch, time); each row equals its single call."""
    keys = jax.random.split(jax.random.key(2), 3)
    w = jnp.asarray(_window())
    noise = jax.vmap(lambda k: S.normalized_noise_spectrum(k, w, "expected"))(keys)
    target = jnp.asarray(np.linspace(0.0, 1.0, N // 2 + 1))
    out = S.synthesize_from_target(target, noise, N, DT)
    assert out.shape == (3, N)
    assert_array_roundoff(
        np.asarray(out[2]),
        np.asarray(S.synthesize_from_target(target, noise[2], N, DT)),
        n_ops=4 * N,
        dtype="float64",
        label="E16 batched row",
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_every_function_preserves_dtype_and_jit_equals_eager(dtype):
    """Library code is dtype-generic: floats in give floats of the same width out; ``jax.jit`` equals eager."""
    cdtype = jnp.complex64 if dtype == jnp.float32 else jnp.complex128
    dt = jnp.asarray(DT, dtype)
    w = jnp.asarray(_window(), dtype)
    a = jnp.asarray(_signal(), dtype)
    noise = S.normalized_noise_spectrum(jax.random.key(4), w, "realization")
    target = jnp.asarray(np.linspace(0.0, 2.0, N // 2 + 1), dtype)
    syn = S.synthesize_from_target(target, noise, N, dt)
    energy = S.energy_from_spectrum(noise, N, dt)
    outs = {
        "rfft_grid": (S.rfft_grid(N, dt), dtype),
        "fourier_transform": (S.fourier_transform(a, dt), cdtype),
        "fourier_transform_two_sided": (S.fourier_transform_two_sided(a, dt), cdtype),
        "one_sided_weights": (S.one_sided_weights(N, dtype), dtype),
        "normalized_noise_spectrum": (noise, cdtype),
        "synthesize_from_target": (syn, dtype),
        "energy_from_spectrum": (energy, dtype),
    }
    for name, (value, want) in outs.items():
        assert value.dtype == want, name
    eager = {"ft": S.fourier_transform(a, dt), "syn": syn, "noise": noise, "energy": energy}
    jitted = {
        "ft": jax.jit(S.fourier_transform)(a, dt),
        "syn": jax.jit(S.synthesize_from_target, static_argnames="capacity")(target, noise, capacity=N, dt=dt),
        "noise": jax.jit(S.normalized_noise_spectrum, static_argnames="normalization")(
            jax.random.key(4), w, normalization="realization"
        ),
        "energy": jax.jit(S.energy_from_spectrum, static_argnames="capacity")(noise, capacity=N, dt=dt),
    }
    for name, value in eager.items():
        assert_array_roundoff(
            np.asarray(jitted[name]), np.asarray(value), n_ops=4 * N, dtype=dtype, label=f"jit equals eager {name}"
        )


def test_vmap_over_keys_equals_a_loop():
    """``jax.vmap`` of ``normalized_noise_spectrum`` over keys equals the loop of single calls (round-off, n_ops=4N)."""
    keys = jax.random.split(jax.random.key(6), 4)
    w = jnp.asarray(_window())
    batched = jax.vmap(lambda k: S.normalized_noise_spectrum(k, w, "realization"))(keys)
    looped = jnp.stack([S.normalized_noise_spectrum(k, w, "realization") for k in keys])
    assert_array_roundoff(
        np.asarray(batched), np.asarray(looped), n_ops=4 * N, dtype="float64", label="vmap equals loop"
    )


def test_invalid_capacity_and_shapes_raise_value_error():
    """E1: an odd or tiny capacity, or a spectrum with the wrong number of bins, is refused with ``ValueError``."""
    odd = jnp.zeros(63)
    with pytest.raises(ValueError, match="even"):
        S.fourier_transform(odd, DT)
    with pytest.raises(ValueError, match="even"):
        S.fourier_transform_two_sided(odd, DT)
    with pytest.raises(ValueError, match="even"):
        S.one_sided_weights(0, jnp.float64)
    with pytest.raises(ValueError, match="even"):
        S.normalized_noise_spectrum(jax.random.key(0), odd, "expected")
    with pytest.raises(ValueError, match="bins"):
        S.energy_from_spectrum(jnp.zeros(N // 2, jnp.complex128), N, DT)
    with pytest.raises(TypeCheckError):  # mismatched named dimension ``freq`` is caught by the runtime type check
        S.synthesize_from_target(jnp.ones(N // 2), jnp.zeros(N // 2 + 1, jnp.complex128), N, DT)
    with pytest.raises(ValueError, match="bins"):  # consistent but wrong for the capacity
        S.synthesize_from_target(jnp.ones(N // 2), jnp.zeros(N // 2, jnp.complex128), N, DT)


def test_synthesis_adjoint_and_noise_taylor_slopes():
    """AD (jvp and vjp): <J v, u> = <v, J^T u> for the linear map target -> a; Taylor slopes 1 and 2 in the window."""
    noise = S.normalized_noise_spectrum(jax.random.key(8), jnp.asarray(_window()), "realization")
    target = jnp.asarray(np.linspace(0.1, 2.0, N // 2 + 1))
    v = jnp.asarray(np.random.default_rng(0).standard_normal(N // 2 + 1))
    u = jnp.asarray(np.random.default_rng(1).standard_normal(N))

    def f(t):
        return S.synthesize_from_target(t, noise, N, DT)

    _, jv = jax.jvp(f, (target,), (v,))
    _, pullback = jax.vjp(f, target)
    (jtu,) = pullback(u)
    lhs, rhs = float(jnp.vdot(jv, u)), float(jnp.vdot(v, jtu))
    scale = float(jnp.linalg.norm(jv) * jnp.linalg.norm(u))
    assert_roundoff(lhs - rhs, scale=scale, n_ops=4 * N, dtype="float64", label="synthesis adjoint")
    with pytest.raises(ToleranceError):
        assert_roundoff(lhs - 1.01 * rhs, scale=scale, n_ops=4 * N, dtype="float64", label="synthesis wrong adjoint")

    w0 = jnp.asarray(_window())
    d = jnp.asarray(np.random.default_rng(2).standard_normal(N))
    weights = jnp.arange(N // 2 + 1, dtype=w0.dtype)
    key = jax.random.key(8)

    def loss(w):
        return jnp.sum(weights * jnp.abs(S.normalized_noise_spectrum(key, w, "realization")) ** 2)

    f0, df = jax.jvp(loss, (w0,), (d,))
    hs = [2.0**-k for k in range(6, 11)]
    r0 = [abs(float(loss(w0 + h * d) - f0)) for h in hs]
    r1 = [abs(float(loss(w0 + h * d) - f0 - h * df)) for h in hs]
    assert_taylor_slopes(hs, r0, r1, scale=abs(float(f0)), label="noise spectrum Taylor in the window")
