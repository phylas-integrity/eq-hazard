"""Verification of the polynomial baseline (criterion P01-C05; contract equations E2 and E3). No reference key.

Laws checked, all derived in the test (gates.md rule 1) and compared at round-off through
``eqhazard.testing.tolerances``:

- E2: the least-squares projection removes every polynomial of degree <= k in time (t in s) up to round-off.
- E3: a signal ``s = Delta^m g`` with ``g`` zero on the first and last ``m = k + 1`` samples has vanishing discrete
  moments 0 .. k (summation by parts), hence lies in the orthogonal complement of the fitted space and is
  left unchanged.
- Linearity: ``B(s + p) = s`` to round-off.
- Idempotency of a projection: ``B(B(x)) = B(x)``; the second pass removes the first pass's residual, which is of order
  u max|x|, so the scale is max|x|.

Non-vacuity: each check is paired with a deliberately wrong implementation (wrong degree, a fit that includes the
padding, one degree too many, a shrunk projection) that must exceed the same tolerance.
"""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given

from eqhazard.core.interfaces import Motion
from eqhazard.motion.baseline import PolynomialBaseline
from eqhazard.motion.provenance import Provenance
from eqhazard.testing.strategies import synthetic_records
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.verification

DT = 0.01
DEGREES = [0, 1, 2, 3]
SIZES = [64, 1000, 4001]
PAD = 37


def _n_ops(k: int, n: int) -> int:
    return 4 * (k + 1) * n


def _motion(valid: np.ndarray, padding: np.ndarray) -> Motion:
    """Single-component record: ``valid`` samples then ``padding`` samples (not valid, NaN-free nonzero)."""
    acc = np.concatenate([valid, padding])[None, :]
    return Motion.create(
        jnp.asarray(acc),
        DT,
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="strategy:baseline_verification",
        n_valid=jnp.asarray(valid.size, dtype=jnp.int32),
    )


def _poly(j: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeded polynomial of degree j in t [s] over ``n + PAD`` samples; returns (values, valid-part scale array)."""
    rng = np.random.default_rng([seed, j, n])
    coef = rng.choice([-1.0, 1.0], size=j + 1) * rng.uniform(0.5, 1.5, size=j + 1)
    t = np.arange(n + PAD) * DT
    return np.polynomial.polynomial.polyval(t, coef), t


def _polynomial_record(j: int, n: int, seed: int = 0) -> tuple[Motion, float]:
    """Record whose valid samples are p(t); padding is p continued plus an offset (so a fit that sees it fails)."""
    p, _ = _poly(j, n, seed)
    scale = float(np.max(np.abs(p[:n])))
    padding = p[n:] + 3.0 * scale
    return _motion(p[:n], padding), scale


def _b(x: Motion, k: int) -> np.ndarray:
    return np.asarray(PolynomialBaseline(degree=k)(x).acc[0, : int(x.n_valid)])


def _wrong_fit(valid: np.ndarray, padding: np.ndarray, degree: int, *, include_padding: bool) -> np.ndarray:
    """Plain NumPy least-squares residual on the Legendre basis; optionally (wrongly) fitting the padding too."""
    full = np.concatenate([valid, padding]) if include_padding else valid
    x = 2.0 * np.arange(full.size) / (full.size - 1) - 1.0
    v = np.polynomial.legendre.legvander(x, degree)
    coef, *_ = np.linalg.lstsq(v, full, rcond=None)
    return (full - v @ coef)[: valid.size]


def _burst(k: int, n: int, dc: float = 0.0) -> np.ndarray:
    """Hann-tapered tone burst g (frequency 0.2 / dt) plus ``dc`` times the window, zero on the first and last k + 1."""
    m = k + 1
    w = np.zeros(n)
    inner = n - 2 * m
    idx = np.arange(inner)
    hann = 0.5 * (1.0 - np.cos(2.0 * math.pi * (idx + 1) / (inner + 1)))
    w[m : n - m] = hann * (np.sin(2.0 * math.pi * 0.2 * idx) + dc)
    return w


def _vanishing_moment_signal(k: int, n: int, dc: float = 0.0) -> np.ndarray:
    """E3: s = Delta^m g (m = k + 1), placed on the n-sample grid (the last m samples are zero)."""
    s = np.diff(_burst(k, n, dc), n=k + 1)
    return np.concatenate([s, np.zeros(k + 1)])


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("k", DEGREES)
def test_removes_polynomials_to_roundoff(k, n, request):
    """E2: B removes every polynomial of degree j <= k to round-off (scale max|p|, t in s); wrong degree fails."""
    worst = 0.0
    for j in range(k + 1):
        x, scale = _polynomial_record(j, n)
        defect = float(np.max(np.abs(_b(x, k))))
        atol = roundoff_atol(_n_ops(k, n), scale, np.float64)
        worst = max(worst, defect / atol)
        assert_roundoff(
            defect,
            scale=scale,
            n_ops=_n_ops(k, n),
            dtype=np.float64,
            label=f"{request.node.name} B(p) k={k} n={n} j={j} defect/scale={defect / scale:.3e}",
        )
    # non-vacuity: degree k - 1 (no removal for k = 0) leaves the degree-k part of p, far above the tolerance
    x, scale = _polynomial_record(k, n)
    wrong = (
        _b(x, k - 1) if k > 0 else np.asarray(x.acc[0, :n])  # no baseline at all
    )
    assert float(np.max(np.abs(wrong))) > 1e3 * roundoff_atol(_n_ops(k, n), scale, np.float64)
    # non-vacuity: a fit that includes the padding (trend continued plus offset) cannot reach the tolerance either
    p, _ = _poly(k, n, 0)
    leaky = _wrong_fit(p[:n], p[n:] + 3.0 * scale, k, include_padding=True)
    assert float(np.max(np.abs(leaky))) > 1e3 * roundoff_atol(_n_ops(k, n), scale, np.float64)
    assert worst < 1.0


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("k", DEGREES)
def test_preserves_vanishing_moment_signals(k, n, request):
    """E3: a signal with vanishing moments 0 .. k is unchanged by B; the same signal is changed by degree k + 1."""
    s = _vanishing_moment_signal(k, n)
    # E3 itself, checked by the test: the Legendre moments of s of degree <= k vanish (summation by parts)
    x = 2.0 * np.arange(n) / (n - 1) - 1.0
    moments = np.polynomial.legendre.legvander(x, k).T @ s
    assert_roundoff(
        float(np.max(np.abs(moments))),
        scale=float(np.max(np.abs(s))) * n,
        n_ops=_n_ops(k, n),
        dtype=np.float64,
        label=f"{request.node.name} E3 moments k={k} n={n}",
    )
    out = _b(_motion(s, np.full(PAD, 7.0)), k)
    assert_array_roundoff(
        out,
        s,
        n_ops=_n_ops(k, n),
        dtype=np.float64,
        label=f"{request.node.name} B(s) k={k} n={n} max|s|={np.max(np.abs(s)):.3e}",
    )


@pytest.mark.parametrize("k", DEGREES)
def test_vanishing_moment_bound_is_sharp(k):
    """Non-vacuity of E3: for a window with nonzero mean, fitting one degree too many changes s far above round-off."""
    n = 64
    s = _vanishing_moment_signal(k, n, dc=1.0)
    scale = float(np.max(np.abs(s)))
    x = _motion(s, np.full(PAD, 7.0))
    exact = _b(x, k)
    over = _b(x, k + 1)
    assert float(np.max(np.abs(exact - s))) <= roundoff_atol(_n_ops(k, n), scale, np.float64)
    assert float(np.max(np.abs(over - s))) > 1e3 * roundoff_atol(_n_ops(k, n), scale, np.float64)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("k", DEGREES)
def test_signal_plus_trend_recovers_signal(k, n, request):
    """B(s + p) = s to round-off for p a degree-k polynomial in t [s]; padding is the trend continued plus an offset."""
    s = _vanishing_moment_signal(k, n)
    p, _ = _poly(k, n, 1)
    total = np.concatenate([s, np.zeros(PAD)]) + p
    scale = float(np.max(np.abs(total[:n])))
    x = _motion(total[:n], total[n:] + 3.0 * scale)
    out = _b(x, k)
    assert_roundoff(
        float(np.max(np.abs(out - s))),
        scale=scale,
        n_ops=_n_ops(k, n),
        dtype=np.float64,
        label=f"{request.node.name} B(s+p)-s k={k} n={n}",
    )
    # non-vacuity: baseline of degree k - 1 (identity for k = 0) leaves the degree-k trend
    wrong = _b(x, k - 1) if k > 0 else total[:n]
    assert float(np.max(np.abs(wrong - s))) > 1e3 * roundoff_atol(_n_ops(k, n), scale, np.float64)


def _tones(n: int) -> np.ndarray:
    """Seeded record: a constant 0.5 plus three tones (0.7, 2.3, 4.1 Hz) with seeded phases (nonzero fitted trend)."""
    rng = np.random.default_rng(n)
    t = np.arange(n) * DT
    return 0.5 + np.sum([np.sin(2.0 * math.pi * f * t + rng.uniform(0.0, 6.28)) for f in (0.7, 2.3, 4.1)], axis=0)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("k", DEGREES)
def test_projection_idempotent(k, n):
    """B(B(x)) = B(x) for Hypothesis band-limited records (scale max|x|, n_ops = 8 (k + 1) n); a shrunk fit fails."""
    ops = 2 * _n_ops(k, n)
    t = eqx.filter_jit(PolynomialBaseline(degree=k))

    @given(rec=synthetic_records(n_time=n, dt=DT, n_components=1))
    def check(rec: Motion) -> None:
        valid = np.asarray(rec.acc[0])
        once = t(_motion(valid, np.full(PAD, 5.0)))
        twice = t(once)
        assert_roundoff(
            float(np.max(np.abs(np.asarray(twice.acc) - np.asarray(once.acc)))),
            scale=float(np.max(np.abs(valid))),
            n_ops=ops,
            dtype=np.float64,
            label=f"test_projection_idempotent k={k} n={n}",
        )

    check()
    # non-vacuity: removing (1 - eps) of the fitted trend (a regularised fit) is not a projection
    eps = 1e-3
    valid = _tones(n)

    def shrunk(v: np.ndarray) -> np.ndarray:
        return v - (1.0 - eps) * (v - _b(_motion(v, np.full(PAD, 5.0)), k))

    once = shrunk(valid)
    assert float(np.max(np.abs(shrunk(once) - once))) > roundoff_atol(ops, float(np.max(np.abs(valid))), np.float64)
