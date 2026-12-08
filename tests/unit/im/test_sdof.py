"""Unit tests of the SDOF core (contract phase-02 section 2.1, P02-C03 NumPy-vs-JAX part).

Law: the exact piecewise-linear recurrence E4 and the E8 peaks, implemented twice (JAX scan, NumPy loop) with no shared
code except the series length; cross-implementation agreement is a round-off identity (E19 v). Correctness against
exact values is pinned by the verification tier (P02-C01, P02-C02), not here. No reference key is read.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eqhazard.im import sdof
from eqhazard.testing.strategies import synthetic_records
from eqhazard.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.unit

DT = 0.01
PERIODS = (0.05, 0.2, 1.0, 5.0)
DAMPINGS = (0.0, 0.05, 0.2)
N_TIME = 512


def _peaks_np_both(acc: np.ndarray, n_valid: int):
    return [sdof.sdof_peaks_np(acc[c], n_valid, DT, np.array(PERIODS), np.array(DAMPINGS)) for c in range(acc.shape[0])]


@given(rec=synthetic_records(n_time=N_TIME), n_valid=st.integers(min_value=2, max_value=N_TIME))
def test_numpy_and_jax_spectra_agree(rec, n_valid):
    """C03: JAX and NumPy peaks agree at the E19 tolerance for PSV, then SD, PSA, SA (scaled by E8)."""
    acc = np.asarray(rec.acc)
    got = sdof.sdof_peaks(jnp.asarray(acc), jnp.asarray(n_valid), DT, jnp.asarray(PERIODS), jnp.asarray(DAMPINGS))
    ref = _peaks_np_both(acc, n_valid)
    omega = 2.0 * math.pi / np.asarray(PERIODS)[:, None]
    n_ops = 32 * n_valid + 64
    for c, r in enumerate(ref):
        scale = max(float(np.max(r["PSV"])), DT * float(np.max(np.abs(acc[c, :n_valid]))))
        assert_roundoff(
            float(np.max(np.abs(np.asarray(got["PSV"])[c] - r["PSV"]))),
            scale=scale,
            n_ops=n_ops,
            dtype=np.float64,
            label="C03 PSV jax vs numpy",
        )
        factors = {"SD": 1.0 / omega, "PSA": omega, "SA": omega * (1.0 + 2.0 * max(DAMPINGS))}
        for name, f in factors.items():
            diff = np.abs(np.asarray(got[name])[c] - r[name])
            assert_roundoff(
                float(np.max(diff / f)),
                scale=scale,
                n_ops=n_ops + 2,
                dtype=np.float64,
                label=f"C03 {name} jax vs numpy",
            )


def _records(batch: int = 3, comps: int = 2, n: int = 128, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((batch, comps, n))


def test_coefficients_hand_case_undamped_is_a_rotation():
    """E5 hand case: for zeta = 0 the matrix Phi is the rotation [[cos th, sin th], [-sin th, cos th]] (E4)."""
    t, dt = 1.0, 0.125
    theta = 2.0 * math.pi / t * dt
    c = sdof.sdof_coefficients(jnp.array([t]), jnp.array([0.0]), dt)
    want = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
    assert_roundoff(
        float(np.max(np.abs(np.asarray(c.phi)[0, 0] - want))),
        scale=1.0,
        n_ops=4,
        dtype=np.float64,
        label="unit sdof Phi rotation",
    )
    assert c.phi.shape == (1, 1, 2, 2)
    assert c.gamma0.shape == c.gamma1.shape == (1, 1, 2)
    assert float(c.dt) == dt


def test_history_hand_case_constant_acceleration():
    """Hand case (E1, zeta = 0, a = 1 constant): u = -(1 - cos(w t)) / w^2, v = -sin(w t) / w; SD = 2 / w^2."""
    t, dt, n = 1.0, 0.25, 5
    w = 2.0 * math.pi / t
    acc = jnp.ones((1, n))
    u, v = sdof.sdof_history(acc, jnp.asarray(n), dt, jnp.array([t]), jnp.array([0.0]))
    tk = dt * np.arange(n)
    err = max(
        float(np.max(np.abs(np.asarray(u)[0, 0, 0] + (1.0 - np.cos(w * tk)) / w**2))) * w,
        float(np.max(np.abs(np.asarray(v)[0, 0, 0] + np.sin(w * tk) / w))),
    )
    assert_roundoff(err, scale=1.0 / w, n_ops=32 * n + 64, dtype=np.float64, label="unit sdof hand history")
    peaks = sdof.sdof_peaks(acc, jnp.asarray(n), dt, jnp.array([t]), jnp.array([0.0]))
    assert_roundoff(
        abs(float(peaks["SD"][0, 0, 0]) - 2.0 / w**2),
        scale=2.0 / w**2,
        n_ops=32 * n + 64,
        dtype=np.float64,
        label="unit sdof hand SD",
    )
    # undamped: absolute acceleration u'' + a = -w^2 u, so SA equals PSA
    assert_roundoff(
        abs(float(peaks["SA"][0, 0, 0]) - float(peaks["PSA"][0, 0, 0])),
        scale=float(peaks["PSA"][0, 0, 0]),
        n_ops=32 * n + 64,
        dtype=np.float64,
        label="unit sdof hand SA = PSA",
    )


def test_peaks_relations_of_e8():
    """E8: PSV = omega SD and PSA = omega^2 SD hold entrywise."""
    acc = jnp.asarray(_records(1, 2, 128)[0])
    p = sdof.sdof_peaks(acc, jnp.asarray(128), DT, jnp.asarray(PERIODS), jnp.asarray(DAMPINGS))
    omega = 2.0 * math.pi / np.asarray(PERIODS)[:, None]
    for name, factor in (("PSV", omega), ("PSA", omega**2)):
        assert_roundoff(
            float(np.max(np.abs(np.asarray(p[name]) - factor * np.asarray(p["SD"])) / factor)),
            scale=float(np.max(np.asarray(p["SD"]))),
            n_ops=4,
            dtype=np.float64,
            label=f"unit sdof E8 {name}",
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_sdof_dtype_preserved(dtype):
    """Library code is dtype generic: outputs keep the dtype of ``acc`` (history, peaks, Newmark)."""
    acc = jnp.asarray(_records(1, 2, 64)[0], dtype)
    per, damp = jnp.asarray([0.2, 1.0], dtype), jnp.asarray([0.05], dtype)
    u, v = sdof.sdof_history(acc, jnp.asarray(64), 0.01, per, damp)
    un, vn = sdof.newmark_history(acc, jnp.asarray(64), 0.01, per, damp)
    peaks = sdof.sdof_peaks(acc, jnp.asarray(64), 0.01, per, damp)
    assert {u.dtype, v.dtype, un.dtype, vn.dtype, *(p.dtype for p in peaks.values())} == {jnp.dtype(dtype)}


def test_sdof_float32_agrees_with_numpy_to_float32_roundoff():
    """The float32 scan agrees with the float64 NumPy loop at the float32 round-off bound (E19 v, n_valid 64)."""
    acc = _records(1, 1, 64)[0]
    p32 = sdof.sdof_peaks(
        jnp.asarray(acc, jnp.float32),
        jnp.asarray(64),
        0.01,
        jnp.asarray([1.0], jnp.float32),
        jnp.asarray([0.05], jnp.float32),
    )
    ref = sdof.sdof_peaks_np(acc[0], 64, 0.01, np.array([1.0]), np.array([0.05]))
    assert_roundoff(
        abs(float(p32["PSV"][0, 0, 0]) - float(ref["PSV"][0, 0])),
        scale=max(float(ref["PSV"][0, 0]), 0.01 * float(np.max(np.abs(acc)))),
        n_ops=32 * 64 + 64,
        dtype=np.float32,
        label="unit sdof float32 PSV",
    )


def test_sdof_jit_eager_vmap_loop_agree():
    """jit, eager, ``eqx.filter_vmap`` over a batch of 3, and a Python loop give the same peaks (E19 tolerance)."""
    acc, n = jnp.asarray(_records(3, 2, 128)), jnp.asarray([128, 100, 77])
    per, damp = jnp.asarray(PERIODS), jnp.asarray(DAMPINGS)

    def call(a, nv):
        return sdof.sdof_peaks(a, nv, DT, per, damp)["PSV"]

    eager = call(acc, n)
    jitted = eqx.filter_jit(call)(acc, n)
    vmapped = eqx.filter_vmap(call)(acc, n)
    looped = jnp.stack([call(acc[i], n[i]) for i in range(3)])
    scale = max(float(jnp.max(eager)), DT * float(jnp.max(jnp.abs(acc))))
    for name, other in (("jit", jitted), ("vmap", vmapped), ("loop", looped)):
        assert_roundoff(
            float(jnp.max(jnp.abs(eager - other))),
            scale=scale,
            n_ops=32 * 128 + 64,
            dtype=np.float64,
            label=f"unit sdof {name} vs eager",
        )


def test_sdof_one_trace_per_shape():
    """Equal shapes with different values trace once (periods and acceleration are arrays, not static)."""
    dampings = jnp.asarray(DAMPINGS)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(acc, n, periods):
        return sdof.sdof_peaks(acc, n, DT, periods, dampings)["PSV"]

    for seed in range(3):
        f(jnp.asarray(_records(1, 2, 64, seed)[0]), jnp.asarray(64 - seed), jnp.asarray(PERIODS) * (1.0 + seed))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"periods": [0.0]}, "periods"),
        ({"periods": [-1.0]}, "periods"),
        ({"dampings": [1.0]}, "dampings"),
        ({"dampings": [-0.1]}, "dampings"),
        ({"dt": 0.0}, "dt"),
        ({"n_valid": 1}, "n_valid"),
        ({"n_valid": 65}, "n_valid"),
    ],
)
def test_sdof_invalid_config_raises(kwargs, match):
    """Out-of-range concrete arguments raise ValueError naming the argument (history, peaks, Newmark)."""
    args = {"periods": [1.0], "dampings": [0.05], "dt": 0.01, "n_valid": 64}
    args.update(kwargs)
    acc = jnp.asarray(_records(1, 1, 64)[0])
    for fn in (sdof.sdof_history, sdof.sdof_peaks, sdof.newmark_history):
        with pytest.raises(ValueError, match=match):
            fn(
                acc,
                jnp.asarray(args["n_valid"]),
                args["dt"],
                jnp.asarray(args["periods"]),
                jnp.asarray(args["dampings"]),
            )
    with pytest.raises(ValueError, match=r"n_valid|need"):
        sdof.sdof_peaks_np(
            np.asarray(acc[0]), args["n_valid"], args["dt"], np.asarray(args["periods"]), np.asarray(args["dampings"])
        )


def test_sdof_traced_invalid_argument_fails_through_error_if():
    """A traced violation cannot raise ValueError; it fails at run time through ``eqx.error_if``."""
    acc = jnp.asarray(_records(1, 1, 64)[0])
    f = eqx.filter_jit(lambda n: sdof.sdof_peaks(acc, n, 0.01, jnp.asarray([1.0]), jnp.asarray([0.05]))["PSV"])
    with pytest.raises((eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError), match="n_valid"):
        f(jnp.asarray(1))


def test_sdof_nan_padding_ignored():
    """Samples at k >= n_valid never influence the result, even when NaN (history, peaks, Newmark)."""
    n_valid, n = 40, 64
    clean = np.zeros((1, n))
    clean[0, :n_valid] = _records(1, 1, n_valid)[0, 0]
    dirty = clean.copy()
    dirty[0, n_valid:] = np.nan
    args = (jnp.asarray(n_valid), 0.01, jnp.asarray([0.3, 1.0]), jnp.asarray([0.0, 0.05]))
    for fn in (sdof.sdof_history, sdof.newmark_history):
        for a, b in zip(fn(jnp.asarray(clean), *args), fn(jnp.asarray(dirty), *args), strict=True):
            assert np.array_equal(np.asarray(a), np.asarray(b))
            assert np.all(np.asarray(b)[..., n_valid:] == 0.0)
    pa, pb = sdof.sdof_peaks(jnp.asarray(clean), *args), sdof.sdof_peaks(jnp.asarray(dirty), *args)
    assert all(np.array_equal(np.asarray(pa[k]), np.asarray(pb[k])) for k in pa)


def test_sdof_scan_adjoint_identity():
    """Reverse mode through the checkpointed scan: <J v, w> = <v, J^T w> for the linear map acc -> y (E4)."""
    n = 96
    coeffs = sdof.sdof_coefficients(jnp.asarray([0.2, 1.0]), jnp.asarray([0.05]), DT)
    nv = jnp.asarray([n])

    def f(a):
        return sdof.sdof_scan(a, nv, coeffs)

    rng = np.random.default_rng(3)
    a0, v = (jnp.asarray(rng.standard_normal((1, 1, n))) for _ in range(2))
    y, jv = jax.jvp(f, (a0,), (v,))
    w = jnp.asarray(rng.standard_normal(y.shape))
    _, pull = jax.vjp(f, a0)
    lhs, rhs = float(jnp.sum(jv * w)), float(jnp.sum(v * pull(w)[0]))
    assert_roundoff(
        abs(lhs - rhs),
        scale=max(abs(lhs), abs(rhs)),
        n_ops=32 * n + 64,
        dtype=np.float64,
        label="unit sdof adjoint identity",
    )


def test_newmark_hand_case_zero_input_stays_at_rest():
    """Newmark from rest with zero input stays at rest exactly (E10 recursion is linear and homogeneous)."""
    u, v = sdof.newmark_history(jnp.zeros((1, 32)), jnp.asarray(32), 0.01, jnp.asarray([1.0]), jnp.asarray([0.05]))
    assert not np.any(np.asarray(u))
    assert not np.any(np.asarray(v))
    un, vn = sdof.newmark_history_np(np.zeros(32), 32, 0.01, 1.0, 0.05)
    assert not np.any(un)
    assert not np.any(vn)


def test_sdof_history_np_shapes_and_zero_tail():
    """NumPy history has shape (period, damping, time) and is exactly zero for k >= n_valid."""
    u, v = sdof.sdof_history_np(np.ones(20), 12, 0.01, np.array([0.3, 1.0]), np.array([0.0, 0.05, 0.2]))
    assert u.shape == v.shape == (2, 3, 20)
    assert not np.any(u[..., 12:])
    assert not np.any(v[..., 12:])
    assert np.all(u[..., 1] != 0.0)
