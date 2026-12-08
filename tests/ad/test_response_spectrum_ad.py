"""Reverse-mode gradients of the response spectrum with respect to the input acceleration (contract phase-02, P02-C04).

Model: ``registry.get("im.response_spectrum").factory()`` (kinds SD, PSV, PSA, SA); the objective uses its SD entries,
``J(a) = sum_zeta sum_entries SD^2`` for zeta in (0.02, 0.05), quadratic in the response while every argmax over time
is fixed (E8). Laws, each with its scale stated:

* Taylor (E8): remainders of J along a direction d have slopes 1 and 2, steps ``h_k = 1e-4 2^-k`` (d scaled so that
  ``max|d| = max|a|``), scale ``|J(a)|``;
* ``jax.test_util.check_grads`` order 1 reverse mode on the scalar restriction ``f(s) = J(a + s d) / J(a)``, atol from
  ``roundoff_atol(32 n + 64, 25 / eps)`` (central differences are exact for a quadratic; stated, not asserted);
* adjoint identity of the linear map ``a -> y0`` of the SDOF scan (E4), scale ``||Hx|| ||w|| + ||x|| ||H^T w||``;
* ``jvp`` equals ``<grad J, d>``;
* the backward jaxpr holds a checkpointed scan and no ``while``;
* non-vacuity: a gradient scaled by ``1 + 1e-3`` fails the Taylor test.

Precondition (asserted, not a tolerance): the NumPy reference ``sdof_history_np`` has identical argmax indices at ``a``
and at every evaluated point. No reference key is read.
"""

import dataclasses

import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.core.interfaces import Motion
from eqhazard.im import sdof
from eqhazard.motion.provenance import Provenance
from eqhazard.testing.jaxprs import backward_jaxpr, primitive_counts
from eqhazard.testing.tolerances import ToleranceError, assert_roundoff, assert_taylor_slopes, roundoff_atol

pytestmark = pytest.mark.ad

KEY = "im.response_spectrum"
N = 1500
DT = 0.01
PERIODS = (0.1, 0.5, 1.0, 2.0)
DAMPINGS = (0.02, 0.05)
HS = [1e-4 / 2**k for k in range(5)]


def _smooth_record(seed: int) -> np.ndarray:
    """Seeded smooth random record: 5-point moving average of normals times a half-sine envelope."""
    rng = np.random.default_rng(seed)
    raw = np.convolve(rng.standard_normal(N + 4), np.ones(5) / 5.0, mode="valid")
    return raw * np.sin(np.pi * (np.arange(N) + 0.5) / N)


A = _smooth_record(1)
D = _smooth_record(2)
D = D * (np.max(np.abs(A)) / np.max(np.abs(D)))  # max|d| = max|a|, so a step s moves the record by s relative


def _motion(acc) -> Motion:
    return Motion.create(
        jnp.asarray(acc)[None, :],
        jnp.asarray(DT),
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:ad response_spectrum",
        components=("H1",),
    )


_IM = registry.get(KEY).factory()
_BASE = _motion(A)
_SD = np.asarray(
    [i for i, n in enumerate(_IM(_BASE, periods=jnp.asarray(PERIODS), damping=0.05).names) if n[:3] == "SD:"]
)


def objective(acc):
    """J(a): sum of the squared SD entries over both damping ratios (all argmax fixed in the tests)."""
    m = dataclasses.replace(_BASE, acc=acc[None, :])
    total = 0.0
    for zeta in DAMPINGS:
        out = _IM(m, periods=jnp.asarray(PERIODS), damping=zeta)
        total = total + jnp.sum(out.values[..., _SD] ** 2)
    return total


def _argmax_indices(acc: np.ndarray) -> np.ndarray:
    u, _ = sdof.sdof_history_np(acc, N, DT, np.asarray(PERIODS), np.asarray(DAMPINGS))
    return np.argmax(np.abs(u), axis=-1)


def _gap(acc: np.ndarray) -> float:
    u, _ = sdof.sdof_history_np(acc, N, DT, np.asarray(PERIODS), np.asarray(DAMPINGS))
    top = np.sort(np.abs(u), axis=-1)[..., -2:]
    return float(np.min((top[..., 1] - top[..., 0]) / top[..., 1]))


def _assert_argmax_fixed(scales, label: str) -> None:
    ref = _argmax_indices(A)
    for s in scales:
        assert np.array_equal(_argmax_indices(A + s * D), ref), f"{label}: argmax changed at s={s}"


def test_ad_selection_is_exactly_the_response_spectrum():
    """The vjp_checkpointed selection of the im family is non-empty and equals {im.response_spectrum} (A3 ruling)."""
    keys = {e.metadata.key for e in registry.select(family="im", ad_mode="vjp_checkpointed")}
    assert keys == {KEY}


def test_taylor_slopes():
    """E8: J(a + h d) - J(a) has slope 1 and the first-order remainder slope 2 in h (reverse-mode gradient)."""
    _assert_argmax_fixed(HS, "taylor")
    j0 = float(objective(jnp.asarray(A)))
    grad = jax.grad(objective)(jnp.asarray(A))
    gd = float(jnp.vdot(grad, jnp.asarray(D)))
    r0, r1 = [], []
    for h in HS:
        jh = float(objective(jnp.asarray(A + h * D)))
        r0.append(abs(jh - j0))
        r1.append(abs(jh - j0 - h * gd))
    print(f"top-two time gap (relative, minimum over oscillators): {_gap(A):.3e}")
    assert_taylor_slopes(HS, r0, r1, scale=abs(j0), label=f"C04 taylor J0={j0:.6e}")


def test_check_grads_order1_rev():
    """Reverse mode of f(s) = J(a + s d) / J(a) against central differences (jax.test_util.check_grads, order 1)."""
    eps = 1e-5
    _assert_argmax_fixed([s * eps for s in (-5.0, 5.0)], "check_grads")
    j0 = float(objective(jnp.asarray(A)))

    def f(s):
        return objective(jnp.asarray(A) + s * jnp.asarray(D)) / j0

    atol = roundoff_atol(32 * N + 64, scale=25.0 / eps, dtype=np.float64)
    rtol = roundoff_atol(1, scale=0.0, dtype=np.float64)  # the tiny-scale floor: no relative allowance (R12)
    jax.test_util.check_grads(f, (jnp.asarray(0.0),), order=1, modes=("rev",), eps=eps, atol=atol, rtol=rtol)


def test_vjp_adjoint_identity():
    """<H x, w> = <x, H^T w> for the linear map H: a -> y (E4 scan, reverse mode through the checkpointed scan)."""
    coeffs = sdof.sdof_coefficients(jnp.asarray(PERIODS), jnp.asarray(DAMPINGS), DT)
    nv = jnp.asarray(N)

    def h(a):
        return sdof.sdof_scan(a, nv, coeffs)

    rng = np.random.default_rng(11)
    x = jnp.asarray(rng.standard_normal((1, N)))
    y, pullback = jax.vjp(h, jnp.zeros((1, N)))
    w = jnp.asarray(rng.standard_normal(y.shape))
    hx = h(x)
    (htw,) = pullback(w)
    lhs, rhs = float(jnp.vdot(hx, w)), float(jnp.vdot(x, htw))
    scale = float(jnp.linalg.norm(hx) * jnp.linalg.norm(w) + jnp.linalg.norm(x) * jnp.linalg.norm(htw))
    assert_roundoff(lhs - rhs, scale=scale, n_ops=32 * N + 64, dtype=np.float64, label=f"C04 adjoint lhs={lhs:.6e}")


def test_jvp_matches_vjp():
    """The forward directional derivative equals <grad J, d> (modes jvp and vjp agree)."""
    a, d = jnp.asarray(A), jnp.asarray(D)
    gd = float(jnp.vdot(jax.grad(objective)(a), d))
    jv = float(jax.jvp(objective, (a,), (d,))[1])
    scale = float(jnp.linalg.norm(jax.grad(objective)(a)) * jnp.linalg.norm(d))
    assert_roundoff(jv - gd, scale=scale, n_ops=32 * N + 64, dtype=np.float64, label=f"C04 jvp vs vjp gd={gd:.6e}")


def _checkpoint_primitive_name() -> str:
    """Name of the checkpoint primitive, read by tracing a one-line ``jax.checkpoint`` function."""
    jaxpr = jax.make_jaxpr(jax.checkpoint(jnp.sin))(1.0)
    return jaxpr.jaxpr.eqns[0].primitive.name


def test_backward_pass_has_checkpointed_scan_and_no_while():
    """The pullback of J holds a scan and a checkpoint primitive and no ``while`` (declared mode vjp_checkpointed)."""
    counts = primitive_counts(backward_jaxpr(objective, jnp.asarray(A)))
    assert counts["scan"] >= 1
    assert counts["while"] == 0
    assert counts[_checkpoint_primitive_name()] >= 1


def test_wrong_gradient_fails():
    """Non-vacuity: a gradient scaled by 1 + 1e-3 leaves a linear term in r1, so the Taylor test must raise."""
    j0 = float(objective(jnp.asarray(A)))
    gd = float(jnp.vdot(jax.grad(objective)(jnp.asarray(A)), jnp.asarray(D))) * (1.0 + 1e-3)
    r0, r1 = [], []
    for h in HS:
        jh = float(objective(jnp.asarray(A + h * D)))
        r0.append(abs(jh - j0))
        r1.append(abs(jh - j0 - h * gd))
    with pytest.raises(ToleranceError):
        assert_taylor_slopes(HS, r0, r1, scale=abs(j0), label="C04 wrong gradient")
