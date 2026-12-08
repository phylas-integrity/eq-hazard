"""Differentiability of every registered motion transform, over ``(entry, mode)`` pairs (contract AD tier, W8 part).

The pairs come from ``registry.select(family="transform", ad_mode=mode)`` for each declared mode, never from a
hand-written list. No ``check_grads`` tolerances are used. Laws checked, each with its scale stated:

* ``vjp``: every transform is linear in ``acc``, so the dot-product test ``<T dx, y> = <dx, T^T y>`` holds with
  ``T^T`` from ``jax.vjp``; scale ``||T dx||_2 ||y||_2 + ||dx||_2 ||T^T y||_2``; the cotangent of padded input
  samples is exactly 0;
* ``jvp``: ``jax.jvp(T, x, dx) = T dx`` (linearity), scale ``||T dx||_2``;
* ``vjp_checkpointed``: the pullback jaxpr contains a checkpoint (remat) primitive;
* Taylor slopes 1 and 2 (``assert_taylor_slopes``) for the nonlinear parameters only: ``RotatePair.angle`` and the
  ``ButterworthIIR`` corner frequencies, steps ``h = 1e-2 / 2^k``, ``k = 0 .. 4``, away from every declared
  non-smooth point. The objective is ``sum_c w_c sum_t T(m).acc^2 dt`` with distinct component weights
  ``w_c``: a rotation preserves ``sum_c a_c^2``, so the unweighted energy is independent of the angle.

``n_ops`` per transform follows the contract: baseline ``8 (k + 1) capacity``; window, pad, taper ``4 capacity``;
rotate ``8 capacity``; resample ``2 (2 Q + 1) capacity_out``; filter ``2 capacity (2 n_sections + 2)``, doubled for
zero phase. A deliberately wrong adjoint (1 percent too large) is shown to fail the same assertion. No reference key.
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.core.interfaces import ModelEntry, Motion
from eqhazard.motion.baseline import PolynomialBaseline
from eqhazard.motion.filters import ButterworthIIR
from eqhazard.motion.resample import SincResample
from eqhazard.motion.rotate import RotatePair
from eqhazard.motion.window import CosineTaper, TimeWindow, ZeroPad
from eqhazard.testing.jaxprs import backward_jaxpr, primitive_counts
from eqhazard.testing.tolerances import ToleranceError, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

MODES = ("jvp", "vjp", "vjp_checkpointed")
PAIRS = [(e, m) for m in MODES for e in registry.select(family="transform", ad_mode=m, allow_empty=True)]  # type: ignore[arg-type]
PAIR_IDS = [f"{e.metadata.key}-{m}" for e, m in PAIRS]


def _motion(entry: ModelEntry) -> Motion:
    return entry.smoke_case()["provenance_propagation"].motion


def _n_ops(model: Any, cap_in: int, cap_out: int) -> int:
    """Return the contract's operation budget for the adjoint and jvp identities of ``model``."""
    if isinstance(model, PolynomialBaseline):
        return 8 * (model.degree + 1) * cap_in
    if isinstance(model, RotatePair):
        return 8 * cap_in
    if isinstance(model, CosineTaper | TimeWindow | ZeroPad):
        return 4 * max(cap_in, cap_out)
    if isinstance(model, SincResample):
        q = model.half_width * max(model.up, model.down)
        return 2 * (2 * q + 1) * cap_out
    if isinstance(model, ButterworthIIR):
        n_sections = model.order if model.kind == "bandpass" else (model.order + 1) // 2
        return 2 * cap_in * (2 * n_sections + 2) * (2 if model.zero_phase else 1)
    raise AssertionError(f"no n_ops rule for {type(model).__name__}")


def _linear_map(model: Any, m: Motion) -> Callable[[Any], Any]:
    def transform(acc: Any) -> Any:
        return model(dataclasses.replace(m, acc=acc)).acc

    return transform


def _adjoint(entry: ModelEntry, scale_pullback: float = 1.0) -> tuple[float, float, float, Any, Motion, Any, int]:
    """Return ``lhs, rhs, scale, cotangent, motion, model, n_ops`` of the dot-product test."""
    model = entry.factory()
    m = _motion(entry)
    transform = _linear_map(model, m)
    rng = np.random.default_rng(11)
    dx = jnp.asarray(rng.normal(size=m.acc.shape), dtype=m.acc.dtype)
    t_dx = transform(dx)
    y = jnp.asarray(rng.normal(size=t_dx.shape), dtype=m.acc.dtype)
    _, pullback = jax.vjp(transform, m.acc)
    (t_t_y,) = pullback(y)
    lhs = float(jnp.vdot(t_dx, y))
    rhs = scale_pullback * float(jnp.vdot(dx, t_t_y))
    scale = float(jnp.linalg.norm(t_dx) * jnp.linalg.norm(y) + jnp.linalg.norm(dx) * jnp.linalg.norm(t_t_y))
    return lhs, rhs, scale, t_t_y, m, model, _n_ops(model, m.acc.shape[-1], t_dx.shape[-1])


def test_every_declared_mode_has_entries_and_pairs_cover_the_registry():
    """The generated pairs are exactly the declared modes of the 7 transforms (R8): filter alone has the third mode."""
    by_mode = {m: sorted(e.metadata.key for e, mm in PAIRS if mm == m) for m in MODES}
    all_keys = sorted(e.metadata.key for e in registry.select(family="transform"))
    assert by_mode["jvp"] == all_keys
    assert by_mode["vjp"] == all_keys
    assert by_mode["vjp_checkpointed"] == ["motion.filters.butterworth"]
    assert not registry.select(family="transform", ad_mode="vjp_implicit", allow_empty=True)
    print(f"AD pairs per mode: { {m: len(v) for m, v in by_mode.items()} }")


@pytest.mark.parametrize(("entry", "mode"), PAIRS, ids=PAIR_IDS)
def test_declared_mode_works(entry, mode, request):
    """Each (entry, mode) pair: jvp equals T dx, vjp satisfies the adjoint identity, vjp_checkpointed has a remat."""
    model = entry.factory()
    m = _motion(entry)
    transform = _linear_map(model, m)
    if mode == "vjp":
        lhs, rhs, scale, t_t_y, m, model, n_ops = _adjoint(entry)
        assert_roundoff(
            lhs - rhs, scale=scale, n_ops=n_ops, dtype=m.acc.dtype, label=f"{request.node.name} adjoint lhs={lhs:.6e}"
        )
        pad = ~np.asarray(m.mask)[..., None, :] & np.ones(m.acc.shape, dtype=bool)
        assert np.all(np.asarray(t_t_y)[pad] == 0.0), "cotangent of padded input samples must be exactly 0"
    elif mode == "jvp":
        rng = np.random.default_rng(12)
        dx = jnp.asarray(rng.normal(size=m.acc.shape), dtype=m.acc.dtype)
        t_dx = transform(dx)
        _, jvp_out = jax.jvp(transform, (m.acc,), (dx,))
        n_ops = _n_ops(model, m.acc.shape[-1], t_dx.shape[-1])
        assert_roundoff(
            float(jnp.linalg.norm(jvp_out - t_dx)),
            scale=float(jnp.linalg.norm(t_dx)),
            n_ops=n_ops,
            dtype=m.acc.dtype,
            label=f"{request.node.name} jvp vs T dx",
        )
    else:

        def energy(x: Any) -> Any:
            acc, n_valid = x  # n_valid is an argument so that check_motion sees a value under make_jaxpr
            return jnp.sum(model(dataclasses.replace(m, acc=acc, n_valid=n_valid)).acc ** 2)

        counts = primitive_counts(backward_jaxpr(energy, (m.acc, m.n_valid)))
        names = [n for n in counts if "checkpoint" in n or "remat" in n]
        assert names, f"{entry.metadata.key}: no checkpoint primitive in the pullback; primitives {sorted(counts)}"
        assert math.isfinite(float(energy((m.acc, m.n_valid))))


def test_adjoint_assertion_is_not_vacuous():
    """A pullback that is 1 percent too large exceeds the adjoint tolerance, so the test above can fail."""
    entry = registry.get("motion.rotate.pair")
    lhs, rhs, scale, _, m, _, n_ops = _adjoint(entry, scale_pullback=1.01)
    with pytest.raises(ToleranceError):
        assert_roundoff(lhs - rhs, scale=scale, n_ops=n_ops, dtype=m.acc.dtype, label="wrong adjoint 1.01")


def _weighted_energy(out: Motion, weights: Any) -> Any:
    masked = jnp.where(out.mask[..., None, :], out.acc, 0.0)
    return jnp.sum(masked**2 * weights[:, None]) * out.dt


def _taylor(objective: Callable[[Any], Any], x0: Any, direction: Any, scale_label: str, n_ops: int) -> None:
    grad = jax.grad(objective)(x0)
    d_rev = float(jnp.vdot(grad, direction))
    d_fwd = float(jax.jvp(objective, (x0,), (direction,))[1])
    assert_roundoff(
        d_rev - d_fwd,
        scale=abs(d_rev),
        n_ops=n_ops,
        dtype=np.float64,
        label=f"{scale_label} reverse vs forward directional derivative",
    )
    j0 = float(objective(x0))
    hs = [1e-2 / 2**k for k in range(5)]
    r0 = [abs(float(objective(x0 + h * direction)) - j0) for h in hs]
    r1 = [abs(float(objective(x0 + h * direction)) - j0 - h * d_rev) for h in hs]
    assert_taylor_slopes(hs, r0, r1, scale=j0, label=f"{scale_label} J0={j0:.6e}")


def test_taylor_slopes_rotation_angle():
    """J(theta) = sum_c w_c sum_t a'_c^2 dt has remainder slopes 1 and 2 at theta = 0.3 rad (E5, no kink)."""
    entry = registry.get("motion.rotate.pair")
    m = _motion(entry)
    weights = jnp.asarray([1.0, 3.0] + [2.0] * (m.acc.shape[-2] - 2))

    def objective(theta: Any) -> Any:
        return _weighted_energy(RotatePair(angle=theta)(m), weights)

    _taylor(objective, jnp.asarray(0.3), jnp.asarray(1.0), "rotate angle theta=0.3", n_ops=8 * m.acc.shape[-1])


@pytest.mark.parametrize("zero_phase", [False, True], ids=["causal", "zero_phase"])
def test_taylor_slopes_filter_corners(zero_phase, request):
    """J(f_low, f_high) of a bandpass N = 2 has remainder slopes 1 and 2 at the P01-C08 corners (0.5, 20 Hz)."""
    entry = registry.get("motion.filters.butterworth")
    m = _motion(entry)
    cap = m.acc.shape[-1]
    weights = jnp.ones(m.acc.shape[-2])
    base = jnp.asarray([0.5, 20.0])
    direction = jax.random.normal(jax.random.key(7), (2,)) * base  # relative step: h moves each corner by h x value

    def objective(f: Any) -> Any:
        model = ButterworthIIR(f_low=f[0], f_high=f[1], order=2, kind="bandpass", zero_phase=zero_phase)
        return _weighted_energy(model(m), weights)

    n_ops = 8 * cap * (2 * 2 + 2)
    _taylor(objective, base, direction, request.node.name, n_ops=n_ops)
