"""Differentiability of ``ButterworthIIR`` (declared modes jvp, vjp, vjp_checkpointed; contract AD tier, W4 part).

No ``check_grads`` tolerances are used. Laws checked, each with its scale stated:

* adjoint (the filter is linear in ``acc``): ``<T dx, y> = <dx, T^T y>`` with ``T^T`` from ``jax.vjp``; scale
  ``||T dx||_2 ||y||_2 + ||dx||_2 ||T^T y||_2``, ``n_ops = 2 capacity (2 n_sections + 2)``, doubled for zero phase;
* jvp agrees with the linear map: ``jax.jvp(T, x, dx) = T dx``, same scale form;
* the cotangent of padded samples is exactly 0;
* Taylor slopes (1 and 2) of ``J(f) = sum(T_f(m).acc^2) dt`` in the corner frequencies, relative steps
  ``h = 1e-2 / 2^k``, ``k = 0 .. 4``, at the P01-C08 corners (away from every declared non-smooth point), with the
  reverse-mode directional derivative checked against forward mode at round-off;
* ``vjp_checkpointed``: the backward jaxpr contains a checkpoint (remat) primitive.
"""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.core.interfaces import Motion
from eqhazard.motion.filters import ButterworthIIR
from eqhazard.motion.provenance import Provenance
from eqhazard.testing.jaxprs import backward_jaxpr, primitive_counts
from eqhazard.testing.tolerances import assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

KEY = "motion.filters.butterworth"
CAP = 256
NV = (256, 200)
DT = 0.01
FL, FH = 0.5, 20.0
CASES = [
    ("bandpass", 2, False),
    ("bandpass", 3, True),
    ("lowpass", 3, False),
    ("highpass", 2, True),
]
IDS = ["bandpass2-causal", "bandpass3-zero_phase", "lowpass3-causal", "highpass2-zero_phase"]


def _n_sections(kind: str, order: int) -> int:
    return order if kind == "bandpass" else (order + 1) // 2


def _motion(seed: int = 0) -> Motion:
    rng = np.random.default_rng(seed)
    acc = rng.normal(size=(2, 2, CAP))
    nv = np.asarray(NV)
    acc[np.broadcast_to(np.arange(CAP)[None, None, :] >= nv[:, None, None], acc.shape)] = 0.0
    return Motion(
        acc=jnp.asarray(acc),
        dt=jnp.asarray(DT),
        n_valid=jnp.asarray(nv, dtype=jnp.int32),
        scale_factor=jnp.ones(2),
        components=("H1", "H2"),
        units="m/s^2",
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:ad",
    )


def _model(kind: str, order: int, zero_phase: bool, f_low=FL, f_high=FH) -> ButterworthIIR:
    return ButterworthIIR(
        f_low=jnp.asarray(f_low),
        f_high=jnp.asarray(f_high),
        order=order,
        kind=kind,  # pyright: ignore[reportArgumentType]  # why: parametrized str
        zero_phase=zero_phase,
    )


def _declares(mode: str) -> bool:
    return KEY in [e.metadata.key for e in registry.select(family="transform", ad_mode=mode)]


@pytest.mark.parametrize("mode", ["jvp", "vjp", "vjp_checkpointed"])
def test_filter_declares_mode(mode):
    """The registry lists the filter under each declared AD mode."""
    assert _declares(mode)


@pytest.mark.parametrize(("kind", "order", "zero_phase"), CASES, ids=IDS)
def test_adjoint_and_jvp_agree_with_the_linear_map(kind, order, zero_phase, request):
    """Dot-product test of the reverse mode and linearity of the forward mode, padding cotangent exactly 0."""
    m = _motion()
    model = _model(kind, order, zero_phase)

    def transform(acc):
        return model(dataclasses.replace(m, acc=acc)).acc

    rng = np.random.default_rng(5)
    x = m.acc
    dx = jnp.asarray(rng.normal(size=x.shape))
    y = jnp.asarray(rng.normal(size=x.shape))
    t_dx = transform(dx)
    _, pullback = jax.vjp(transform, x)
    (t_t_y,) = pullback(y)
    lhs, rhs = float(jnp.vdot(t_dx, y)), float(jnp.vdot(dx, t_t_y))
    scale = float(jnp.linalg.norm(t_dx) * jnp.linalg.norm(y) + jnp.linalg.norm(dx) * jnp.linalg.norm(t_t_y))
    n_ops = 2 * CAP * (2 * _n_sections(kind, order) + 2) * (2 if zero_phase else 1)
    assert_roundoff(
        lhs - rhs, scale=scale, n_ops=n_ops, dtype=np.float64, label=f"{request.node.name} adjoint lhs={lhs:.6e}"
    )
    pad = ~np.asarray(m.mask)[:, None, :] & np.ones(x.shape, dtype=bool)
    assert np.all(np.asarray(t_t_y)[pad] == 0.0)
    _, jvp_out = jax.jvp(transform, (x,), (dx,))
    assert_roundoff(
        float(jnp.linalg.norm(jvp_out - t_dx)),
        scale=float(jnp.linalg.norm(t_dx)),
        n_ops=n_ops,
        dtype=np.float64,
        label=f"{request.node.name} jvp vs T dx",
    )


@pytest.mark.parametrize(("kind", "order", "zero_phase"), CASES, ids=IDS)
def test_taylor_slopes_in_corner_frequencies(kind, order, zero_phase, request):
    """Remainders of J(f_low, f_high) = sum(T(m).acc^2) dt have slopes 1 and 2 (relative steps h = 1e-2 / 2^k)."""
    m = _motion(seed=2)
    base = jnp.asarray([FL, FH])

    # the record is an explicit argument of the jitted objective: check_motion reads n_valid concretely, which a
    # closed-over constant inside a trace does not allow (reported to the owner of motion/motion.py)
    def objective_of(f, rec):
        out = _model(kind, order, zero_phase, f_low=f[0], f_high=f[1])(rec)
        return jnp.sum(jnp.where(out.mask[..., None, :], out.acc, 0.0) ** 2) * DT

    def objective(f):
        return objective_of(f, m)

    obj = jax.jit(objective_of)
    direction = jax.random.normal(jax.random.key(7), (2,))
    direction = direction * base  # relative perturbation: step h moves each corner by h times its value
    grad = jax.grad(objective)(base)
    d_rev = float(jnp.vdot(grad, direction))
    d_fwd = float(jax.jvp(objective, (base,), (direction,))[1])
    j0 = float(obj(base, m))
    assert_roundoff(
        d_rev - d_fwd,
        scale=abs(d_rev),
        n_ops=8 * CAP * (2 * _n_sections(kind, order) + 2),
        dtype=np.float64,
        label=f"{request.node.name} reverse vs forward directional derivative",
    )
    hs = [1e-2 / 2**k for k in range(5)]
    r0, r1 = [], []
    for h in hs:
        jh = float(obj(base + h * direction, m))
        r0.append(abs(jh - j0))
        r1.append(abs(jh - j0 - h * d_rev))
    assert_taylor_slopes(hs, r0, r1, scale=j0, label=f"{request.node.name} J0={j0:.6e}")


def test_reverse_mode_is_checkpointed():
    """The pullback of the filter contains a checkpoint (remat) primitive (mode vjp_checkpointed)."""
    m = _motion()
    model = _model("bandpass", 2, True)

    def energy(x):
        acc, n_valid = x  # n_valid is an argument so that check_motion sees a value, not a closed-over constant
        return jnp.sum(model(dataclasses.replace(m, acc=acc, n_valid=n_valid)).acc ** 2)

    counts = primitive_counts(backward_jaxpr(energy, (m.acc, m.n_valid)))
    names = [n for n in counts if "checkpoint" in n or "remat" in n]
    assert names, f"no checkpoint primitive in the backward jaxpr; primitives: {sorted(counts)}"
    assert sum(counts[n] for n in names) >= 1
    assert math.isfinite(float(energy((m.acc, m.n_valid))))
