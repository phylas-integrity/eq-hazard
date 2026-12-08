"""Motion validation (IF-1) and the helpers of eqhazard.motion.motion (criterion P01-C01, W1 part).

Laws checked: pytree round trip, jit identity, vmap equals a Python loop over records, the closed-form gradient of the
masked energy ``E = sum(where(mask, a, 0)^2) dt`` (``dE/da = 2 dt a`` on valid samples, 0 on padding), NaN padding never
leaks (contract section 0, masking convention), static validation at construction and in ``check_motion`` (Equinox
unflatten skips ``__check_init__``). No reference key.
"""

import hashlib
import math
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core.interfaces import Motion
from eqhazard.motion.motion import (
    batch_motions,
    check_motion,
    masked_acc,
    pad_to_capacity,
    stack_components,
    step_source,
    time_axis,
    unbatch,
)
from eqhazard.motion.provenance import Provenance, combine, rank
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

TAG = Provenance.SYNTHETIC_STOCHASTIC
CAP = 512
NV = (512, 300, 17)
DT = 0.01


def _batched(tag: Provenance = TAG, seed: int = 0, config_hash: str = "h0") -> Motion:
    """Batched Motion (3, 2, 512) with NaN padding beyond n_valid (512, 300, 17)."""
    rng = np.random.default_rng(seed)
    acc = rng.normal(size=(3, 2, CAP))
    nv = np.asarray(NV)
    acc[np.broadcast_to(np.arange(CAP)[None, None, :] >= nv[:, None, None], acc.shape)] = np.nan
    return Motion(
        acc=jnp.asarray(acc),
        dt=jnp.asarray(DT),
        n_valid=jnp.asarray(nv, dtype=jnp.int32),
        scale_factor=jnp.asarray([1.0, 2.0, 0.5]),
        components=("H1", "H2"),
        units="m/s^2",
        provenance=tag,
        source="analytic:test",
        event="ev",
        station="st",
        distances=(("rrup", 12.5),),
        config_hash=config_hash,
    )


def _single(
    tag: Provenance = TAG, seed: int = 1, n: int = 64, comps: tuple[str, ...] = ("H1",), cap: int = 64
) -> Motion:
    acc = np.random.default_rng(seed).normal(size=(len(comps), cap))
    return Motion.create(
        jnp.asarray(acc),
        DT,
        provenance=tag,
        source=f"analytic:s{seed}",
        components=comps,
        n_valid=jnp.asarray(n, dtype=jnp.int32),
        event="ev",
        station="st",
        config_hash=f"h{seed}",
    )


def _all_leaves_equal(a: Motion, b: Motion) -> None:
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert jax.tree.structure(a) == jax.tree.structure(b)
    assert len(la) == len(lb)
    for x, y in zip(la, lb, strict=True):
        assert x.dtype == y.dtype
        assert x.shape == y.shape
        assert np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)


def test_motion_pytree_flatten_roundtrip():
    """Flatten and unflatten reproduce every leaf bitwise and every static field exactly."""
    m = _batched()
    leaves, treedef = jax.tree.flatten(m)
    back = jax.tree.unflatten(treedef, leaves)
    _all_leaves_equal(m, back)
    for name in ("components", "units", "source", "event", "station", "distances", "config_hash"):
        assert getattr(back, name) == getattr(m, name)
    assert back.provenance is m.provenance
    assert len(leaves) == 4  # acc, dt, n_valid, scale_factor; everything else is static


def test_jit_identity_preserves_every_field():
    """A jitted identity returns every array leaf bitwise (including NaN padding) and every static field."""
    m = _batched()
    out = eqx.filter_jit(lambda x: x)(m)
    _all_leaves_equal(m, out)
    assert out.provenance is m.provenance
    assert (out.components, out.units, out.source, out.event, out.station, out.distances, out.config_hash) == (
        m.components,
        m.units,
        m.source,
        m.event,
        m.station,
        m.distances,
        m.config_hash,
    )


def test_vmap_matches_python_loop():
    """Vmap over records of the masked energy equals a Python loop over unbatch (n_valid 512, 300, 17; NaN padding)."""
    m = _batched()

    def energy(acc, n_valid):
        rec = Motion.create(
            acc, m.dt, provenance=m.provenance, source=m.source, n_valid=n_valid, components=m.components
        )
        return jnp.sum(masked_acc(check_motion(rec)) ** 2) * rec.dt

    out = jax.vmap(energy)(m.acc, m.n_valid)
    ref = jnp.stack([jnp.sum(masked_acc(r) ** 2) * r.dt for r in unbatch(m)])
    assert out.shape == (3,)
    assert bool(jnp.all(jnp.isfinite(out)))
    assert_array_roundoff(out, ref, n_ops=CAP + 16, dtype=m.acc.dtype, label="vmap_vs_loop energy (3,2,512)")


def test_grad_of_masked_energy_closed_form():
    """d/da of sum(where(mask, a, 0)^2) dt is 2 dt a on valid samples and exactly 0 on padding (NaN padded input)."""
    m = _batched()

    def energy(acc):
        rec = Motion(
            acc=acc,
            dt=m.dt,
            n_valid=m.n_valid,
            scale_factor=m.scale_factor,
            components=m.components,
            units=m.units,
            provenance=m.provenance,
            source=m.source,
        )
        return jnp.sum(masked_acc(rec) ** 2) * rec.dt

    g = np.asarray(jax.grad(energy)(m.acc))
    mask = np.asarray(m.mask)[:, None, :] & np.ones((3, 2, CAP), dtype=bool)
    expected = 2.0 * DT * np.asarray(m.acc)
    assert np.all(g[~mask] == 0.0)
    assert not np.any(np.isnan(g))
    assert_array_roundoff(g[mask], expected[mask], n_ops=4, dtype=np.float64, label="grad masked energy (3,2,512)")
    print(f"valid samples {int(mask.sum())}, padded samples {int((~mask).sum())}, max |grad| {np.abs(g).max():.3e}")


def test_nan_padding_never_leaks():
    """masked_acc is finite, exactly zero on padding, and equals acc on valid samples; reductions stay finite."""
    m = _batched()
    assert bool(jnp.any(jnp.isnan(m.acc)))
    out = np.asarray(masked_acc(m))
    mask = np.asarray(m.mask)[:, None, :] & np.ones(out.shape, dtype=bool)
    assert np.all(np.isfinite(out))
    assert np.all(out[~mask] == 0.0)
    assert np.array_equal(out[mask], np.asarray(m.acc)[mask])
    assert math.isfinite(float(jnp.sum(out**2)))


def _good_kwargs() -> dict:
    return {
        "acc": jnp.zeros((2, 8)),
        "dt": jnp.asarray(DT),
        "n_valid": jnp.asarray(8, dtype=jnp.int32),
        "scale_factor": jnp.asarray(1.0),
        "components": ("H1", "H2"),
        "units": "m/s^2",
        "provenance": TAG,
        "source": "analytic:x",
    }


# (id, overrides, raised by the constructor (IF-1) or only by check_motion (concrete values))
INVALID = [
    ("component_count_mismatch", {"components": ("H1",)}, True),
    ("provenance_not_a_tag", {"provenance": "MEASURED"}, True),
    ("unknown_units", {"units": "furlong/s^2"}, True),
    ("duplicate_component_names", {"components": ("H1", "H1")}, True),
    ("empty_component_name", {"components": ("H1", "")}, True),
    ("n_valid_batch_shape_mismatch", {"n_valid": jnp.zeros((3,), dtype=jnp.int32)}, True),
    ("scale_factor_batch_shape_mismatch", {"scale_factor": jnp.ones((3,))}, True),
    ("dt_not_scalar", {"dt": jnp.asarray([DT, DT])}, True),
    ("n_valid_exceeds_capacity", {"n_valid": jnp.asarray(9, dtype=jnp.int32)}, False),
    ("n_valid_negative", {"n_valid": jnp.asarray(-1, dtype=jnp.int32)}, False),
    ("dt_zero", {"dt": jnp.asarray(0.0)}, False),
    ("dt_negative", {"dt": jnp.asarray(-DT)}, False),
]


@pytest.mark.parametrize(("overrides", "at_construction"), [c[1:] for c in INVALID], ids=[c[0] for c in INVALID])
def test_invalid_static_config_raises(overrides, at_construction):
    """check_motion rejects every invalid Motion; IF-1 checks (static) also raise in the constructor."""
    kwargs = {**_good_kwargs(), **overrides}
    if at_construction:
        with pytest.raises((ValueError, TypeError)):
            Motion(**kwargs)
        return
    bad = Motion(**kwargs)  # concrete-value problems are not constructor checks (they would fail under tracing)
    with pytest.raises(ValueError, match=r"n_valid|dt"):
        check_motion(bad)


def test_check_motion_passes_valid_and_returns_same_object():
    """check_motion returns its argument for valid input, batched or not, and for n_valid == capacity and 0."""
    for m in (_batched(), _single()):
        assert check_motion(m) is m
    zero = _single(n=0)
    assert check_motion(zero) is zero


def test_check_motion_catches_unflattened_invalid():
    """Unflatten skips __check_init__, so a rebuilt invalid Motion constructs; check_motion still rejects it."""
    m = _single()
    leaves, treedef = jax.tree.flatten(m)  # acc, dt, n_valid, scale_factor
    cases = {
        "n_valid_gt_capacity": [leaves[0], leaves[1], jnp.asarray(65, dtype=jnp.int32), leaves[3]],
        "dt_nonpositive": [leaves[0], jnp.asarray(0.0), leaves[2], leaves[3]],
        "scale_factor_shape": [leaves[0], leaves[1], leaves[2], jnp.ones((2,))],
        "dt_shape": [leaves[0], jnp.ones((2,)), leaves[2], leaves[3]],
    }
    for name, bad_leaves in cases.items():
        bad = jax.tree.unflatten(treedef, bad_leaves)  # no exception: validation is skipped
        assert isinstance(bad, Motion), name
        with pytest.raises(ValueError, match=r"n_valid|dt|scale_factor"):
            check_motion(bad)


def test_same_shapes_trace_once():
    """Three calls with the same shapes (different values) trace the jitted body once."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def energy(rec: Motion):
        return jnp.sum(masked_acc(rec) ** 2) * rec.dt

    base = _single(seed=1)
    recs = [eqx.tree_at(lambda r: r.acc, base, _single(seed=k).acc) for k in (1, 2, 3)]  # same statics, new values
    vals = [float(energy(r)) for r in recs]
    assert all(math.isfinite(v) for v in vals)
    assert len(set(vals)) == 3


def test_helpers_provenance_and_hash():
    """pad/unbatch keep config_hash and use combine(tag); stack/batch hash the joined input hashes; mixes raise."""
    m = _batched(tag=Provenance.SYNTHETIC_PHYSICS)
    padded = pad_to_capacity(m, CAP + 100)
    assert padded.acc.shape == (3, 2, CAP + 100)
    assert padded.provenance is combine(m.provenance)
    assert padded.config_hash == m.config_hash
    assert np.array_equal(np.asarray(padded.n_valid), np.asarray(m.n_valid))
    assert np.all(np.asarray(padded.acc[..., CAP:]) == 0.0)
    assert np.array_equal(np.asarray(padded.acc[..., :CAP]), np.asarray(m.acc), equal_nan=True)
    with pytest.raises(ValueError, match="smaller than the current capacity"):
        pad_to_capacity(m, CAP - 1)

    parts = unbatch(m)
    assert len(parts) == 3
    for i, p in enumerate(parts):
        assert p.acc.shape == (2, CAP)
        assert p.provenance is combine(m.provenance)
        assert p.config_hash == m.config_hash
        assert int(p.n_valid) == NV[i]
        assert float(p.scale_factor) == float(m.scale_factor[i])
    assert len(unbatch(parts[0])) == 1

    a, b = _single(seed=1, comps=("H1",)), _single(seed=2, comps=("H2",))
    stacked = stack_components([a, b], ("H1", "H2"))
    assert stacked.components == ("H1", "H2")
    assert stacked.acc.shape == (2, 64)
    assert stacked.config_hash == hashlib.sha256("|".join([a.config_hash, b.config_hash]).encode()).hexdigest()
    assert np.array_equal(np.asarray(stacked.acc[1]), np.asarray(b.acc[0]))

    c = _single(seed=3, comps=("H1",))
    batched = batch_motions([a, c])
    assert batched.acc.shape == (2, 1, 64)
    assert batched.provenance is a.provenance
    assert batched.config_hash == hashlib.sha256("|".join([a.config_hash, c.config_hash]).encode()).hexdigest()
    assert np.array_equal(np.asarray(batched.acc[1]), np.asarray(c.acc))

    mixed = _single(seed=4, tag=Provenance.SYNTHETIC_PHYSICS)
    with pytest.raises(ValueError, match="identical provenance"):
        batch_motions([a, mixed])
    mix_stack = stack_components([a, mixed], ("H1", "H2"))
    assert mix_stack.provenance is combine(a.provenance, mixed.provenance)
    assert rank(mix_stack.provenance) == max(rank(a.provenance), rank(mixed.provenance))
    with pytest.raises(ValueError, match="component names"):
        stack_components([a, b], ("H1",))

    assert step_source(m, "motion.test") == "analytic:test|motion.test"
    t = np.asarray(time_axis(m))
    assert t.shape == (CAP,)
    assert_roundoff(
        float(np.max(np.abs(t - np.arange(CAP) * DT))),
        scale=float(t[-1]),
        n_ops=2,
        dtype=t.dtype,
        label="time_axis k dt",
    )


ORDERS = {
    "core_first": ("eqhazard.core.interfaces", "eqhazard.motion.motion", "eqhazard.io._common"),
    "motion_first": ("eqhazard.motion.motion", "eqhazard.core.interfaces", "eqhazard.io._common"),
    "io_first": ("eqhazard.io._common", "eqhazard.motion.motion", "eqhazard.core.interfaces"),
}


@pytest.mark.parametrize("order", list(ORDERS), ids=list(ORDERS))
def test_import_orders_in_fresh_interpreters(order):
    """W1 modules import cleanly in every order (core.interfaces imports motion.provenance, no import cycle)."""
    code = "; ".join(f"import {m}" for m in ORDERS[order])
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_check_motion_accepts_a_record_captured_as_a_jit_closure():
    """A concrete Motion closed over inside jit must validate (the n_valid range check reads it with NumPy)."""
    import jax

    from eqhazard.motion.motion import check_motion
    from eqhazard.testing.motions import harmonic

    m = harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=64)

    @jax.jit
    def f(x):
        return check_motion(m).acc.sum() + x

    assert float(f(0.0)) == float(m.acc.sum())
    jaxpr = jax.make_jaxpr(lambda x: check_motion(m).acc.sum() + x)(0.0)
    assert jaxpr is not None
