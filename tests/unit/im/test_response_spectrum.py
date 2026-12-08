"""Unit tests of ``eqhazard.im.response_spectrum`` (contract phase-02 section 2.2, E8; P02-C03 per-module list).

Laws: E8 (SD, PSV = omega SD, PSA = omega^2 SD, SA = absolute acceleration peak) on the exact recurrence E4. Expected
values are rebuilt here from the closed form of E1 for a constant input (zeta = 0) or from the independent NumPy
implementation ``sdof_peaks_np``. No reference key is read.
"""

import dataclasses
import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eqhazard import registry
from eqhazard.core import units
from eqhazard.core.interfaces import Motion
from eqhazard.im import _common, sdof
from eqhazard.im.response_spectrum import ResponseSpectrum, response_spectrum
from eqhazard.motion.provenance import Provenance
from eqhazard.testing.invariants import check_time_shift_invariance, pad_start
from eqhazard.testing.strategies import synthetic_records
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

DT = 0.01


def test_response_spectrum_hand_case_constant_acceleration():
    """E8 hand case (E1, zeta = 0, a = 1 constant): SD = 2 / w^2, PSV = 2 / w, PSA = SA = 2."""
    t, dt, n = 1.0, 0.25, 5
    w = 2.0 * math.pi / t
    acc = jnp.ones((1, n))
    kinds = ("SD", "PSV", "PSA", "SA")
    out = response_spectrum(acc, jnp.asarray(n), dt, jnp.asarray([t]), jnp.asarray([0.0]), kinds)
    assert out.shape == (1, 4, 1, 1)
    expected = np.asarray([2.0 / w**2, 2.0 / w, 2.0, 2.0]).reshape(1, 4, 1, 1)
    assert_array_roundoff(out, expected, n_ops=32 * n + 66, dtype=np.float64, label="unit response_spectrum hand case")
    flipped = response_spectrum(acc, jnp.asarray(n), dt, jnp.asarray([t]), jnp.asarray([0.0]), kinds[::-1])
    assert_array_roundoff(
        flipped, np.asarray(out)[:, ::-1], n_ops=4, dtype=np.float64, label="unit response_spectrum kind order"
    )


KEY = "im.response_spectrum"


def test_response_spectrum_is_registered_with_declared_modes():
    """The class registers under its contract key (im family) with the declared AD modes and invariants."""
    entry = registry.get(KEY)
    meta = entry.metadata
    assert meta is ResponseSpectrum.metadata
    assert meta.family == "im"
    assert meta.ad_modes == frozenset({"jvp", "vjp", "vjp_checkpointed"})
    assert meta.invariants == frozenset({"amplitude_linearity", "time_shift_invariance"})
    assert isinstance(entry.factory(), ResponseSpectrum)
    assert set(entry.smoke_case()) == set(meta.invariants)


def test_response_spectrum_entry_names_units_degrees():
    """Entries are ``<kind>:<comp>`` kind-major then component then period, in m, m/s, m/s^2, m/s^2, degree 1 (E8)."""
    motion, periods, damping = _common.smoke_pair()
    kinds = ("PSA", "SD", "PSV", "SA")
    out = ResponseSpectrum(kinds=kinds)(motion, periods=periods, damping=damping)
    assert out.names == tuple(f"{k}:{c}" for k in kinds for c in motion.components for _ in range(4))
    unit_of = {
        "SD": units.LENGTH_UNITS[1],
        "PSV": units.VELOCITY_UNITS[0],
        "PSA": units.ACC_UNITS,
        "SA": units.ACC_UNITS,
    }
    assert out.units == tuple(unit_of[k] for k in kinds for _ in range(8))
    assert out.degrees == (1,) * 32
    assert out.values.shape == (32,)
    expected = np.tile(np.asarray(periods), 8)
    assert_array_roundoff(out.periods, expected, n_ops=4, dtype=np.float64, label="unit response_spectrum periods")


def test_time_shift_invariance_needs_a_record_starting_at_zero():
    """E2: zero padding before a record with a_0 != 0 adds a ramp and changes the response; a_0 = 0 does not."""
    motion, periods, damping = _common.smoke_pair()
    im = registry.get(KEY).factory()
    nonzero_start = motion.acc[..., 0] != 0.0
    assert bool(jnp.any(nonzero_start))
    base = im(motion, periods=periods, damping=damping)
    shifted = im(pad_start(motion, 17), periods=periods, damping=damping)
    assert float(jnp.max(jnp.abs(shifted.values - base.values))) > 1e-6 * float(jnp.max(jnp.abs(base.values)))
    case = registry.get(KEY).smoke_case()["time_shift_invariance"]
    assert bool(jnp.all(case.im.motion.acc[..., 0] == 0.0))
    check_time_shift_invariance(registry.get(KEY), case)


PERIODS = (0.05, 0.2, 1.0, 5.0)
KINDS = ("SD", "PSV", "PSA", "SA")
N_TIME = 512


@given(rec=synthetic_records(n_time=N_TIME), n_valid=st.integers(min_value=2, max_value=N_TIME))
def test_response_spectrum_class_matches_numpy_implementation(rec, n_valid):
    """E8 via the class equals the independent NumPy loop ``sdof_peaks_np`` entry by entry (C03 tolerance E19 v)."""
    motion = dataclasses.replace(rec, n_valid=jnp.asarray(n_valid))
    damping = 0.05
    out = ResponseSpectrum(kinds=KINDS)(motion, periods=jnp.asarray(PERIODS), damping=damping)
    acc = np.asarray(motion.acc)
    dt = float(motion.dt)
    ref = [
        sdof.sdof_peaks_np(acc[c], n_valid, dt, np.asarray(PERIODS), np.asarray([damping])) for c in range(acc.shape[0])
    ]
    expected = np.concatenate([ref[c][k][:, 0] for k in KINDS for c in range(acc.shape[0])])
    omega = 2.0 * math.pi / np.asarray(PERIODS)
    scale = max(float(np.max(np.concatenate([r["PSV"] for r in ref]))), dt * float(np.max(np.abs(acc[:, :n_valid]))))
    factor = np.concatenate(
        [
            {"SD": 1.0 / omega, "PSV": 1.0 + 0 * omega, "PSA": omega, "SA": omega * (1.0 + 2.0 * damping)}[k]
            for k in KINDS
            for _ in range(acc.shape[0])
        ]
    )
    assert_roundoff(
        float(np.max(np.abs(np.asarray(out.values) - expected) / factor)),
        scale=scale,
        n_ops=32 * n_valid + 66,
        dtype=np.float64,
        label="unit response_spectrum class vs numpy",
    )


def _motion(batch=(), n=128, n_valid=None, seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    acc = rng.standard_normal((*batch, 2, n)).astype(dtype)
    nv = jnp.full(batch, n if n_valid is None else n_valid, dtype=jnp.int32)
    return Motion.create(
        jnp.asarray(acc),
        jnp.asarray(DT, dtype),
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:unit response_spectrum",
        n_valid=nv,
        components=("H1", "H2"),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_response_spectrum_dtype_preserved(dtype):
    """Library code is dtype generic: values and periods keep the dtype of the record."""
    m = _motion(dtype=dtype)
    out = ResponseSpectrum(kinds=KINDS)(m, periods=jnp.asarray([0.2, 1.0], dtype), damping=0.05)
    assert out.values.dtype == jnp.dtype(dtype)
    fn = response_spectrum(m.acc, m.n_valid, DT, jnp.asarray([0.2], dtype), jnp.asarray([0.05], dtype), KINDS)
    assert fn.dtype == jnp.dtype(dtype)


def test_response_spectrum_jit_eager_vmap_loop_agree():
    """jit, eager, ``eqx.filter_vmap`` over a batch of 3 and a Python loop agree at the E19 tolerance."""
    m = _motion(batch=(3,), n=128)
    n = jnp.asarray([128, 100, 77])
    per, damp = jnp.asarray(PERIODS), jnp.asarray([0.02, 0.05])

    def call(a, nv):
        return response_spectrum(a, nv, DT, per, damp, KINDS)

    eager = call(m.acc, n)
    jitted = eqx.filter_jit(call)(m.acc, n)
    vmapped = eqx.filter_vmap(call)(m.acc, n)
    looped = jnp.stack([call(m.acc[i], n[i]) for i in range(3)])
    assert eager.shape == (3, 2, 4, 4, 2)
    scale = max(float(jnp.max(eager[..., 1, :, :])), DT * float(jnp.max(jnp.abs(m.acc))))
    omega_max = 2.0 * math.pi / min(PERIODS) ** 1
    for name, other in (("jit", jitted), ("vmap", vmapped), ("loop", looped)):
        assert_roundoff(
            float(jnp.max(jnp.abs(eager - other))) / omega_max,
            scale=scale,
            n_ops=32 * 128 + 64,
            dtype=np.float64,
            label=f"unit response_spectrum {name} vs eager",
        )


def test_response_spectrum_one_trace_per_shape():
    """Equal shapes with different values trace once (periods and acceleration are arrays, kinds are static)."""
    dampings = jnp.asarray([0.05])

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(acc, n, periods):
        return response_spectrum(acc, n, DT, periods, dampings, KINDS)

    for seed in range(3):
        m = _motion(seed=seed, n=64)
        f(m.acc, jnp.asarray(64 - seed), jnp.asarray(PERIODS) * (1.0 + seed))


@pytest.mark.parametrize("kinds", [(), ("SD", "SD")])
def test_response_spectrum_invalid_kinds_raise(kinds):
    """Empty or duplicated kinds raise ValueError (unknown names are rejected by the Literal type)."""
    with pytest.raises(ValueError, match="kinds"):
        ResponseSpectrum(kinds=kinds)
    m = _motion(n=64)
    with pytest.raises(ValueError, match="kinds"):
        response_spectrum(m.acc, m.n_valid, DT, jnp.asarray([1.0]), jnp.asarray([0.05]), kinds)


@pytest.mark.parametrize(
    ("periods", "damping", "n_valid", "match"),
    [
        ([0.0], 0.05, 64, "periods"),
        ([-1.0], 0.05, 64, "periods"),
        ([1.0], 1.0, 64, "dampings"),
        ([1.0], -0.1, 64, "dampings"),
        ([1.0], 0.05, 1, "n_valid"),
    ],
)
def test_response_spectrum_invalid_config_raises(periods, damping, n_valid, match):
    """Out-of-range concrete arguments raise ValueError naming the argument; a record in g is refused."""
    m = _motion(n=64, n_valid=n_valid)
    with pytest.raises(ValueError, match=match):
        ResponseSpectrum(kinds=KINDS)(m, periods=jnp.asarray(periods), damping=damping)
    wrong_units = Motion.create(m.acc, DT, provenance=m.provenance, source=m.source, units="g", components=m.components)
    with pytest.raises(ValueError, match="m/s"):
        ResponseSpectrum(kinds=KINDS)(wrong_units, periods=jnp.asarray([1.0]), damping=0.05)


def test_response_spectrum_nan_padding_ignored():
    """Samples at k >= n_valid never influence the entries, even when NaN."""
    n_valid, n = 40, 64
    clean = _motion(n=n, n_valid=n_valid)
    dirty_acc = clean.acc.at[..., n_valid:].set(jnp.nan)
    dirty = dataclasses.replace(clean, acc=dirty_acc)
    clean = dataclasses.replace(clean, acc=clean.acc.at[..., n_valid:].set(0.0))
    im = ResponseSpectrum(kinds=KINDS)
    a = im(dirty, periods=jnp.asarray([0.3, 1.0]), damping=0.05)
    b = im(clean, periods=jnp.asarray([0.3, 1.0]), damping=0.05)
    assert bool(jnp.all(jnp.isfinite(a.values)))
    assert np.array_equal(np.asarray(a.values), np.asarray(b.values))
