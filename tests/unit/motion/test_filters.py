"""Unit tests of eqhazard.motion.filters (Butterworth IIR, contract phase-01 section 2.6, work order W4).

Laws checked: closed-form impulse response of the first-order section (E10 to E12), the zero-phase operator
``H^T H`` (E14) against an explicit lower-triangular Toeplitz matrix, agreement of ``sos_filter`` with
``scipy.signal.sosfilt`` (a second implementation of the same difference equations), dtype preservation,
jit, eager and vmap agreement, static and traced validity checks, padding and ``n_valid`` handling, provenance
(``combine``), the registry slot. No reference key; every expected value is derived here from the stated equation.
"""

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import signal

from eqhazard import registry
from eqhazard.core.interfaces import Motion
from eqhazard.motion.filters import (
    ENTRIES,
    ButterworthIIR,
    analytic_magnitude,
    butterworth_poles,
    butterworth_sos,
    section_conditioning,
    sos_filter,
    sos_filtfilt,
    sos_response,
)
from eqhazard.motion.provenance import Provenance, combine
from eqhazard.testing.invariants import CATALOG
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

KEY = "motion.filters.butterworth"
TAG = Provenance.SYNTHETIC_STOCHASTIC
DT = 0.01
CAP = 512
NV = (512, 300, 17)


def _model(
    kind: str = "bandpass",
    order: int = 2,
    zero_phase: bool = False,
    f_low: float = 0.5,
    f_high: float = 20.0,
    dtype=jnp.float64,
) -> ButterworthIIR:
    return ButterworthIIR(
        f_low=jnp.asarray(f_low, dtype=dtype),
        f_high=jnp.asarray(f_high, dtype=dtype),
        order=order,
        kind=kind,  # pyright: ignore[reportArgumentType]  # why: test passes a str built from a parametrize id
        zero_phase=zero_phase,
    )


def _batched(seed: int = 0, dtype=jnp.float64, tag: Provenance = TAG) -> Motion:
    """Batched Motion (3, 2, 512), n_valid (512, 300, 17), NaN padding."""
    rng = np.random.default_rng(seed)
    acc = rng.normal(size=(3, 2, CAP))
    nv = np.asarray(NV)
    acc[np.broadcast_to(np.arange(CAP)[None, None, :] >= nv[:, None, None], acc.shape)] = np.nan
    return Motion(
        acc=jnp.asarray(acc, dtype=dtype),
        dt=jnp.asarray(DT, dtype=dtype),
        n_valid=jnp.asarray(nv, dtype=jnp.int32),
        scale_factor=jnp.asarray([1.0, 2.0, 0.5], dtype=dtype),
        components=("H1", "H2"),
        units="m/s^2",
        provenance=tag,
        source="analytic:test",
        event="ev",
        station="st",
        distances=(("rrup", 12.5),),
        config_hash="h0",
    )


def _single(n: int = 64, cap: int = 64, seed: int = 1, comps: tuple[str, ...] = ("H1",), dt: float = DT) -> Motion:
    acc = np.random.default_rng(seed).normal(size=(len(comps), cap))
    return Motion.create(
        jnp.asarray(acc),
        dt,
        provenance=TAG,
        source=f"analytic:s{seed}",
        components=comps,
        n_valid=jnp.asarray(n, dtype=jnp.int32),
        config_hash="h1",
    )


def _impulse_motion(n: int, index: int, dt: float = DT) -> Motion:
    acc = np.zeros((1, n))
    acc[0, index] = 1.0
    return Motion.create(jnp.asarray(acc), dt, provenance=TAG, source="analytic:impulse")


def _lowpass_n1_h(f_high: float, dt: float, n: int) -> np.ndarray:
    """Impulse response of the first-order lowpass built from E10 and E12 (hand derivation, NumPy).

    sigma = Omega(f_high) = c tan(pi f dt), c = 2 / dt; a1 = (sigma - c) / (sigma + c); numerator (g, g) with
    g = sigma / (c + sigma) so that |H(z = 1)| = 1; y[n] = g (x[n] + x[n-1]) - a1 y[n-1].
    """
    c = 2.0 / dt
    sigma = c * math.tan(math.pi * f_high * dt)
    a1 = (sigma - c) / (sigma + c)
    g = sigma / (c + sigma)
    h = np.zeros(n)
    h[0] = g
    h[1] = g * (1.0 - a1)
    for k in range(2, n):
        h[k] = -a1 * h[k - 1]
    return h


# ----------------------------------------------------------------------------------------------------------
# Hand case
# ----------------------------------------------------------------------------------------------------------
def test_butterworth_hand_case_first_order_lowpass_impulse_response(request):
    """N = 1 lowpass: impulse response equals the closed form of E10 to E12 (causal), and ``H^T H`` for zero phase."""
    n, idx, f_high = 64, 20, 5.0
    h = _lowpass_n1_h(f_high, DT, n)
    causal = _model("lowpass", 1, f_high=f_high)(_impulse_motion(n, 0))
    assert_array_roundoff(
        causal.acc[0], h, n_ops=4 * n + 16, dtype=np.float64, label=f"{request.node.name} causal impulse response"
    )
    # zero phase: y = H^T H e_idx with H the explicit lower-triangular Toeplitz matrix built from h
    big_h = np.zeros((n, n))
    for k in range(n):
        big_h[k:, k] = h[: n - k]
    e = np.zeros(n)
    e[idx] = 1.0
    expected = big_h.T @ (big_h @ e)
    zp = _model("lowpass", 1, zero_phase=True, f_high=f_high)(_impulse_motion(n, idx))
    assert_array_roundoff(
        zp.acc[0], expected, n_ops=4 * n + 16, dtype=np.float64, label=f"{request.node.name} zero-phase H^T H"
    )


def test_sos_filter_matches_scipy_sosfilt(request):
    """The scan recursion equals ``scipy.signal.sosfilt`` (same direct form II transposed) on a random record."""
    n = 1024
    x = np.random.default_rng(3).normal(size=(2, n))
    sos = butterworth_sos("bandpass", 2, 0.5, 20.0, DT)
    ref = signal.sosfilt(np.array(sos), x, axis=-1)
    out = sos_filter(sos, jnp.asarray(x), jnp.asarray(n, dtype=jnp.int32))
    assert_array_roundoff(
        out, ref, n_ops=4 * n + 16 * 2, dtype=np.float64, label=f"{request.node.name} sosfilt N=2 bandpass n={n}"
    )


def test_sos_filtfilt_matches_reversed_scipy_passes_with_padding(request):
    """Zero phase on a record with NaN padding equals reverse, filter, reverse, filter on the valid prefix."""
    n_valid, cap = 300, 512
    x = np.random.default_rng(4).normal(size=(2, cap))
    x[:, n_valid:] = np.nan
    sos = butterworth_sos("lowpass", 3, 0.5, 20.0, DT)
    xv = x[:, :n_valid]
    fwd = signal.sosfilt(np.array(sos), xv, axis=-1)
    ref = signal.sosfilt(np.array(sos), fwd[:, ::-1], axis=-1)[:, ::-1]
    out = np.asarray(sos_filtfilt(sos, jnp.asarray(x), jnp.asarray(n_valid, dtype=jnp.int32)))
    assert_array_roundoff(
        out[:, :n_valid], ref, n_ops=8 * n_valid + 16 * 3, dtype=np.float64, label=f"{request.node.name} lowpass N=3"
    )
    assert np.all(out[:, n_valid:] == 0.0)


# ----------------------------------------------------------------------------------------------------------
# Design helpers
# ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["bandpass", "lowpass", "highpass"])
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_butterworth_sos_shape_normalisation_and_unit_gain(kind, order, request):
    """Row layout (b0 b1 b2 a0 a1 a2), a0 exactly 1, and unit gain at the reference point of E12."""
    f_low, f_high = 0.5, 20.0
    sos = np.asarray(butterworth_sos(kind, order, f_low, f_high, DT))
    n_sections = order if kind == "bandpass" else (order + 1) // 2
    assert sos.shape == (n_sections, 6)
    assert np.all(sos[:, 3] == 1.0)
    if kind == "lowpass":
        zi = 1.0 + 0.0j
    elif kind == "highpass":
        zi = -1.0 + 0.0j
    else:
        c = 2.0 / DT
        w0 = 2.0 * math.atan(math.sqrt(c * math.tan(math.pi * f_low * DT) * c * math.tan(math.pi * f_high * DT)) / c)
        zi = complex(math.cos(w0), -math.sin(w0))
    h = 1.0 + 0.0j
    for b0, b1, b2, a0, a1, a2 in sos:
        h *= (b0 + b1 * zi + b2 * zi**2) / (a0 + a1 * zi + a2 * zi**2)
    assert_roundoff(
        abs(h) - 1.0, scale=1.0, n_ops=64 * order, dtype=np.float64, label=f"{request.node.name} |H| at ref"
    )


@pytest.mark.parametrize("kind", ["bandpass", "lowpass", "highpass"])
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_butterworth_poles_inside_unit_circle_and_match_roots(kind, order, request):
    """Poles are the roots of each section's denominator, all with modulus below 1, count = digital order."""
    poles = np.asarray(butterworth_poles(kind, order, 0.5, 20.0, DT))
    assert poles.shape == ((2 * order) if kind == "bandpass" else order,)
    assert np.all(np.abs(poles) < 1.0)
    sos = np.asarray(butterworth_sos(kind, order, 0.5, 20.0, DT))
    roots = np.concatenate([np.roots([1.0, r[4]] if r[5] == 0.0 else [1.0, r[4], r[5]]) for r in sos])
    assert roots.size == poles.size
    dist = max(float(np.min(np.abs(roots - p))) for p in poles)
    assert_roundoff(dist, scale=1.0, n_ops=64, dtype=np.float64, label=f"{request.node.name} pole vs np.roots")


def test_sos_response_horner_matches_power_evaluation(request):
    """``sos_response`` equals the product of section ratios evaluated with powers of ``exp`` (E16 form)."""
    dt = 0.01
    sos = np.asarray(butterworth_sos("bandpass", 3, 0.5, 20.0, dt))
    f = np.linspace(0.3, 45.0, 40)
    z = np.exp(-2j * np.pi * f * dt)
    ref = np.ones_like(z)
    for b0, b1, b2, a0, a1, a2 in sos:
        ref = ref * (b0 + b1 * z + b2 * z**2) / (a0 + a1 * z + a2 * z**2)
    out = np.asarray(sos_response(jnp.asarray(sos), jnp.asarray(f), dt))
    kappa = np.asarray(section_conditioning(jnp.asarray(sos), jnp.asarray(f), dt))
    assert_roundoff(
        float(np.max(np.abs(out - ref))),
        scale=1.0,
        n_ops=math.ceil(float(np.max(kappa))) + 16 * 3,
        dtype=np.float64,
        label=f"{request.node.name} Horner vs powers",
    )


def test_section_conditioning_hand_case_single_section():
    """For b = (1, 0, -1), a = (1, 0, 0) the conditioning at z = exp(-i theta) is 1 + 2 / |1 - z^2| (E16)."""
    sos = jnp.asarray([[1.0, 0.0, -1.0, 1.0, 0.0, 0.0]])
    f = jnp.asarray([5.0, 12.5, 30.0])
    out = np.asarray(section_conditioning(sos, f, 0.01))
    z = np.exp(-2j * np.pi * np.asarray(f) * 0.01)
    expected = 1.0 / 1.0 + 2.0 / np.abs(1.0 - z**2)
    assert_array_roundoff(out, expected, n_ops=64, dtype=np.float64, label="conditioning single section")


@pytest.mark.parametrize("kind", ["bandpass", "lowpass", "highpass"])
def test_analytic_magnitude_matches_independent_e13(kind, request):
    """``analytic_magnitude`` equals sqrt of E13 evaluated here from E10 (independent code path)."""
    order, dt, fl, fh = 3, 0.01, 0.5, 20.0
    f = np.linspace(0.2, 49.0, 60)
    c = 2.0 / dt
    om = c * np.tan(np.pi * f * dt)
    ol, oh = c * math.tan(math.pi * fl * dt), c * math.tan(math.pi * fh * dt)
    if kind == "lowpass":
        h2 = 1.0 / (1.0 + (om / oh) ** (2 * order))
    elif kind == "highpass":
        h2 = 1.0 / (1.0 + (ol / om) ** (2 * order))
    else:
        h2 = 1.0 / (1.0 + ((om**2 - ol * oh) / ((oh - ol) * om)) ** (2 * order))
    out = np.asarray(analytic_magnitude(kind, order, fl, fh, dt, jnp.asarray(f)))
    assert_array_roundoff(out, np.sqrt(h2), n_ops=64, dtype=np.float64, label=f"{request.node.name} E13")


@pytest.mark.parametrize("fn", [butterworth_sos, butterworth_poles])
def test_design_invalid_order_raises(fn):
    """Order below 1 is a static configuration error."""
    with pytest.raises(ValueError, match="order"):
        fn("lowpass", 0, 0.5, 20.0, DT)


# ----------------------------------------------------------------------------------------------------------
# Transform contract (P01-C01 per-transform quantities)
# ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("zero_phase", [False, True], ids=["causal", "zero_phase"])
def test_butterworth_dtype_preserved(dtype, zero_phase):
    """float32 in gives float32 out and float64 in gives float64 out; other fields are untouched."""
    m = _batched(dtype=dtype)
    out = _model(zero_phase=zero_phase, dtype=dtype)(m)
    assert out.acc.dtype == jnp.dtype(dtype)
    assert out.dt.dtype == m.dt.dtype
    assert out.n_valid.dtype == m.n_valid.dtype
    assert bool(jnp.all(jnp.isfinite(out.acc)))
    # corners stored in the other dtype are cast to the record dtype, not promoted
    other = jnp.float64 if dtype == jnp.float32 else jnp.float32
    assert _model(zero_phase=zero_phase, dtype=other)(m).acc.dtype == jnp.dtype(dtype)


@pytest.mark.parametrize("zero_phase", [False, True], ids=["causal", "zero_phase"])
def test_butterworth_jit_eager_vmap_agree(zero_phase, request):
    """Jit equals eager; vmap over the batch axis and a Python loop over records equal the batched call."""
    m = _batched()
    model = _model(order=3, zero_phase=zero_phase)
    eager = model(m).acc
    jitted = eqx.filter_jit(model)(m).acc
    n_ops = CAP + 16
    label = f"{request.node.name} {{}}"
    assert_array_roundoff(jitted, eager, n_ops=n_ops, dtype=eager.dtype, label=label.format("jit vs eager"))

    def one(acc, nv):
        return model(_rec(m, acc, nv)).acc

    vmapped = eqx.filter_vmap(one)(m.acc, m.n_valid)
    assert_array_roundoff(vmapped, eager, n_ops=n_ops, dtype=eager.dtype, label=label.format("vmap vs batched"))
    looped = jnp.stack([one(m.acc[i], m.n_valid[i]) for i in range(3)])
    assert_array_roundoff(looped, eager, n_ops=n_ops, dtype=eager.dtype, label=label.format("loop vs batched"))


def _rec(m: Motion, acc, nv) -> Motion:
    """One unbatched record of ``m`` (shape (component, time), scalar n_valid)."""
    return Motion(
        acc=acc,
        dt=m.dt,
        n_valid=nv,
        scale_factor=jnp.ones((), dtype=acc.dtype),
        components=m.components,
        units=m.units,
        provenance=m.provenance,
        source=m.source,
    )


def test_butterworth_no_retracing_for_equal_shapes():
    """Three calls with equal shapes and different values trace once."""
    model = _model(order=2, zero_phase=True)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(mdl: ButterworthIIR, m: Motion):
        return mdl(m).acc

    for seed in range(3):
        run(model, _batched(seed=seed))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"order": 0}, "order"),
        ({"order": -2}, "order"),
    ],
)
def test_butterworth_invalid_config_raises(kwargs, match):
    """Static configuration errors raise ValueError at construction."""
    with pytest.raises(ValueError, match=match):
        _model(**kwargs)


def test_butterworth_unknown_kind_raises():
    """An unknown kind string is rejected at construction (ValueError, or the runtime type check naming the field)."""
    with pytest.raises((ValueError, TypeError), match="kind"):
        _model(kind="notch")


@pytest.mark.parametrize(
    ("kind", "f_low", "f_high"),
    [
        ("bandpass", 0.0, 20.0),
        ("bandpass", 20.0, 20.0),
        ("bandpass", 25.0, 20.0),
        ("bandpass", 0.5, 50.0),
        ("bandpass", -1.0, 20.0),
        ("lowpass", 0.5, 0.0),
        ("lowpass", 0.5, 50.0),
        ("highpass", 0.0, 20.0),
        ("highpass", 60.0, 20.0),
    ],
)
def test_butterworth_invalid_corners_raise_at_runtime(kind, f_low, f_high):
    """Corner frequencies outside 0 < f < 1 / (2 dt) (or f_low >= f_high for a bandpass) fail ``eqx.error_if``."""
    m = _single()
    with pytest.raises(RuntimeError):
        _model(kind, 2, f_low=f_low, f_high=f_high)(m)
    with pytest.raises(RuntimeError):
        eqx.filter_jit(_model(kind, 2, f_low=f_low, f_high=f_high))(m)


def test_unused_corner_is_ignored_for_lowpass_and_highpass():
    """The unused corner is not validated and does not change the output."""
    m = _single(n=64, cap=64)
    a = _model("lowpass", 3, f_low=0.5, f_high=20.0)(m).acc
    b = _model("lowpass", 3, f_low=-7.0, f_high=20.0)(m).acc
    assert bool(jnp.array_equal(a, b))
    c = _model("highpass", 3, f_low=0.5, f_high=20.0)(m).acc
    d = _model("highpass", 3, f_low=0.5, f_high=-7.0)(m).acc
    assert bool(jnp.array_equal(c, d))


def test_butterworth_invalid_motion_raises_at_entry():
    """``check_motion`` runs at entry: n_valid above the capacity raises ValueError."""
    m = _single(n=64, cap=64)
    bad = dataclasses.replace(m, n_valid=jnp.asarray(65, dtype=jnp.int32))
    with pytest.raises(ValueError, match="n_valid"):
        _model()(bad)


@pytest.mark.parametrize("zero_phase", [False, True], ids=["causal", "zero_phase"])
def test_butterworth_padding_zero_and_n_valid(zero_phase, request):
    """Padding is exact zeros, NaN padding never leaks, metadata is unchanged, and a record equals its cut copy.

    The cut copy is the same record truncated to its valid length (ringing past the record is truncated).
    """
    m = _batched()
    model = _model(order=2, zero_phase=zero_phase)
    out = model(m)
    mask = np.asarray(m.mask)[:, None, :]
    acc = np.asarray(out.acc)
    assert np.all(acc[~np.broadcast_to(mask, acc.shape)] == 0.0)
    assert bool(np.all(np.isfinite(acc)))
    assert bool(jnp.array_equal(out.n_valid, m.n_valid))
    assert bool(jnp.array_equal(out.scale_factor, m.scale_factor))
    assert out.components == m.components
    assert out.units == m.units
    assert (out.event, out.station, out.distances) == (m.event, m.station, m.distances)
    for i, nv in enumerate(NV):
        cut = _rec(m, m.acc[i, :, :nv], jnp.asarray(nv, dtype=jnp.int32))
        ref = model(cut).acc
        assert_array_roundoff(
            acc[i, :, :nv],
            ref,
            n_ops=8 * nv + 16,
            dtype=np.float64,
            label=f"{request.node.name} record {i} n_valid={nv} vs cut",
        )


def test_butterworth_provenance_source_and_hash():
    """Provenance is ``combine(tag)`` for every tag (identity), the step is appended to ``source``, hash unchanged."""
    m = _single()
    for tag in Provenance:
        out = _model()(dataclasses.replace(m, provenance=tag))
        assert out.provenance is combine(tag)
    out = _model()(m)
    assert out.source == f"{m.source}|{KEY}"
    assert out.config_hash == m.config_hash


def test_filters_registered_once_with_declared_modes():
    """The module registers exactly one entry; the key is in the registry once with the three AD modes."""
    assert [e.metadata.key for e in ENTRIES] == [KEY]
    assert registry.keys().count(KEY) == 1
    meta = registry.get(KEY).metadata
    assert meta.family == "transform"
    assert meta.ad_modes == frozenset({"jvp", "vjp", "vjp_checkpointed"})
    assert meta.invariants == frozenset({"provenance_propagation"})
    assert meta.invariants <= set(CATALOG)
    assert len(meta.non_smooth) >= 4
    case = registry.get(KEY).smoke_case()
    assert set(case) == set(meta.invariants)


def test_butterworth_is_final_and_derives_provenance_by_combine():
    """The class has no subclasses; ``jax.jit`` of the transform returns a Motion with the same structure."""
    assert ButterworthIIR.__subclasses__() == []
    m = _single()
    out = eqx.filter_jit(_model())(m)
    assert jax.tree.structure(out) == jax.tree.structure(
        dataclasses.replace(m, source=f"{m.source}|{KEY}", provenance=combine(m.provenance))
    )
