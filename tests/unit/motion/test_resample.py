"""SincResample, kaiser_sinc_taps, fir_response, design_bounds, rational_ratio (contract 2.4, E6 to E8; P01-C01, W3).

Laws checked: the polyphase gather reproduces E6 on a hand-computable case (an impulse at input sample k0 gives
y[m] = h[m M - k0 L], read from the taps), the output capacity and ``n_valid`` rule floor((n - 1) L / M) + 1,
dt' = dt M / L, dtype preserved, jit, eager and vmap agree on a batched NaN-padded record, invalid configuration
raises, padding is exactly zero, provenance and source bookkeeping, no retrace, registry slot. The tap values and the
stopband bound are verified against an independent rebuild in ``tests/verification/motion/test_resample_rotate.py``.
No reference key.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.core.interfaces import Motion
from eqhazard.motion.provenance import Provenance, combine
from eqhazard.motion.resample import (
    SincResample,
    design_bounds,
    fir_response,
    kaiser_sinc_taps,
    rational_ratio,
)
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

CAP = 512
NV = (512, 300, 17)
DT = 0.01
KEY = "motion.resample.kaiser_sinc"
DESIGN = {"half_width": 8, "beta": 6.0, "passband_edge": 0.8, "stopband_edge": 1.0}


def _rs(up: int = 3, down: int = 2, **over: float) -> SincResample:
    return SincResample(up=up, down=down, **{**DESIGN, **over})  # pyright: ignore[reportArgumentType]


def _batched(dtype: type = np.float64, tag: Provenance = Provenance.SYNTHETIC_STOCHASTIC) -> Motion:
    """Batched Motion (3, 2, 512) with NaN padding beyond n_valid (512, 300, 17)."""
    rng = np.random.default_rng(5)
    acc = rng.normal(size=(3, 2, CAP))
    nv = np.asarray(NV)
    acc[np.broadcast_to(np.arange(CAP)[None, None, :] >= nv[:, None, None], acc.shape)] = np.nan
    return Motion(
        acc=jnp.asarray(acc, dtype=dtype),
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
        config_hash="h0",
    )


@pytest.mark.parametrize(("up", "down"), [(2, 1), (1, 2), (3, 2)], ids=["2/1", "1/2", "3/2"])
def test_resample_hand_case(up, down):
    """An impulse at input sample k0 gives y[m] = h[m M - k0 L] (E6), zero where |m M - k0 L| > Q."""
    k0 = 100
    acc = np.zeros((1, 256))
    acc[0, k0] = 1.0
    m = Motion.create(jnp.asarray(acc), DT, provenance=Provenance.SYNTHETIC_STOCHASTIC, source="analytic:impulse")
    rs = _rs(up, down)
    out = rs(m)
    r = max(up, down)
    q = DESIGN["half_width"] * r
    h = kaiser_sinc_taps(
        up, down, DESIGN["half_width"], DESIGN["beta"], DESIGN["passband_edge"], DESIGN["stopband_edge"]
    )
    assert h.shape == (2 * q + 1,)
    n_out = out.acc.shape[-1]
    expected = np.zeros(n_out)
    for mm in range(n_out):
        n = mm * down - k0 * up
        if abs(n) <= q:
            expected[mm] = h[n + q]
    assert np.count_nonzero(expected) > q // down  # the response is actually exercised
    assert_array_roundoff(
        out.acc[0], expected, n_ops=2 * q + 1, dtype=np.float64, label=f"resample impulse response {up}/{down}"
    )


@pytest.mark.parametrize(
    ("up", "down", "cap", "nv"),
    [(2, 1, 256, 200), (1, 2, 255, 255), (3, 2, 256, 1), (3, 2, 100, 0), (1, 1, 64, 64), (5, 3, 301, 17)],
)
def test_resample_capacity_n_valid_dt_rule(up, down, cap, nv):
    """Capacity floor((cap - 1) L / M) + 1, n_valid floor((n - 1) L / M) + 1 (0 for 0), dt' = dt M / L (E6)."""
    m = Motion.create(
        jnp.ones((1, cap)),
        DT,
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:ones",
        n_valid=jnp.asarray(nv),
    )
    out = _rs(up, down)(m)
    assert out.acc.shape == (1, (cap - 1) * up // down + 1)
    assert int(out.n_valid) == (0 if nv == 0 else (nv - 1) * up // down + 1)
    assert_roundoff(
        float(out.dt) - DT * down / up, scale=DT, n_ops=4, dtype=np.float64, label=f"resample dt {up}/{down}"
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_resample_dtype_preserved(dtype):
    """Output acc keeps the input dtype (taps are cast to ``acc.dtype``)."""
    out = _rs()(_batched(dtype))
    assert out.acc.dtype == np.dtype(dtype)
    assert out.n_valid.dtype == jnp.int32


def test_resample_jit_eager_vmap_agree():
    """Eager, filter_jit and vmap over records agree on (3, 2, 512), n_valid (512, 300, 17), NaN padding."""
    m = _batched()
    t = _rs()
    eager = t(m)
    jitted = eqx.filter_jit(t)(m)
    assert_array_roundoff(jitted.acc, eager.acc, n_ops=CAP + 16, dtype=m.acc.dtype, label="resample jit vs eager")
    assert np.array_equal(np.asarray(jitted.n_valid), np.asarray(eager.n_valid))

    def one(acc, n_valid):
        rec = Motion.create(
            acc, m.dt, provenance=m.provenance, source=m.source, n_valid=n_valid, components=m.components
        )
        return t(rec).acc

    mapped = jax.vmap(one)(m.acc, m.n_valid)
    assert_array_roundoff(mapped, eager.acc, n_ops=CAP + 16, dtype=m.acc.dtype, label="resample vmap vs batched")
    assert not np.any(np.isnan(np.asarray(eager.acc)))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"up": 0}, "up"),
        ({"down": 0}, "down"),
        ({"up": 2, "down": 4}, "coprime"),
        ({"half_width": 0}, "half_width"),
        ({"beta": -0.5}, "beta"),
        ({"passband_edge": 0.0}, "passband_edge"),
        ({"passband_edge": 1.0, "stopband_edge": 1.0}, "passband_edge"),
        ({"stopband_edge": 1.5}, "stopband_edge"),
    ],
    ids=["up0", "down0", "gcd", "half_width0", "beta_neg", "pass0", "pass_eq_stop", "stop_gt1"],
)
def test_resample_invalid_config_raises(kwargs, match):
    """Static design checks raise ValueError naming the offending field (contract 2.4)."""
    base = {"up": 3, "down": 2, **DESIGN}
    with pytest.raises(ValueError, match=match):
        SincResample(**{**base, **kwargs})  # pyright: ignore[reportArgumentType]


def test_resample_invalid_motion_raises():
    """A Motion with a non-positive dt is refused at entry (check_motion)."""
    bad = eqx.tree_at(lambda r: r.dt, _batched(), jnp.asarray(-1.0))
    with pytest.raises(ValueError, match="dt must be positive"):
        _rs()(bad)


def test_rational_ratio():
    """dt_in / dt_out as a reduced fraction from the decimal reprs; a ratio beyond max_denominator raises."""
    assert rational_ratio(0.01, 0.005, 16) == (2, 1)
    assert rational_ratio(0.01, 0.02, 16) == (1, 2)
    assert rational_ratio(0.03, 0.02, 16) == (3, 2)
    assert rational_ratio(0.01, 0.01, 16) == (1, 1)
    with pytest.raises(ValueError, match="max_denominator"):
        rational_ratio(0.01, 0.0137, 16)
    with pytest.raises(ValueError, match="positive"):
        rational_ratio(0.0, 0.01, 16)


def test_resample_padding_zero_and_n_valid():
    """Output samples at k >= n_valid' are exactly 0 (NaN padding of the input does not leak)."""
    m = _batched()
    out = _rs()(m)
    n_out = out.acc.shape[-1]
    k = np.arange(n_out)[None, None, :]
    pad = k >= np.asarray(out.n_valid)[:, None, None]
    assert np.all(np.asarray(out.acc)[np.broadcast_to(pad, out.acc.shape)] == 0.0)
    assert np.array_equal(np.asarray(out.n_valid), (np.asarray(NV) - 1) * 3 // 2 + 1)
    assert np.array_equal(np.asarray(out.scale_factor), np.asarray(m.scale_factor))


@pytest.mark.parametrize("tag", list(Provenance), ids=lambda t: t.name)
def test_resample_provenance_source_hash(tag):
    """Provenance is combine(tag), source gains '|key', config_hash and identifiers are unchanged."""
    m = _batched(tag=tag)
    out = _rs()(m)
    assert out.provenance is combine(tag)
    assert out.source == f"{m.source}|{KEY}"
    assert (out.config_hash, out.event, out.station, out.distances) == (m.config_hash, m.event, m.station, m.distances)


def test_resample_same_shapes_trace_once():
    """Three calls with the same shapes and statics trace the jitted body once."""
    t = _rs()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(rec: Motion):
        return t(rec).acc

    base = _batched()
    for s in (1.0, 2.0, 3.0):
        run(eqx.tree_at(lambda r: r.acc, base, base.acc * s))


def test_kaiser_taps_structure_and_response_helpers():
    """Taps are symmetric with 2 Q + 1 entries; fir_response and design_bounds agree with a direct E8 evaluation."""
    up, down = 3, 2
    h = kaiser_sinc_taps(
        up, down, DESIGN["half_width"], DESIGN["beta"], DESIGN["passband_edge"], DESIGN["stopband_edge"]
    )
    q = (len(h) - 1) // 2
    assert q == DESIGN["half_width"] * max(up, down)
    assert np.array_equal(h, h[::-1])
    omega = np.linspace(0.0, math.pi, 257)
    g_test = np.array([np.sum(h * np.cos(w * np.arange(-q, q + 1))) for w in omega]) / up
    g_lib = np.asarray(fir_response(jnp.asarray(h), up, jnp.asarray(omega)))
    assert_array_roundoff(g_lib, g_test, n_ops=2 * q + 8, dtype=np.float64, label="fir_response E8 vs direct sum")
    rs = _rs(up, down)
    n_grid = 2048
    dp, ds = design_bounds(rs, n_grid)
    r = max(up, down)
    wp, ws = math.pi * DESIGN["passband_edge"] / r, math.pi * DESIGN["stopband_edge"] / r
    pass_w, stop_w = np.linspace(0.0, wp, n_grid), np.linspace(ws, math.pi, n_grid)
    g = lambda w: np.array([np.sum(h * np.cos(x * np.arange(-q, q + 1))) for x in w]) / up  # noqa: E731
    assert_roundoff(
        dp - float(np.max(np.abs(g(pass_w) - 1.0))), scale=1.0, n_ops=2 * q + 8, dtype=np.float64, label="delta_p"
    )
    assert_roundoff(
        ds - float(np.max(np.abs(g(stop_w)))), scale=1.0, n_ops=2 * q + 8, dtype=np.float64, label="delta_s"
    )
    extra = jnp.asarray([0.5 * wp, 1.5 * ws])
    dp2, ds2 = design_bounds(rs, n_grid, extra)
    assert dp2 >= dp
    assert ds2 >= ds


def test_resample_registered_once_with_declared_metadata():
    """One registry row: AD jvp and vjp, no non-smooth points, family transform, provenance invariant."""
    rows = [e for e in registry.ALL if e.metadata.key == KEY]
    assert len(rows) == 1
    md = rows[0].metadata
    assert md.family == "transform"
    assert md.ad_modes == frozenset({"jvp", "vjp"})
    assert md.non_smooth == ()
    assert md.invariants == frozenset({"provenance_propagation"})
    assert isinstance(rows[0].factory(), SincResample)
    assert set(rows[0].smoke_case()) >= set(md.invariants)
