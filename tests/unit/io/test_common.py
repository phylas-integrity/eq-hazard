"""Shared reader plumbing (eqhazard.io._common): the synthetic-looking guard and RawRecord to Motion conversion.

Laws checked: the guard refuses every provenance tag ranked below SYNTHETIC_PHYSICS for text that reads as
synthetic (contract 2.7, R17); ``raw_to_motion`` converts with ``core.units`` only and pads to a static capacity.
Reference key: ``standard_gravity`` (VERIFIED) for the "g" conversion case.
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.io._common import SYNTHETIC_TOKENS, RawRecord, raw_to_motion, reject_synthetic_looking
from eqhazard.motion.provenance import Provenance, rank
from eqhazard.testing.provenance import reference
from eqhazard.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

TAGS = tuple(Provenance)
LOW_RANK = tuple(t for t in TAGS if rank(t) < rank(Provenance.SYNTHETIC_PHYSICS))
HIGH_RANK = tuple(t for t in TAGS if rank(t) >= rank(Provenance.SYNTHETIC_PHYSICS))


def _raw(values, *, units="cm/s^2", dt=0.01, component="H1", event="ev", station="st") -> RawRecord:
    v = np.asarray(values, dtype=np.float64)
    return RawRecord(
        values=v,
        dt=dt,
        units=units,
        npts=v.size,
        component=component,
        event=event,
        station=station,
        header=("line one",),
        metadata=(("k", "v"),),
    )


def test_synthetic_token_list_is_the_contract_list():
    """The token tuple is exactly the contract's six tokens."""
    assert SYNTHETIC_TOKENS == ("synthetic", "simulated", "simulation", "stochastic", "analytic:", "strategy:")


@pytest.mark.parametrize("tag", TAGS, ids=lambda t: t.name)
@pytest.mark.parametrize("token", SYNTHETIC_TOKENS)
def test_reject_synthetic_looking_by_rank(tag, token):
    """A token (any case, in any of the texts) raises for tags ranked below SYNTHETIC_PHYSICS and passes otherwise."""
    texts = ["PEER NGA STRONG MOTION DATABASE RECORD", f"prefix {token.upper()} suffix", ""]
    if tag in LOW_RANK:
        with pytest.raises(ValueError, match="synthetic-looking"):
            reject_synthetic_looking(texts, tag, source="file:test:x")
    else:
        assert reject_synthetic_looking(texts, tag, source="file:test:x") is None


@pytest.mark.parametrize("tag", TAGS, ids=lambda t: t.name)
def test_reject_synthetic_looking_clean_text_passes(tag):
    """Text without a token passes for every tag, including the low-rank ones; an empty text list passes."""
    assert reject_synthetic_looking(["Chi-Chi, Taiwan, 9/20/1999, TCU999, E", "NPTS= 7"], tag, source="s") is None
    assert reject_synthetic_looking([], tag, source="s") is None


def test_raw_to_motion_capacity_and_stacking():
    """Two components stack with m/s^2 conversion (cm/s^2 and g), pad with exact zeros and keep the argument tag."""
    g = reference("standard_gravity").value
    c1 = _raw([100.0, -250.0, 3.5, 0.0], units="cm/s^2", component="H1")
    c2 = _raw([0.5, -0.25, 0.125, 2.0], units="g", component="H2")
    tag = Provenance.SYNTHETIC_PHYSICS
    m = raw_to_motion([c1, c2], provenance=tag, source="file:test:abc", capacity=6)
    assert m.provenance is tag
    assert m.units == "m/s^2"
    assert m.components == ("H1", "H2")
    assert m.acc.shape == (2, 6)
    assert int(m.n_valid) == 4
    assert float(m.dt) == 0.01
    assert (m.source, m.event, m.station) == ("file:test:abc", "ev", "st")
    expected = np.stack([c1.values / 100.0, c2.values * g])
    assert_array_roundoff(m.acc[:, :4], expected, n_ops=2, dtype=np.float64, label="raw_to_motion cm/s^2 and g, (2,4)")
    assert np.all(np.asarray(m.acc[:, 4:]) == 0.0)

    default_cap = raw_to_motion([c1, c2], provenance=tag, source="s", capacity=None)
    assert default_cap.acc.shape == (2, 4)
    named = raw_to_motion([c1], provenance=tag, source="s", capacity=None, components=("Z",))
    assert named.components == ("Z",)
    assert jnp.array_equal(named.n_valid, jnp.asarray(4))


def test_raw_to_motion_rejects_bad_input():
    """Capacity below npts, unequal dt or npts, unknown units, empty input and component-count mismatch raise."""
    a = _raw([1.0, 2.0, 3.0])
    tag = Provenance.SYNTHETIC_STOCHASTIC
    with pytest.raises(ValueError, match="capacity"):
        raw_to_motion([a], provenance=tag, source="s", capacity=2)
    with pytest.raises(ValueError, match="dt"):
        raw_to_motion([a, dataclasses.replace(a, dt=0.02)], provenance=tag, source="s", capacity=None)
    with pytest.raises(ValueError, match="npts"):
        raw_to_motion([a, _raw([1.0, 2.0])], provenance=tag, source="s", capacity=None)
    with pytest.raises(ValueError, match="unknown acceleration unit"):
        raw_to_motion([dataclasses.replace(a, units="furlong/s^2")], provenance=tag, source="s", capacity=None)
    with pytest.raises(ValueError, match="at least one"):
        raw_to_motion([], provenance=tag, source="s", capacity=None)
    with pytest.raises(ValueError, match="component"):
        raw_to_motion([a], provenance=tag, source="s", capacity=None, components=("A", "B"))
