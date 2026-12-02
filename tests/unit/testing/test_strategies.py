"""Hypothesis strategies (KICKOFF C8) produce inputs satisfying the invariants they document."""

import jax.numpy as jnp
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eqhazard.core.interfaces import ModelEntry, ModelMetadata, ValidityRange
from eqhazard.motion.provenance import Provenance
from eqhazard.testing import strategies as S
from eqhazard.testing.invariants import LogicTreeCase, check_covariance_psd, check_logic_tree_mean

pytestmark = pytest.mark.unit

_STUB = ModelEntry(ModelMetadata(key="stub", name="stub"), factory=lambda: None, smoke_case=dict)


@given(S.magnitudes(5.0, 7.0), S.vs30s(200.0, 800.0))
def test_magnitudes_and_vs30_in_range(m, v):
    """Drawn magnitudes and Vs30 lie inside the requested bounds."""
    assert 5.0 <= m <= 7.0
    assert 200.0 <= v <= 800.0


@given(S.planar_ruptures())
def test_planar_ruptures_are_crustal(r):
    """Dip, width and depth are inside their documented domains and ztor + w sin(dip) stays within 40 km."""
    assert 4.0 <= r["magnitude"] <= 8.5
    assert 10.0 <= r["dip"] <= 90.0
    assert 0.0 <= r["strike"] < 360.0
    assert r["width"] >= 1.0
    assert r["ztor"] + r["width"] * float(jnp.sin(jnp.deg2rad(r["dip"]))) <= 40.0 + 1e-9 or r["width"] == 1.0


@given(S.planar_ruptures((ValidityRange("magnitude", 6.0, 6.5, ""),)))
def test_planar_ruptures_respect_validity(r):
    """A magnitude validity range restricts the drawn magnitude."""
    assert 6.0 <= r["magnitude"] <= 6.5


@given(S.sites())
def test_sites_domains(s):
    """Site parameters are non-negative with Vs30 in the default range."""
    assert 150.0 <= s["vs30"] <= 1500.0
    assert s["z1p0"] >= 0.0
    assert s["z2p5"] >= 0.0


@given(S.rupture_contexts(n=4), S.site_contexts(n=4))
def test_contexts_shapes_and_ordering(r, s):
    """Contexts have one entry per scenario and satisfy rjb <= rrup."""
    assert r.magnitude.shape == r.rx.shape == s.vs30.shape == (4,)
    assert bool(jnp.all(r.rjb <= r.rrup))


@given(S.period_grids(0.05, 4.0))
def test_period_grids_inside_range_and_increasing(t):
    """Periods are strictly increasing and inside [lo, hi]."""
    assert t.shape[0] >= 2
    assert bool(jnp.all(jnp.diff(t) > 0.0))
    assert float(t[0]) >= 0.05
    assert float(t[-1]) <= 4.0


@given(S.synthetic_records(n_time=64, n_components=2))
def test_synthetic_records_are_tagged_synthetic(m):
    """Every drawn record is SYNTHETIC_STOCHASTIC with a source and finite samples."""
    assert m.provenance is Provenance.SYNTHETIC_STOCHASTIC
    assert m.source.startswith("strategy:")
    assert m.acc.shape == (2, 64)
    assert bool(jnp.all(jnp.isfinite(m.acc)))


@given(S.logic_trees(), st.integers(min_value=1, max_value=4))
def test_logic_trees_weights_sum_to_one(tree, n_levels):
    """Branch weights are positive and sum to one to round-off; the weighted mean check accepts them."""
    keys, w = tree
    assert len(keys) == w.shape[0] >= 2
    assert bool(jnp.all(w > 0.0))
    curves = jnp.outer(jnp.arange(1.0, w.shape[0] + 1.0), jnp.arange(1.0, n_levels + 1.0)) * 1e-3
    out = check_logic_tree_mean(_STUB, LogicTreeCase(curves, w, w @ curves))
    assert out["weight_sum_defect"] < 1e-12


def test_strategy_covariance_matrix_is_psd_for_drawn_periods():
    """A log-period exponential kernel on drawn period grids is PSD (strategy output feeds the checker)."""

    @given(S.period_grids())
    def inner(t):
        c = jnp.exp(-jnp.abs(jnp.log(t)[:, None] - jnp.log(t)[None, :]))
        assert check_covariance_psd(_STUB, c)["min_eigenvalue"] > -1e-10

    inner()
