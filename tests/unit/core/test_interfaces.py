"""Core interfaces import, abstract classes refuse instantiation, data classes behave (criterion P00-C09)."""

import dataclasses

import equinox as eqx
import jax.numpy as jnp
import jaxtyping
import pytest

from eqhazard.core import interfaces as I
from eqhazard.motion.provenance import Provenance
from eqhazard.testing.motions import harmonic

pytestmark = pytest.mark.unit

ABSTRACT = [
    I.AbstractMotionTransform,
    I.AbstractIntensityMeasure,
    I.AbstractGroundMotionModel,
    I.AbstractCorrelationModel,
    I.AbstractMagnitudeScaling,
    I.AbstractMFD,
    I.AbstractSource,
    I.AbstractHazardCalculator,
    I.AbstractTargetSpectrum,
    I.AbstractSelector,
    I.AbstractStochasticModel,
]


@pytest.mark.parametrize("cls", ABSTRACT, ids=lambda c: c.__name__)
def test_abstract_not_instantiable(cls):
    """An interface with abstract members cannot be instantiated."""
    with pytest.raises(TypeError, match="abstract"):
        cls()


def test_all_names_exported():
    """__all__ names exist and cover the D1 data classes and abstract classes."""
    for name in I.__all__:
        assert hasattr(I, name), name
    for cls in ABSTRACT:
        assert cls.__name__ in I.__all__


def _motion(**kw):
    return I.Motion.create(jnp.ones((2, 10)), 0.01, provenance=Provenance.SYNTHETIC_STOCHASTIC, source="t", **kw)


def test_motion_create_defaults_and_mask():
    """create() fills n_valid, scale_factor, component names; mask marks the first n_valid samples."""
    m = _motion()
    assert m.components == ("C0", "C1")
    assert int(m.n_valid) == 10
    assert float(m.scale_factor) == 1.0
    assert m.n_records == 1
    m2 = _motion(n_valid=jnp.asarray(4))
    assert m2.mask.tolist() == [True] * 4 + [False] * 6


def test_motion_batched_and_records():
    """A batched Motion has leading batch dims and counts its records."""
    m = I.Motion.create(jnp.ones((3, 2, 10)), 0.01, provenance=Provenance.MEASURED, source="t")
    assert m.n_valid.shape == (3,)
    assert m.n_records == 3


def test_motion_validation():
    """Component names must match the component axis; wrong-rank acc is rejected by the jaxtyping hook."""
    with pytest.raises(ValueError, match="component names"):
        _motion(components=("H1",))
    with pytest.raises(jaxtyping.TypeCheckError):
        I.Motion.create(jnp.ones(10), 0.01, provenance=Provenance.MEASURED, source="t")


def test_motion_attribute():
    """attribute() reads scale_factor and named distances; unknown names raise KeyError."""
    m = _motion(distances=(("rrup", 12.5),))
    assert m.attribute("rrup") == 12.5
    assert m.attribute("scale_factor") == 1.0
    with pytest.raises(KeyError):
        m.attribute("nope")


def test_motion_is_a_pytree_with_static_provenance():
    """Provenance is static metadata, not a leaf; array fields are leaves."""
    m = harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=20)
    leaves = list(__import__("jax").tree_util.tree_leaves(m))
    assert all(hasattr(x, "shape") for x in leaves)
    assert m.provenance is Provenance.SYNTHETIC_STOCHASTIC
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.source = "x"  # type: ignore[misc]  # why: frozen module; assignment must raise


def test_motion_suite_reports_the_mix():
    """provenance_mix counts records per tag and never collapses a mixed suite."""
    a = I.Motion.create(jnp.ones((2, 5)), 0.01, provenance=Provenance.MEASURED, source="a")
    b = I.Motion.create(jnp.ones((4, 2, 5)), 0.01, provenance=Provenance.SYNTHETIC_STOCHASTIC, source="b")
    assert I.MotionSuite((a, b)).provenance_mix() == {"MEASURED": 1, "SYNTHETIC_STOCHASTIC": 4}
    assert I.MotionSuite(()).provenance_mix() == {}


def test_imvector_requires_consistent_metadata():
    """One name, unit and degree per entry."""
    kw = {"values": jnp.ones((2, 3)), "periods": jnp.zeros(3)}
    ok = I.IMVector(**kw, names=("a", "b", "c"), units=("u",) * 3, degrees=(1, 1, 2))
    assert ok.values.shape == (2, 3)
    with pytest.raises(ValueError, match="each have 3 entries"):
        I.IMVector(**kw, names=("a",), units=("u",) * 3, degrees=(1, 1, 2))


def test_metadata_and_entry_validation():
    """ModelMetadata needs a key; ValidityRange needs lo <= hi; ModelEntry stores callables."""
    with pytest.raises(ValueError, match="key"):
        I.ModelMetadata(key="", name="x")
    with pytest.raises(ValueError, match="lo="):
        I.ValidityRange("magnitude", 8.0, 5.0)
    md = I.ModelMetadata(key="k", name="n", validity=(I.ValidityRange("period", 0.01, 10.0, "s"),))
    assert md.dtypes_verified == frozenset({"float64"})
    entry = I.ModelEntry(md, factory=lambda: 1, smoke_case=lambda: {})
    assert entry.factory() == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        md.key = "z"  # type: ignore[misc]  # why: frozen metadata; assignment must raise


def test_remaining_data_classes_construct():
    """The remaining D1 data classes accept conforming arrays."""
    n = jnp.ones(3)
    r = I.RuptureContext(n, n, n, n, n, n, n, n)
    s = I.SiteContext(n, n, n)
    im = I.IMSpec(jnp.asarray([0.1, 1.0]), jnp.asarray(0.05))
    assert r.estimated == ()
    assert s.estimated == ()
    assert im.kind == "SA"
    hc = I.HazardCurve(jnp.ones(4), jnp.ones((2, 4)), jnp.ones(2), ("g",), "h")
    assert hc.rates.shape == (2, 4)
    uhs = I.UniformHazardSpectrum(jnp.ones(2), jnp.ones((1, 2)), jnp.asarray(475.0))
    assert uhs.sa.shape == (1, 2)
    dg = I.Deaggregation(jnp.ones((2, 2, 2)) / 8, jnp.ones(3), jnp.ones(3), jnp.ones(3))
    assert dg.weights.shape == (2, 2, 2)
    ts = I.TargetSpectrum(jnp.ones(2), jnp.ones(2), jnp.ones(2), jnp.eye(2), jnp.asarray(1.0), "cms")
    assert ts.method == "cms"
    gp = I.GMMPrediction(*(jnp.ones((3, 2)),) * 4)
    assert gp.sigma.shape == (3, 2)
    rs = I.RuptureSet(n, n, n, n, n, n, jnp.ones(3, bool), n, n, n, n)
    assert rs.mask.all()
    assert rs.strike.shape == rs.length.shape == rs.x0.shape == rs.y0.shape == rs.mask.shape
    c = I.Constraint("rrup", 0.0, 10.0)
    assert (c.lo, c.hi) == (0.0, 10.0)
    assert isinstance(c, eqx.Module)


def test_wrong_shape_data_class_rejected():
    """Mismatched named dims across fields are rejected by the jaxtyping hook."""
    with pytest.raises(jaxtyping.TypeCheckError):
        I.GMMPrediction(jnp.ones((3, 2)), jnp.ones((3, 2)), jnp.ones((3, 2)), jnp.ones((3, 5)))


# =========================================================================================================
# Phase 03 (IF-3): optional site and rupture inputs, estimated entries on predictions, reference keys
# =========================================================================================================
def test_if3_optional_inputs_are_empty_pytree_nodes_and_estimated_is_static():
    """IF-3: None inputs add no pytree leaf, ``estimated`` is static aux data, and jit sees both.

    Law: an unknown input (None) must not become a traced leaf, so one compiled function serves a site with and
    without ``z1p0`` and ``vs30_measured``; ``estimated`` strings are static metadata, never arrays.
    Reference key: none.
    """
    import jax

    n = jnp.ones(3)
    bare = I.SiteContext(n)
    full = I.SiteContext(n, n, n, vs30_measured=jnp.array([True, False, True]))
    assert len(jax.tree_util.tree_leaves(bare)) == 1
    assert len(jax.tree_util.tree_leaves(full)) == 4
    assert jax.tree_util.tree_structure(bare) != jax.tree_util.tree_structure(full)
    pred = I.GMMPrediction(*(jnp.ones((3, 2)),) * 4, estimated=("z1p0=k:loc",))
    other = I.GMMPrediction(*(jnp.ones((3, 2)),) * 4, estimated=("z2p5=k:loc",))
    assert len(jax.tree_util.tree_leaves(pred)) == 4
    assert jax.tree_util.tree_structure(pred) != jax.tree_util.tree_structure(other)
    seen = []

    @eqx.filter_jit
    def f(site, prediction):
        seen.append((site.z1p0 is None, prediction.estimated))
        return prediction.mean_ln * jnp.sum(site.vs30)

    assert float(f(bare, pred)[0, 0]) == 3.0
    assert float(f(full, pred)[0, 0]) == 3.0
    assert seen == [(True, ("z1p0=k:loc",)), (False, ("z1p0=k:loc",))]
    vm = jax.vmap(lambda v: I.SiteContext(v).vs30 * 2.0)(jnp.ones((4, 3)))
    assert vm.shape == (4, 3)
    md = I.ModelMetadata("k", "n", reference_keys=("ask14", "kaklamanos2011"))
    assert md.reference_keys == ("ask14", "kaklamanos2011")
    with pytest.raises(dataclasses.FrozenInstanceError):
        md.reference_keys = ()  # type: ignore[misc]  # why: frozen metadata; assignment must raise
