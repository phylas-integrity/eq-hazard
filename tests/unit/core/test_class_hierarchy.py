"""Class hierarchy rules (KICKOFF Appendix D3; criterion P00-C09).

(a) a class with no abstract members has no subclasses (final);
(b) no subclass redefines a method that is concrete in a parent;
(c) every final model has metadata whose invariants exist in CATALOG and whose key is in the registry
    exactly once. Fixtures in eqhazard.testing are exempt from the registry half of (c): they are not
    hazard models.
"""

import importlib
import inspect
import pkgutil

import pytest

import eqhazard
from eqhazard import registry
from eqhazard.core import interfaces as I
from eqhazard.testing import fixtures
from eqhazard.testing.invariants import CATALOG

pytestmark = pytest.mark.unit

ROOTS = (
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
    I.Motion,
    I.RuptureContext,
    I.SiteContext,
    I.IMSpec,
    I.IMVector,
    I.HazardCurve,
    I.UniformHazardSpectrum,
    I.Deaggregation,
    I.TargetSpectrum,
    I.MotionSuite,
    I.GMMPrediction,
    I.RuptureSet,
    I.Constraint,
)
MODEL_ROOTS = ROOTS[:11]


def _eqhazard_classes() -> list[type]:
    for mod in pkgutil.walk_packages(eqhazard.__path__, "eqhazard."):
        importlib.import_module(mod.name)
    seen: dict[type, None] = {}
    stack = list(ROOTS)
    while stack:
        c = stack.pop()
        if c.__module__.startswith("eqhazard") and c not in seen:
            seen[c] = None
            stack.extend(c.__subclasses__())
    return list(seen)


def is_abstract(cls: type) -> bool:
    """Return True if the class has abstract methods, AbstractVars or AbstractClassVars."""
    return bool(
        getattr(cls, "__abstractmethods__", ())
        or getattr(cls, "__abstractvars__", ())
        or getattr(cls, "__abstractclassvars__", ())
    )


def final_violations(classes: list[type]) -> list[str]:
    """Return rule (a) violations: concrete classes with eqhazard subclasses."""
    out = []
    for c in classes:
        subs = [s for s in c.__subclasses__() if s.__module__.startswith("eqhazard")]
        if not is_abstract(c) and subs:
            out.append(f"{c.__qualname__} is concrete but subclassed by {[s.__qualname__ for s in subs]}")
    return out


def override_violations(classes: list[type]) -> list[str]:
    """Return rule (b) violations: methods redefining a concrete eqhazard parent method."""
    out = []
    for c in classes:
        for name, member in vars(c).items():
            if not inspect.isfunction(member) or (name.startswith("__") and name != "__call__"):
                continue
            for parent in c.__mro__[1:]:
                pm = vars(parent).get(name)
                if inspect.isfunction(pm) and parent.__module__.startswith("eqhazard"):
                    if not getattr(pm, "__isabstractmethod__", False):
                        out.append(f"{c.__qualname__}.{name} overrides concrete {parent.__qualname__}.{name}")
                    break
    return out


@pytest.mark.parametrize("cls", MODEL_ROOTS, ids=lambda c: c.__name__)
def test_abstract_roots_are_abstract(cls):
    """Every model interface has abstract members and refuses instantiation."""
    assert is_abstract(cls)
    with pytest.raises(TypeError, match="abstract"):
        cls()


def test_concrete_classes_are_final():
    """Rule (a): concrete eqhazard classes have no subclasses."""
    classes = _eqhazard_classes()
    assert I.AbstractGroundMotionModel in classes
    assert fixtures.ToyGMM in classes
    assert final_violations(classes) == []


def test_no_concrete_method_overridden():
    """Rule (b): no eqhazard class redefines a concrete method of a parent."""
    assert override_violations(_eqhazard_classes()) == []


def test_final_models_registered():
    """Rule (c): every final eqhazard model outside eqhazard.testing is registered exactly once."""
    keys = registry.keys()
    for c in _eqhazard_classes():
        is_model = any(issubclass(c, r) for r in MODEL_ROOTS)
        if not is_model or is_abstract(c) or c.__module__.startswith("eqhazard.testing"):
            continue
        assert keys.count(c.metadata.key) == 1, c.metadata.key
        assert c.metadata.invariants <= set(CATALOG), c.metadata.key


def test_fixture_models_declare_known_invariants():
    """Exempt fixtures still name only invariants that exist in CATALOG, and each has a smoke case for them."""
    for entry in fixtures.HARNESS_ENTRIES:
        assert entry.metadata.invariants <= set(CATALOG)
        assert set(entry.smoke_case()) == set(entry.metadata.invariants)


def test_detectors_catch_violations():
    """The rule checkers flag a subclassed concrete class and overridden concrete methods."""

    class AbstractThing(I.AbstractCorrelationModel):
        def helper(self):
            return 1

    class Concrete(AbstractThing):
        metadata = fixtures.ToyCorrelation.metadata

        def rho(self, t1, t2):
            return t1

    class Sub(Concrete):
        def helper(self):
            return 2

        def rho(self, t1, t2):
            return 2 * t1

    classes = [AbstractThing, Concrete, Sub]
    try:
        for c in classes:
            c.__module__ = "eqhazard._synthetic"
        subclassed = final_violations(classes)
        found = override_violations(classes)
    finally:
        for c in classes:
            c.__module__ = __name__
    assert any("Concrete is concrete but subclassed" in v for v in subclassed)
    assert any("Sub.helper overrides concrete" in v for v in found)
