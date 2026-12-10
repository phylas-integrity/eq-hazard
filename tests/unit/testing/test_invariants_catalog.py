"""Invariant catalog (KICKOFF C7).

Every named checker is a real callable that passes on a conforming stub and raises ToleranceError on a
violating stub. The generated registry-wide test lives in tests/invariants.
"""

import copy
import dataclasses

import jax
import jax.numpy as jnp
import pytest

from eqhazard import registry
from eqhazard.core import interfaces as I
from eqhazard.motion.provenance import Provenance, after_scaling
from eqhazard.registry import EmptySelectionError
from eqhazard.testing import fixtures as F
from eqhazard.testing import invariants as inv
from eqhazard.testing.motions import harmonic
from eqhazard.testing.tolerances import ToleranceError, assert_array_roundoff

pytestmark = pytest.mark.unit

REQUIRED = {
    "provenance_propagation",
    "amplitude_linearity",
    "rotation_invariance",
    "time_shift_invariance",
    "parseval",
    "sigma_positive",
    "sigma_decomposition",
    "distance_ordering",
    "hazard_monotone",
    "deagg_normalized",
    "poisson_consistency",
    "logic_tree_mean",
    "cms_anchor",
    "covariance_psd",
    "seed_reproducibility",
    "selection_constraints",
    "rupture_floating",
}


def _entry(factory=lambda: None):
    return I.ModelEntry(I.ModelMetadata(key="stub", name="stub"), factory=factory, smoke_case=dict)


def test_catalog_has_every_required_name_as_callable_with_doc():
    """CATALOG contains all C7 names, each a documented callable."""
    assert set(inv.CATALOG) == REQUIRED
    for name, fn in inv.CATALOG.items():
        assert callable(fn), name
        assert fn.__doc__, name


@pytest.mark.parametrize("case", inv.invariant_cases(F.HARNESS_ENTRIES), ids=inv.case_id)
def test_checkers_pass_on_fixture_models(case):
    """Each fixture model passes each invariant it claims; the result carries finite magnitudes."""
    entry, name = case
    out = inv.CATALOG[name](entry, entry.smoke_case()[name])
    assert out
    assert all(jnp.isfinite(v) for v in out.values())


def test_invariant_cases_errors():
    """invariant_cases rejects unknown names and (by default) an empty result."""
    bad = I.ModelEntry(
        I.ModelMetadata(key="bad", name="bad", invariants=frozenset({"nope"})), factory=lambda: None, smoke_case=dict
    )
    with pytest.raises(KeyError, match="unknown invariant"):
        inv.invariant_cases([bad])
    with pytest.raises(EmptySelectionError):
        inv.invariant_cases([])
    assert inv.invariant_cases([], allow_empty=True) == []
    assert inv.case_id((F.HARNESS_ENTRIES[1], "amplitude_linearity")) == "toy.im::amplitude_linearity"


def test_helpers_rotate_pair_and_pad_start():
    """rotate_pair by 90 degrees swaps components with a sign; pad_start prepends zeros and bumps n_valid."""
    acc = jnp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    r = inv.rotate_pair(acc, jnp.pi / 2)
    assert_array_roundoff(r[0], acc[1], n_ops=2, dtype="float64", label="rotate_pair 90 deg component 0")
    assert_array_roundoff(r[1], -acc[0], n_ops=2, dtype="float64", label="rotate_pair 90 deg component 1")
    assert jnp.array_equal(r[2], acc[2])
    m = harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=20)
    p = inv.pad_start(m, 5)
    assert p.acc.shape == (1, 25)
    assert int(p.n_valid) == 25
    assert float(jnp.abs(p.acc[0, :5]).max()) == 0.0


# --- provenance_propagation -------------------------------------------------------------------------------
class _Launder:
    def __call__(self, motion):
        return dataclasses.replace(motion, provenance=Provenance.MEASURED)


def test_provenance_propagation_detects_laundering_and_wrong_effect():
    """A transform that relabels a synthetic motion MEASURED, or ignores the declared effect, fails."""
    case = F.HARNESS_ENTRIES[0].smoke_case()["provenance_propagation"]
    with pytest.raises(ToleranceError, match=r"laundered|gave"):
        inv.check_provenance_propagation(_entry(_Launder), case)
    wrong = inv.ProvenanceCase(case.motion, lambda t: Provenance.SYNTHETIC_STOCHASTIC)
    with pytest.raises(ToleranceError, match="gave"):
        inv.check_provenance_propagation(F.HARNESS_ENTRIES[0], wrong)
    out = inv.check_provenance_propagation(F.HARNESS_ENTRIES[0], inv.ProvenanceCase(case.motion, after_scaling))
    assert out["n_tags"] == 5.0


# --- IM invariants ---------------------------------------------------------------------------------------
class _BadIM:
    """Nonlinear (offset), rotation-dependent and shift-dependent IM."""

    def __call__(self, motion, *, periods, damping):
        a = motion.acc
        v = jnp.stack([jnp.max(jnp.abs(a[..., 0, :])) + 1.0, jnp.sum(a[..., 0, 0:1] ** 2) + a.shape[-1] * 1e-3], -1)
        return I.IMVector(
            values=v, periods=jnp.zeros(2), names=("RotD50_peak", "second"), units=("m/s^2",) * 2, degrees=(1, 2)
        )


def test_im_invariants_detect_violations():
    """A model failing homogeneity, rotation and shift invariance is rejected by each checker."""
    base = F.HARNESS_ENTRIES[1].smoke_case()
    bad = _entry(_BadIM)
    with pytest.raises(ToleranceError):
        inv.check_amplitude_linearity(bad, base["amplitude_linearity"])
    with pytest.raises(ToleranceError):
        inv.check_rotation_invariance(bad, base["rotation_invariance"])
    with pytest.raises(ToleranceError):
        inv.check_time_shift_invariance(bad, base["time_shift_invariance"])


def test_rotation_requires_rotd_entries():
    """An IM without RotD entries cannot claim rotation invariance."""

    class NoRot:
        def __call__(self, motion, *, periods, damping):
            return I.IMVector(values=jnp.ones(1), periods=jnp.zeros(1), names=("peak",), units=("m/s^2",), degrees=(1,))

    case = F.HARNESS_ENTRIES[1].smoke_case()["rotation_invariance"]
    with pytest.raises(ToleranceError, match="no RotD"):
        inv.check_rotation_invariance(_entry(NoRot), case)


# --- parseval ----------------------------------------------------------------------------------------------
def test_parseval_default_convention_and_wrong_scaling():
    """The default dt-scaled FFT satisfies Parseval; an FFT scaled by 2 violates it."""
    m = harmonic(amplitude=2.0, frequency=3.0, dt=0.01, n=128)
    e = _entry()
    out = inv.check_parseval(e, inv.ParsevalCase(m))
    assert out["energy_time"] > 0.0
    assert out["defect"] < 1e-9 * out["energy_time"]
    with pytest.raises(ToleranceError):
        inv.check_parseval(e, inv.ParsevalCase(m, fft=lambda a, dt: 2.0 * jnp.fft.fft(a, axis=-1) * dt))


# --- sigma -------------------------------------------------------------------------------------------------
def test_sigma_checks_detect_violations():
    """A zero sigma fails sigma_positive; sigma != sqrt(tau^2 + phi^2) fails sigma_decomposition."""
    case = F.HARNESS_ENTRIES[2].smoke_case()["sigma_positive"]
    shape = (4, 3)

    class Zero:
        def predict(self, rupture, site, im):
            z = jnp.zeros(shape)
            return I.GMMPrediction(z, z, z, z)

    class Off:
        def predict(self, rupture, site, im):
            o = jnp.ones(shape)
            return I.GMMPrediction(o, o, o, 2.0 * o)

    with pytest.raises(ToleranceError):
        inv.check_sigma_positive(_entry(Zero), case)
    with pytest.raises(ToleranceError):
        inv.check_sigma_decomposition(_entry(Off), case)
    ok = inv.check_sigma_decomposition(F.HARNESS_ENTRIES[2], case)
    assert ok["max_abs_defect"] < 1e-12


# --- distance_ordering ---------------------------------------------------------------------------------
def _dist_case():
    r = F.toy_rupture(4)
    above = jnp.asarray([True, False, False, False])
    r = dataclasses.replace(r, rjb=r.rjb.at[0].set(0.0))
    return inv.DistanceCase(r, above, dataclasses.replace(r, rx=-r.rx))


def test_distance_ordering():
    """Conforming geometry passes; Rjb > Rrup, Rjb != 0 above the rupture and a non-flipping Rx fail."""
    e, c = _entry(), _dist_case()
    out = inv.check_distance_ordering(e, c)
    assert out["max_rjb_excess"] == 0.0
    assert out["max_rjb_above"] == 0.0
    r = c.rupture
    with pytest.raises(ToleranceError):
        inv.check_distance_ordering(e, dataclasses.replace(c, rupture=dataclasses.replace(r, rjb=r.rrup + 1.0)))
    with pytest.raises(ToleranceError):
        inv.check_distance_ordering(e, dataclasses.replace(c, rupture=dataclasses.replace(r, rjb=r.rjb.at[0].set(1.0))))
    with pytest.raises(ToleranceError):
        inv.check_distance_ordering(e, dataclasses.replace(c, reversed_rupture=r))


# --- hazard and deaggregation -------------------------------------------------------------------------
def _curve(rates):
    n = rates.shape[-1]
    return I.HazardCurve(jnp.arange(1.0, n + 1.0), rates, jnp.ones(1), ("g",), "h")


def test_hazard_monotone():
    """A decreasing curve passes; a rising segment or non-ascending levels fail."""
    good = _curve(jnp.asarray([[1e-1, 1e-2, 1e-2, 1e-4]]))
    assert inv.check_hazard_monotone(_entry(), good)["max_increase"] == 0.0
    with pytest.raises(ToleranceError):
        inv.check_hazard_monotone(_entry(), _curve(jnp.asarray([[1e-1, 1e-2, 2e-2, 1e-4]])))
    with pytest.raises(ToleranceError, match="ascending"):
        inv.check_hazard_monotone(_entry(), dataclasses.replace(good, im_levels=good.im_levels[::-1]))


def test_deagg_normalized():
    """Weights summing to one pass; negative weights or a wrong sum fail."""
    w = jnp.asarray([[[0.1, 0.2], [0.3, 0.4]]])
    e = jnp.ones(3)
    ok = I.Deaggregation(w, e, e, e)
    assert inv.check_deagg_normalized(_entry(), ok)["sum_defect"] < 1e-14
    with pytest.raises(ToleranceError, match="negative"):
        inv.check_deagg_normalized(_entry(), I.Deaggregation(w.at[0, 0, 0].set(-0.1), e, e, e))
    with pytest.raises(ToleranceError):
        inv.check_deagg_normalized(_entry(), I.Deaggregation(2.0 * w, e, e, e))


def test_poisson_consistency():
    """The closed-form pair passes; a linearized P = rate * t and an inconsistent inverse fail."""
    rate = jnp.asarray([1e-4, 1e-2, 0.3])
    good = inv.PoissonCase(rate, 50.0, lambda r, t: -jnp.expm1(-r * t), lambda p, t: -jnp.log1p(-p) / t)
    out = inv.check_poisson_consistency(_entry(), good)
    assert out["forward_defect"] < 1e-12
    assert out["roundtrip_defect"] < 1e-10
    with pytest.raises(ToleranceError):
        inv.check_poisson_consistency(_entry(), dataclasses.replace(good, to_prob=lambda r, t: r * t))
    with pytest.raises(ToleranceError):
        inv.check_poisson_consistency(_entry(), dataclasses.replace(good, to_rate=lambda p, t: p / t))


def test_logic_tree_mean():
    """The weighted mean passes; a plain average or non-normalized weights fail."""
    curves = jnp.asarray([[1.0, 0.5], [0.2, 0.1], [0.6, 0.3]])
    w = jnp.asarray([0.5, 0.3, 0.2])
    good = inv.LogicTreeCase(curves, w, w @ curves)
    assert inv.check_logic_tree_mean(_entry(), good)["max_abs_defect"] < 1e-14
    with pytest.raises(ToleranceError):
        inv.check_logic_tree_mean(_entry(), dataclasses.replace(good, mean_curve=curves.mean(0)))
    with pytest.raises(ToleranceError):
        inv.check_logic_tree_mean(_entry(), dataclasses.replace(good, weights=w * 1.1))


def test_cms_anchor():
    """Mean equal to the conditioning value with zero sigma at T* passes; offsets and nonzero sigma fail."""
    t = jnp.asarray([0.1, 0.5, 1.0])
    mean = jnp.asarray([-1.0, -2.0, -3.0])
    sigma = jnp.asarray([0.5, 0.4, 0.0])
    corr = jnp.eye(3)
    good = inv.CMSCase(I.TargetSpectrum(t, mean, sigma, corr, jnp.asarray(1.0), "cms"), conditioning_ln=-3.0)
    assert inv.check_cms_anchor(_entry(), good)["sigma_at_tstar"] == 0.0
    with pytest.raises(ToleranceError):
        inv.check_cms_anchor(_entry(), dataclasses.replace(good, conditioning_ln=-2.9))
    bad_sigma = dataclasses.replace(good.target, sigma=jnp.asarray([0.5, 0.4, 0.1]))
    with pytest.raises(ToleranceError):
        inv.check_cms_anchor(_entry(), dataclasses.replace(good, target=bad_sigma))
    off_grid = dataclasses.replace(good.target, t_star=jnp.asarray(0.7))
    with pytest.raises(ToleranceError):
        inv.check_cms_anchor(_entry(), dataclasses.replace(good, target=off_grid))


def test_covariance_psd():
    """A correlation matrix passes; an asymmetric or indefinite matrix fails."""
    good = F.HARNESS_ENTRIES[3].smoke_case()["covariance_psd"]
    assert inv.check_covariance_psd(_entry(), good)["min_eigenvalue"] > -1e-12
    with pytest.raises(ToleranceError):
        inv.check_covariance_psd(_entry(), good.at[0, 1].add(0.1))
    indefinite = jnp.asarray([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ToleranceError):
        inv.check_covariance_psd(_entry(), indefinite)


def test_seed_reproducibility():
    """A pure function of (config_hash, key) passes; one using hidden state fails."""

    def gen(h, key):
        acc = jax.random.normal(key, (1, 16))
        return I.Motion.create(acc, 0.01, provenance=Provenance.SYNTHETIC_STOCHASTIC, source="s", config_hash=h)

    key = jax.random.key(3)
    assert inv.check_seed_reproducibility(_entry(), inv.SeedCase(gen, "abc", key))["n_samples"] == 16.0
    state = [0]

    def hidden(h, key):
        state[0] += 1
        return gen(h, jax.random.fold_in(key, state[0]))

    with pytest.raises(ToleranceError, match="bitwise"):
        inv.check_seed_reproducibility(_entry(), inv.SeedCase(hidden, "abc", key))


def test_selection_constraints():
    """Records inside every interval pass; a single record outside (no tolerance) fails."""

    def rec(r):
        return I.Motion.create(
            jnp.ones((1, 4)), 0.01, provenance=Provenance.MEASURED, source=f"r{r}", distances=(("rrup", r),)
        )

    cons = (I.Constraint("rrup", 10.0, 50.0), I.Constraint("scale_factor", 0.5, 2.0))
    ok = inv.SelectionCase(I.MotionSuite((rec(10.0), rec(50.0), rec(30.0))), cons)
    assert inv.check_selection_constraints(_entry(), ok)["n_checked"] == 6.0
    bad = inv.SelectionCase(I.MotionSuite((rec(10.0), rec(50.0000001))), cons)
    with pytest.raises(ToleranceError, match="outside"):
        inv.check_selection_constraints(_entry(), bad)


# --- rupture_floating (contract phase-04 2.7, E17 and E18) --------------------------------------------
def _fault_entry():
    return registry.get("source.fault.planar")


def _floating_case(**mutate):
    """One ``FloatingFault`` from the registered planar fault; ``mutate`` scales the case inputs."""
    src = _fault_entry().factory()
    areas = src.msr.area(src.m_bins, src.rake)[0] * mutate.get("areas", 1.0)
    rates = src.mfd.rates(src.m_bins) * mutate.get("bin_rates", 1.0)
    return inv.FloatingCase(faults=(inv.FloatingFault(source=src, areas=areas, bin_rates=rates, label="generic"),))


def test_rupture_floating_passes_on_the_registered_fault_and_detects_mutants():
    """E17 and E18 checker: the conforming fault passes; rates and areas off by 2^-20, one slot short fail.

    Mutants (each must raise ``ToleranceError``): bin_rates x (1 + 2^-20) (rate sums no longer equal the MFD rates),
    areas x (1 + 2^-20) (L_i W_i no longer equals the area of an unsaturated bin), a source whose ``max_along`` is
    one smaller than its largest n_a (capacity mismatch).
    """
    entry = _fault_entry()
    out = inv.CATALOG["rupture_floating"](entry, _floating_case())
    assert out
    assert all(jnp.isfinite(v) for v in out.values())
    eps20 = 1.0 + 2.0**-20
    for name, why in (("bin_rates", "rate sums"), ("areas", "L_i W_i = A_i")):
        with pytest.raises(ToleranceError, match=why):
            inv.check_rupture_floating(entry, _floating_case(**{name: eps20}))
    case = _floating_case()
    src = case.faults[0].source
    lay = src.layout()
    short = copy.copy(src)
    object.__setattr__(short, "max_along", int(lay.n_along.max()) - 1)
    mutant = inv.FloatingCase(faults=(dataclasses.replace(case.faults[0], source=short),))
    with pytest.raises(ToleranceError, match="max_along"):
        inv.check_rupture_floating(entry, mutant)
