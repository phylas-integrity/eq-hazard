"""Unit tests of ``eqhazard.gmm.logic_tree`` (contract phase-03 sections 1 S13, 2.10 and 5.8; criterion P03-C08).

No reference key is read: the logic tree is a combinator over ground-motion models and carries no coefficient
(contract 0.3, P03-C08 must pass on code alone). The branch models are test-local fakes built on
``AbstractGroundMotionModel`` (contract 7, R10: no import of any GMM model module).

Law under test (S13): for branches ``b`` with weights ``w_b``, ln-means ``mu_b`` and standard deviations ``s_b``,
the mixture has ``m = sum_b w_b mu_b`` and ``v = sum_b w_b s_b^2 + sum_b w_b (mu_b - m)^2`` (centred form only).
"""

from fractions import Fraction
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from jaxtyping import Array, Float
from numpy.polynomial.hermite_e import hermegauss

from eqhazard.core.interfaces import (
    AbstractGroundMotionModel,
    GMMPrediction,
    IMSpec,
    ModelEntry,
    ModelMetadata,
    RuptureContext,
    SiteContext,
)
from eqhazard.gmm.logic_tree import BranchPredictions, GMMLogicTree, mixture_moments, validate_weights
from eqhazard.testing.fixtures import ToyGMM, toy_rupture, toy_site
from eqhazard.testing.invariants import CATALOG, LogicTreeCase
from eqhazard.testing.strategies import logic_trees
from eqhazard.testing.tolerances import ToleranceError, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.unit

N_SCENARIO = 3  # test domain choice (contract 5.8)
N_PERIOD = 4  # test domain choice (contract 5.8)

# Unregistered stub: CATALOG["logic_tree_mean"] needs a ModelEntry for its label only (contract 5.8, gap 10).
_LT_ENTRY = ModelEntry(
    metadata=ModelMetadata(key="test.gmm_logic_tree", name="logic tree test stub", family="test"),
    factory=lambda: None,
    smoke_case=dict,
)


@st.composite
def _branch_moments(draw):
    """Draw branch keys, weights, ln-means in [-8, 2] and sigmas in [0.2, 1.0] (test domain choices)."""
    keys, weights = draw(logic_trees(max_branches=6))
    shape = (len(keys), N_SCENARIO, N_PERIOD)
    mu = draw(hnp.arrays(np.float64, shape, elements=st.floats(-8.0, 2.0)))
    sigma = draw(hnp.arrays(np.float64, shape, elements=st.floats(0.2, 1.0)))
    return keys, np.asarray(weights), mu, sigma


@given(_branch_moments())
def test_mixture_mean_matches_logic_tree_checker(case):
    """S13: the mixture mean is ``sum_b w_b mu_b`` and passes ``CATALOG["logic_tree_mean"]`` (reference key: none).

    The scenario x period axes are flattened into the checker's ``level`` axis.
    """
    _, w, mu, sigma = case
    m, _ = mixture_moments(jnp.asarray(mu), jnp.asarray(sigma), jnp.asarray(w))
    out = CATALOG["logic_tree_mean"](
        _LT_ENTRY,
        LogicTreeCase(
            branch_curves=jnp.asarray(mu.reshape(mu.shape[0], -1)),
            weights=jnp.asarray(w),
            mean_curve=jnp.reshape(m, (-1,)),
        ),
    )
    assert np.isfinite(out["max_abs_defect"])
    assert np.isfinite(out["weight_sum_defect"])


N_GH = 4  # Gauss-Hermite points, exact to degree 7 (contract 5.8, test design choice)


def _moments_by_quadrature(w, mu, sigma):
    z, g = hermegauss(N_GH)
    g = g / np.sqrt(2.0 * np.pi)
    nodes = mu[:, None] + sigma[:, None] * z[None, :, None, None]
    m_q = np.einsum("b,k,bkxy->xy", w, g, nodes)
    v_q = np.einsum("b,k,bkxy->xy", w, g, (nodes - m_q) ** 2)
    return m_q, v_q, z


@given(_branch_moments())
def test_mixture_variance_matches_quadrature(case):
    """S13 against Gauss-Hermite quadrature of the mixture density (reference key: none).

    ``m_q`` and ``v_q`` are the first two moments of the mixture integrated with K = 4 probabilists' Gauss-Hermite
    nodes, which is exact for the degree-2 integrand; the tolerance scales are the contract's 5.8 sizes.
    """
    _, w, mu, sigma = case
    m, v = mixture_moments(jnp.asarray(mu), jnp.asarray(sigma), jnp.asarray(w))
    m_q, v_q, z = _moments_by_quadrature(w, mu, sigma)
    n_b = w.shape[0]
    reach = float(np.max(np.abs(mu)) + np.max(np.abs(z)) * np.max(sigma))
    assert_roundoff(
        float(np.max(np.abs(np.asarray(v) - v_q))),
        scale=reach**2,
        n_ops=8 * N_GH * n_b + 16,
        dtype=np.float64,
        label="logic tree mixture variance vs Gauss-Hermite",
    )
    assert_roundoff(
        float(np.max(np.abs(np.asarray(m) - m_q))),
        scale=reach,
        n_ops=4 * N_GH * n_b + 8,
        dtype=np.float64,
        label="logic tree mixture mean vs Gauss-Hermite",
    )


@given(_branch_moments())
def test_mixture_detects_missing_spread(case):
    """S13: omitting the between-branch spread term is detected by the quadrature comparison (key: none).

    Only entries whose spread ``sum_b w_b (mu_b - m)^2`` exceeds 100 times the variance tolerance are eligible, so
    the mutant ``v = sum_b w_b s_b^2`` must exceed the tolerance of ``test_mixture_variance_matches_quadrature``.
    """
    _, w, mu, sigma = case
    _, v_q, z = _moments_by_quadrature(w, mu, sigma)
    n_b = w.shape[0]
    reach = float(np.max(np.abs(mu)) + np.max(np.abs(z)) * np.max(sigma))
    n_ops = 8 * N_GH * n_b + 16
    tol = roundoff_atol(n_ops, reach**2, np.float64)
    within = np.einsum("b,bxy->xy", w, sigma**2)
    eligible = (v_q - within) > 100.0 * tol  # entries whose spread is far above the tolerance
    assume(bool(np.any(eligible)))
    with pytest.raises(ToleranceError):
        assert_roundoff(
            float(np.max(np.abs(within - v_q)[eligible])),
            scale=reach**2,
            n_ops=n_ops,
            dtype=np.float64,
            label="mutant without spread term",
        )
    _, v = mixture_moments(jnp.asarray(mu), jnp.asarray(sigma), jnp.asarray(w))
    assert float(np.max((np.asarray(v) - within)[eligible])) > tol


def test_centered_variance_no_cancellation():
    """S13 measurement: close branch means keep the centred variance at round-off; the raw-moment form does not.

    Two equally weighted branches with ln-means -8.0 and -8.01 and sigma 0.2: the exact variance (rational
    arithmetic on the float inputs) is compared with the centred library form and with the raw-moment form
    ``sum_b w_b (mu_b^2 + s_b^2) - m^2``, whose cancellation error is above the round-off bound (reference key:
    none).
    """
    mu = np.array([-8.0, -8.01]).reshape(2, 1, 1)
    sigma = np.full((2, 1, 1), 0.2)
    w = np.array([0.5, 0.5])
    wf, muf, sf = [Fraction(float(x)) for x in w], [Fraction(float(x)) for x in mu.ravel()], Fraction(0.2)
    m_exact = sum(wi * mi for wi, mi in zip(wf, muf, strict=True))
    v_exact = float(sum(wi * (sf**2 + (mi - m_exact) ** 2) for wi, mi in zip(wf, muf, strict=True)))
    _, v = mixture_moments(jnp.asarray(mu), jnp.asarray(sigma), jnp.asarray(w))
    n_ops = 8
    tol = roundoff_atol(n_ops, v_exact, np.float64)
    assert_roundoff(
        abs(float(v[0, 0]) - v_exact), scale=v_exact, n_ops=n_ops, dtype=np.float64, label="centred mixture variance"
    )
    raw = float(np.sum(w * (mu.ravel() ** 2 + 0.2**2)) - np.sum(w * mu.ravel()) ** 2)
    assert abs(raw - v_exact) > tol


_GOOD_WEIGHTS = (0.25, 0.25, 0.5)


@pytest.mark.parametrize(
    ("weights", "n_branches", "pattern"),
    [
        ((0.75, -0.25, 0.5), 3, "positive"),
        ((0.5, 0.5, 0.0), 3, "positive"),
        ((0.25, float("nan"), 0.75), 3, "finite"),
        ((0.25, float("inf"), 0.75), 3, "finite"),
        (tuple(w * (1.0 + 1e-6) for w in _GOOD_WEIGHTS), 3, "sum"),
        (_GOOD_WEIGHTS, 4, "length"),
        ((0.5, 0.5), 3, "length"),
    ],
    ids=["negative", "zero", "nan", "inf", "sum_1_plus_1e-6", "too_few_branches", "too_many_branches"],
)
def test_weights_validated(weights, n_branches, pattern):
    """Contract 2.10 weight rules: each violation raises ``ValueError`` naming the rule (reference key: none).

    Valid weights (positive, finite, sum 1 within ``roundoff_atol(B + 4, 1.0, dtype)``) pass untouched.
    """
    validate_weights(jnp.asarray(_GOOD_WEIGHTS), len(_GOOD_WEIGHTS))
    with pytest.raises(ValueError, match=pattern):
        validate_weights(jnp.asarray(weights), n_branches)


def _metadata(key):
    return ModelMetadata(key=key, name=f"fake {key}", ad_modes=frozenset({"jvp", "vjp"}), family="gmm")


class _FakeA(AbstractGroundMotionModel):
    """Test-local branch model: ``mean_ln = a M - ln(1 + Rrup) - T`` with constant tau, phi; records one input."""

    metadata: ClassVar[ModelMetadata] = _metadata("test.fake_a")
    slope: Float[Array, ""]
    tau: Float[Array, ""]
    phi: Float[Array, ""]

    def predict(self, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> GMMPrediction:
        del site
        mean = self.slope * rupture.magnitude[:, None] - jnp.log1p(rupture.rrup)[:, None] - im.periods[None, :]
        tau = jnp.full(mean.shape, self.tau)
        phi = jnp.full(mean.shape, self.phi)
        return GMMPrediction(mean, tau, phi, jnp.sqrt(tau**2 + phi**2), estimated=("z1p0=test:fake_a",))


class _FakeB(AbstractGroundMotionModel):
    """Test-local branch model with its own key and a different ``estimated`` entry."""

    metadata: ClassVar[ModelMetadata] = _metadata("test.fake_b")
    offset: Float[Array, ""]

    def predict(self, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> GMMPrediction:
        mean = jnp.broadcast_to(
            self.offset + 0.0 * site.vs30[:, None], (rupture.magnitude.shape[0], im.periods.shape[0])
        )
        tau = jnp.full(mean.shape, 0.25)
        phi = jnp.full(mean.shape, 0.5)
        return GMMPrediction(
            mean, tau, phi, jnp.sqrt(tau**2 + phi**2), estimated=("z2p5=test:fake_b", "z1p0=test:fake_a")
        )


def test_predict_branches_with_toy_gmms():
    """Contract 2.10 and 5.8: branch predictions are stacked in branch order and the mixture matches S13.

    Branches are ``ToyGMM`` and two test-local fakes (distinct keys). Checks the stacked shapes, the keys, the
    ordered union of ``estimated``, bitwise equality of each branch with a direct ``predict`` and the mixture
    moments against ``mixture_moments`` of the stacked arrays (reference key: none).
    """
    branches = (
        ToyGMM(tau=jnp.asarray(0.3), phi=jnp.asarray(0.6)),
        _FakeA(*(jnp.asarray(x) for x in (1.5, 0.2, 0.4))),
        _FakeB(jnp.asarray(-2.0)),
    )
    weights = jnp.asarray([0.25, 0.25, 0.5])
    tree = GMMLogicTree(branches=branches, weights=weights)
    rupture, site = toy_rupture(3), toy_site(3)
    im = IMSpec(periods=jnp.asarray([0.1, 0.5, 1.0, 2.0]), damping=jnp.asarray(0.05))
    out = tree.predict_branches(rupture, site, im)
    assert isinstance(out, BranchPredictions)
    assert out.mean_ln.shape == out.tau.shape == out.phi.shape == out.sigma.shape == (3, 3, 4)
    assert out.keys == ("toy.gmm", "test.fake_a", "test.fake_b")
    assert out.estimated == ("z1p0=test:fake_a", "z2p5=test:fake_b")
    assert np.array_equal(np.asarray(out.weights), np.asarray(weights))
    for b, model in enumerate(branches):
        direct = model.predict(rupture, site, im)
        assert np.array_equal(np.asarray(out.mean_ln[b]), np.asarray(direct.mean_ln))
        assert np.array_equal(np.asarray(out.sigma[b]), np.asarray(direct.sigma))
    m, v = tree.mixture(rupture, site, im)
    m_ref, v_ref = mixture_moments(out.mean_ln, out.sigma, out.weights)
    assert np.array_equal(np.asarray(m), np.asarray(m_ref))
    assert np.array_equal(np.asarray(v), np.asarray(v_ref))
    assert m.shape == v.shape == (3, 4)


def _two_branches():
    return (_FakeA(jnp.asarray(1.5), jnp.asarray(0.2), jnp.asarray(0.4)), _FakeB(jnp.asarray(-2.0)))


def test_weights_validated_on_the_tree():
    """Contract 2.10: duplicate branch keys, a wrong weight count and invalid concrete weights raise ``ValueError``.

    Reference key: none.
    """
    twin = (_FakeB(jnp.asarray(-2.0)), _FakeB(jnp.asarray(-1.0)))
    with pytest.raises(ValueError, match="duplicate"):
        GMMLogicTree(branches=twin, weights=jnp.asarray([0.5, 0.5]))
    with pytest.raises(ValueError, match="length"):
        GMMLogicTree(branches=_two_branches(), weights=jnp.asarray(_GOOD_WEIGHTS))
    with pytest.raises(ValueError, match="positive"):
        GMMLogicTree(branches=_two_branches(), weights=jnp.asarray([1.5, -0.5]))
    with pytest.raises(ValueError, match="at least one"):
        GMMLogicTree(branches=(), weights=jnp.asarray([]))


@pytest.mark.parametrize(
    ("weights", "pattern"),
    [([1.5, -0.5], "positive"), ([0.5, 0.0], "positive"), ([0.5, float("nan")], "finite"), ([0.5, 0.5 + 1e-6], "sum")],
    ids=["negative", "zero", "nan", "sum_1_plus_5e-7"],
)
def test_weights_validated_when_traced(weights, pattern):
    """Contract 2.10: an invalid traced weight reaches ``eqx.error_if`` inside ``predict_branches`` (key: none).

    Valid traced weights give the same mixture as concrete weights, bitwise.
    """
    branches = _two_branches()
    rupture, site = toy_rupture(3), toy_site(3)
    im = IMSpec(periods=jnp.asarray([0.1, 1.0]), damping=jnp.asarray(0.05))

    @eqx.filter_jit
    def run(w):
        return GMMLogicTree(branches=branches, weights=w).mixture(rupture, site, im)

    good = jnp.asarray([0.25, 0.75])
    m, v = run(good)
    m_ref, v_ref = GMMLogicTree(branches=branches, weights=good).mixture(rupture, site, im)
    assert np.array_equal(np.asarray(m), np.asarray(m_ref))
    assert np.array_equal(np.asarray(v), np.asarray(v_ref))
    with pytest.raises(eqx.EquinoxRuntimeError, match=pattern):
        run(jnp.asarray(weights))
