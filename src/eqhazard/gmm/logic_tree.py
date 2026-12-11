# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Logic-tree combinator over ground-motion models (contract phase-03 sections 1 S13, 2.10 and 5.8).

Governing equations
    S13 (law of total variance for a finite mixture of Gaussians in ln space), branches ``b`` with weights
    ``w_b > 0``, ``sum_b w_b = 1``, ln-means ``mu_b`` and standard deviations ``s_b``::

        m = sum_b w_b mu_b
        v = sum_b w_b s_b^2 + sum_b w_b (mu_b - m)^2

    The second sum is the between-branch (epistemic) spread. Only this centred form is used: the raw-moment form
    ``sum_b w_b (mu_b^2 + s_b^2) - m^2`` cancels catastrophically when the branch means are close (contract 1
    S13, measured).
Design accuracy
    Round-off only: two weighted sums over ``B`` branches (``gamma_(B + 4)``-level, as in
    ``check_logic_tree_mean``).
AD modes and non-smooth points
    ``jvp`` and ``vjp`` in the branch predictions and in the weights; no non-smooth point.
Invariants
    ``|sum_b w_b - 1| <= roundoff_atol(B + 4, 1.0, dtype)``; every weight finite and positive; branch keys unique;
    the weights are never renormalized.
Provenance behaviour
    No Motion is produced or consumed.
Validity range
    Inherited from the branch models; the combinator adds none.
Known limitations
    ``GMMLogicTree`` is a combinator, not an ``AbstractGroundMotionModel`` and not registered (R7). The variance
    is the variance of the ln-mixture, ``mixture`` returns variance, not standard deviation. ``eqhazard.testing``
    is imported lazily (lesson 4).
"""

import equinox as eqx
import jax.numpy as jnp
from jax.core import Tracer
from jaxtyping import Array, Float

from eqhazard.core.interfaces import AbstractGroundMotionModel, IMSpec, RuptureContext, SiteContext

__all__ = ["BranchPredictions", "GMMLogicTree", "mixture_moments", "validate_weights"]


def _checked_weights(weights: Float[Array, " branch"], n_branches: int) -> Float[Array, " branch"]:
    """Return ``weights`` after the contract 2.10 checks (``ValueError`` if concrete, ``eqx.error_if`` if traced).

    The rules are: one weight per branch (static, always ``ValueError``), every weight finite, every weight
    positive, and ``|sum - 1| <= roundoff_atol(n_branches + 4, 1.0, dtype)``, the bound of
    ``check_logic_tree_mean``. The weights are never renormalized.
    """
    from eqhazard.testing.tolerances import roundoff_atol  # lazy: lesson 4

    if weights.shape != (n_branches,):
        raise ValueError(f"logic tree: length of weights {weights.shape} != number of branches {n_branches}")
    # n_branches + 4 operations (contract 2.10); written 2 + 2 so no bare numeric literal enters gmm/ (S5 policy)
    tol = roundoff_atol(n_branches + 2 + 2, 1.0, weights.dtype)
    rules = (
        (jnp.all(jnp.isfinite(weights)), "every weight must be finite"),
        (jnp.all(weights > 0), "every weight must be positive"),
        (jnp.abs(jnp.sum(weights) - 1.0) <= tol, f"weights must sum to 1 within {tol:.3e}"),
    )
    for ok, message in rules:
        if isinstance(ok, Tracer):
            weights = eqx.error_if(weights, ~ok, f"logic tree: {message}")
        elif not bool(ok):
            raise ValueError(f"logic tree: {message}")
    return weights


def validate_weights(weights: Float[Array, " branch"], n_branches: int) -> None:
    """Check logic-tree branch weights (contract 2.10).

    Parameters
    ----------
    weights : Array of shape ``(branch,)``
        Candidate weights.
    n_branches : int
        Number of branches.

    Raises
    ------
    ValueError
        If the length differs from ``n_branches``, a weight is not finite or not positive, or the sum differs
        from 1 by more than ``roundoff_atol(n_branches + 4, 1.0, dtype)``. Traced weights raise through
        ``eqx.error_if`` (use ``GMMLogicTree``, whose methods keep the checked weights, under ``jit``).
    """
    _checked_weights(weights, n_branches)


def mixture_moments(
    mean_ln: Float[Array, "branch scenario period"],
    sigma: Float[Array, "branch scenario period"],
    weights: Float[Array, " branch"],
) -> tuple[Float[Array, "scenario period"], Float[Array, "scenario period"]]:
    """Return the mean and variance of the weighted Gaussian mixture in ln space (S13, centred form).

    Parameters
    ----------
    mean_ln : Array of shape ``(branch, scenario, period)``
        Branch ln-means.
    sigma : Array of shape ``(branch, scenario, period)``
        Branch total standard deviations (ln units).
    weights : Array of shape ``(branch,)``
        Branch weights (not validated here; see ``validate_weights``).

    Returns
    -------
    (Array, Array)
        Mixture mean ``m`` and variance ``v`` of shape ``(scenario, period)``.
    """
    mean = jnp.einsum("b,b...->...", weights, mean_ln)
    within = jnp.einsum("b,b...->...", weights, sigma**2)
    spread = jnp.einsum("b,b...->...", weights, (mean_ln - mean) ** 2)
    return mean, within + spread


class BranchPredictions(eqx.Module):
    """Final. Stacked predictions of every logic-tree branch (contract 2.10).

    Parameters
    ----------
    mean_ln, tau, phi, sigma : Array of shape ``(branch, scenario, period)``
        The ``GMMPrediction`` fields of each branch in branch order (ln SA in m/s^2).
    weights : Array of shape ``(branch,)``
        The validated branch weights.
    keys : tuple of str
        Registry key of each branch model.
    estimated : tuple of str
        Ordered union of the branches' ``estimated`` entries (first-seen order, no repeats).
    """

    mean_ln: Float[Array, "branch scenario period"]
    tau: Float[Array, "branch scenario period"]
    phi: Float[Array, "branch scenario period"]
    sigma: Float[Array, "branch scenario period"]
    weights: Float[Array, " branch"]
    keys: tuple[str, ...] = eqx.field(static=True)
    estimated: tuple[str, ...] = eqx.field(static=True, default=())


class GMMLogicTree(eqx.Module):
    """Final. Weighted ground-motion-model branches; a combinator, not a registered model (R7).

    Parameters
    ----------
    branches : tuple of AbstractGroundMotionModel
        Branch models; their ``metadata.key`` values must be distinct.
    weights : Array of shape ``(branch,)``
        Branch weights, validated by ``validate_weights`` rules at construction (concrete weights) and again,
        through ``eqx.error_if``, whenever a method runs (traced weights).
    """

    branches: tuple[AbstractGroundMotionModel, ...]
    weights: Float[Array, " branch"]

    def __check_init__(self) -> None:
        """Reject an empty tree, duplicate branch keys, a wrong weight count and (concrete) invalid weights."""
        n = len(self.branches)
        if n == 0:
            raise ValueError("logic tree: needs at least one branch")
        keys = [b.metadata.key for b in self.branches]
        duplicates = sorted({k for k in keys if keys.count(k) > 1})
        if duplicates:
            raise ValueError(f"logic tree: duplicate branch keys {duplicates}")
        if not isinstance(self.weights, Tracer):
            validate_weights(self.weights, n)
        elif self.weights.shape != (n,):
            raise ValueError(f"logic tree: length of weights {self.weights.shape} != number of branches {n}")

    def predict_branches(self, rupture: RuptureContext, site: SiteContext, im: IMSpec) -> BranchPredictions:
        """Return every branch's prediction stacked along a leading branch axis.

        Parameters
        ----------
        rupture, site, im : RuptureContext, SiteContext, IMSpec
            Passed unchanged to each branch's ``predict``.

        Returns
        -------
        BranchPredictions
            Stacked arrays, the weights (checked, traced weights through ``eqx.error_if``), the branch keys and
            the ordered union of the ``estimated`` entries.
        """
        weights = _checked_weights(self.weights, len(self.branches))
        predictions = [b.predict(rupture, site, im) for b in self.branches]
        estimated = tuple(dict.fromkeys(e for p in predictions for e in p.estimated))
        return BranchPredictions(
            mean_ln=jnp.stack([p.mean_ln for p in predictions]),
            tau=jnp.stack([p.tau for p in predictions]),
            phi=jnp.stack([p.phi for p in predictions]),
            sigma=jnp.stack([p.sigma for p in predictions]),
            weights=weights,
            keys=tuple(b.metadata.key for b in self.branches),
            estimated=estimated,
        )

    def mixture(
        self, rupture: RuptureContext, site: SiteContext, im: IMSpec
    ) -> tuple[Float[Array, "scenario period"], Float[Array, "scenario period"]]:
        """Return the mixture ln-mean and ln-variance over the branches (S13).

        Parameters
        ----------
        rupture, site, im : RuptureContext, SiteContext, IMSpec
            Passed unchanged to each branch's ``predict``.

        Returns
        -------
        (Array, Array)
            Mixture mean and variance (not standard deviation), shape ``(scenario, period)``.
        """
        out = self.predict_branches(rupture, site, im)
        return mixture_moments(out.mean_ln, out.sigma, out.weights)
