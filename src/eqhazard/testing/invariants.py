# why: third-party typing gap (jax.numpy and numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Catalog of physical and numerical invariants (KICKOFF Appendix C7).

``CATALOG`` maps an invariant name to ``check(entry, case) -> dict[str, float]``. ``entry`` is the registry
row (``entry.factory()`` builds the model when the invariant exercises one) and ``case`` is the object
``entry.smoke_case()[name]`` returns (``smoke_case`` returns a dict keyed by invariant name); its type
is fixed per invariant (the ``*Case`` dataclasses below, or a library type where one exists) and documented
in each checker. A checker raises
``eqhazard.testing.tolerances.ToleranceError`` when the invariant is violated and otherwise returns the
absolute magnitudes it measured (also logged to ``artifacts/test_metrics.jsonl`` by the tolerance helpers).

Governing equations
    amplitude_linearity   IM_i(c a) = |c|^{d_i} IM_i(a), d_i the homogeneity degree (1 for SA/PGA, 2 for Arias).
    rotation_invariance   RotD50, RotD100 of the pair (a1, a2) unchanged under (a1, a2) -> R(theta)(a1, a2).
    time_shift_invariance IM(pad_start(a, n)) = IM(a).
    parseval              sum_n |a_n|^2 dt = sum_k |X_k|^2 df with X_k = dt sum_n a_n exp(-2 pi i k n / N),
                          df = 1 / (N dt).
    sigma_decomposition   sigma^2 = tau^2 + phi^2.
    poisson_consistency   P = 1 - exp(-lambda t); lambda = -ln(1 - P) / t.
    logic_tree_mean       mean curve = sum_b w_b curve_b with sum_b w_b = 1.
Design accuracy
    Round-off bounds ``C gamma_n max|scale|`` from ``eqhazard.testing.tolerances`` (Higham 2002).
AD modes and non-smooth points
    Not applicable; checkers run forward evaluations only.
Invariants
    The 16 names in ``CATALOG``: provenance_propagation, amplitude_linearity, rotation_invariance,
    time_shift_invariance, parseval, sigma_positive, sigma_decomposition, distance_ordering, hazard_monotone,
    deagg_normalized, poisson_consistency, logic_tree_mean, cms_anchor, covariance_psd, seed_reproducibility,
    selection_constraints.
Provenance behaviour
    ``provenance_propagation`` applies the entry's transform to a motion carrying each ``Provenance`` tag and
    requires the output tag to equal the declared effect and never be less synthetic than the input.
Validity range
    Each checker states its case type; checkers on modules that do not exist yet (hazard, selection, target
    spectra) take the library data classes and need no implementation, so they are real callables today.
Known limitations
    The rotation sweep and the amplitude scales are fixed here; a model whose RotD grid does not contain the
    case angle must supply a case angle that is a multiple of its grid step.

Generated tests use::

    @pytest.mark.invariants
    @pytest.mark.parametrize("case", invariant_cases(registry.ALL), ids=case_id)
    def test_invariant(case):
        entry, inv = case
        CATALOG[inv](entry, entry.smoke_case()[inv])
"""

import dataclasses
from collections.abc import Callable, Iterable
from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

from eqhazard.core.interfaces import (
    Constraint,
    Deaggregation,
    GMMPrediction,
    HazardCurve,
    IMSpec,
    ModelEntry,
    Motion,
    MotionSuite,
    RuptureContext,
    SiteContext,
    TargetSpectrum,
)
from eqhazard.motion.provenance import Provenance, combine, rank
from eqhazard.registry import EmptySelectionError
from eqhazard.testing.tolerances import (
    ToleranceError,
    assert_array_roundoff,
    assert_positive,
    assert_roundoff,
)

__all__ = [
    "CATALOG",
    "CMSCase",
    "Checker",
    "DistanceCase",
    "GMMCase",
    "IMCase",
    "LogicTreeCase",
    "ParsevalCase",
    "PoissonCase",
    "ProvenanceCase",
    "RotationCase",
    "SeedCase",
    "SelectionCase",
    "TimeShiftCase",
    "case_id",
    "invariant_cases",
    "pad_start",
    "rotate_pair",
]

Checker = Callable[[ModelEntry, Any], dict[str, float]]

_LINEARITY_SCALES = (-2.0, 0.5, 3.0)


# ---------------------------------------------------------------------------------------------------------
# Case types
# ---------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class ProvenanceCase:
    """Case for ``provenance_propagation``: a motion and the transform's declared tag map.

    Parameters
    ----------
    motion : Motion
        Input record; its tag is overwritten for each ``Provenance`` value.
    effect : callable
        ``effect(input_tag)`` returns the tag the transform must produce (for example
        ``eqhazard.motion.provenance.after_scaling`` for amplitude scaling).
    """

    motion: Motion
    effect: Callable[[Provenance], Provenance]


@dataclasses.dataclass(frozen=True)
class IMCase:
    """Case for ``amplitude_linearity``: a motion and the IM request.

    Parameters
    ----------
    motion : Motion
        Input record (m/s^2).
    periods : Array of shape ``(period,)``
        Oscillator periods [s].
    damping : float
        Damping ratio.
    """

    motion: Motion
    periods: Float[Array, " period"]
    damping: float


@dataclasses.dataclass(frozen=True)
class RotationCase:
    """Case for ``rotation_invariance``: a two-component motion and a rotation angle.

    Parameters
    ----------
    im : IMCase
        Motion with two horizontal components and the IM request.
    angle : float
        Rotation angle [rad]; must be a multiple of the IM's angle-grid step.
    """

    im: IMCase
    angle: float


@dataclasses.dataclass(frozen=True)
class TimeShiftCase:
    """Case for ``time_shift_invariance``.

    Parameters
    ----------
    im : IMCase
        Motion and IM request.
    n_pad : int
        Number of zero samples inserted at the start.
    """

    im: IMCase
    n_pad: int


@dataclasses.dataclass(frozen=True)
class ParsevalCase:
    """Case for ``parseval``.

    Parameters
    ----------
    motion : Motion
        Record whose valid samples are transformed.
    fft : callable, optional
        ``fft(acc, dt)`` returning the complex array ``dt * sum_n a_n exp(-2 pi i k n / N)`` over the last
        axis (the convention in the module docstring). Defaults to ``jnp.fft.fft(acc) * dt``.
    """

    motion: Motion
    fft: Callable[[Array, Array], Array] | None = None


@dataclasses.dataclass(frozen=True)
class GMMCase:
    """Case for the sigma invariants: the arguments of ``predict``."""

    rupture: RuptureContext
    site: SiteContext
    im: IMSpec


@dataclasses.dataclass(frozen=True)
class DistanceCase:
    """Case for ``distance_ordering``.

    Parameters
    ----------
    rupture : RuptureContext
        Scenario geometry (distances in km).
    above : Array of shape ``(scenario,)``
        True where the site lies above the rupture surface projection.
    reversed_rupture : RuptureContext
        The same scenarios with strike reversed.
    """

    rupture: RuptureContext
    above: Bool[Array, " scenario"]
    reversed_rupture: RuptureContext


@dataclasses.dataclass(frozen=True)
class PoissonCase:
    """Case for ``poisson_consistency``.

    Parameters
    ----------
    rate : Array
        Annual rates [1/yr].
    duration : float
        Exposure time [yr].
    to_prob : callable
        ``to_prob(rate, duration)`` returns the probability of at least one event.
    to_rate : callable
        ``to_rate(prob, duration)`` is its inverse.
    """

    rate: Float[Array, " n"]
    duration: float
    to_prob: Callable[[Array, float], Array]
    to_rate: Callable[[Array, float], Array]


@dataclasses.dataclass(frozen=True)
class LogicTreeCase:
    """Case for ``logic_tree_mean``.

    Parameters
    ----------
    branch_curves : Array of shape ``(branch, level)``
        Exceedance rates per branch [1/yr].
    weights : Array of shape ``(branch,)``
        Branch weights.
    mean_curve : Array of shape ``(level,)``
        The mean curve under test.
    """

    branch_curves: Float[Array, "branch level"]
    weights: Float[Array, " branch"]
    mean_curve: Float[Array, " level"]


@dataclasses.dataclass(frozen=True)
class CMSCase:
    """Case for ``cms_anchor``.

    Parameters
    ----------
    target : TargetSpectrum
        Conditional target whose ``t_star`` must be one of its periods.
    conditioning_ln : float
        The conditioning value of ln SA(T*) (SA in m/s^2).
    """

    target: TargetSpectrum
    conditioning_ln: float


@dataclasses.dataclass(frozen=True)
class SeedCase:
    """Case for ``seed_reproducibility``.

    Parameters
    ----------
    generate : callable
        ``generate(config_hash, key)`` returns a ``Motion``.
    config_hash : str
        Configuration hash passed to ``generate``.
    key : Array
        Typed PRNG key.
    """

    generate: Callable[[str, Any], Motion]
    config_hash: str
    key: Any


@dataclasses.dataclass(frozen=True)
class SelectionCase:
    """Case for ``selection_constraints``: a selected suite and the constraints it must satisfy."""

    suite: MotionSuite
    constraints: tuple[Constraint, ...]


# ---------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------
def rotate_pair(acc: Float[Array, "*batch component time"], angle: float) -> Float[Array, "*batch component time"]:
    """Rotate the first two components by ``angle``.

    Parameters
    ----------
    acc : Array of shape ``(*batch, component, time)``
        Acceleration with at least two components.
    angle : float
        Rotation angle [rad].

    Returns
    -------
    Array
        ``a1' = cos a1 + sin a2``, ``a2' = -sin a1 + cos a2``; other components unchanged.
    """
    c, s = jnp.cos(angle), jnp.sin(angle)
    a1, a2 = acc[..., 0, :], acc[..., 1, :]
    rot = jnp.stack([c * a1 + s * a2, -s * a1 + c * a2], axis=-2)
    return jnp.concatenate([rot, acc[..., 2:, :]], axis=-2)


def pad_start(motion: Motion, n_pad: int) -> Motion:
    """Insert ``n_pad`` zero samples at the start of every record.

    Parameters
    ----------
    motion : Motion
        Input record.
    n_pad : int
        Number of zero samples, ``>= 0``.

    Returns
    -------
    Motion
        Record with capacity ``time + n_pad`` and ``n_valid + n_pad``.
    """
    zeros = jnp.zeros((*motion.acc.shape[:-1], n_pad), dtype=motion.acc.dtype)
    return dataclasses.replace(
        motion, acc=jnp.concatenate([zeros, motion.acc], axis=-1), n_valid=motion.n_valid + n_pad
    )


def _default_fft(acc: Array, dt: Array) -> Array:
    return jnp.fft.fft(acc, axis=-1) * dt


def _n_ops(motion: Motion) -> int:
    return int(motion.acc.shape[-1]) + 16


def _compare(out: Array, expected: Array, *, n_ops: int, label: str) -> float:
    assert_array_roundoff(out, expected, n_ops=n_ops, dtype=out.dtype, label=label)
    return float(jnp.max(jnp.abs(out - expected)))


# ---------------------------------------------------------------------------------------------------------
# Checkers
# ---------------------------------------------------------------------------------------------------------
def check_provenance_propagation(entry: ModelEntry, case: ProvenanceCase) -> dict[str, float]:
    """Check that a transform returns the declared provenance for every input tag.

    Parameters
    ----------
    entry : ModelEntry
        Row whose ``factory()`` builds an ``AbstractMotionTransform``.
    case : ProvenanceCase
        Motion and declared tag map.

    Returns
    -------
    dict of str to float
        ``n_tags`` checked and the largest ``rank(out) - rank(in)`` seen.

    Raises
    ------
    ToleranceError
        If an output tag differs from ``case.effect(tag)``, is less synthetic than its input, or the mixed
        suite does not report the combined mix.
    """
    model = entry.factory()
    outs: list[Motion] = []
    effects: list[Provenance] = []
    max_gap = 0
    for tag in Provenance:
        out = model(dataclasses.replace(case.motion, provenance=tag))
        want = case.effect(tag)
        if out.provenance is not want:
            raise ToleranceError(f"{entry.metadata.key}: input {tag.name} gave {out.provenance.name}, want {want.name}")
        if rank(out.provenance) < rank(tag):
            raise ToleranceError(f"{entry.metadata.key}: {tag.name} laundered to {out.provenance.name}")
        max_gap = max(max_gap, rank(out.provenance) - rank(tag))
        outs.append(out)
        effects.append(want)
    suite = MotionSuite(tuple(outs))
    mix = suite.provenance_mix()
    if sum(mix.values()) != len(outs) or combine(*(o.provenance for o in outs)) is not combine(*effects):
        raise ToleranceError(f"{entry.metadata.key}: mixed suite reports {mix}")
    return {"n_tags": float(len(outs)), "max_rank_gap": float(max_gap)}


def check_amplitude_linearity(entry: ModelEntry, case: IMCase) -> dict[str, float]:
    """Check ``IM_i(c a) = |c|^{d_i} IM_i(a)`` for several scales ``c`` (including a negative one).

    Parameters
    ----------
    entry : ModelEntry
        Row whose ``factory()`` builds an ``AbstractIntensityMeasure``.
    case : IMCase
        Motion and IM request.

    Returns
    -------
    dict of str to float
        ``max_abs_defect`` over all scales and entries (same units as the IM).
    """
    im = entry.factory()
    base = im(case.motion, periods=case.periods, damping=case.damping)
    worst = 0.0
    for c in _LINEARITY_SCALES:
        out = im(dataclasses.replace(case.motion, acc=c * case.motion.acc), periods=case.periods, damping=case.damping)
        for i, d in enumerate(base.degrees):
            expected = abs(c) ** d * base.values[..., i]
            worst = max(
                worst,
                _compare(
                    out.values[..., i], expected, n_ops=_n_ops(case.motion), label=f"{entry.metadata.key} c={c} d={d}"
                ),
            )
    return {"max_abs_defect": worst}


def check_rotation_invariance(entry: ModelEntry, case: RotationCase) -> dict[str, float]:
    """Check RotD50 and RotD100 entries are unchanged under rotation of the horizontal pair.

    Parameters
    ----------
    entry : ModelEntry
        Row whose ``factory()`` builds an ``AbstractIntensityMeasure``.
    case : RotationCase
        Two-component motion, IM request and angle.

    Returns
    -------
    dict of str to float
        ``max_abs_defect`` over the ``RotD*`` entries.

    Raises
    ------
    ToleranceError
        If the IM exposes no entry named ``RotD*`` or any such entry changes.
    """
    im = entry.factory()
    m = case.im.motion
    base = im(m, periods=case.im.periods, damping=case.im.damping)
    rot = im(
        dataclasses.replace(m, acc=rotate_pair(m.acc, case.angle)), periods=case.im.periods, damping=case.im.damping
    )
    idx = [i for i, n in enumerate(base.names) if n.startswith("RotD")]
    if not idx:
        raise ToleranceError(f"{entry.metadata.key}: no RotD entries in {base.names}")
    worst = max(
        _compare(
            rot.values[..., i], base.values[..., i], n_ops=_n_ops(m), label=f"{entry.metadata.key} {base.names[i]}"
        )
        for i in idx
    )
    return {"max_abs_defect": worst}


def check_time_shift_invariance(entry: ModelEntry, case: TimeShiftCase) -> dict[str, float]:
    """Check intensity measures are unchanged by zero-padding at the start.

    Parameters
    ----------
    entry : ModelEntry
        Row whose ``factory()`` builds an ``AbstractIntensityMeasure``.
    case : TimeShiftCase
        Motion, IM request and padding length.

    Returns
    -------
    dict of str to float
        ``max_abs_defect`` over all entries.
    """
    im = entry.factory()
    m = case.im.motion
    base = im(m, periods=case.im.periods, damping=case.im.damping)
    out = im(pad_start(m, case.n_pad), periods=case.im.periods, damping=case.im.damping)
    worst = max(
        _compare(
            out.values[..., i], base.values[..., i], n_ops=_n_ops(m) + case.n_pad, label=f"{entry.metadata.key} {n}"
        )
        for i, n in enumerate(base.names)
    )
    return {"max_abs_defect": worst}


def check_parseval(entry: ModelEntry, case: ParsevalCase) -> dict[str, float]:
    """Check time-domain energy equals frequency-domain energy for the Fourier convention in use.

    Parameters
    ----------
    entry : ModelEntry
        Row (used for the label only).
    case : ParsevalCase
        Record and optional transform.

    Returns
    -------
    dict of str to float
        ``energy_time`` [m^2/s^3] and ``defect`` (absolute).
    """
    m = case.motion
    acc = jnp.where(m.mask[..., None, :], m.acc, 0.0)
    fft = case.fft if case.fft is not None else _default_fft
    spec = fft(acc, m.dt)
    n = acc.shape[-1]
    df = 1.0 / (n * m.dt)
    e_t = float(jnp.sum(acc**2) * m.dt)
    e_f = float(jnp.sum(jnp.abs(spec) ** 2) * df)
    assert_roundoff(e_f - e_t, scale=e_t, n_ops=n + 16, dtype=acc.dtype, label=f"{entry.metadata.key} parseval")
    return {"energy_time": e_t, "defect": abs(e_f - e_t)}


def check_sigma_positive(entry: ModelEntry, case: GMMCase) -> dict[str, float]:
    """Check total sigma is finite and strictly positive.

    Parameters
    ----------
    entry : ModelEntry
        Row whose ``factory()`` builds an ``AbstractGroundMotionModel``.
    case : GMMCase
        Arguments of ``predict``.

    Returns
    -------
    dict of str to float
        ``min_sigma`` (ln units).
    """
    pred: GMMPrediction = entry.factory().predict(case.rupture, case.site, case.im)
    assert_positive(pred.sigma, scale=float(jnp.max(jnp.abs(pred.sigma))), label=f"{entry.metadata.key} sigma")
    return {"min_sigma": float(jnp.min(pred.sigma))}


def check_sigma_decomposition(entry: ModelEntry, case: GMMCase) -> dict[str, float]:
    """Check ``sigma^2 = tau^2 + phi^2`` to round-off.

    Parameters
    ----------
    entry : ModelEntry
        Row whose ``factory()`` builds an ``AbstractGroundMotionModel``.
    case : GMMCase
        Arguments of ``predict``.

    Returns
    -------
    dict of str to float
        ``max_abs_defect`` of the variances (ln units squared).
    """
    p: GMMPrediction = entry.factory().predict(case.rupture, case.site, case.im)
    return {"max_abs_defect": _compare(p.sigma**2, p.tau**2 + p.phi**2, n_ops=4, label=f"{entry.metadata.key} sigma")}


def check_distance_ordering(entry: ModelEntry, case: DistanceCase) -> dict[str, float]:
    """Check Rjb <= Rrup, Rjb = 0 above the rupture, and Rx flips sign under strike reversal.

    Parameters
    ----------
    entry : ModelEntry
        Row (used for the label only).
    case : DistanceCase
        Rupture geometry, above-rupture mask and the strike-reversed geometry.

    Returns
    -------
    dict of str to float
        ``max_rjb_excess`` [km], ``max_rjb_above`` [km], ``max_rx_defect`` [km].

    Raises
    ------
    ToleranceError
        If Rjb exceeds Rrup by more than round-off, or the other conditions fail.
    """
    r, rev, key = case.rupture, case.reversed_rupture, entry.metadata.key
    scale = float(jnp.max(jnp.abs(r.rrup)))
    excess = float(jnp.max(r.rjb - r.rrup))
    if excess > 0.0:
        assert_roundoff(excess, scale=scale, n_ops=4, dtype=r.rrup.dtype, label=f"{key} rjb<=rrup")
    above = float(jnp.max(jnp.where(case.above, jnp.abs(r.rjb), 0.0)))
    assert_roundoff(above, scale=scale, n_ops=4, dtype=r.rrup.dtype, label=f"{key} rjb above")
    rx = _compare(rev.rx, -r.rx, n_ops=4, label=f"{key} rx flip")
    return {"max_rjb_excess": max(excess, 0.0), "max_rjb_above": above, "max_rx_defect": rx}


def check_hazard_monotone(entry: ModelEntry, case: HazardCurve) -> dict[str, float]:
    """Check exceedance rates are non-increasing in IM level.

    Parameters
    ----------
    entry : ModelEntry
        Row (used for the label only).
    case : HazardCurve
        Curve under test (levels ascending).

    Returns
    -------
    dict of str to float
        ``max_increase`` [1/yr], the largest rate increase between adjacent levels (0 if none).
    """
    if bool(jnp.any(jnp.diff(case.im_levels) <= 0.0)):
        raise ToleranceError(f"{entry.metadata.key}: im_levels not strictly ascending")
    inc = float(jnp.max(jnp.diff(case.rates, axis=-1)))
    if inc > 0.0:
        assert_roundoff(
            inc,
            scale=float(jnp.max(case.rates)),
            n_ops=8,
            dtype=case.rates.dtype,
            label=f"{entry.metadata.key} monotone",
        )
    return {"max_increase": max(inc, 0.0)}


def check_deagg_normalized(entry: ModelEntry, case: Deaggregation) -> dict[str, float]:
    """Check deaggregation weights are non-negative and sum to one.

    Parameters
    ----------
    entry : ModelEntry
        Row (used for the label only).
    case : Deaggregation
        Result under test.

    Returns
    -------
    dict of str to float
        ``min_weight`` and ``sum_defect`` (absolute).
    """
    w = case.weights
    wmin = float(jnp.min(w))
    if wmin < 0.0:
        raise ToleranceError(f"{entry.metadata.key}: negative deaggregation weight {wmin:.3e}")
    defect = float(jnp.sum(w)) - 1.0
    assert_roundoff(defect, scale=1.0, n_ops=int(w.size) + 4, dtype=w.dtype, label=f"{entry.metadata.key} deagg sum")
    return {"min_weight": wmin, "sum_defect": abs(defect)}


def check_poisson_consistency(entry: ModelEntry, case: PoissonCase) -> dict[str, float]:
    """Check ``P = 1 - exp(-rate t)`` and that the inverse round-trips.

    Parameters
    ----------
    entry : ModelEntry
        Row (used for the label only).
    case : PoissonCase
        Rates, duration and the two functions under test.

    Returns
    -------
    dict of str to float
        ``forward_defect`` (probability) and ``roundtrip_defect`` (rate, 1/yr), both absolute.
        The round-trip tolerance is scaled by the inverse's condition number ``1 / ((1 - P) t)``.
    """
    key = entry.metadata.key
    p = case.to_prob(case.rate, case.duration)
    fwd = _compare(p, -jnp.expm1(-case.rate * case.duration), n_ops=8, label=f"{key} P(rate)")
    back = case.to_rate(p, case.duration)
    # the inverse -ln(1 - P) / t amplifies round-off in P by 1 / ((1 - P) t) (its condition number)
    kappa = float(jnp.max(1.0 / ((1.0 - p) * case.duration)))
    scale = max(float(jnp.max(jnp.abs(case.rate))), kappa)
    rt = float(jnp.max(jnp.abs(back - case.rate)))
    assert_roundoff(rt, scale=scale, n_ops=16, dtype=back.dtype, label=f"{key} rate(P(rate))")
    return {"forward_defect": fwd, "roundtrip_defect": rt}


def check_logic_tree_mean(entry: ModelEntry, case: LogicTreeCase) -> dict[str, float]:
    """Check the mean curve is the weighted mean of the branch curves.

    Parameters
    ----------
    entry : ModelEntry
        Row (used for the label only).
    case : LogicTreeCase
        Branch curves, weights and the mean curve.

    Returns
    -------
    dict of str to float
        ``weight_sum_defect`` and ``max_abs_defect`` [1/yr].
    """
    key = entry.metadata.key
    wsum = float(jnp.sum(case.weights)) - 1.0
    assert_roundoff(wsum, scale=1.0, n_ops=int(case.weights.size) + 4, dtype=case.weights.dtype, label=f"{key} weights")
    expected = jnp.einsum("b,bl->l", case.weights, case.branch_curves)
    return {
        "weight_sum_defect": abs(wsum),
        "max_abs_defect": _compare(case.mean_curve, expected, n_ops=int(case.weights.size) + 4, label=f"{key} mean"),
    }


def check_cms_anchor(entry: ModelEntry, case: CMSCase) -> dict[str, float]:
    """Check the conditional mean equals the conditioning value at T* and sigma is zero there.

    Parameters
    ----------
    entry : ModelEntry
        Row (used for the label only).
    case : CMSCase
        Target spectrum and conditioning value.

    Returns
    -------
    dict of str to float
        ``mean_defect`` (ln units), ``sigma_at_tstar`` (ln units) and ``period_gap`` [s].
    """
    t, key = case.target, entry.metadata.key
    i = int(jnp.argmin(jnp.abs(t.periods - t.t_star)))
    gap = float(jnp.abs(t.periods[i] - t.t_star))
    scale_t = float(jnp.max(jnp.abs(t.periods)))
    assert_roundoff(gap, scale=scale_t, n_ops=4, dtype=t.periods.dtype, label=f"{key} T* in periods")
    scale_m = max(abs(case.conditioning_ln), 1.0)
    mean_defect = float(t.mean_ln[i]) - case.conditioning_ln
    assert_roundoff(mean_defect, scale=scale_m, n_ops=8, dtype=t.mean_ln.dtype, label=f"{key} CMS mean at T*")
    sig = float(t.sigma[i])
    assert_roundoff(sig, scale=float(jnp.max(t.sigma)), n_ops=8, dtype=t.sigma.dtype, label=f"{key} CMS sigma at T*")
    return {"mean_defect": abs(mean_defect), "sigma_at_tstar": abs(sig), "period_gap": gap}


def check_covariance_psd(entry: ModelEntry, case: Float[Array, "n n"]) -> dict[str, float]:
    """Check a correlation or covariance matrix is symmetric and positive semi-definite to round-off.

    Parameters
    ----------
    entry : ModelEntry
        Row (used for the label only).
    case : Array of shape ``(n, n)``
        Matrix under test.

    Returns
    -------
    dict of str to float
        ``asymmetry`` (max abs of ``C - C^T``) and ``min_eigenvalue``.
    """
    key, c = entry.metadata.key, case
    scale = float(jnp.max(jnp.abs(c)))
    asym = float(jnp.max(jnp.abs(c - c.T)))
    assert_roundoff(asym, scale=scale, n_ops=4, dtype=c.dtype, label=f"{key} symmetry")
    lam = float(jnp.min(jnp.linalg.eigvalsh(0.5 * (c + c.T))))
    if lam < 0.0:
        assert_roundoff(-lam, scale=scale, n_ops=10 * int(c.shape[0]), dtype=c.dtype, label=f"{key} min eigenvalue")
    return {"asymmetry": asym, "min_eigenvalue": lam}


def check_seed_reproducibility(entry: ModelEntry, case: SeedCase) -> dict[str, float]:
    """Check regenerating from ``(config_hash, key)`` is bitwise identical.

    Parameters
    ----------
    entry : ModelEntry
        Row (used for the label only).
    case : SeedCase
        Generator, configuration hash and key.

    Returns
    -------
    dict of str to float
        ``n_samples`` compared.

    Raises
    ------
    ToleranceError
        If any sample, the provenance or the ``config_hash`` differs.
    """
    a = case.generate(case.config_hash, case.key)
    b = case.generate(case.config_hash, case.key)
    same = (
        bool(np.array_equal(np.asarray(a.acc), np.asarray(b.acc)))
        and a.provenance is b.provenance
        and a.config_hash == b.config_hash
    )
    if not same:
        raise ToleranceError(f"{entry.metadata.key}: regeneration from (config_hash, key) is not bitwise identical")
    return {"n_samples": float(a.acc.size)}


def check_selection_constraints(entry: ModelEntry, case: SelectionCase) -> dict[str, float]:
    """Check every selected record satisfies every declared constraint exactly.

    Parameters
    ----------
    entry : ModelEntry
        Row (used for the label only).
    case : SelectionCase
        Selected suite and constraints.

    Returns
    -------
    dict of str to float
        ``n_checked`` record-constraint pairs.

    Raises
    ------
    ToleranceError
        If any value lies outside ``[lo, hi]`` (no tolerance is applied).
    """
    n = 0
    for m in case.suite.motions:
        for c in case.constraints:
            v = m.attribute(c.name)
            n += 1
            if not (c.lo <= v <= c.hi):
                raise ToleranceError(f"{entry.metadata.key}: {m.source} has {c.name}={v:.6g} outside [{c.lo}, {c.hi}]")
    return {"n_checked": float(n)}


CATALOG: dict[str, Checker] = {
    "provenance_propagation": check_provenance_propagation,
    "amplitude_linearity": check_amplitude_linearity,
    "rotation_invariance": check_rotation_invariance,
    "time_shift_invariance": check_time_shift_invariance,
    "parseval": check_parseval,
    "sigma_positive": check_sigma_positive,
    "sigma_decomposition": check_sigma_decomposition,
    "distance_ordering": check_distance_ordering,
    "hazard_monotone": check_hazard_monotone,
    "deagg_normalized": check_deagg_normalized,
    "poisson_consistency": check_poisson_consistency,
    "logic_tree_mean": check_logic_tree_mean,
    "cms_anchor": check_cms_anchor,
    "covariance_psd": check_covariance_psd,
    "seed_reproducibility": check_seed_reproducibility,
    "selection_constraints": check_selection_constraints,
}


def invariant_cases(entries: Iterable[ModelEntry], *, allow_empty: bool = False) -> list[tuple[ModelEntry, str]]:
    """Return one ``(entry, invariant)`` pair per invariant each entry claims.

    Parameters
    ----------
    entries : iterable of ModelEntry
        Registry rows.
    allow_empty : bool, optional
        If False (default) an empty result raises ``EmptySelectionError`` so a generated test cannot pass
        vacuously.

    Returns
    -------
    list of (ModelEntry, str)
        Registration order, invariants sorted by name.

    Raises
    ------
    KeyError
        If an entry claims a name that is not in ``CATALOG``.
    EmptySelectionError
        If the result is empty and ``allow_empty`` is False.
    """
    out: list[tuple[ModelEntry, str]] = []
    for e in entries:
        for inv in sorted(e.metadata.invariants):
            if inv not in CATALOG:
                raise KeyError(f"{e.metadata.key}: unknown invariant {inv!r}")
            out.append((e, inv))
    if not out and not allow_empty:
        raise EmptySelectionError("no (entry, invariant) pairs; a generated test over them would pass vacuously")
    return out


def case_id(case: tuple[ModelEntry, str]) -> str:
    """Return the pytest id ``"<key>::<invariant>"`` of an ``invariant_cases`` pair.

    Parameters
    ----------
    case : tuple of (ModelEntry, str)
        One element of ``invariant_cases``.

    Returns
    -------
    str
        Test id.
    """
    return f"{case[0].metadata.key}::{case[1]}"
