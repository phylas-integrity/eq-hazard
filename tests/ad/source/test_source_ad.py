"""Differentiability of the Phase 04 model families msr, mfd and source (declared modes jvp and vjp; contract 6).

Laws, each with its scale stated:

* every entry of the families ``msr``, ``mfd`` and ``source`` declares exactly ``{jvp, vjp}`` (there is no scan and no
  implicit solve, so ``vjp_checkpointed`` and ``vjp_implicit`` are not declared) and states its ``non_smooth`` points;
* adjoint consistency ``<J v, w> = <v, J^T w>`` for every registered entry (parametrized over
  ``registry.select(family=f, ad_mode="vjp")``) in every array field at once, scale
  ``||J v|| ||w|| + ||v|| ||J^T w||``, n_ops 64; a 1 percent wrong adjoint is shown to fail the same assertion;
* Taylor slopes (``assert_taylor_slopes``, slopes 1 and 2) of the floating-fault ruptures (rates, positions, depth,
  dimensions) in every array field with both ``jvp`` and the reverse-mode gradient, steps ``h = s 2^-(k + 7)``,
  ``k = 0 .. 4``, ``s = 1/8``, on a random positive projection of the output; the scale is ``sum |w_j f_j|``. The
  non-smooth structure is held constant over the steps: counts, saturation flags, ``min`` branches and the margin
  between every MFD bin edge and ``m_min``, ``m_max`` (at least ``20 h_max``) are asserted. A field the output does not
  depend on has derivative exactly 0; a field the output is exactly linear in has a remainder at round-off.
* the same Taylor test for ``LogLinearScaling`` (area, length, width).

Entries whose factory reads an UNVERIFIED reference key are parametrized with ``reference_blocked``.
Reference key: none read; every number is a test design parameter.
"""

import importlib

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from eqhazard import registry
from eqhazard.testing.provenance import UnverifiedReference
from eqhazard.testing.tolerances import ToleranceError, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

FAMILIES = ("msr", "mfd", "source")
KS = range(5)
STEP = 1 / 8  # step scale s: h = s 2^-(k + 7)
M_GRID = jnp.asarray([5.1, 5.6, 6.1, 6.6])  # evaluation magnitudes (test design values)
LOGLINEAR = "source.msr.loglinear"
FAULT = "source.fault.planar"


def _reference_keys() -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for m in ("msr", "mfd", "point", "area", "fault"):
        out.update(getattr(importlib.import_module(f"eqhazard.source.{m}"), "REFERENCE_KEYS", {}))
    return out


def _blocked(entry) -> bool:
    keys = _reference_keys()
    if entry.metadata.key in keys:
        return bool(keys[entry.metadata.key])
    try:  # a module without a REFERENCE_KEYS table: a factory that reads a key raises until it is VERIFIED
        entry.factory()
    except UnverifiedReference:
        return True
    return False


def _params(family: str):
    return [
        pytest.param(e, id=e.metadata.key, marks=[pytest.mark.reference_blocked] if _blocked(e) else [])
        for e in registry.select(family=family, ad_mode="vjp")
    ]


ALL_PARAMS = [p for f in FAMILIES for p in _params(f)]


def _output(entry):
    """Return the float-vector map of the entry's model used for differentiation."""
    fam = entry.metadata.family
    if fam == "msr":
        return lambda m: jnp.concatenate([m.area(M_GRID, 0.0 * M_GRID)[0], m.length(M_GRID, 0.0 * M_GRID)[0]])
    if fam == "mfd":
        return lambda m: m.rates(M_GRID)

    def src(m):
        r = m.ruptures()
        return jnp.concatenate([r.rate, r.x0, r.y0, r.ztor, r.length, r.width])

    return src


@pytest.mark.parametrize("family", FAMILIES)
def test_declared_modes_are_exactly_jvp_and_vjp(family):
    """Every entry of the family declares {jvp, vjp} and states non-smooth points; the other modes are absent."""
    entries = registry.select(family=family, ad_mode="vjp")
    assert {e.metadata.key for e in registry.select(family=family, ad_mode="jvp")} == {e.metadata.key for e in entries}
    assert len(entries) >= 1
    for e in entries:
        assert e.metadata.ad_modes == frozenset({"jvp", "vjp"}), e.metadata.key
        assert e.metadata.non_smooth or e.metadata.key == LOGLINEAR, e.metadata.key
    for mode in ("vjp_checkpointed", "vjp_implicit"):
        assert registry.select(family=family, ad_mode=mode, allow_empty=True) == ()


def _flat(entry, *, wrt_magnitude=False):
    model = entry.factory()
    if wrt_magnitude:  # the table models are differentiated in the magnitude (contract section 6: "jvp, vjp (in M)")

        def of_m(m):
            zero = 0.0 * m
            return jnp.concatenate([model.area(m, zero)[0], model.length(m, zero)[0]])

        return M_GRID, of_m, None
    params, static = eqx.partition(model, eqx.is_inexact_array)
    vec, unravel = ravel_pytree(params)
    fn = _output(entry)
    return vec, (lambda p: fn(eqx.combine(unravel(p), static))), params


@pytest.mark.parametrize("entry", ALL_PARAMS)
def test_jvp_vjp_adjoint_consistency(entry):
    """``<J v, w> = <v, J^T w>`` at round-off in all array fields at once; a 1 percent wrong adjoint fails."""
    p0, fn, _ = _flat(entry, wrt_magnitude=entry.metadata.family == "msr")
    out = fn(p0)
    k1, k2 = jax.random.split(jax.random.key(7))
    v, w = jax.random.normal(k1, p0.shape), jax.random.normal(k2, out.shape)
    _, jv = jax.jvp(fn, (p0,), (v,))
    _, pull = jax.vjp(fn, p0)
    (jtw,) = pull(w)
    assert bool(jnp.all(jnp.isfinite(jv)))
    assert bool(jnp.all(jnp.isfinite(jtw)))
    lhs, rhs = float(jnp.vdot(jv, w)), float(jnp.vdot(v, jtw))
    scale = float(jnp.linalg.norm(jv) * jnp.linalg.norm(w) + jnp.linalg.norm(v) * jnp.linalg.norm(jtw))
    label = f"{entry.metadata.key} adjoint"
    assert_roundoff(abs(lhs - rhs), scale=scale, n_ops=64, dtype=p0.dtype, label=label)
    with pytest.raises(ToleranceError):
        assert_roundoff(abs(lhs - 1.01 * rhs), scale=scale, n_ops=64, dtype=p0.dtype, label=label + " wrong")


def _segments(params):
    sizes = [int(np.size(leaf)) for leaf in jax.tree_util.tree_leaves(params)]
    paths = [jax.tree_util.keystr(k) for k, _ in jax.tree_util.tree_leaves_with_path(params)]
    ends = np.cumsum(sizes)
    return [(n, int(e - s), int(e)) for n, s, e in zip(paths, sizes, ends, strict=True)]


def _taylor_every_field(entry, structure=None):
    """Taylor slopes (jvp and vjp) of a random projection of the output in every array leaf; returns the count."""
    p0, fn, params = _flat(entry)
    out0 = fn(p0)
    w = jnp.abs(jax.random.normal(jax.random.key(3), out0.shape)) + 1.0
    proj = jax.jit(lambda p: jnp.vdot(w, fn(p)))
    grad = jax.jit(jax.grad(lambda p: jnp.vdot(w, fn(p))))
    f0 = float(proj(p0))
    scale = float(jnp.sum(jnp.abs(w * out0)))
    g = np.asarray(grad(p0))
    n_taylor = 0
    for name, size, end in _segments(params):
        e = jnp.zeros_like(p0).at[end - size : end].set(1.0)
        hs = [STEP * 2.0 ** -(k + 7) for k in KS]
        if structure is not None:
            for h in (hs[0], -hs[0]):
                structure(p0, p0 + h * e, name)
        f_fwd = jax.jvp(lambda p: jnp.vdot(w, fn(p)), (p0,), (e,))[1]
        for mode, deriv in (("jvp", float(f_fwd)), ("vjp", float(g @ np.asarray(e)))):
            fh = np.array([float(proj(p0 + h * e)) for h in hs])
            r0 = np.abs(fh - f0)
            r1 = np.abs(fh - f0 - np.asarray(hs) * deriv)
            label = f"{entry.metadata.key} {name} {mode}"
            if np.all(r0 == 0.0):  # the output does not depend on this field: derivative exactly 0
                assert deriv == 0.0, label
            elif np.max(r1) <= 16 * np.finfo(np.float64).eps * scale:  # exactly linear in the field
                assert_roundoff(float(np.max(r1)), scale=scale, n_ops=16, dtype="float64", label=label)
            else:
                assert_taylor_slopes(hs, r0, r1, scale=scale, label=label)
                n_taylor += 1
    return n_taylor


def test_loglinear_scaling_taylor_slopes_in_every_field():
    """Taylor slopes of the log-linear area and length in a, b, sigma (derivative 0) and the aspect ratio."""
    entry = registry.get(LOGLINEAR)
    n = _taylor_every_field(entry)
    assert n >= 4  # a, b and the aspect ratio, both modes: the count cannot silently degrade


def test_fault_taylor_slopes_in_every_array_field():
    """Taylor slopes of the floating-fault rupture fields in every array field, jvp and vjp.

    The fault of the registry is widened in the MFD (``m_min`` and ``m_max`` 0.15 outside the outer bin edges) so
    that no bin edge is a kink; the structural constancy check runs at ``+-h_max`` for every field.
    """
    entry = registry.get(FAULT)
    base = entry.factory()
    wide = eqx.tree_at(
        lambda s: (s.mfd.m_min, s.mfd.m_max, s.spacing_down),
        base,
        (jnp.asarray(4.6), jnp.asarray(6.9), jnp.asarray(3.7)),
    )  # g / Delta of every bin is at least 0.17 from an integer (counts are constant over the steps)
    entry = _WithFactory(entry, wide)

    def structure(p0, p1, leaf):
        _, unravel = ravel_pytree(eqx.partition(wide, eqx.is_inexact_array)[0])
        static = eqx.partition(wide, eqx.is_inexact_array)[1]
        f0, f1 = (eqx.combine(unravel(p), static) for p in (p0, p1))
        a0, a1 = f0.layout(), f1.layout()
        for name in ("n_along", "n_down", "saturated"):
            assert np.array_equal(np.asarray(getattr(a0, name)), np.asarray(getattr(a1, name))), (leaf, name)
        assert np.array_equal(np.asarray(a0.width < f0.width), np.asarray(a1.width < f1.width)), leaf
        edges = np.concatenate([np.asarray(f1.m_bins) - 0.25, np.asarray(f1.m_bins) + 0.25])
        for kink in (float(f1.mfd.m_min), float(f1.mfd.m_max)):
            assert float(np.min(np.abs(edges - kink))) > 20.0 * STEP * 2.0**-7, (leaf, kink)

    n = _taylor_every_field(entry, structure)
    assert n >= 20  # 17 array leaves minus those with exact-linear or zero dependence, both modes


class _WithFactory:
    """A registry-entry stand-in whose factory returns a given model (metadata and family unchanged)."""

    def __init__(self, entry, model):
        self.metadata = entry.metadata
        self._model = model

    def factory(self):
        return self._model
