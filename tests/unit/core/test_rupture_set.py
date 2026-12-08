"""IF-04a: ``RuptureSet`` carries the rupture position (strike, length, x0, y0) as required fields.

Contract phase-04 section 3 (IF-04a). The four new fields are appended after ``mask`` with no defaults, so the
positional order of the original seven fields is unchanged and no construction can silently omit the geometry.
No reference key.
"""

import dataclasses

import equinox as eqx
import jax.numpy as jnp
import jaxtyping
import pytest

from eqhazard.core import interfaces as I

pytestmark = pytest.mark.unit

_ORIGINAL = ("magnitude", "rake", "dip", "ztor", "width", "rate", "mask")
_NEW = ("strike", "length", "x0", "y0")
_SHAPE_ERRORS = (ValueError, jaxtyping.TypeCheckError)


def _arrays(n: int = 3) -> dict[str, jnp.ndarray]:
    base = jnp.arange(1.0, n + 1.0)  # test design values, not physical
    out: dict[str, jnp.ndarray] = {name: base + k for k, name in enumerate(_ORIGINAL[:-1] + _NEW)}
    out["mask"] = jnp.ones(n, bool)
    return out


def test_field_order_original_seven_then_four_new():
    """The original seven fields keep their positions; strike, length, x0, y0 follow ``mask``."""
    names = tuple(f.name for f in dataclasses.fields(I.RuptureSet))
    assert names == _ORIGINAL + _NEW


def test_new_fields_have_no_defaults():
    """No field of RuptureSet has a default (a silent default position would give plausible wrong distances)."""
    for f in dataclasses.fields(I.RuptureSet):
        assert f.default is dataclasses.MISSING, f.name
        assert f.default_factory is dataclasses.MISSING, f.name


@pytest.mark.parametrize("missing", _NEW)
def test_omitting_a_new_field_raises(missing):
    """Constructing without any one of the four new fields raises TypeError."""
    kw = _arrays()
    del kw[missing]
    with pytest.raises(TypeError):
        I.RuptureSet(**kw)


def test_positional_construction_in_declared_order():
    """Positional arguments bind in the declared order and are stored unchanged."""
    kw = _arrays()
    rs = I.RuptureSet(*(kw[n] for n in _ORIGINAL + _NEW))
    for name in _ORIGINAL + _NEW:
        assert getattr(rs, name) is kw[name]
    assert isinstance(rs, eqx.Module)


@pytest.mark.parametrize("name", _NEW)
def test_new_field_shape_must_match_mask(name):
    """Each new field must have the shape of ``mask``; a length-2 array against a length-3 mask raises."""
    kw = _arrays(3)
    kw[name] = jnp.ones(2)
    with pytest.raises(_SHAPE_ERRORS):
        I.RuptureSet(**kw)


def test_mask_must_be_boolean():
    """A float ``mask`` raises."""
    kw = _arrays()
    kw["mask"] = jnp.ones(3)
    with pytest.raises(_SHAPE_ERRORS):
        I.RuptureSet(**kw)


def test_check_init_rejects_two_dimensional_geometry():
    """``__check_init__`` itself raises ValueError for fields whose shape differs from the mask (called directly)."""
    rs = I.RuptureSet(**_arrays())
    object.__setattr__(rs, "x0", jnp.ones(5))  # bypass construction to reach the check
    with pytest.raises(ValueError, match="x0"):
        rs.__check_init__()
    object.__setattr__(rs, "x0", jnp.ones(3))
    object.__setattr__(rs, "mask", jnp.ones(3))
    with pytest.raises(ValueError, match="mask"):
        rs.__check_init__()
