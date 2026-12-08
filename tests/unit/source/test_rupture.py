"""Unit tests of ``eqhazard.source.rupture`` (contract phase-04 section 2.2, E9 (v), IF-04a).

Reference key: none. Test numbers are design parameters.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eqhazard.core.interfaces import RuptureSet
from eqhazard.source import rupture as rup
from eqhazard.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

_FIELDS = ("magnitude", "rake", "dip", "ztor", "width", "rate", "strike", "length", "x0", "y0")
_ERRORS = (ValueError, jaxtyping.TypeCheckError)


def _kw(n: int = 4, mask=None):
    base = jnp.arange(1.0, n + 1.0)
    kw = {name: base + k for k, name in enumerate(_FIELDS)}
    kw["mask"] = jnp.ones(n, bool) if mask is None else jnp.asarray(mask)
    return kw


def test_make_rupture_set_all_valid_keeps_values():
    """With every slot valid the fields are stored unchanged."""
    kw = _kw()
    rs = rup.make_rupture_set(**kw)
    assert isinstance(rs, RuptureSet)
    for name in _FIELDS:
        assert_array_roundoff(getattr(rs, name), kw[name], n_ops=1, dtype=kw[name].dtype, label=f"keep {name}")


def test_masked_fill_copies_first_valid_slot_and_zeroes_rate():
    """Padded slots get rate exactly 0 and the geometry (and magnitude, rake) of the first valid slot."""
    kw = _kw(5, mask=[False, True, True, False, False])
    kw["x0"] = kw["x0"].at[3].set(jnp.nan)  # a NaN in a padded slot must not survive
    rs = rup.make_rupture_set(**kw)
    for name in _FIELDS:
        got = np.asarray(getattr(rs, name))
        assert np.all(np.isfinite(got)), name
        if name != "rate":
            assert got[0] == got[3] == got[4] == got[1], name
            assert got[2] == np.asarray(kw[name])[2], name
    assert np.asarray(rs.rate)[[0, 3, 4]].tolist() == [0.0, 0.0, 0.0]
    assert np.asarray(rs.rate)[[1, 2]].tolist() == np.asarray(kw["rate"])[[1, 2]].tolist()


def test_make_rupture_set_shape_and_dtype_errors():
    """Mismatched shapes and non-boolean masks raise."""
    kw = _kw()
    kw["length"] = jnp.ones(3)
    with pytest.raises(_ERRORS):
        rup.make_rupture_set(**kw)
    kw = _kw()
    kw["mask"] = jnp.ones(4)
    with pytest.raises(_ERRORS):
        rup.make_rupture_set(**kw)
    kw = _kw()
    kw["dip"] = jnp.ones((2, 2))
    with pytest.raises(_ERRORS):
        rup.make_rupture_set(**kw)


def test_make_rupture_set_is_jittable_and_keeps_float32():
    """The constructor traces under jit and keeps float32."""
    kw = {k: v.astype(jnp.float32) if k != "mask" else v for k, v in _kw(4, mask=[True, False, True, False]).items()}
    rs = jax.jit(lambda d: rup.make_rupture_set(**d))(kw)
    assert rs.rate.dtype == jnp.float32
    assert np.asarray(rs.rate)[1] == 0.0


def test_reverse_strike_hand_case():
    """Strike 0, L 20 from (1, 2): reversed start (1, 22), strike 180; strike 90 reverses to start x + L."""
    rs = rup.make_rupture_set(
        magnitude=jnp.asarray([6.0, 6.0]),
        rake=jnp.zeros(2),
        dip=jnp.asarray([90.0, 45.0]),
        ztor=jnp.ones(2),
        width=jnp.full(2, 10.0),
        rate=jnp.ones(2),
        mask=jnp.ones(2, bool),
        strike=jnp.asarray([0.0, 90.0]),
        length=jnp.full(2, 20.0),
        x0=jnp.asarray([1.0, 0.0]),
        y0=jnp.asarray([2.0, 0.0]),
    )
    rv = rup.reverse_strike(rs)
    assert_array_roundoff(rv.x0, np.asarray([1.0, 20.0]), n_ops=8, dtype=rv.x0.dtype, label="reversed x0")
    assert_array_roundoff(rv.y0, np.asarray([22.0, 0.0]), n_ops=8, dtype=rv.y0.dtype, label="reversed y0")
    assert np.asarray(rv.strike).tolist() == [180.0, 270.0]
    for name in ("magnitude", "rake", "dip", "ztor", "width", "rate", "length", "mask"):
        assert np.array_equal(np.asarray(getattr(rv, name)), np.asarray(getattr(rs, name))), name


@given(
    st.floats(0.0, 359.0),
    st.floats(1.0, 200.0),
    st.floats(-100.0, 100.0),
    st.floats(-100.0, 100.0),
)
def test_reverse_strike_twice_is_identity_at_roundoff(strike, length, x0, y0):
    """Reversing twice returns the start (n_ops 16, scale the extent) and the strike (exact modulo 360)."""
    one = jnp.ones(1)
    rs = rup.make_rupture_set(
        magnitude=6.0 * one,
        rake=0.0 * one,
        dip=60.0 * one,
        ztor=one,
        width=5.0 * one,
        rate=one,
        mask=jnp.ones(1, bool),
        strike=strike * one,
        length=length * one,
        x0=x0 * one,
        y0=y0 * one,
    )
    back = rup.reverse_strike(rup.reverse_strike(rs))
    extent = max(abs(x0), abs(y0), length)
    for name in ("x0", "y0"):
        d = float(abs(getattr(back, name)[0] - getattr(rs, name)[0]))
        assert_roundoff(d, scale=extent, n_ops=16, dtype=back.x0.dtype, label=f"reverse twice {name}")
    d_strike = abs(float(back.strike[0]) - strike)
    assert_roundoff(
        min(d_strike, 360.0 - d_strike), scale=360.0, n_ops=8, dtype=back.x0.dtype, label="reverse twice strike"
    )


def test_reverse_strike_mutant_without_translation_fails():
    """Reversing only the strike (no translation of P0) is not the identity-after-twice-correct map: x0 stays put."""
    one = jnp.ones(1)
    rs = rup.make_rupture_set(
        magnitude=6.0 * one, rake=0.0 * one, dip=60.0 * one, ztor=one, width=5.0 * one, rate=one,
        mask=jnp.ones(1, bool), strike=0.0 * one, length=20.0 * one, x0=0.0 * one, y0=0.0 * one,
    )  # fmt: skip
    rv = rup.reverse_strike(rs)
    with pytest.raises(ToleranceError):
        assert_roundoff(
            float(abs(rv.y0[0] - rs.y0[0])), scale=20.0, n_ops=8, dtype=rv.y0.dtype, label="mutant: y0 unchanged"
        )


def test_reverse_strike_gradient_wrt_length():
    """d(x0')/dL = sin(strike) in reverse mode."""
    rs = rup.make_rupture_set(
        magnitude=jnp.ones(1), rake=jnp.zeros(1), dip=jnp.ones(1), ztor=jnp.ones(1), width=jnp.ones(1),
        rate=jnp.ones(1), mask=jnp.ones(1, bool), strike=jnp.full(1, 90.0), length=jnp.full(1, 5.0),
        x0=jnp.zeros(1), y0=jnp.zeros(1),
    )  # fmt: skip

    def fx(length):
        return rup.reverse_strike(eqx.tree_at(lambda r: r.length, rs, length)).x0[0]

    g = float(jax.grad(fx)(rs.length)[0])
    assert_roundoff(abs(g - 1.0), scale=1.0, n_ops=8, dtype=rs.x0.dtype, label="d x0'/dL at strike 90")


def test_concat_and_count():
    """Concatenation sums capacities, keeps order and masks; n_ruptures counts valid slots."""
    a = rup.make_rupture_set(**_kw(3, mask=[True, True, False]))
    b = rup.make_rupture_set(**_kw(2, mask=[True, False]))
    c = rup.concat_rupture_sets([a, b])
    assert c.mask.shape == (5,)
    assert np.asarray(c.mask).tolist() == [True, True, False, True, False]
    assert int(rup.n_ruptures(c)) == 3
    assert int(rup.n_ruptures(a)) == 2
    assert np.array_equal(np.asarray(c.magnitude)[:3], np.asarray(a.magnitude))
    assert np.array_equal(np.asarray(c.x0)[3:], np.asarray(b.x0))
    with pytest.raises(ValueError, match="at least one"):
        rup.concat_rupture_sets([])
