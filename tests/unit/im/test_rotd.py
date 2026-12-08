"""Unit tests of ``eqhazard.im.rotd`` (contract phase-02, section 2.3, E15). No reference key is read.

Laws: E15 (Boore 2010 RotD: peaks of the rotated oscillator response over the grid ``theta_j = j pi / n_angles``) and
E4/E8 (exact piecewise-linear SDOF recurrence). The expected values are rebuilt here from the NumPy recurrence of
``sdof_history_np`` applied to each component, rotated afterwards (linearity), with an explicit Python loop over
angles. Tolerance: ``n_ops = 32 n + 64`` (E19 v) on the scale of the peaks.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from eqhazard import registry
from eqhazard.core import units
from eqhazard.im import _common
from eqhazard.im.rotd import RotD, rotd_peaks
from eqhazard.im.sdof import sdof_history_np, sdof_peaks_np
from eqhazard.testing.invariants import rotate_pair
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

DT = 0.01
PERIODS = np.array([0.1, 0.5, 1.0])
DAMPINGS = np.array([0.05, 0.2])


def _record(seed: int, n: int = 160, n_comp: int = 2) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n_comp, n))


def _reference_peaks(
    acc: np.ndarray, n_valid: int, n_angles: int, periods: np.ndarray = PERIODS, dampings: np.ndarray = DAMPINGS
) -> np.ndarray:
    """E15 as written: respond per component (E4), rotate the scaled displacement histories, peak per angle."""
    y0 = []
    for c in range(2):
        u, _ = sdof_history_np(acc[c], n_valid, DT, periods, dampings)
        y0.append(2.0 * np.pi / periods[:, None, None] * u[..., :n_valid])
    out = np.zeros((len(periods), len(dampings), n_angles))
    for j in range(n_angles):
        th = j * np.pi / n_angles
        out[..., j] = np.max(np.abs(np.cos(th) * y0[0] + np.sin(th) * y0[1]), axis=-1)
    return out


@pytest.mark.parametrize("n_angles", [2, 7, 36])
def test_rotd_peaks_match_rotated_component_responses(n_angles):
    """E15 linearity: rotating the two SDOF responses equals the per-angle peaks of the scan (units m/s)."""
    acc = _record(11)
    n = acc.shape[-1]
    out = rotd_peaks(jnp.asarray(acc), jnp.asarray(n), DT, jnp.asarray(PERIODS), jnp.asarray(DAMPINGS), n_angles)
    ref = _reference_peaks(acc, n, n_angles)
    assert out.shape == (len(PERIODS), len(DAMPINGS), n_angles)
    assert_array_roundoff(out, ref, n_ops=32 * n + 64, dtype=np.float64, label=f"E15 peaks n_angles={n_angles}")
    # non-vacuity: dropping the second component (a wrong rotation) moves the peaks by far more than the bound
    wrong = _reference_peaks(np.stack([acc[0], np.zeros_like(acc[1])]), n, n_angles)
    assert np.max(np.abs(wrong - ref)) > 1e6 * np.max(np.abs(ref)) * np.finfo(np.float64).eps


def test_rotd_peaks_rejects_invalid_arguments():
    """Validity range (module docstring): n_angles >= 2, two components, n_valid in [2, time]."""
    acc = jnp.asarray(_record(1))
    args = (jnp.asarray(PERIODS), jnp.asarray(DAMPINGS))
    with pytest.raises(ValueError, match="n_angles"):
        rotd_peaks(acc, jnp.asarray(160), DT, *args, 1)
    with pytest.raises(ValueError, match="components"):
        rotd_peaks(acc[:1], jnp.asarray(160), DT, *args, 4)
    with pytest.raises(ValueError, match="n_valid must be at least 2"):
        rotd_peaks(acc, jnp.asarray(1), DT, *args, 4)
    with pytest.raises(ValueError, match="capacity"):
        rotd_peaks(acc, jnp.asarray(161), DT, *args, 4)


def test_rotd_peaks_mask_nan_padding_and_per_record_n_valid():
    """NaN padding never enters (k >= n_valid); a batch with different n_valid equals per-record runs (E15, E8)."""
    n_angles = 12
    valid = (90, 130)
    full = np.stack([_record(2), _record(3)])  # (batch 2, component 2, time 160)
    padded = full.copy()
    for b, nv in enumerate(valid):
        padded[b, :, nv:] = np.nan
    out = rotd_peaks(jnp.asarray(padded), jnp.asarray(valid), DT, jnp.asarray(PERIODS), jnp.asarray(DAMPINGS), n_angles)
    assert out.shape == (2, len(PERIODS), len(DAMPINGS), n_angles)
    assert bool(jnp.all(jnp.isfinite(out)))
    for b, nv in enumerate(valid):
        ref = _reference_peaks(full[b], nv, n_angles)
        assert_array_roundoff(
            out[b], ref, n_ops=32 * nv + 64, dtype=np.float64, label=f"E15 masked record {b} n_valid {nv}"
        )


@pytest.mark.parametrize("n_angles", [4, 36, 90])
@pytest.mark.parametrize("m", [0, 5, 13])
def test_rotd_peaks_linearly_polarized_max_equals_single_component(n_angles, m):
    """E15 / RU-2, RotD100 half: a1 = cos(phi) s, a2 = sin(phi) s with phi on the grid.

    The largest angle peak is the single-component PSV of s from ``sdof_peaks_np`` (E8). The RotD50 half is on hold
    (DECISIONS-02 item 3).
    """
    n = 160
    s = _record(7, n, 1)[0]
    phi = m * np.pi / n_angles
    acc = np.stack([np.cos(phi) * s, np.sin(phi) * s])
    out = rotd_peaks(jnp.asarray(acc), jnp.asarray(n), DT, jnp.asarray(PERIODS), jnp.asarray(DAMPINGS), n_angles)
    psv = sdof_peaks_np(s, n, DT, PERIODS, DAMPINGS)["PSV"]
    assert_array_roundoff(
        np.max(np.asarray(out), axis=-1),
        psv,
        n_ops=32 * n + 64 + 8,
        dtype=np.float64,
        label=f"RotD100 n_angles={n_angles} m={m}",
    )
    # the peak at the polarization angle itself is that same value
    assert_array_roundoff(
        np.asarray(out)[..., m % n_angles],
        psv,
        n_ops=32 * n + 64 + 8,
        dtype=np.float64,
        label="peak at polarization angle",
    )


@pytest.mark.parametrize("m", [1, 5])
def test_rotd_peaks_rotation_by_grid_multiple_permutes_the_angle_axis(m):
    """E15: rotating the input by m pi / n_angles maps the angle set onto itself, peak(theta + pi) = peak(theta).

    The rotated record's peak at index j equals the original's at index (j + m) mod n_angles, so the sorted peaks
    (hence RotD50 and RotD100) are unchanged. Rotation convention of ``testing.invariants.rotate_pair``.
    """
    n_angles, n = 12, 160
    acc = jnp.asarray(_record(9))
    args = (jnp.asarray(n), DT, jnp.asarray(PERIODS), jnp.asarray(DAMPINGS), n_angles)
    base = np.asarray(rotd_peaks(acc, *args))
    rot = np.asarray(rotd_peaks(rotate_pair(acc, m * np.pi / n_angles), *args))
    expected = np.roll(base, -m, axis=-1)
    assert_array_roundoff(rot, expected, n_ops=32 * n + 64, dtype=np.float64, label=f"E15 rotation by {m} grid steps")
    # non-vacuity: without the index shift the comparison fails by far more than the bound
    assert np.max(np.abs(rot - base)) > 1e6 * np.max(np.abs(base)) * np.finfo(np.float64).eps


_KIND_UNIT = {"SD": units.LENGTH_UNITS[1], "PSV": units.VELOCITY_UNITS[0], "PSA": units.ACCELERATION_UNITS[0]}


@pytest.mark.parametrize("kind", ["SD", "PSV", "PSA"])
def test_rotd_class_entries_and_values_match_median_and_max_of_peaks(kind):
    """E15 and E8: RotD50 is the median and RotD100 the maximum of the angle peaks, converted to SD, PSV or PSA.

    Layout (contract section 1): entries ``RotD50:<kind>`` per period then ``RotD100:<kind>`` per period, periods
    repeated per entry, one unit and degree 1 per entry. Expected values are rebuilt from the NumPy recurrence.
    """
    motion, periods, damping = _common.smoke_pair()
    n_angles, n = 36, int(motion.n_valid)
    out = RotD(kind=kind, n_angles=n_angles)(motion, periods=periods, damping=damping)
    per = np.asarray(periods)
    peaks = _reference_peaks(np.asarray(motion.acc), n, n_angles, per, np.array([damping]))[
        :, 0, :
    ]  # PSV, (period, angle)
    omega = 2.0 * np.pi / per
    conv = {"SD": 1.0 / omega, "PSV": np.ones_like(omega), "PSA": omega}[kind]
    expected = np.concatenate([np.median(peaks, axis=-1) * conv, np.max(peaks, axis=-1) * conv])
    assert out.names == (f"RotD50:{kind}",) * len(per) + (f"RotD100:{kind}",) * len(per)
    assert out.units == (_KIND_UNIT[kind],) * (2 * len(per))
    assert out.degrees == (1,) * (2 * len(per))
    assert_array_roundoff(
        np.asarray(out.periods), np.concatenate([per, per]), n_ops=1, dtype=np.float64, label="periods"
    )
    assert_array_roundoff(
        np.asarray(out.values), expected, n_ops=32 * n + 64, dtype=np.float64, label=f"RotD {kind} entries"
    )
    assert np.all(np.asarray(out.values)[len(per) :] >= np.asarray(out.values)[: len(per)])  # RotD100 >= RotD50


def test_rotd_registered_metadata_and_invalid_design():
    """Section 2.3 and DECISIONS-02 item 6: key im.rotd, family im, no vjp_checkpointed; bad design raises."""
    entry = registry.get("im.rotd")
    assert entry.metadata is RotD.metadata
    assert entry.metadata.family == "im"
    assert {"jvp", "vjp"} <= entry.metadata.ad_modes
    assert "vjp_checkpointed" not in entry.metadata.ad_modes  # reserved for im.response_spectrum (gate C04 selection)
    assert entry.metadata.invariants == {"amplitude_linearity", "rotation_invariance", "time_shift_invariance"}
    assert "im.rotd" not in {
        e.metadata.key for e in registry.select(family="im", ad_mode="vjp_checkpointed", allow_empty=True)
    }
    with pytest.raises(ValueError, match="n_angles"):
        RotD(kind="PSA", n_angles=1)
    with pytest.raises(TypeCheckError):  # the Literal annotation is enforced at construction
        RotD(kind="SA", n_angles=4)  # type: ignore[arg-type]


def test_rotd_peaks_jit_eager_agree_and_scan_has_no_while_loop():
    """Rules (jax.md): one scan over time, no lax.while_loop on the reverse-mode path; jit equals eager bitwise."""
    acc = jnp.asarray(_record(4))
    args = (jnp.asarray(160), DT, jnp.asarray(PERIODS), jnp.asarray(DAMPINGS), 8)
    eager = rotd_peaks(acc, *args)
    with jax.disable_jit():
        unjitted = rotd_peaks(acc, *args)
    assert_array_roundoff(eager, unjitted, n_ops=32 * 160 + 64, dtype=np.float64, label="jit vs eager")
    text = str(jax.make_jaxpr(lambda a: rotd_peaks(a, *args))(acc))
    assert "scan" in text
    assert "while" not in text


def test_rotd_peaks_jvp_vjp_adjoint_identity():
    """AD (module docstring): forward and reverse mode agree, <J v, w> = <v, J^T w> (checkpointed scan transpose).

    ``rotd_peaks`` is piecewise linear in ``acc`` and differentiable almost everywhere; at a seeded random point the
    derivative is a linear map ``J`` and the identity holds at round-off. Taylor slopes: tests/ad/im (W7).
    """
    n, n_angles = 96, 6
    acc = jnp.asarray(_record(21, n))
    nv, per, dmp = jnp.asarray(n), jnp.asarray(PERIODS), jnp.asarray(DAMPINGS)

    def f(a):
        return rotd_peaks(a, nv, DT, per, dmp, n_angles)

    rng = np.random.default_rng(5)
    v = jnp.asarray(rng.standard_normal(acc.shape))
    out, jv = jax.jvp(f, (acc,), (v,))
    w = jnp.asarray(rng.standard_normal(out.shape))
    _, pullback = jax.vjp(f, acc)
    (jtw,) = pullback(w)
    lhs, rhs = float(jnp.vdot(jv, w)), float(jnp.vdot(v, jtw))
    scale = float(jnp.linalg.norm(jv) * jnp.linalg.norm(w))
    assert_roundoff(lhs - rhs, scale=scale, n_ops=32 * n + 64, dtype=np.float64, label="adjoint identity rotd_peaks")
