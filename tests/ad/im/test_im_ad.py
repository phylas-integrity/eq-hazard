"""Gradients of every registered intensity measure (contract phase-02, AD tier; not gate evidence).

Parametrized over ``registry.select(family="im", ad_mode="vjp")`` (A3 ruling; the selection raises
``EmptySelectionError`` when empty and a test pins it to the 8 contract keys). Per key, with the objective
``J(a) = sum(values^2)`` of the IM at periods (0.1, 0.5, 1, 2) s and damping 0.05, a smooth seeded two-component
record ``a`` and a direction ``d`` with ``max|d| = max|a|``, steps ``h_k = h0 2^-k``, ``k = 0 .. 4``:

* Taylor (E8, E11, E13, E15, E16): the remainders ``|J(a + h d) - J(a)|`` and ``|... - h <grad J, d>|`` have slopes 1
  and 2 (``assert_taylor_slopes``, scale ``|J(a)|``); J is quadratic in the values and the values are piecewise smooth
  in ``a``, so the second-order remainder is exact while no argmax, crossing segment or sign changes;
* ``jvp`` equals ``<grad J, d>`` at ``n_ops = 32 n + 64`` (scale ``||grad J|| ||d||``);
* no ``while`` in any backward jaxpr; entries declaring ``vjp_checkpointed`` hold a scan and a checkpoint;
* non-vacuity: a gradient scaled by ``1 + 1e-3`` fails the Taylor test.

Adjoint identities ``<H x, w> = <x, H^T w>`` for the linear inner maps (SDOF history, PL velocity and displacement,
DFT) at ``n_ops = 32 n + 64``, scale ``||Hx|| ||w|| + ||x|| ||H^T w||``.

Precondition (measured, not a tolerance; contract R16). The test takes the first ``(seed, size)`` in seeds 0 .. 63 and
sizes {600, 1500} whose every decisive relative gap exceeds ``MARGIN = 100`` times its own change over the largest
Taylor step, ``|gap(a + h0 d) - gap(a)|`` with h0 = 1e-4. The contract's coarser bound ``h0 max|d| / max|a|`` admits
no record (best ratio over the 128 records: 5.3 response spectrum, 5.8 Sa_avg, 4.1 RotD, 3.2 CAV);
the gap is compared with its measured change instead. Decisive quantities: the time argmax of every
oscillator response that enters the values (SD, PSV, PSA, SA; for RotD only at the angle that sets RotD100 and at the
two middle angles of the sorted peaks), the order gaps of the sorted angle peaks next to the median, the gap between
the top two angle peaks, the argmax of |a|, |v|, |d| (PeakMotion), the smallest sample magnitude (CAV sign changes)
and the distance of the Husid curve from the requested levels (SignificantDuration). Arias intensity and the DFT are
smooth (no gap). The chosen (seed, size) and gaps are printed. No reference key is read.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.core.interfaces import Motion
from eqhazard.im import sdof
from eqhazard.im.duration import husid
from eqhazard.im.fourier import fourier_transform
from eqhazard.im.scalar import pl_velocity_displacement
from eqhazard.motion.provenance import Provenance
from eqhazard.testing.jaxprs import backward_jaxpr, primitive_counts
from eqhazard.testing.tolerances import ToleranceError, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

DT = 0.01
PERIODS = (0.1, 0.5, 1.0, 2.0)
DAMPING = 0.05
H0 = 1e-4
HS = [H0 / 2**k for k in range(5)]
SEEDS = range(64)
SIZES = (600, 1500)
MARGIN = 100.0
LEVELS = (0.05, 0.75, 0.95)  # the Husid levels of D5-75 and D5-95
EXPECTED_KEYS = frozenset(
    {
        "im.response_spectrum",
        "im.rotd",
        "im.peak",
        "im.arias",
        "im.cav",
        "im.duration.significant",
        "im.sa_avg",
        "im.fourier.konno_ohmachi",
    }
)


# ---------------------------------------------------------------------------------------------------------
# records, models and objectives
# ---------------------------------------------------------------------------------------------------------
def _smooth(seed: int, n: int) -> np.ndarray:
    """Seeded smooth two-component record: 5-point moving average of normals times a half-sine envelope."""
    rng = np.random.default_rng(seed)
    raw = np.stack([np.convolve(rng.standard_normal(n + 4), np.ones(5) / 5.0, mode="valid") for _ in range(2)])
    return raw * np.sin(np.pi * (np.arange(n) + 0.5) / n)


def _record(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    a = _smooth(seed, n)
    d = _smooth(1000 + seed, n)
    return a, d * (np.max(np.abs(a)) / np.max(np.abs(d)))


def _motion(acc: np.ndarray) -> Motion:
    return Motion.create(
        jnp.asarray(acc),
        jnp.asarray(DT),
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="analytic:ad im",
        components=("H1", "H2"),
    )


def _model(key: str, n: int):
    model = registry.get(key).factory()
    if hasattr(model, "n_fft"):  # SmoothedFAS needs n_fft >= capacity; 2048 holds both sizes
        model = type(model)(n_fft=2048, bandwidth=model.bandwidth)
    return model


def _objective(key: str, n: int):
    model = _model(key, n)
    base = _motion(np.zeros((2, n)))

    def j(acc):
        out = model(dataclasses.replace(base, acc=acc), periods=jnp.asarray(PERIODS), damping=DAMPING)
        return jnp.sum(out.values**2)

    return j


# ---------------------------------------------------------------------------------------------------------
# decisive gaps (relative, smallest over everything that sets the value)
# ---------------------------------------------------------------------------------------------------------
def _top_gap(x: np.ndarray) -> float:
    """Smallest relative gap between the largest and second largest |x| along the last axis."""
    top = np.sort(np.abs(x), axis=-1)[..., -2:]
    return float(np.min((top[..., 1] - top[..., 0]) / top[..., 1]))


def _sdof(acc: np.ndarray):
    n = acc.shape[-1]
    u, v = sdof.sdof_history(jnp.asarray(acc), jnp.asarray(n), DT, jnp.asarray(PERIODS), jnp.asarray([DAMPING]))
    om = 2.0 * np.pi / np.asarray(PERIODS)
    return np.asarray(u)[..., 0, :], np.asarray(v)[..., 0, :], om  # (component, period, time)


def _gap_sdof(acc: np.ndarray, kinds: tuple[str, ...]) -> dict[str, float]:
    u, v, om = _sdof(acc)
    y0 = om[None, :, None] * u
    out = {"time argmax |y0|": _top_gap(y0)}
    if "SA" in kinds:
        out["time argmax |y0 + 2 zeta y1|"] = _top_gap(y0 + 2.0 * DAMPING * v)
    return out


def _gap_rotd(acc: np.ndarray, n_angles: int = 36) -> dict[str, float]:
    u, _, om = _sdof(acc)
    y0 = om[None, :, None] * u  # (2, period, time)
    th = np.arange(n_angles) * np.pi / n_angles
    yt = np.cos(th)[:, None, None] * y0[0][None] + np.sin(th)[:, None, None] * y0[1][None]  # (angle, period, time)
    peaks = np.max(np.abs(yt), axis=-1)  # (angle, period)
    order = np.argsort(peaks, axis=0)  # ascending per period
    decisive = np.concatenate([order[[n_angles // 2 - 1, n_angles // 2]], order[[-1]]], axis=0)  # (3, period)
    srt = np.sort(peaks, axis=0)
    mid = slice(n_angles // 2 - 2, n_angles // 2 + 2)
    order_gap = np.min(np.diff(srt[mid], axis=0) / srt[-1][None])
    top_gap = np.min((srt[-1] - srt[-2]) / srt[-1])
    time_gap = min(_top_gap(yt[decisive[i, p], p]) for i in range(3) for p in range(len(PERIODS)))
    return {
        "time argmax at decisive angles": time_gap,
        "sorted-peak order near median": float(order_gap),
        "top two angle peaks": float(top_gap),
    }


def _gap_peak(acc: np.ndarray) -> dict[str, float]:
    n = acc.shape[-1]
    v, d = pl_velocity_displacement(jnp.asarray(acc), jnp.asarray(n), DT)
    return {"argmax |a|": _top_gap(acc), "argmax |v|": _top_gap(np.asarray(v)), "argmax |d|": _top_gap(np.asarray(d))}


def _gap_cav(acc: np.ndarray) -> dict[str, float]:
    return {"min |a_k| / max |a|": float(np.min(np.abs(acc)) / np.max(np.abs(acc)))}


def _gap_duration(acc: np.ndarray) -> dict[str, float]:
    h = np.asarray(husid(jnp.asarray(acc), jnp.asarray(acc.shape[-1]), DT))
    return {"Husid distance to levels": float(min(np.min(np.abs(h - p)) for p in LEVELS))}


def decisive_gaps(key: str, acc: np.ndarray) -> dict[str, float]:
    """Return the smallest relative decisive gaps of ``key`` at ``acc`` (empty for the smooth measures)."""
    if key == "im.response_spectrum":
        return _gap_sdof(acc, ("SD", "PSV", "PSA", "SA"))
    if key == "im.sa_avg":
        return _gap_sdof(acc, ("PSA",))
    if key == "im.rotd":
        return _gap_rotd(acc)
    if key == "im.peak":
        return _gap_peak(acc)
    if key == "im.cav":
        return _gap_cav(acc)
    if key == "im.duration.significant":
        return _gap_duration(acc)
    return {}


def _step_changes(key: str, a: np.ndarray, d: np.ndarray, gaps: dict[str, float]) -> dict[str, float]:
    """Change of every decisive gap over the largest Taylor step: ``|gap(a + h0 d) - gap(a)|`` (floored at 1e-12).

    A gap is linear in h while the decisive index stays fixed, so a gap above ``MARGIN`` times this change cannot
    close within the steps h <= h0 (the largest relative change of a Taylor step, contract R16).
    """
    moved = decisive_gaps(key, a + H0 * d)
    return {name: max(abs(moved[name] - g), 1e-12) for name, g in gaps.items()}


def _select(key: str) -> tuple[int, int, dict[str, float]]:
    """Return the first (seed, size) whose every decisive gap exceeds ``MARGIN`` times its change over h0."""
    for n in SIZES:
        for seed in SEEDS:
            a, d = _record(seed, n)
            gaps = decisive_gaps(key, a)
            changes = _step_changes(key, a, d, gaps)
            if all(g > MARGIN * changes[name] for name, g in gaps.items()):
                return seed, n, gaps
    raise AssertionError(f"{key}: no (seed, size) in {SEEDS} x {SIZES} has every decisive gap above {MARGIN} x change")


_CACHE: dict[str, tuple[int, int, dict[str, float]]] = {}


def _chosen(key: str) -> tuple[int, int, dict[str, float]]:
    if key not in _CACHE:
        _CACHE[key] = _select(key)
    return _CACHE[key]


def _fixture(key: str):
    seed, n, gaps = _chosen(key)
    a, d = _record(seed, n)
    return seed, n, gaps, jnp.asarray(a), jnp.asarray(d)


def _taylor_data(j, a, d):
    j0 = float(j(a))
    grad = jax.grad(j)(a)
    gd = float(jnp.vdot(grad, d))
    r0, r1 = [], []
    for h in HS:
        jh = float(j(a + h * d))
        r0.append(abs(jh - j0))
        r1.append(abs(jh - j0 - h * gd))
    return j0, grad, gd, r0, r1


KEYS = [e.metadata.key for e in registry.select(family="im", ad_mode="vjp")]


def test_ad_selection_is_every_registered_im():
    """The ``vjp`` selection of family im is non-empty and equals the 8 keys of contract 2.9 (A3, R16)."""
    assert len(KEYS) > 0
    assert set(KEYS) == EXPECTED_KEYS
    assert {registry.get(k).metadata.key for k in KEYS} == EXPECTED_KEYS


@pytest.mark.parametrize("key", KEYS)
def test_taylor_slopes(key):
    """E8, E11, E13, E15, E16: J(a + h d) - J(a) and its first-order remainder have slopes 1 and 2 (reverse mode)."""
    seed, n, gaps, a, d = _fixture(key)
    j0, _, gd, r0, r1 = _taylor_data(_objective(key, n), a, d)
    print(f"{key}: seed {seed} size {n} gaps {gaps} J0 {j0:.6e} <grad,d> {gd:.6e} r1[-1] {r1[-1]:.3e}")
    assert_taylor_slopes(HS, r0, r1, scale=abs(j0), label=f"AD {key} seed={seed} n={n} J0={j0:.6e}")


@pytest.mark.parametrize("key", KEYS)
def test_wrong_gradient_fails(key):
    """Non-vacuity: a gradient scaled by 1 + 1e-3 leaves a linear term in the first-order remainder and must raise."""
    _, n, _, a, d = _fixture(key)
    j = _objective(key, n)
    j0 = float(j(a))
    gd = float(jnp.vdot(jax.grad(j)(a), d)) * (1.0 + 1e-3)
    r0 = [abs(float(j(a + h * d)) - j0) for h in HS]
    r1 = [abs(float(j(a + h * d)) - j0 - h * gd) for h in HS]
    with pytest.raises(ToleranceError):
        assert_taylor_slopes(HS, r0, r1, scale=abs(j0), label=f"AD {key} wrong gradient")


@pytest.mark.parametrize("key", KEYS)
def test_jvp_matches_vjp(key):
    """The forward directional derivative equals <grad J, d> (modes jvp and vjp agree), n_ops = 32 n + 64."""
    _, n, _, a, d = _fixture(key)
    j = _objective(key, n)
    grad = jax.grad(j)(a)
    gd = float(jnp.vdot(grad, d))
    jv = float(jax.jvp(j, (a,), (d,))[1])
    scale = float(jnp.linalg.norm(grad) * jnp.linalg.norm(d))
    assert_roundoff(jv - gd, scale=scale, n_ops=32 * n + 64, dtype=np.float64, label=f"AD {key} jvp vs vjp gd={gd:.6e}")


CHECKPOINTED = frozenset(e.metadata.key for e in registry.select(family="im", ad_mode="vjp_checkpointed"))


@pytest.mark.parametrize("key", KEYS)
def test_backward_pass_has_no_while(key):
    """Reverse mode never goes through ``while`` (rules/jax); entries declaring vjp_checkpointed hold scan + checkpoint.

    The vjp_checkpointed selection is non-empty (``EmptySelectionError`` otherwise); DECISIONS-02 item 6 declares only
    ``im.response_spectrum`` there, and the other SDOF measures (RotD, Sa_avg) are checked for a scan in their pullback.
    """
    _, n, _, a, _ = _fixture(key)
    counts = primitive_counts(backward_jaxpr(_objective(key, n), a))
    ckpt = jax.make_jaxpr(jax.checkpoint(jnp.sin))(1.0).jaxpr.eqns[0].primitive.name
    assert counts["while"] == 0
    assert "im.response_spectrum" in CHECKPOINTED
    if key in CHECKPOINTED:
        assert counts["scan"] >= 1
        assert counts[ckpt] >= 1
    if key in {"im.rotd", "im.sa_avg"}:
        assert counts["scan"] >= 1


@pytest.mark.parametrize("key", sorted(EXPECTED_KEYS - {"im.arias", "im.fourier.konno_ohmachi"}))
def test_decisive_gaps_exceed_the_step_change(key):
    """The chosen record keeps every argmax, crossing segment and sign fixed over the Taylor steps (precondition)."""
    _, _, gaps, a, d = _fixture(key)
    assert gaps, key
    changes = _step_changes(key, np.asarray(a), np.asarray(d), gaps)
    for name, g in gaps.items():
        assert g > MARGIN * changes[name], (key, name, g, changes[name])


# ---------------------------------------------------------------------------------------------------------
# adjoint identities of the linear inner maps
# ---------------------------------------------------------------------------------------------------------
def _adjoint(h, shape, label: str, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal(shape))
    y, pullback = jax.vjp(h, jnp.zeros(shape))
    w = jnp.asarray(rng.standard_normal(y.shape))
    hx = h(x)
    (htw,) = pullback(w)
    lhs, rhs = float(jnp.vdot(hx, w)), float(jnp.vdot(x, htw))
    scale = float(jnp.linalg.norm(hx) * jnp.linalg.norm(w) + jnp.linalg.norm(x) * jnp.linalg.norm(htw))
    assert_roundoff(lhs - rhs, scale=scale, n_ops=32 * n + 64, dtype=np.float64, label=f"{label} lhs={lhs:.6e}")


def test_adjoint_sdof_history():
    """<H x, w> = <x, H^T w> for the SDOF displacement and velocity history (E4, checkpointed scan)."""
    n = 600
    nv = jnp.asarray(n)

    def h(a):
        u, v = sdof.sdof_history(a, nv, DT, jnp.asarray(PERIODS), jnp.asarray([DAMPING]))
        return jnp.stack([u, v])

    _adjoint(h, (2, n), "AD adjoint sdof_history", n, 3)


def test_adjoint_pl_integrals():
    """<H x, w> = <x, H^T w> for the PL velocity and displacement of a record (E11)."""
    n = 600
    nv = jnp.asarray(n)

    def h(a):
        v, d = pl_velocity_displacement(a, nv, DT)
        return jnp.stack([v, d])

    _adjoint(h, (2, n), "AD adjoint pl_integrals", n, 4)


def test_adjoint_dft():
    """<H x, w> = <x, H^T w> for the real and imaginary parts of the rectangle-rule DFT (E16)."""
    n = 600

    def h(a):
        x = fourier_transform(a, DT, 1024)
        return jnp.stack([jnp.real(x), jnp.imag(x)])

    _adjoint(h, (2, n), "AD adjoint dft", n, 5)
