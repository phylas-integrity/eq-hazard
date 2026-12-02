# why: hypothesis strategies are generic over untyped draw callables, see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUnknownLambdaType=false, reportUntypedFunctionDecorator=false
"""Hypothesis strategies for eq-hazard property tests (KICKOFF Appendix C8).

Governing equations
    None. Strategies draw inputs; ``logic_trees`` normalizes positive integers ``n_b`` to weights
    ``w_b = n_b / sum(n)``.
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Not applicable.
Invariants
    ``rupture_contexts`` always satisfy ``rjb <= rrup``; ``logic_trees`` weights are positive and sum to one
    to round-off; ``period_grids`` are strictly increasing and inside the supplied range;
    ``synthetic_records`` are tagged ``SYNTHETIC_STOCHASTIC``.
Provenance behaviour
    ``synthetic_records`` builds ``Motion`` objects with ``source="strategy:band_limited"`` and a
    ``config_hash`` of the drawn parameters; this module is a generator for provenance purposes.
Validity range
    The ranges below are input domains for property tests, not reference values: magnitude 4 to 8.5,
    dip 10 to 90 degrees, Vs30 150 to 1500 m/s, distances up to 200 km. Pass ``validity`` arguments to
    stay inside a specific model range.
Known limitations
    Distances are drawn independently of fault geometry, so ``rjb``, ``rrup`` and ``rx`` are consistent
    only in the ordering sense (``rjb <= rrup``), not geometrically; use a geometry module when it exists.
"""

import functools
import hashlib
import random
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

import hypothesis.strategies as st
import jax.numpy as jnp
import numpy as np
from hypothesis.strategies import SearchStrategy

from eqhazard.core.interfaces import Motion, RuptureContext, SiteContext, ValidityRange
from eqhazard.motion.provenance import Provenance

__all__ = [
    "logic_trees",
    "magnitudes",
    "period_grids",
    "planar_ruptures",
    "rupture_contexts",
    "site_contexts",
    "sites",
    "synthetic_records",
    "vs30s",
]

_FIN: dict[str, Any] = {"allow_nan": False, "allow_infinity": False}
_P = ParamSpec("_P")
_R = TypeVar("_R")


def _restore_random(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Restore the global ``random`` state after ``fn``.

    The beartype import hook checks one randomly chosen item of each container argument with
    ``random.getrandbits``, which perturbs the global state that Hypothesis forbids strategies from
    touching. Restoring the state keeps the hook active inside strategies without that false alarm.
    """

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        state = random.getstate()
        try:
            return fn(*args, **kwargs)
        finally:
            random.setstate(state)

    return wrapper


def magnitudes(lo: float = 4.0, hi: float = 8.5) -> SearchStrategy[float]:
    """Return a strategy of moment magnitudes in ``[lo, hi]``.

    Parameters
    ----------
    lo, hi : float, optional
        Bounds (dimensionless).

    Returns
    -------
    SearchStrategy of float
        Finite magnitudes.
    """
    return st.floats(min_value=lo, max_value=hi, **_FIN)


def vs30s(lo: float = 150.0, hi: float = 1500.0) -> SearchStrategy[float]:
    """Return a strategy of Vs30 values [m/s] in ``[lo, hi]``.

    Parameters
    ----------
    lo, hi : float, optional
        Bounds [m/s].

    Returns
    -------
    SearchStrategy of float
        Finite positive velocities.
    """
    return st.floats(min_value=lo, max_value=hi, **_FIN)


@st.composite
@_restore_random
def planar_ruptures(draw: Any, validity: tuple[ValidityRange, ...] = ()) -> dict[str, float]:
    """Draw a planar rupture as a dict of parameters.

    Parameters
    ----------
    draw : callable
        Hypothesis draw function (supplied by ``st.composite``).
    validity : tuple of ValidityRange, optional
        If it contains ``"magnitude"``, the magnitude is drawn inside it.

    Returns
    -------
    dict of str to float
        Keys ``magnitude``, ``strike`` [deg], ``dip`` [deg], ``rake`` [deg], ``width`` [km], ``ztor`` [km]
        with ``ztor + width sin(dip) <= 40 km`` so the rupture stays in the crust.
    """
    rng = {v.name: v for v in validity}
    m = rng.get("magnitude")
    mag = draw(magnitudes(m.lo, m.hi) if m else magnitudes())
    dip = draw(st.floats(min_value=10.0, max_value=90.0, **_FIN))
    ztor = draw(st.floats(min_value=0.0, max_value=20.0, **_FIN))
    max_w = (40.0 - ztor) / float(np.sin(np.deg2rad(dip)))
    width = draw(st.floats(min_value=1.0, max_value=max(1.0, min(40.0, max_w)), **_FIN))
    return {
        "magnitude": mag,
        "strike": draw(st.floats(min_value=0.0, max_value=360.0, exclude_max=True, **_FIN)),
        "dip": dip,
        "rake": draw(st.floats(min_value=-180.0, max_value=180.0, **_FIN)),
        "width": width,
        "ztor": ztor,
    }


@st.composite
@_restore_random
def sites(draw: Any) -> dict[str, float]:
    """Draw a site as a dict of parameters.

    Parameters
    ----------
    draw : callable
        Hypothesis draw function.

    Returns
    -------
    dict of str to float
        Keys ``vs30`` [m/s], ``z1p0`` [km], ``z2p5`` [km].
    """
    return {
        "vs30": draw(vs30s()),
        "z1p0": draw(st.floats(min_value=0.0, max_value=2.0, **_FIN)),
        "z2p5": draw(st.floats(min_value=0.0, max_value=6.0, **_FIN)),
    }


@st.composite
@_restore_random
def rupture_contexts(draw: Any, n: int = 3, validity: tuple[ValidityRange, ...] = ()) -> RuptureContext:
    """Draw a ``RuptureContext`` of ``n`` scenarios with ``rjb <= rrup``.

    Parameters
    ----------
    draw : callable
        Hypothesis draw function.
    n : int, optional
        Number of scenarios.
    validity : tuple of ValidityRange, optional
        Passed to ``planar_ruptures``.

    Returns
    -------
    RuptureContext
        Scenarios (km, degrees).
    """
    rs = [draw(planar_ruptures(validity)) for _ in range(n)]
    rrup = [draw(st.floats(min_value=0.5, max_value=200.0, **_FIN)) for _ in range(n)]
    frac = [draw(st.floats(min_value=0.0, max_value=1.0, **_FIN)) for _ in range(n)]
    rx = [draw(st.floats(min_value=-200.0, max_value=200.0, **_FIN)) for _ in range(n)]

    def col(k: str) -> Any:
        return jnp.asarray([r[k] for r in rs])

    rrup_a = jnp.asarray(rrup)
    return RuptureContext(
        magnitude=col("magnitude"),
        rake=col("rake"),
        dip=col("dip"),
        ztor=col("ztor"),
        width=col("width"),
        rjb=rrup_a * jnp.asarray(frac),
        rrup=rrup_a,
        rx=jnp.asarray(rx),
    )


@st.composite
@_restore_random
def site_contexts(draw: Any, n: int = 3) -> SiteContext:
    """Draw a ``SiteContext`` of ``n`` scenarios.

    Parameters
    ----------
    draw : callable
        Hypothesis draw function.
    n : int, optional
        Number of scenarios.

    Returns
    -------
    SiteContext
        Sites (m/s, km).
    """
    ss = [draw(sites()) for _ in range(n)]
    return SiteContext(
        vs30=jnp.asarray([s["vs30"] for s in ss]),
        z1p0=jnp.asarray([s["z1p0"] for s in ss]),
        z2p5=jnp.asarray([s["z2p5"] for s in ss]),
    )


@st.composite
@_restore_random
def period_grids(draw: Any, lo: float = 0.01, hi: float = 10.0, max_size: int = 12) -> Any:
    """Draw a strictly increasing period grid inside ``[lo, hi]``.

    Parameters
    ----------
    draw : callable
        Hypothesis draw function.
    lo, hi : float, optional
        A model validity range for the period [s]; every drawn period lies inside it.
    max_size : int, optional
        Maximum number of periods.

    Returns
    -------
    Array of shape ``(period,)``
        Periods [s], at least two, strictly increasing, spaced by more than 1% in ``T``.
    """
    n = draw(st.integers(min_value=2, max_value=max_size))
    ln_lo, ln_hi = float(np.log(lo)), float(np.log(hi))
    cuts = draw(
        st.lists(st.floats(min_value=0.0, max_value=1.0, **_FIN), min_size=n, max_size=n, unique=True).map(sorted)
    )
    grid = np.clip(np.exp(ln_lo + (ln_hi - ln_lo) * np.asarray(cuts)), lo, hi)
    keep = [float(grid[0])]
    for g in grid[1:]:
        if g / keep[-1] > 1.01:
            keep.append(float(g))
    if len(keep) < 2:
        keep = [lo, hi]
    return jnp.asarray(keep)


@st.composite
@_restore_random
def synthetic_records(draw: Any, n_time: int = 256, dt: float = 0.01, n_components: int = 2) -> Motion:
    """Draw a band-limited synthetic record tagged ``SYNTHETIC_STOCHASTIC``.

    The record is a sum of three sinusoids per component with drawn amplitudes, frequencies below
    ``0.4 / dt`` (below Nyquist) and phases.

    Parameters
    ----------
    draw : callable
        Hypothesis draw function.
    n_time : int, optional
        Number of samples.
    dt : float, optional
        Sample interval [s].
    n_components : int, optional
        Number of components.

    Returns
    -------
    Motion
        Record in m/s^2, ``source="strategy:band_limited"``.
    """
    t = np.arange(n_time) * dt
    f_max = 0.4 / dt
    comps: list[Any] = []
    params: list[float] = []
    for _ in range(n_components):
        acc = np.zeros(n_time)
        for _ in range(3):
            a = draw(st.floats(min_value=0.0, max_value=5.0, **_FIN))
            f = draw(st.floats(min_value=0.1, max_value=f_max, **_FIN))
            ph = draw(st.floats(min_value=0.0, max_value=6.28, **_FIN))
            params += [a, f, ph]
            acc += a * np.sin(2.0 * np.pi * f * t + ph)
        comps.append(acc)
    digest = hashlib.sha256(repr((n_time, dt, params)).encode()).hexdigest()
    return Motion.create(
        jnp.asarray(np.stack(comps)),
        dt,
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source="strategy:band_limited",
        components=tuple(f"H{i + 1}" for i in range(n_components)),
        config_hash=digest,
    )


@st.composite
@_restore_random
def logic_trees(draw: Any, max_branches: int = 6) -> tuple[tuple[str, ...], Any]:
    """Draw a small logic tree: branch keys and weights summing to one.

    Parameters
    ----------
    draw : callable
        Hypothesis draw function.
    max_branches : int, optional
        Maximum number of branches (at least 2).

    Returns
    -------
    (tuple of str, Array of shape ``(branch,)``)
        Branch labels ``"b0", "b1", ...`` and strictly positive weights with sum 1 to round-off.
    """
    n = draw(st.integers(min_value=2, max_value=max_branches))
    counts = np.asarray(draw(st.lists(st.integers(min_value=1, max_value=20), min_size=n, max_size=n)), float)
    return tuple(f"b{i}" for i in range(n)), jnp.asarray(counts / counts.sum())
