# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Analytic fixture motions with exactly known intensity measures (KICKOFF Appendix C9).

Governing equations (a(t) sampled at t_k = k dt, k = 0 .. n - 1; A amplitude, f frequency)
    harmonic        a = A cos(2 pi f t)
    damped_harmonic a = A exp(-zeta w t) cos(w_d t),  w = 2 pi f,  w_d = w sqrt(1 - zeta^2)
    impulse         a_k = A at one sample index, 0 elsewhere
    boxcar          a_k = A on ``length`` consecutive samples, 0 elsewhere
    linear_chirp    a = A cos(2 pi (f0 t + (f1 - f0) t^2 / (2 T))),  T = (n - 1) dt
    sine_burst      a = A sin(2 pi f t) on exactly ``cycles`` full cycles, 0 elsewhere
Design accuracy
    Samples are evaluated in closed form, so they are exact to round-off in the working dtype.
AD modes and non-smooth points
    Parameters are Python floats here, so tests differentiate by re-tracing a wrapper. ``impulse``,
    ``boxcar`` and ``sine_burst`` are piecewise (edges at fixed sample indices).
Invariants
    ``exact_ims`` returns only quantities that are exact for the sampled series (discrete peak and discrete
    energy ``sum(a^2) dt``) under stated conditions; otherwise it returns bounds or nothing.
Provenance behaviour
    Every motion is tagged ``SYNTHETIC_STOCHASTIC`` with ``source="analytic:<name>"`` and a ``config_hash``
    that is the SHA-256 of the generating parameters. This module is a generator, so it is one of the places
    allowed to construct a ``Provenance`` value. Nothing here is ever measured data.
Validity range
    ``n >= 2``, ``dt > 0``; the discrete-energy results require an integer number of full cycles in the
    window and ``2 f dt`` not an integer (no aliasing of the double-frequency term).
Known limitations
    Single-component records; use ``stack_components`` for horizontal pairs. Units are m/s^2 (the amplitude
    argument is in m/s^2).
"""

import hashlib
import json
import math
from typing import Any

import jax.numpy as jnp
from jaxtyping import Array, Float

from eqhazard.core.interfaces import Motion
from eqhazard.motion.provenance import Provenance, combine

__all__ = [
    "boxcar",
    "damped_harmonic",
    "exact_ims",
    "harmonic",
    "impulse",
    "linear_chirp",
    "sine_burst",
    "stack_components",
]


def _time(n: int, dt: float) -> Float[Array, " time"]:
    if n < 2 or not dt > 0.0:
        raise ValueError(f"need n >= 2 and dt > 0, got n={n}, dt={dt}")
    return jnp.arange(n) * jnp.asarray(dt, dtype=jnp.result_type(float))


def _make(name: str, acc: Float[Array, " time"], dt: float, params: dict[str, Any]) -> Motion:
    digest = hashlib.sha256(json.dumps({"name": name, **params}, sort_keys=True).encode()).hexdigest()
    return Motion.create(
        acc[None, :],
        dt,
        provenance=Provenance.SYNTHETIC_STOCHASTIC,
        source=f"analytic:{name}",
        components=("H1",),
        config_hash=digest,
    )


def harmonic(*, amplitude: float, frequency: float, dt: float, n: int) -> Motion:
    """Return ``a = A cos(2 pi f t)``.

    Parameters
    ----------
    amplitude : float
        A [m/s^2].
    frequency : float
        f [Hz].
    dt : float
        Sample interval [s].
    n : int
        Number of samples.

    Returns
    -------
    Motion
        One-component record, ``SYNTHETIC_STOCHASTIC``, ``source="analytic:harmonic"``.
    """
    t = _time(n, dt)
    acc = amplitude * jnp.cos(2.0 * math.pi * frequency * t)
    return _make("harmonic", acc, dt, {"amplitude": amplitude, "frequency": frequency, "dt": dt, "n": n})


def damped_harmonic(*, amplitude: float, frequency: float, zeta: float, dt: float, n: int) -> Motion:
    """Return ``a = A exp(-zeta w t) cos(w_d t)`` (free decay of a damped oscillator).

    Parameters
    ----------
    amplitude : float
        A [m/s^2].
    frequency : float
        Undamped frequency f [Hz].
    zeta : float
        Damping ratio, ``0 <= zeta < 1``.
    dt : float
        Sample interval [s].
    n : int
        Number of samples.

    Returns
    -------
    Motion
        One-component record, ``source="analytic:damped_harmonic"``.
    """
    if not 0.0 <= zeta < 1.0:
        raise ValueError(f"zeta must be in [0, 1), got {zeta}")
    t = _time(n, dt)
    w = 2.0 * math.pi * frequency
    acc = amplitude * jnp.exp(-zeta * w * t) * jnp.cos(w * math.sqrt(1.0 - zeta**2) * t)
    params = {"amplitude": amplitude, "frequency": frequency, "zeta": zeta, "dt": dt, "n": n}
    return _make("damped_harmonic", acc, dt, params)


def impulse(*, amplitude: float, dt: float, n: int, index: int) -> Motion:
    """Return a single-sample impulse ``a_index = A``.

    Parameters
    ----------
    amplitude : float
        A [m/s^2].
    dt : float
        Sample interval [s].
    n : int
        Number of samples.
    index : int
        Sample index of the impulse, ``0 <= index < n``.

    Returns
    -------
    Motion
        One-component record, ``source="analytic:impulse"``.
    """
    t = _time(n, dt)
    if not 0 <= index < n:
        raise ValueError(f"index {index} outside [0, {n})")
    acc = jnp.where(jnp.arange(n) == index, amplitude, 0.0 * t)
    return _make("impulse", acc, dt, {"amplitude": amplitude, "dt": dt, "n": n, "index": index})


def boxcar(*, amplitude: float, dt: float, n: int, start: int, length: int) -> Motion:
    """Return a boxcar ``a_k = A`` for ``start <= k < start + length``.

    Parameters
    ----------
    amplitude : float
        A [m/s^2].
    dt : float
        Sample interval [s].
    n : int
        Number of samples.
    start, length : int
        First sample and number of samples of the box (``length >= 1``, inside ``[0, n]``).

    Returns
    -------
    Motion
        One-component record, ``source="analytic:boxcar"``.
    """
    t = _time(n, dt)
    if length < 1 or start < 0 or start + length > n:
        raise ValueError(f"box [{start}, {start + length}) outside [0, {n}]")
    k = jnp.arange(n)
    acc = jnp.where((k >= start) & (k < start + length), amplitude, 0.0 * t)
    return _make("boxcar", acc, dt, {"amplitude": amplitude, "dt": dt, "n": n, "start": start, "length": length})


def linear_chirp(*, amplitude: float, f0: float, f1: float, dt: float, n: int) -> Motion:
    """Return a linear chirp sweeping from ``f0`` to ``f1`` over the record.

    Parameters
    ----------
    amplitude : float
        A [m/s^2].
    f0, f1 : float
        Start and end frequencies [Hz].
    dt : float
        Sample interval [s].
    n : int
        Number of samples.

    Returns
    -------
    Motion
        One-component record, ``source="analytic:linear_chirp"``.
    """
    t = _time(n, dt)
    big_t = (n - 1) * dt
    phase = 2.0 * math.pi * (f0 * t + (f1 - f0) * t**2 / (2.0 * big_t))
    acc = amplitude * jnp.cos(phase)
    return _make("linear_chirp", acc, dt, {"amplitude": amplitude, "f0": f0, "f1": f1, "dt": dt, "n": n})


def sine_burst(*, amplitude: float, frequency: float, cycles: int, dt: float, n: int, start: int = 0) -> Motion:
    """Return ``A sin(2 pi f t)`` over exactly ``cycles`` full cycles, zero elsewhere.

    Parameters
    ----------
    amplitude : float
        A [m/s^2].
    frequency : float
        f [Hz].
    cycles : int
        Number of full cycles; ``cycles / (f dt)`` must be an integer sample count.
    dt : float
        Sample interval [s].
    n : int
        Number of samples.
    start : int, optional
        First sample of the burst.

    Returns
    -------
    Motion
        One-component record, ``source="analytic:sine_burst"``.
    """
    t = _time(n, dt)
    m_exact = cycles / (frequency * dt)
    m = round(m_exact)
    if abs(m_exact - m) > 1e-9 or start < 0 or start + m > n:
        raise ValueError(f"burst needs integer samples ({m_exact}) inside the record (start={start}, n={n})")
    k = jnp.arange(n)
    inside = (k >= start) & (k < start + m)
    acc = jnp.where(inside, amplitude * jnp.sin(2.0 * math.pi * frequency * (t - start * dt)), 0.0 * t)
    params = {"amplitude": amplitude, "frequency": frequency, "cycles": cycles, "dt": dt, "n": n, "start": start}
    return _make("sine_burst", acc, dt, params)


def stack_components(first: Motion, second: Motion, components: tuple[str, str] = ("H1", "H2")) -> Motion:
    """Stack two single-component, equal-length motions into a horizontal pair.

    Parameters
    ----------
    first, second : Motion
        Unbatched single-component records with equal ``dt`` and capacity.
    components : tuple of str, optional
        Names of the two components.

    Returns
    -------
    Motion
        Two-component record whose provenance is ``combine`` of the inputs and whose ``source`` joins theirs.
    """
    if first.acc.shape != second.acc.shape or first.acc.shape[:-1] != (1,):
        raise ValueError(f"need equal unbatched single-component records, got {first.acc.shape}, {second.acc.shape}")
    return Motion.create(
        jnp.concatenate([first.acc, second.acc], axis=0),
        first.dt,
        provenance=combine(first.provenance, second.provenance),
        source=f"{first.source}+{second.source}",
        components=components,
        n_valid=jnp.minimum(first.n_valid, second.n_valid),
        config_hash=hashlib.sha256((first.config_hash + second.config_hash).encode()).hexdigest(),
    )


def _is_integer(x: float) -> bool:
    return abs(x - round(x)) < 1e-9


def exact_ims(name: str, **params: float | int) -> dict[str, float]:
    """Return the exactly known intensity measures of an analytic fixture.

    Parameters
    ----------
    name : str
        One of ``harmonic``, ``damped_harmonic``, ``impulse``, ``boxcar``, ``linear_chirp``, ``sine_burst``.
    **params : float or int
        The same keyword parameters used to build the motion.

    Returns
    -------
    dict of str to float
        Keys: ``peak`` (discrete peak |a|, m/s^2), ``energy`` (discrete ``sum(a^2) dt``, m^2/s^3),
        ``peak_upper_bound`` (m/s^2). Only entries that are exact for the sampled series under the
        documented conditions are present: ``harmonic`` has ``peak = A`` (sample at t = 0) and
        ``energy = A^2 n dt / 2`` when ``n f dt`` is an integer number of cycles and ``2 f dt`` is not an
        integer; ``damped_harmonic`` has ``peak = A``; ``impulse`` has ``peak = |A|`` and
        ``energy = A^2 dt``; ``boxcar`` has ``peak = |A|`` and ``energy = A^2 length dt``; ``sine_burst``
        has ``peak_upper_bound = |A|`` and ``energy = A^2 m dt / 2`` for ``m`` burst samples;
        ``linear_chirp`` has ``peak = A`` (sample at t = 0).

    Raises
    ------
    KeyError
        For an unknown name.
    """
    a = abs(params.get("amplitude", 0.0))
    dt = params.get("dt", 0.0)
    out: dict[str, float] = {}
    if name in ("harmonic", "damped_harmonic", "linear_chirp"):
        out["peak"] = a
        if name == "harmonic":
            f, n = params["frequency"], params["n"]
            if _is_integer(n * f * dt) and not _is_integer(2.0 * f * dt):
                out["energy"] = a**2 * n * dt / 2.0
    elif name == "impulse":
        out["peak"] = a
        out["energy"] = a**2 * dt
    elif name == "boxcar":
        out["peak"] = a
        out["energy"] = a**2 * params["length"] * dt
    elif name == "sine_burst":
        m = round(params["cycles"] / (params["frequency"] * dt))
        out["peak_upper_bound"] = a
        out["energy"] = a**2 * m * dt / 2.0
    else:
        raise KeyError(f"unknown analytic motion {name!r}")
    return out
