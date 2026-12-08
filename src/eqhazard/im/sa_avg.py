# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Average spectral acceleration, the geometric mean of pseudo-spectral ordinates (contract phase-02, section 2.6).

Governing equations
    E14: ``Sa_avg = exp((1 / P) sum_i ln PSA(T_i))`` over the ``P`` periods passed to the call, with ``PSA(T_i)``
    the pseudo-spectral acceleration of E8 (``PSA = omega^2 max_k |u_k|`` over the valid samples, exact SDOF
    recurrence E4 for piecewise-linear input) at the call's damping. The mean is the plain geometric mean of the
    ordinates; it is a definition, no published reference value is involved.
Design accuracy
    ``PSA(T_i)`` carries the recurrence budget of E19 (``10 gamma_{32 n + 64}`` times its scale); the logarithm,
    mean and exponential add ``4 P`` operations, so the budget used by the tests is ``n_ops = 32 n + 64 + 4 P``.
AD modes and non-smooth points
    ``jvp`` and ``vjp`` (reverse mode runs through the checkpointed ``lax.scan`` of ``sdof_peaks``; the label
    ``vjp_checkpointed`` is reserved for ``im.response_spectrum`` by DECISIONS-02 item 6). Differentiable almost
    everywhere: non-smooth where the argmax over time of some oscillator switches (ties of ``|u_k|``), at
    ``|u_k| = 0`` at a peak, and where a ``PSA`` is 0.
Invariants
    ``amplitude_linearity`` (degree 1: ``Sa_avg(c a) = |c| Sa_avg(a)``) and ``time_shift_invariance`` (a zero
    padded shift of the record leaves every ``PSA`` unchanged, hence the mean).
Provenance behaviour
    Returns an ``IMVector``; no provenance is constructed here (IMs carry none). The input record's tag is not
    altered.
Validity range
    Records in m/s^2 with ``n_valid >= 2``; periods ``T > 0`` and a damping ratio in ``[0, 1)`` (validated range 0
    to 0.5), both enforced by ``sdof_peaks``. Every ``PSA(T_i)`` must be positive (``eqx.error_if``): a zero record
    would give ``-inf`` in the logarithm.
Known limitations
    Peaks are sample peaks and free vibration past ``n_valid`` is not included (contract R3, R4). Memory is
    ``O(time x period)`` per record (see ``sdof_peaks``). Depends only on ``eqhazard.im.sdof`` (not on the
    response-spectrum module).

References: the geometric mean of spectral ordinates is cited as a definition only (contract section 5).
"""

from typing import Any, ClassVar, cast

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from eqhazard.core.interfaces import (
    AbstractIntensityMeasure,
    IMVector,
    ModelEntry,
    ModelMetadata,
    Motion,
    ScalarF,
)
from eqhazard.core.units import ACCELERATION_UNITS
from eqhazard.im._common import assemble, check_im_motion, entry_names
from eqhazard.im.sdof import sdof_peaks
from eqhazard.motion.motion import masked_acc

__all__ = ["ENTRIES", "SaAvg"]

_KEY = "im.sa_avg"


class SaAvg(AbstractIntensityMeasure):
    """Final. Geometric mean of ``PSA(T_i)`` over the requested periods (E14), one entry per component.

    Notes
    -----
    Entries are named ``"Sa_avg:<component>"`` in m/s^2, homogeneity degree 1, period 0 (the entry summarises all
    requested periods). ``periods`` is the averaging set: it must be non-empty. The damping is the call's scalar
    ratio.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_KEY,
        name="Average spectral acceleration (geometric mean of PSA)",
        references=(),  # why: definition only, no cited source (contract section 5)
        # why: DECISIONS-02 item 6 reserves vjp_checkpointed for im.response_spectrum (C04 selection)
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(
            "argmax over time of some oscillator switches (ties of |u_k|)",
            "|u_k| = 0 at a peak, and PSA = 0 (logarithm undefined)",
        ),
        invariants=frozenset({"amplitude_linearity", "time_shift_invariance"}),
        family="im",
    )

    def __call__(self, motion: Motion, *, periods: Float[Array, " period"], damping: ScalarF) -> IMVector:
        """Evaluate ``Sa_avg`` for each component.

        Parameters
        ----------
        motion : Motion
            Record in m/s^2.
        periods : Array of shape ``(period,)``
            Averaging periods ``T_i`` [s], non-empty, each positive.
        damping : float or scalar Array
            Damping ratio of the oscillators.

        Returns
        -------
        IMVector
            Values of shape ``(*batch, component)`` in m/s^2.

        Raises
        ------
        ValueError
            If the record is not in m/s^2, has fewer than 2 valid samples, ``periods`` is empty, or an oscillator
            parameter is outside its validity range.
        EquinoxRuntimeError
            If some ``PSA(T_i)`` is not positive.
        """
        check_im_motion(motion)
        periods = jnp.asarray(periods)
        if periods.ndim != 1 or periods.shape[0] < 1:
            raise ValueError(f"periods must be a non-empty 1-D array, got shape {periods.shape}")
        dampings = jnp.asarray(damping, dtype=motion.acc.dtype).reshape(1)
        psa = sdof_peaks(masked_acc(motion), motion.n_valid, motion.dt, periods, dampings)["PSA"][..., 0]
        psa = cast(Array, eqx.error_if(psa, jnp.any(~(psa > 0.0)), "Sa_avg needs every PSA(T_i) > 0"))
        values = jnp.exp(jnp.mean(jnp.log(psa), axis=-1))  # E14
        names = entry_names(("Sa_avg",), motion.components)
        n = len(names)
        return assemble(values, jnp.zeros(n, dtype=values.dtype), names, (ACCELERATION_UNITS[0],) * n, (1,) * n)


def _smoke_case() -> dict[str, Any]:
    import jax.numpy as jnp

    from eqhazard.testing.invariants import IMCase, TimeShiftCase
    from eqhazard.testing.motions import sine_burst, stack_components  # lazy: library modules never import testing

    # why: the shared ``smoke_pair`` chirp starts at a nonzero sample, so zero padding at the start inserts a one-sample
    # ramp into the piecewise-linear record and changes the SDOF response (a real signal change, not round-off); two
    # sine bursts that start from zeros make time_shift_invariance exact. Values are test design values.
    motion = stack_components(
        sine_burst(amplitude=1.0, frequency=2.0, cycles=3, dt=0.01, n=600, start=50),
        sine_burst(amplitude=0.5, frequency=2.5, cycles=5, dt=0.01, n=600, start=20),
    )
    im = IMCase(motion, jnp.asarray([0.1, 0.5, 1.0, 2.0]), 0.05)
    return {"amplitude_linearity": im, "time_shift_invariance": TimeShiftCase(im, n_pad=17)}


ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(SaAvg.metadata, factory=SaAvg, smoke_case=_smoke_case),)
