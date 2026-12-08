"""miniSEED reader (optional extra ``seed``, which installs ObsPy).

Primary source
    ObsPy (Beyreuther et al., Seismol. Res. Lett. 81(3), 2010). Trace attributes used: ``Trace.data`` (samples),
    ``Trace.stats.delta`` (sample interval in seconds), ``Trace.stats.npts``, ``Trace.stats.network``,
    ``Trace.stats.station`` and ``Trace.stats.channel``; reading by ``obspy.read(filename, format="MSEED")``.
Verification status
    NOT VERIFIED AGAINST REAL OBSPY. The tests (``tests/unit/io/test_seed.py``) inject a fake ``obspy`` module whose
    ``read`` returns duck-typed traces with exactly the attributes above. ObsPy is an optional extra and is not
    installed in the development environment, so nothing here has run against the real package or a real
    miniSEED file. The same statement is recorded in NOTICE (contract R11).
Governing equations
    ``a[m/s^2] = a[units] * factor`` through ``core.units.convert_acceleration`` (contract E17) after the samples
    are taken from the traces unchanged. The caller names the unit of the samples; miniSEED stores counts or a
    physical unit that the file does not state in a form this reader trusts, so it is never guessed.
Design accuracy
    One multiplication or division per sample (round-off only); padding is exactly zero.
AD modes and non-smooth points
    Not differentiable: readers are not registry models, they build data.
Invariants
    The provenance tag of the result is the tag passed in, unchanged; ``reject_synthetic_looking`` refuses a tag
    ranked below ``SYNTHETIC_PHYSICS`` when the source, network, station or channel strings read as synthetic.
Provenance behaviour
    ``provenance`` is keyword-only with no default, in both functions. Nothing is inferred from the file.
Validity range
    One trace per component; every trace has the same ``stats.delta`` (compared exactly) and the same
    ``stats.npts``; the component name is ``stats.channel`` and must be unique among the traces; the station is
    ``"<network>.<station>"``. ``units`` must be one of ``core.units.ACCELERATION_UNITS``.
Known limitations
    A stream with several traces for one channel (gaps, overlaps) is rejected by the unique-component check; merge
    it first. Instrument response removal is not done: the caller supplies traces already in acceleration units.
"""

import importlib
import os
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np

from eqhazard.core.interfaces import Motion
from eqhazard.io._common import RawRecord, raw_to_motion, reject_synthetic_looking
from eqhazard.motion.provenance import Provenance

__all__ = ["read_mseed", "traces_to_motion"]


def traces_to_motion(
    traces: Sequence[Any],
    *,
    provenance: Provenance,
    units: str,
    capacity: int | None,
    source: str,
) -> Motion:
    """Stack duck-typed ObsPy traces into one Motion in m/s^2.

    Parameters
    ----------
    traces : sequence of Trace-like objects
        Each exposes ``data`` (array of samples in ``units``) and ``stats`` with ``delta`` [s], ``npts``,
        ``network``, ``station`` and ``channel``.
    provenance : Provenance
        Tag attached unchanged to the result; there is no default and it is never inferred.
    units : str
        Acceleration unit of the samples, a member of ``core.units.ACCELERATION_UNITS``.
    capacity : int or None
        Time-axis length; ``None`` means ``npts``.
    source : str
        ``Motion.source`` of the result, also named in error messages.

    Returns
    -------
    Motion
        ``acc`` of shape ``(len(traces), capacity)`` in m/s^2, components named by channel codes.

    Raises
    ------
    ValueError
        For no traces, ``len(data) != stats.npts``, unequal ``delta`` or ``npts``, duplicate channels, an unknown
        unit, ``capacity < npts`` or synthetic-looking identifiers under a tag ranked below ``SYNTHETIC_PHYSICS``.
    """
    if len(traces) == 0:
        raise ValueError(f"{source}: no traces")
    raws: list[RawRecord] = []
    texts = [source]
    for tr in traces:
        st = tr.stats
        values = np.asarray(tr.data, dtype=np.float64)
        if values.ndim != 1 or values.shape[0] != int(st.npts):
            raise ValueError(f"{source}: trace {st.channel!r} has data shape {values.shape} but stats.npts = {st.npts}")
        station = f"{st.network}.{st.station}"
        texts += [str(st.network), str(st.station), str(st.channel)]
        raws.append(
            RawRecord(
                values=values,
                dt=float(st.delta),
                units=units,
                npts=int(st.npts),
                component=str(st.channel),
                event="",
                station=station,
                header=(station, str(st.channel)),
                metadata=(("format", "miniSEED"),),
            )
        )
    reject_synthetic_looking(texts, provenance, source=source)
    return raw_to_motion(raws, provenance=provenance, source=source, capacity=capacity)


def read_mseed(
    path: str | os.PathLike[str],
    *,
    provenance: Provenance,
    units: str,
    capacity: int | None = None,
) -> Motion:
    """Read a miniSEED file with ObsPy into one Motion in m/s^2 (optional extra ``eqhazard[seed]``).

    Parameters
    ----------
    path : str or path-like
        miniSEED file.
    provenance : Provenance
        Tag attached unchanged to the result; there is no default and it is never inferred.
    units : str
        Acceleration unit of the samples (``core.units.ACCELERATION_UNITS``).
    capacity : int, optional
        Time-axis length; default is ``npts``.

    Returns
    -------
    Motion
        See ``traces_to_motion``; ``source = "file:mseed:<basename>"``.

    Raises
    ------
    ImportError
        If ObsPy is not installed; the message names ``eqhazard[seed]``.
    ValueError
        As ``traces_to_motion``.
    """
    try:
        obspy = importlib.import_module("obspy")
    except ImportError as exc:
        raise ImportError(
            "reading miniSEED needs the optional ObsPy dependency: install it with the extra 'eqhazard[seed]'"
        ) from exc
    p = pathlib.Path(path)
    stream = obspy.read(os.fspath(p), format="MSEED")
    return traces_to_motion(
        list(stream), provenance=provenance, units=units, capacity=capacity, source=f"file:mseed:{p.name}"
    )
