"""Lossless HDF5 storage of ``Motion`` and ``MotionSuite`` (Phase 01, contract 2.9, P01-C04).

Governing equations
    None. The format is a bijection between a ``Motion`` and an HDF5 group: every array leaf is stored in
    its native dtype and full shape (padding included), every static field is stored as UTF-8 text or as a
    float64 dataset (lossless for Python floats), so ``read_motion(write_motion(m)) == m`` bitwise.
Design accuracy
    Exact: no tolerance is involved. NaN padding, signed zeros and float32 arrays survive.
AD modes and non-smooth points
    Not differentiable (I/O); not a registry model.
Invariants
    Round trip identity; ``jax.tree.structure`` of the result equals that of the input; a stored suite mix
    equals the mix recomputed from the members.
Provenance behaviour
    The tag is stored by name (``Provenance.name``). A reader may construct a tag, so ``Provenance[name]``
    is used here and a missing or unknown name raises ``ValueError``. The stored tag is never trusted on
    synthetic-looking text: ``reject_synthetic_looking`` runs on ``source``, ``event`` and ``station`` and
    refuses every tag ranked below ``SYNTHETIC_PHYSICS`` (MEASURED, SCALED_MEASURED, SPECTRALLY_MATCHED).
Validity range
    ``format == "eqhazard.motion"`` and ``format_version == 1`` only. Text must be encodable as UTF-8 and
    contain no NUL (HDF5 strings are NUL terminated); the writer raises ``ValueError`` otherwise. A float64
    or int64 dataset cannot be read with ``jax_enable_x64`` off (``ValueError``, never a silent downcast).
Known limitations
    Layout of a motion group ``/<group>``: attributes ``format``, ``format_version``, ``units``,
    ``provenance``, ``source``, ``event``, ``station``, ``config_hash``; datasets ``acc``, ``dt``,
    ``n_valid``, ``scale_factor`` (native dtype and shape), ``components`` and ``distances_names`` (vlen
    UTF-8), ``distances_values`` (float64). A suite group adds attributes ``n_motions`` and
    ``provenance_mix`` (JSON), datasets ``selection_keys`` and ``selection_values`` and member groups
    ``motions/000000``, ``motions/000001``, ... Nothing here is read from licensed data.
"""

import contextlib
import json
import os
from collections.abc import Iterator, Sequence
from typing import Any, TypeAlias

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from eqhazard.core.interfaces import Motion, MotionSuite
from eqhazard.io._common import reject_synthetic_looking
from eqhazard.motion.motion import check_motion
from eqhazard.motion.provenance import Provenance

__all__ = ["FORMAT_NAME", "FORMAT_VERSION", "H5Target", "read_motion", "read_suite", "write_motion", "write_suite"]

FORMAT_NAME: str = "eqhazard.motion"
FORMAT_VERSION: int = 1
H5Target: TypeAlias = str | os.PathLike[str] | h5py.File | h5py.Group

_STR = h5py.string_dtype(encoding="utf-8")
_MEMBER_FMT = "{:06d}"


# ---------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _root(target: H5Target, mode: str) -> Iterator[h5py.Group]:
    """Yield the group to work in: the open object itself, or a file opened from a path and closed after."""
    if isinstance(target, h5py.Group):
        yield target
        return
    with h5py.File(os.fspath(target), mode) as f:
        yield f


def _check_text(name: str, value: str) -> str:
    """Return ``value`` if HDF5 can store it losslessly, else raise ``ValueError`` naming the field."""
    if "\x00" in value:
        raise ValueError(f"{name}: text contains NUL, which HDF5 strings cannot store")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as err:
        raise ValueError(f"{name}: text is not encodable as UTF-8 ({err.reason})") from err
    return value


def _decode(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _str_dataset(group: h5py.Group, name: str, values: Sequence[str]) -> None:
    data = np.asarray(list(values), dtype=object)
    group.create_dataset(name, data=data, dtype=_STR, shape=(len(values),))


def _read_strings(group: h5py.Group, name: str) -> list[str]:
    ds = _dataset(group, name)
    return [_decode(v) for v in np.asarray(ds.asstr()[()]).tolist()]


def _dataset(group: h5py.Group, name: str) -> h5py.Dataset:
    item = group.get(name)
    if not isinstance(item, h5py.Dataset):
        raise ValueError(f"{group.name}: dataset {name!r} is missing")
    return item


def _attr(group: h5py.Group, name: str) -> Any:
    if name not in group.attrs:
        raise ValueError(f"{group.name}: attribute {name!r} is missing")
    return group.attrs[name]


def _set_str_attr(group: h5py.Group, name: str, value: str) -> None:
    group.attrs.create(name, value, dtype=_STR)


def _array(group: h5py.Group, name: str) -> jax.Array:
    """Read a numeric dataset as a JAX array of the stored dtype; refuse 64-bit data with x64 off."""
    raw = np.asarray(_dataset(group, name)[()])
    out = jnp.asarray(raw)
    if out.dtype != raw.dtype:
        raise ValueError(
            f"{group.name}/{name}: stored dtype {raw.dtype} cannot be represented with jax_enable_x64 off "
            f"(would become {out.dtype}); enable x64 to read this file"
        )
    return out


def _guard_format(group: h5py.Group) -> None:
    fmt = _decode(_attr(group, "format"))
    if fmt != FORMAT_NAME:
        raise ValueError(f"{group.name}: format {fmt!r} is not {FORMAT_NAME!r}")
    version = int(_attr(group, "format_version"))
    if version != FORMAT_VERSION:
        raise ValueError(f"{group.name}: format_version {version} is not supported (expected {FORMAT_VERSION})")


def _prepare_replace(root: h5py.Group, group: str, overwrite: bool) -> None:
    if group in root:
        if not overwrite:
            raise FileExistsError(f"group {group!r} already exists in {root.name!r}; pass overwrite=True to replace it")
        del root[group]


def _validate_motion_text(motion: Motion) -> None:
    for name in ("units", "source", "event", "station", "config_hash"):
        _check_text(name, getattr(motion, name))
    for c in motion.components:
        _check_text("components", c)
    for key, _ in motion.distances:
        _check_text("distances", key)


def _write_motion_group(g: h5py.Group, motion: Motion) -> None:
    _set_str_attr(g, "format", FORMAT_NAME)
    g.attrs["format_version"] = np.int64(FORMAT_VERSION)
    _set_str_attr(g, "units", motion.units)
    _set_str_attr(g, "provenance", motion.provenance.name)
    _set_str_attr(g, "source", motion.source)
    _set_str_attr(g, "event", motion.event)
    _set_str_attr(g, "station", motion.station)
    _set_str_attr(g, "config_hash", motion.config_hash)
    g.create_dataset("acc", data=np.asarray(motion.acc))
    g.create_dataset("dt", data=np.asarray(motion.dt))
    g.create_dataset("n_valid", data=np.asarray(motion.n_valid))
    g.create_dataset("scale_factor", data=np.asarray(motion.scale_factor))
    _str_dataset(g, "components", motion.components)
    _str_dataset(g, "distances_names", [k for k, _ in motion.distances])
    g.create_dataset("distances_values", data=np.asarray([v for _, v in motion.distances], dtype=np.float64))


def _read_motion_group(g: h5py.Group) -> Motion:
    _guard_format(g)
    name = _decode(_attr(g, "provenance"))
    try:
        tag = Provenance[name]
    except KeyError as err:
        raise ValueError(f"{g.name}: unknown provenance name {name!r}") from err
    source, event, station = (_decode(_attr(g, k)) for k in ("source", "event", "station"))
    reject_synthetic_looking([source, event, station], tag, source=f"hdf5:{g.name}")
    names = _read_strings(g, "distances_names")
    values = np.asarray(_dataset(g, "distances_values")[()], dtype=np.float64).reshape(-1)
    if len(names) != values.shape[0]:
        raise ValueError(f"{g.name}: {len(names)} distance names for {values.shape[0]} distance values")
    motion = Motion(
        acc=_array(g, "acc"),
        dt=_array(g, "dt"),
        n_valid=_array(g, "n_valid"),
        scale_factor=_array(g, "scale_factor"),
        components=tuple(_read_strings(g, "components")),
        units=_decode(_attr(g, "units")),
        provenance=tag,
        source=source,
        event=event,
        station=station,
        distances=tuple((k, float(v)) for k, v in zip(names, values.tolist(), strict=True)),
        config_hash=_decode(_attr(g, "config_hash")),
    )
    return check_motion(motion)


def _group(root: h5py.Group, group: str) -> h5py.Group:
    item = root.get(group)
    if not isinstance(item, h5py.Group):
        raise ValueError(f"group {group!r} not found in {root.name!r}")
    return item


# ---------------------------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------------------------
def write_motion(target: H5Target, motion: Motion, *, group: str = "motion", overwrite: bool = False) -> None:
    """Write ``motion`` to ``/<group>`` of an HDF5 file, group or path.

    Parameters
    ----------
    target : str, PathLike, ``h5py.File`` or ``h5py.Group``
        Destination. A path is opened in append mode (other groups are kept) and closed on return; an open
        object is written into and left open (in-memory files, ``driver="core"``, are supported).
    motion : Motion
        Record to store; acceleration in ``motion.units``, ``dt`` in s.
    group : str, optional
        Name of the group to create below ``target``.
    overwrite : bool, optional
        Replace an existing group of that name; otherwise ``FileExistsError`` is raised.

    Raises
    ------
    ValueError
        If any text field contains NUL or cannot be encoded as UTF-8 (nothing is written).
    FileExistsError
        If the group exists and ``overwrite`` is false.
    """
    _validate_motion_text(motion)
    _check_text("group", group)
    with _root(target, "a") as root:
        _prepare_replace(root, group, overwrite)
        g = root.create_group(group)
        try:
            _write_motion_group(g, motion)
        except BaseException:
            del root[group]
            raise


def read_motion(target: H5Target, *, group: str = "motion") -> Motion:
    """Read the ``Motion`` stored by ``write_motion``.

    Parameters
    ----------
    target : str, PathLike, ``h5py.File`` or ``h5py.Group``
        Source (a path is opened read-only).
    group : str, optional
        Group name below ``target``.

    Returns
    -------
    Motion
        Bitwise identical to the stored record, validated by ``check_motion``.

    Raises
    ------
    ValueError
        For a missing group, dataset or attribute, a foreign ``format``, an unsupported ``format_version``,
        a missing or unknown provenance name, a 64-bit dataset with ``jax_enable_x64`` off, or a stored
        tag ranked below ``SYNTHETIC_PHYSICS`` on synthetic-looking ``source``, ``event`` or ``station``.
    """
    with _root(target, "r") as root:
        return _read_motion_group(_group(root, group))


def write_suite(target: H5Target, suite: MotionSuite, *, group: str = "suite", overwrite: bool = False) -> None:
    """Write ``suite`` to ``/<group>``; members go to ``/<group>/motions/<i:06d>``.

    Parameters
    ----------
    target : str, PathLike, ``h5py.File`` or ``h5py.Group``
        Destination (see ``write_motion``).
    suite : MotionSuite
        Suite to store; the provenance mix is stored as JSON and checked again on read.
    group : str, optional
        Name of the suite group.
    overwrite : bool, optional
        Replace an existing group of that name.

    Raises
    ------
    ValueError
        If any text field cannot be stored (nothing is written).
    FileExistsError
        If the group exists and ``overwrite`` is false.
    """
    for m in suite.motions:
        _validate_motion_text(m)
    for k, v in suite.selection:
        _check_text("selection key", k)
        _check_text("selection value", v)
    _check_text("group", group)
    with _root(target, "a") as root:
        _prepare_replace(root, group, overwrite)
        g = root.create_group(group)
        try:
            _set_str_attr(g, "format", FORMAT_NAME)
            g.attrs["format_version"] = np.int64(FORMAT_VERSION)
            g.attrs["n_motions"] = np.int64(len(suite.motions))
            _set_str_attr(g, "provenance_mix", json.dumps(suite.provenance_mix()))
            _str_dataset(g, "selection_keys", [k for k, _ in suite.selection])
            _str_dataset(g, "selection_values", [v for _, v in suite.selection])
            members = g.create_group("motions")
            for i, m in enumerate(suite.motions):
                _write_motion_group(members.create_group(_MEMBER_FMT.format(i)), m)
        except BaseException:
            del root[group]
            raise


def read_suite(target: H5Target, *, group: str = "suite") -> MotionSuite:
    """Read the ``MotionSuite`` stored by ``write_suite``.

    Parameters
    ----------
    target : str, PathLike, ``h5py.File`` or ``h5py.Group``
        Source (a path is opened read-only).
    group : str, optional
        Group name below ``target``.

    Returns
    -------
    MotionSuite
        Members in stored order and the selection pairs in stored order.

    Raises
    ------
    ValueError
        As ``read_motion`` for any member, and if ``n_motions`` disagrees with the member groups or the
        stored ``provenance_mix`` differs from the mix recomputed from the members.
    """
    with _root(target, "r") as root:
        g = _group(root, group)
        _guard_format(g)
        n = int(_attr(g, "n_motions"))
        members = _group(g, "motions")
        expected = [_MEMBER_FMT.format(i) for i in range(n)]
        if sorted(members.keys()) != expected:
            raise ValueError(f"{g.name}: n_motions={n} does not match the member groups {sorted(members.keys())}")
        motions = tuple(_read_motion_group(_group(members, name)) for name in expected)
        keys, values = _read_strings(g, "selection_keys"), _read_strings(g, "selection_values")
        if len(keys) != len(values):
            raise ValueError(f"{g.name}: {len(keys)} selection keys for {len(values)} selection values")
        suite = MotionSuite(motions=motions, selection=tuple(zip(keys, values, strict=True)))
        stored = json.loads(_decode(_attr(g, "provenance_mix")))
        if stored != suite.provenance_mix():
            raise ValueError(
                f"{g.name}: stored provenance_mix {stored} differs from the recomputed {suite.provenance_mix()}"
            )
        return suite
