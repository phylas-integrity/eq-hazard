# why: third-party typing gap (h5py and jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Chunked, resumable batch generation of stochastic ground motions with a bounded memory footprint.

Governing equations (contract phase-08 E32, section 2.9; engineering rules, not published equations)
    E32 memory estimate: ``est_bytes = baseline_bytes + K_BUF * chunk_size * n_comp * capacity * itemsize``.
    ``K_BUF`` is a static constant of the generator: noise, ``rfft`` output (counted twice for complex), target
    product, ``irfft`` output, write buffer and slack (initial design 8). The measured value of the Boore point
    program, and the margin of the measured peak over this estimate, are recorded in the "Measured" paragraph below.
    Chunk ``i`` holds the records ``[i * chunk_size, min((i + 1) * chunk_size, n_total))``; its content depends only on
    (config, base key, i) (E18), so a regenerated chunk is bitwise equal to the original.
Measured
    Flat-target test generator (``synthesize_from_target``, ``rfft``/``irfft`` under ``vmap``), float64, 1 component,
    capacity 8192, chunk_size 256 (chunk 16.8 MB), Windows, child process: baseline (after imports and one compile)
    about 207 to 212 MB, peak about 255 MB for n_total 32768 (2.15 GB written) and for n_total 2048 (peaks differ by
    under 1 MB), so (peak - baseline) is about 2.8 chunk bytes against K_BUF = 8 (the estimate 342 MB is conservative).
    The Boore point program has the same buffer structure; W7 re-measures it when that simulator merges.
Source reading
    Not applicable: the batch layout and the crash-safety protocol are design rules of the contract, not equations of
    a paper. HDF5 virtual datasets are the standard HDF5 feature (``h5py.VirtualLayout``).
Design accuracy
    Exact (bytes are copied, hashed and compared; nothing is computed on the values).
AD modes and non-smooth points
    Not differentiable (file I/O).
Invariants
    Every chunk file is written to ``<i:06d>.h5.tmp``, flushed and closed, then renamed with ``os.replace``; a chunk
    counts as done only if it opens, its attributes match and the SHA-256 of its ``acc`` bytes equals ``sha256_acc``.
    ``config.json`` is written first and atomically. ``finalize`` builds ``batch.h5`` (a virtual dataset over the
    chunks) through a temporary file and ``os.replace``.
Provenance behaviour
    Chunks come from the generator and keep its tag (``SYNTHETIC_STOCHASTIC``); ``read_record`` goes through
    ``io.hdf5.read_motion``, which reads the tag from the attribute (it is never inferred here).
Validity range
    ``n_total >= 1``, ``chunk_size >= 1``; the config needs ``capacity``, ``components`` and ``dtype`` (E19).
Known limitations
    ``config.json`` is a JSON array of two objects, ``[generator config, batch metadata]``, so that
    ``_config.load_store`` registers the generator config under its own E19 hash (``store.lookup(motion.config_hash)``
    works on the batch directory). ``stop_after_chunks`` is crash injection for tests: the process calls
    ``os._exit(3)`` right after the rename of the chunk whose index equals ``stop_after_chunks`` (chunks
    ``0 .. stop_after_chunks`` are then on disk). The sandbox has no process-wide memory limit; the ceiling is
    enforced by the E32 estimate before generation and by the caller's ``rss_probe`` after each chunk.
"""

import dataclasses
import hashlib
import json
import os
import pathlib
from collections.abc import Callable, Mapping
from typing import Any

import h5py
import numpy as np

from eqhazard.core.interfaces import Motion
from eqhazard.io.hdf5 import read_motion, write_motion
from eqhazard.stochastic._config import canonical_json, config_hash

__all__ = [
    "K_BUF",
    "BatchReport",
    "BatchSpec",
    "MemoryCeilingExceeded",
    "estimate_peak_bytes",
    "finalize",
    "read_record",
    "resume_batch",
    "run_batch",
]

FORMAT_NAME = "eqhazard.stochastic_batch"
FORMAT_VERSION = 1
K_BUF = 8  # E32 initial design (noise, rfft x2, target product, irfft, write buffer, slack)


class MemoryCeilingExceeded(RuntimeError):
    """Raised when the measured resident memory after a chunk exceeds the configured ceiling."""


@dataclasses.dataclass(frozen=True, slots=True)
class BatchSpec:
    """Final. Description of one batch (contract 2.9).

    Parameters
    ----------
    model_key : str
        Registry key of the generator model.
    config : mapping
        Generator configuration (E19 input; must hold ``capacity``, ``components`` and ``dtype``).
    base_key_data : tuple of int
        ``jax.random.key_data`` of the base key.
    key_impl : str
        Name of the key implementation.
    n_total : int
        Number of records.
    chunk_size : int
        Records per chunk (the last chunk may be shorter).
    memory_ceiling_bytes : int
        Resident-memory ceiling.
    baseline_bytes : int
        Memory in use before the first chunk (imports, compiled programs).
    """

    model_key: str
    config: Mapping[str, Any]
    base_key_data: tuple[int, ...]
    key_impl: str
    n_total: int
    chunk_size: int
    memory_ceiling_bytes: int
    baseline_bytes: int


@dataclasses.dataclass(frozen=True, slots=True)
class BatchReport:
    """Final. Outcome of ``run_batch`` or ``resume_batch``.

    Parameters
    ----------
    config_hash : str
        E19 hash of the generator config.
    n_chunks : int
        Number of chunks of the batch.
    generated : tuple of int
        Chunk indices generated by this call, in order.
    skipped : tuple of int
        Chunk indices found complete and verified (resume only).
    peak_rss_bytes : int or None
        Largest value returned by ``rss_probe`` (None without a probe).
    """

    config_hash: str
    n_chunks: int
    generated: tuple[int, ...]
    skipped: tuple[int, ...]
    peak_rss_bytes: int | None


# ---------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------
def _n_chunks(spec: BatchSpec) -> int:
    return -(-spec.n_total // spec.chunk_size)


def _chunk_count(spec: BatchSpec, i: int) -> int:
    return min((i + 1) * spec.chunk_size, spec.n_total) - i * spec.chunk_size


def _chunk_path(out_dir: pathlib.Path, i: int) -> pathlib.Path:
    return out_dir / "chunks" / f"{i:06d}.h5"


def _sha256_acc(acc: Any) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(acc)).tobytes()).hexdigest()


def _check_spec(spec: BatchSpec) -> None:
    if spec.n_total < 1 or spec.chunk_size < 1:
        raise ValueError(f"n_total and chunk_size must be >= 1, got {spec.n_total}, {spec.chunk_size}")
    if spec.memory_ceiling_bytes < 1 or spec.baseline_bytes < 0:
        raise ValueError("memory_ceiling_bytes must be positive and baseline_bytes non-negative")


def _shape_from_config(config: Mapping[str, Any]) -> tuple[int, int, int]:
    """Return ``(n_comp, capacity, itemsize)`` from an E19 config."""
    try:
        n_comp = len(config["components"])
        capacity = int(config["capacity"])
        itemsize = int(np.dtype(str(config["dtype"])).itemsize)
    except KeyError as err:
        raise ValueError(f"the batch config needs 'components', 'capacity' and 'dtype' (missing {err})") from err
    return n_comp, capacity, itemsize


def estimate_peak_bytes(spec: BatchSpec, *, n_comp: int, capacity: int, itemsize: int) -> int:
    """Return the E32 estimate ``baseline_bytes + K_BUF * chunk_size * n_comp * capacity * itemsize``.

    Parameters
    ----------
    spec : BatchSpec
        Batch description (``baseline_bytes`` and ``chunk_size`` are used).
    n_comp : int
        Components per record.
    capacity : int
        Samples per record.
    itemsize : int
        Bytes per sample of the generator dtype.

    Returns
    -------
    int
        Estimated peak resident bytes.
    """
    return int(spec.baseline_bytes + K_BUF * spec.chunk_size * n_comp * capacity * itemsize)


def _atomic_write_text(path: pathlib.Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _meta(spec: BatchSpec, digest: str) -> dict[str, Any]:
    return {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "config_hash": digest,
        "model_key": spec.model_key,
        "base_key_data": list(spec.base_key_data),
        "key_impl": spec.key_impl,
        "n_total": spec.n_total,
        "chunk_size": spec.chunk_size,
        "memory_ceiling_bytes": spec.memory_ceiling_bytes,
        "baseline_bytes": spec.baseline_bytes,
    }


def _write_config(out_dir: pathlib.Path, spec: BatchSpec) -> str:
    digest = config_hash(spec.config)
    text = "[" + canonical_json(spec.config) + "," + canonical_json(_meta(spec, digest)) + "]"
    _atomic_write_text(out_dir / "config.json", text)
    return digest


def _read_config(out_dir: pathlib.Path) -> tuple[BatchSpec, str]:
    with open(out_dir / "config.json", encoding="utf-8") as fh:
        data = json.load(fh)
    if not (isinstance(data, list) and len(data) == 2):
        raise ValueError(f"{out_dir / 'config.json'}: expected [generator config, batch metadata]")
    config, meta = data
    if meta.get("format") != FORMAT_NAME or int(meta.get("format_version", -1)) != FORMAT_VERSION:
        raise ValueError(f"{out_dir / 'config.json'}: not a {FORMAT_NAME} version {FORMAT_VERSION} batch")
    spec = BatchSpec(
        model_key=str(meta["model_key"]),
        config=config,
        base_key_data=tuple(int(v) for v in meta["base_key_data"]),
        key_impl=str(meta["key_impl"]),
        n_total=int(meta["n_total"]),
        chunk_size=int(meta["chunk_size"]),
        memory_ceiling_bytes=int(meta["memory_ceiling_bytes"]),
        baseline_bytes=int(meta["baseline_bytes"]),
    )
    digest = str(meta["config_hash"])
    if config_hash(config) != digest:
        raise ValueError(f"{out_dir / 'config.json'}: stored config does not hash to its config_hash")
    return spec, digest


def _chunk_ok(path: pathlib.Path, spec: BatchSpec, i: int, digest: str) -> bool:
    """Return True if the chunk file opens, its attributes match and the SHA-256 of ``acc`` equals ``sha256_acc``."""
    try:
        with h5py.File(path, "r") as f:
            attrs: Any = f.attrs
            if int(attrs["chunk_index"]) != i or int(attrs["record_start"]) != i * spec.chunk_size:
                return False
            if str(attrs["config_hash"]) != digest:
                return False
            grp: Any = f["motion"]
            acc: Any = grp["acc"]
            if acc.shape[0] != _chunk_count(spec, i):
                return False
            return _sha256_acc(acc[()]) == str(attrs["sha256_acc"])
    except (OSError, KeyError, ValueError, TypeError):
        return False


def _write_chunk(out_dir: pathlib.Path, spec: BatchSpec, i: int, digest: str, motion: Motion) -> None:
    if motion.config_hash != digest:
        raise ValueError(f"chunk {i}: generator config hash {motion.config_hash!r} differs from the batch's {digest!r}")
    if motion.acc.ndim != 3 or motion.acc.shape[0] != _chunk_count(spec, i):
        raise ValueError(f"chunk {i}: expected {_chunk_count(spec, i)} records, got acc of shape {motion.acc.shape}")
    final = _chunk_path(out_dir, i)
    tmp = final.with_name(final.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    write_motion(tmp, motion)
    with h5py.File(tmp, "a") as f:
        f.attrs["chunk_index"] = np.int64(i)
        f.attrs["record_start"] = np.int64(i * spec.chunk_size)
        f.attrs["config_hash"] = digest
        f.attrs["sha256_acc"] = _sha256_acc(motion.acc)
        f.flush()
    os.replace(tmp, final)


def _generate(
    spec: BatchSpec,
    generator: Callable[[int], Motion],
    out_dir: pathlib.Path,
    digest: str,
    todo: list[int],
    skipped: list[int],
    rss_probe: Callable[[], int] | None,
    stop_after_chunks: int | None,
) -> BatchReport:
    generated: list[int] = []
    peak: int | None = None
    for i in todo:
        _write_chunk(out_dir, spec, i, digest, generator(i))
        generated.append(i)
        if stop_after_chunks is not None and i >= stop_after_chunks:
            os._exit(3)  # crash injection for tests (module docstring)
        if rss_probe is not None:
            rss = int(rss_probe())
            peak = rss if peak is None else max(peak, rss)
            if rss > spec.memory_ceiling_bytes:
                raise MemoryCeilingExceeded(
                    f"resident memory {rss} B after chunk {i} exceeds the ceiling {spec.memory_ceiling_bytes} B"
                )
    return BatchReport(digest, _n_chunks(spec), tuple(generated), tuple(skipped), peak)


def _check_estimate(spec: BatchSpec) -> None:
    n_comp, capacity, itemsize = _shape_from_config(spec.config)
    est = estimate_peak_bytes(spec, n_comp=n_comp, capacity=capacity, itemsize=itemsize)
    if est > spec.memory_ceiling_bytes:
        raise ValueError(
            f"estimated peak {est} B exceeds the memory ceiling {spec.memory_ceiling_bytes} B "
            f"(baseline {spec.baseline_bytes} B, chunk_size {spec.chunk_size}); lower chunk_size or raise the ceiling"
        )


# ---------------------------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------------------------
def run_batch(
    spec: BatchSpec,
    generator: Callable[[int], Motion],
    out_dir: str | os.PathLike[str],
    *,
    rss_probe: Callable[[], int] | None = None,
    stop_after_chunks: int | None = None,
) -> BatchReport:
    """Generate every chunk of ``spec`` into ``out_dir`` (a new directory), one file per chunk.

    Parameters
    ----------
    spec : BatchSpec
        Batch description.
    generator : callable
        ``generator(i)`` returns the ``Motion`` of chunk ``i`` (``(count, component, capacity)``, its ``config_hash``
        equal to the E19 hash of ``spec.config``).
    out_dir : str or path-like
        Output directory; ``config.json`` must not exist yet (use ``resume_batch`` to continue).
    rss_probe : callable, optional
        Returns the current resident bytes; checked after each chunk.
    stop_after_chunks : int, optional
        Test crash injection: ``os._exit(3)`` right after chunk ``stop_after_chunks`` is renamed into place.

    Returns
    -------
    BatchReport
        Chunks generated, in order.

    Raises
    ------
    ValueError
        If the spec is invalid or the E32 estimate exceeds the ceiling (nothing is written), or a chunk's config hash
        or shape is wrong.
    FileExistsError
        If ``out_dir`` already holds a ``config.json``.
    MemoryCeilingExceeded
        If ``rss_probe`` returns more than the ceiling after a chunk (that chunk stays valid).
    """
    _check_spec(spec)
    _check_estimate(spec)
    out = pathlib.Path(out_dir)
    if (out / "config.json").exists():
        raise FileExistsError(f"{out / 'config.json'} exists; call resume_batch to continue")
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    digest = _write_config(out, spec)
    return _generate(spec, generator, out, digest, list(range(_n_chunks(spec))), [], rss_probe, stop_after_chunks)


def resume_batch(
    out_dir: str | os.PathLike[str],
    generator: Callable[[int], Motion],
    *,
    rss_probe: Callable[[], int] | None = None,
) -> BatchReport:
    """Complete an interrupted batch: keep verified chunks, regenerate every other one.

    Reads ``config.json``; refuses if the generator's config hash differs (the generator's ``config_hash``
    attribute when it has one, otherwise the hash carried by each chunk it returns); deletes every ``*.tmp``; a chunk
    is kept only if it opens, its attributes match and the SHA-256 of its ``acc`` bytes equals ``sha256_acc``.

    Parameters
    ----------
    out_dir : str or path-like
        Directory written by ``run_batch``.
    generator : callable
        As for ``run_batch``.
    rss_probe : callable, optional
        As for ``run_batch``.

    Returns
    -------
    BatchReport
        ``skipped`` lists the verified chunks, ``generated`` the others.

    Raises
    ------
    ValueError
        If the generator's config hash differs from the batch's, or the estimate exceeds the ceiling.
    MemoryCeilingExceeded
        As for ``run_batch``.
    """
    out = pathlib.Path(out_dir)
    spec, digest = _read_config(out)
    claimed = getattr(generator, "config_hash", None)
    if isinstance(claimed, str) and claimed != digest:
        raise ValueError(f"generator config hash {claimed!r} differs from the batch's {digest!r}")
    _check_estimate(spec)
    for stale in list(out.glob("*.tmp")) + list((out / "chunks").glob("*.tmp")):
        stale.unlink()
    todo: list[int] = []
    done: list[int] = []
    for i in range(_n_chunks(spec)):
        path = _chunk_path(out, i)
        (done if path.exists() and _chunk_ok(path, spec, i, digest) else todo).append(i)
    return _generate(spec, generator, out, digest, todo, done, rss_probe, None)


def finalize(out_dir: str | os.PathLike[str]) -> pathlib.Path:
    """Build ``batch.h5``: a virtual dataset ``acc`` over every chunk's ``/motion/acc`` plus metadata.

    Parameters
    ----------
    out_dir : str or path-like
        Directory of a complete batch.

    Returns
    -------
    pathlib.Path
        Path of ``batch.h5`` (attributes ``format``, ``format_version``, ``config_hash``, ``n_total``, ``provenance``;
        datasets ``acc`` (virtual, ``(n_total, component, capacity)``), ``n_valid``, ``dt``, ``components``).

    Raises
    ------
    ValueError
        If a chunk is missing or fails verification.
    """
    out = pathlib.Path(out_dir)
    spec, digest = _read_config(out)
    n_chunks = _n_chunks(spec)
    for i in range(n_chunks):
        path = _chunk_path(out, i)
        if not (path.exists() and _chunk_ok(path, spec, i, digest)):
            raise ValueError(f"chunk {i} is missing or fails verification; run resume_batch before finalize")
    with h5py.File(_chunk_path(out, 0), "r") as f0:
        g0: Any = f0["motion"]
        n_comp, capacity = g0["acc"].shape[1], g0["acc"].shape[2]
        dtype = g0["acc"].dtype
        dt = g0["dt"][()]
        components = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in g0["components"][()]]
        provenance = g0.attrs["provenance"]
    layout = h5py.VirtualLayout(shape=(spec.n_total, n_comp, capacity), dtype=dtype)
    n_valid = np.zeros(spec.n_total, dtype=np.int64)
    for i in range(n_chunks):
        start, count = i * spec.chunk_size, _chunk_count(spec, i)
        src = h5py.VirtualSource(f"chunks/{i:06d}.h5", "motion/acc", shape=(count, n_comp, capacity))
        layout[start : start + count] = src
        with h5py.File(_chunk_path(out, i), "r") as f:
            gm: Any = f["motion"]
            nv: Any = gm["n_valid"]
            n_valid[start : start + count] = np.asarray(nv[()])
    final = out / "batch.h5"
    tmp = out / "batch.h5.tmp"
    if tmp.exists():
        tmp.unlink()
    with h5py.File(tmp, "w") as f:
        f.attrs["format"] = FORMAT_NAME
        f.attrs["format_version"] = np.int64(FORMAT_VERSION)
        f.attrs["config_hash"] = digest
        f.attrs["n_total"] = np.int64(spec.n_total)
        f.attrs["provenance"] = provenance
        f.create_virtual_dataset("acc", layout, fillvalue=0)
        f.create_dataset("n_valid", data=n_valid)
        f.create_dataset("dt", data=dt)
        f.create_dataset("components", data=np.asarray(components, dtype=object), dtype=h5py.string_dtype())
    os.replace(tmp, final)
    return final


def read_record(out_dir: str | os.PathLike[str], record: int) -> Motion:
    """Read one record (shape ``(component, capacity)``) from its chunk through ``io.hdf5.read_motion``.

    Parameters
    ----------
    out_dir : str or path-like
        Batch directory.
    record : int
        Global record index, ``0 <= record < n_total``.

    Returns
    -------
    Motion
        Bitwise identical to the generated record, with the stored provenance tag.

    Raises
    ------
    IndexError
        If ``record`` is out of range.
    ValueError
        If the chunk is missing or fails verification.
    """
    out = pathlib.Path(out_dir)
    spec, digest = _read_config(out)
    if not 0 <= record < spec.n_total:
        raise IndexError(f"record {record} outside 0 .. {spec.n_total - 1}")
    i, j = divmod(record, spec.chunk_size)
    path = _chunk_path(out, i)
    if not (path.exists() and _chunk_ok(path, spec, i, digest)):
        raise ValueError(f"chunk {i} (record {record}) is missing or fails verification")
    m = read_motion(path)
    return Motion(
        acc=m.acc[j],
        dt=m.dt,
        n_valid=m.n_valid[j],
        scale_factor=m.scale_factor[j],
        components=m.components,
        units=m.units,
        provenance=m.provenance,
        source=m.source,
        event=m.event,
        station=m.station,
        distances=m.distances,
        config_hash=m.config_hash,
    )
