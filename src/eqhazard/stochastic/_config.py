# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Configuration hash, parameter canonicalization, per-record keys and the in-memory config store.

Governing equations (contract phase-08 E18 and E19; engineering rules, not published equations, so there is no
primary source to quote)
    E19 config hash: ``sha256`` of the canonical JSON (sorted keys, no whitespace, UTF-8) of
    ``{"model", "algorithm_version", "dtype", "dt", "capacity", "chunk_size", "components", "normalization",
    "params", "static", "tables"}``. Floats enter as ``float.hex`` so the hash is exact: changing any element by one ulp
    changes the hash. ``canonical_json`` converts every float it meets (Python, NumPy, concrete JAX) to ``float.hex``;
    integers, booleans, strings and ``None`` pass through; mappings need string keys; sequences and arrays become lists.
    E18 key derivation: ``k_{r,c} = fold_in(fold_in(K, r), c)`` for the base key ``K``, global record index ``r``
    (0-based) and component ``c``; a record depends on (config, K, r) only, never on the chunk it is generated in.
Source reading
    Not applicable: E18 and E19 are design rules of the contract, not equations of a paper. ``jax.random.fold_in`` is
    the JAX key-derivation primitive.
Design accuracy
    Exact (integer and string operations only).
AD modes and non-smooth points
    None: nothing here is differentiable; every function refuses a JAX tracer with ``ValueError`` where it would
    otherwise hash a traced value, so ``simulate`` cannot be called under a transformation.
Invariants
    Hash exactness by ``float.hex``; ``record_key`` independent of chunking.
Provenance behaviour
    Not applicable.
Validity range
    Config values must be JSON-like (see E19 above) and concrete.
Known limitations
    ``ConfigStore`` is process-local and in memory; persistence is the batch ``config.json`` read by ``load_store``.
"""

import dataclasses
import hashlib
import json
import os
from collections.abc import Mapping
from typing import Any

import jax
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, Int, PyTree

from eqhazard.core.interfaces import PRNGKey

__all__ = [
    "ALGORITHM_VERSION",
    "ConfigStore",
    "canonical_json",
    "config_hash",
    "load_store",
    "params_to_config",
    "record_key",
]

ALGORITHM_VERSION: int = 1


def _canonical(obj: Any) -> Any:
    """Return ``obj`` as JSON-ready data with every float replaced by its ``float.hex`` string (E19)."""
    if isinstance(obj, Tracer):
        raise ValueError("a JAX tracer cannot enter a config hash (call simulate outside any transformation)")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj).hex()
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"config keys must be strings, got {key!r}")
            out[key] = _canonical(value)
        return out
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, (np.ndarray, jax.Array)):
        return [_canonical(v) for v in np.asarray(obj).tolist()]
    raise TypeError(f"object of type {type(obj).__name__} has no canonical JSON form")


def canonical_json(config: Mapping[str, Any]) -> str:
    """Return the canonical JSON of ``config`` (E19): sorted keys, no whitespace, floats as ``float.hex``.

    Parameters
    ----------
    config : mapping of str to object
        JSON-like configuration (mappings with string keys, sequences, arrays, numbers, strings, booleans, ``None``).

    Returns
    -------
    str
        Compact JSON text; non-ASCII characters are kept (the hash encodes it as UTF-8).

    Raises
    ------
    ValueError
        If a value is a JAX tracer.
    TypeError
        If a value or a key has no canonical form.
    """
    return json.dumps(_canonical(config), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_hash(config: Mapping[str, Any]) -> str:
    """Return the E19 configuration hash: ``sha256`` of the UTF-8 canonical JSON of ``config`` as 64 hex digits.

    Parameters
    ----------
    config : mapping of str to object
        Configuration as for ``canonical_json``.

    Returns
    -------
    str
        Lower-case hexadecimal digest.
    """
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def params_to_config(params: PyTree) -> dict[str, list[str]]:
    """Return ``{leaf path: [float.hex of every element]}`` for the array leaves of ``params`` (E19).

    The path is ``jax.tree_util.keystr`` of the leaf's key path (``""`` for a bare array); elements are listed in C
    order. Integer and boolean leaves are converted exactly (an integer that float64 cannot represent exactly is
    refused). Static fields of ``eqx.Module`` are not leaves and do not appear; they belong in the ``"static"`` entry of
    the config.

    Parameters
    ----------
    params : PyTree
        Concrete numeric parameters.

    Returns
    -------
    dict of str to list of str
        One entry per leaf.

    Raises
    ------
    ValueError
        If a leaf is a JAX tracer (``simulate`` cannot run under a transformation), or is not a real numeric scalar or
        array (strings, complex numbers, objects).
    """
    leaves, _ = jax.tree_util.tree_flatten_with_path(params)
    out: dict[str, list[str]] = {}
    for path, leaf in leaves:
        name = jax.tree_util.keystr(path)
        if isinstance(leaf, Tracer):
            raise ValueError(f"parameter leaf {name!r} is a JAX tracer; params_to_config needs concrete values")
        if isinstance(leaf, (str, bytes)):
            raise ValueError(f"parameter leaf {name!r} is not numeric: {type(leaf).__name__}")
        arr = np.asarray(leaf)
        if arr.dtype.kind not in "fiub":
            raise ValueError(f"parameter leaf {name!r} is not numeric (real): dtype {arr.dtype}")
        wide = arr.astype(np.float64)
        if arr.dtype.kind in "iu" and not np.array_equal(wide.astype(arr.dtype), arr):
            raise ValueError(f"parameter leaf {name!r} has integers that float64 cannot represent exactly")
        out[name] = [float(v).hex() for v in wide.ravel()]
    return out


def record_key(base: PRNGKey, record: Int[Array, ""] | int, component: int) -> PRNGKey:
    """Return ``fold_in(fold_in(K, r), c)``, the key of record ``r`` and component ``c`` (E18).

    The key depends on the base key, the global record index and the component only, never on the chunk the record is
    generated in; ``record`` may be traced (``jax.vmap`` over a chunk's global indices).

    Parameters
    ----------
    base : PRNGKey
        Typed base key ``K`` (``jax.random.key``).
    record : int or scalar int Array
        Global record index ``r`` (0-based).
    component : int
        Component index ``c`` (static).

    Returns
    -------
    PRNGKey
        Typed key for ``jax.random.normal`` of this record and component.
    """
    return jax.random.fold_in(jax.random.fold_in(base, record), component)


@dataclasses.dataclass(frozen=True, slots=True)
class ConfigStore:
    """Final. In-memory, process-local map from config hash to canonical config (E19).

    A generator registers the config of every batch it produces; ``regenerate`` and the invariant checkers look a
    ``config_hash`` up here. The store holds the canonical (JSON-parsed) form, in which floats are ``float.hex``
    strings, so ``config_hash(store.lookup(h)) == h``.
    """

    _configs: dict[str, str] = dataclasses.field(default_factory=dict[str, str])

    def register(self, config: Mapping[str, Any]) -> str:
        """Store ``config`` and return its E19 hash (idempotent).

        Parameters
        ----------
        config : mapping of str to object
            Configuration as for ``canonical_json``.

        Returns
        -------
        str
            ``config_hash(config)``.
        """
        text = canonical_json(config)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self._configs[digest] = text
        return digest

    def lookup(self, config_hash: str) -> Mapping[str, Any]:
        """Return the canonical config registered under ``config_hash``.

        Parameters
        ----------
        config_hash : str
            Hash returned by ``register``.

        Returns
        -------
        mapping of str to object
            A fresh copy of the canonical config.

        Raises
        ------
        KeyError
            If the hash was never registered in this store.
        """
        return json.loads(self._configs[config_hash])


def load_store(path: str | os.PathLike[str]) -> ConfigStore:
    """Read a batch ``config.json`` into a new ``ConfigStore``.

    The file holds one JSON object (a single config) or a JSON array of objects (one per generated batch); each is
    registered, so the stored hashes equal ``config_hash`` of the original configs.

    Parameters
    ----------
    path : str or path-like
        Location of the JSON file (UTF-8).

    Returns
    -------
    ConfigStore
        Store with every config of the file registered.

    Raises
    ------
    ValueError
        If the file holds neither an object nor an array of objects.
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    items = data if isinstance(data, list) else [data]
    store = ConfigStore()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"{os.fspath(path)}: a config file holds a JSON object or an array of objects")
        store.register(item)
    return store
