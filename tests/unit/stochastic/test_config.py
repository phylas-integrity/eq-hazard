"""Unit tests of ``eqhazard.stochastic._config`` (contract phase-08 E18, E19, section 2.1; owner W0b).

Reference key: none read. Every config value is a test design parameter. The expected canonical strings, hashes and keys
are rebuilt here from the contract text with ``json``, ``hashlib`` and ``jax.random.fold_in``, never from the library.
"""

import dataclasses
import hashlib
import json
import pathlib

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.stochastic import _config as C

pytestmark = pytest.mark.unit

CONFIG = {
    "model": "stochastic.test",
    "algorithm_version": 3,
    "dtype": "float64",
    "dt": float.hex(0.0125),
    "capacity": 64,
    "chunk_size": 4,
    "components": ["H1", "H2"],
    "normalization": "realization",
    "params": {"['a']": [float.hex(1.5), float.hex(-0.25)]},
    "static": {"n_hinges": 1, "label": "café"},
    "tables": {"q": "ab" * 32},
}


def test_canonical_json_is_sorted_compact_utf8_and_hexes_floats():
    """E19: sorted keys, no whitespace, UTF-8 (not ASCII-escaped); a float enters as ``float.hex`` (exact)."""
    cfg = {"b": 0.1, "a": [1, {"z": np.float32(0.5), "y": True}], "c": "café", "d": None}
    expected = '{"a":[1,{"y":true,"z":"' + float.hex(0.5) + '"}],"b":"' + float.hex(0.1) + '","c":"café","d":null}'
    assert C.canonical_json(cfg) == expected
    assert " " not in C.canonical_json({"a": [1, 2], "b": {"c": 3}})
    assert C.canonical_json({"b": 1, "a": 2}) == C.canonical_json({"a": 2, "b": 1})


def test_config_hash_is_sha256_of_the_canonical_utf8_json():
    """E19: ``config_hash`` equals ``hashlib.sha256`` of the canonical JSON string encoded in UTF-8 (64 hex digits)."""
    text = json.dumps(CONFIG, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    expected = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert C.config_hash(CONFIG) == expected
    assert len(expected) == 64


def test_one_ulp_change_of_a_float_changes_the_hash():
    """E19: floats enter exactly, so changing any element by one ulp changes the hash (float64 and float32 leaves)."""
    base = C.config_hash({"dt": 0.0125, "x": [1.0, 2.0]})
    assert C.config_hash({"dt": float(np.nextafter(0.0125, 1.0)), "x": [1.0, 2.0]}) != base
    assert C.config_hash({"dt": 0.0125, "x": [1.0, float(np.nextafter(2.0, 3.0))]}) != base
    assert C.config_hash({"dt": 0.0125, "x": [1.0, 2.0]}) == base
    other = dict(CONFIG, capacity=128)
    assert C.config_hash(other) != C.config_hash(CONFIG)


def test_canonical_json_rejects_tracers_and_unsupported_objects():
    """A traced value cannot be hashed (``ValueError``); an object with no canonical form is a ``TypeError``."""
    with pytest.raises(ValueError, match="tracer"):
        jax.jit(lambda x: C.config_hash({"x": x}) and x)(jnp.asarray(1.0))
    with pytest.raises(TypeError):
        C.canonical_json({"x": object()})
    with pytest.raises(TypeError):
        C.canonical_json({1: "non-string key"})  # type: ignore[arg-type]  # why: deliberate non-string key


class _P(eqx.Module):
    a: jax.Array
    b: jax.Array
    n: int = eqx.field(static=True)


def test_params_to_config_maps_leaf_paths_to_float_hex_lists():
    """E19: leaf path -> ``float.hex`` of every element (C order); float32 enters exactly; static fields are absent."""
    p = _P(a=jnp.asarray([1.5, -0.25]), b=jnp.asarray([[0.1, 2.0]], dtype=jnp.float32), n=7)
    got = C.params_to_config(p)
    assert got == {
        ".a": [float.hex(1.5), float.hex(-0.25)],
        ".b": [float.hex(float(np.float32(0.1))), float.hex(2.0)],
    }
    bumped = _P(a=jnp.asarray([1.5, float(np.nextafter(-0.25, 0.0))]), b=p.b, n=7)
    assert C.params_to_config(bumped) != got
    assert C.params_to_config({"w": 3}) == {"['w']": [float.hex(3.0)]}


def test_params_to_config_refuses_tracers_and_non_numeric_leaves():
    """``simulate`` cannot run under a transformation: a tracer leaf is a ``ValueError``; so are strings and complex."""
    p = _P(a=jnp.asarray([1.0]), b=jnp.asarray([2.0]), n=1)
    with pytest.raises(ValueError, match="tracer"):
        jax.jit(lambda q: len(C.params_to_config(q)))(p)
    with pytest.raises(ValueError, match="numeric"):
        C.params_to_config({"s": "text"})
    with pytest.raises(ValueError, match="numeric"):
        C.params_to_config({"z": jnp.asarray([1.0 + 2.0j])})


def test_record_key_is_fold_in_of_record_then_component():
    """E18: ``k_{r,c} = fold_in(fold_in(K, r), c)``; the draws equal those of an independent rebuild."""
    base = jax.random.key(21)
    for r, c in [(0, 0), (3, 1), (17, 0)]:
        want = jax.random.fold_in(jax.random.fold_in(base, r), c)
        got = C.record_key(base, r, c)
        np.testing.assert_array_equal(jax.random.key_data(got), jax.random.key_data(want))
        np.testing.assert_array_equal(
            np.asarray(jax.random.normal(got, (8,))), np.asarray(jax.random.normal(want, (8,)))
        )


def test_record_key_is_independent_of_the_chunk_and_distinct_per_record_and_component():
    """E18: a record's key depends on (K, r, c) only: chunk offsets 0 and 5 agree; all (r, c) pairs differ."""
    base = jax.random.key(22)
    chunk_a = jax.vmap(lambda r: C.record_key(base, r, 0))(jnp.arange(8))
    chunk_b = jax.vmap(lambda r: C.record_key(base, 5 + r, 0))(jnp.arange(3))
    np.testing.assert_array_equal(jax.random.key_data(chunk_a[5:8]), jax.random.key_data(chunk_b))
    data = {
        (r, c): tuple(np.asarray(jax.random.key_data(C.record_key(base, r, c))).tolist())
        for r in range(6)
        for c in range(3)
    }
    assert len(set(data.values())) == len(data)
    other = tuple(np.asarray(jax.random.key_data(C.record_key(jax.random.key(23), 0, 0))).tolist())
    assert other not in data.values()


def test_config_store_registers_looks_up_and_refuses_unknown_hashes():
    """Store: ``register`` returns the E19 hash, ``lookup`` returns the canonical mapping, unknown hash is KeyError."""
    store = C.ConfigStore()
    h = store.register(CONFIG)
    assert h == C.config_hash(CONFIG)
    assert store.register(CONFIG) == h
    got = store.lookup(h)
    assert got == json.loads(C.canonical_json(CONFIG))
    assert C.config_hash(got) == h
    with pytest.raises(KeyError):
        store.lookup("0" * 64)
    assert C.ConfigStore().register({"x": 1}) != h
    with pytest.raises(KeyError):
        C.ConfigStore().lookup(h)
    with pytest.raises(dataclasses.FrozenInstanceError):
        store._configs = {}  # type: ignore[misc]  # why: deliberate write to a field of a frozen dataclass


def test_load_store_reads_one_config_or_a_list_of_configs(tmp_path: pathlib.Path):
    """``load_store`` reads a batch ``config.json`` (an object or an array) into a store with equal hashes."""
    one = tmp_path / "one.json"
    one.write_text(json.dumps(CONFIG), encoding="utf-8")
    many = tmp_path / "many.json"
    other = dict(CONFIG, chunk_size=8)
    many.write_text(json.dumps([CONFIG, other], ensure_ascii=False), encoding="utf-8")
    assert C.load_store(one).lookup(C.config_hash(CONFIG)) == json.loads(C.canonical_json(CONFIG))
    store = C.load_store(many)
    assert store.lookup(C.config_hash(other))["chunk_size"] == 8
    assert store.lookup(C.config_hash(CONFIG))["static"]["label"] == "café"
    raw = tmp_path / "floats.json"
    raw.write_text(json.dumps({"dt": 0.0125, "x": [0.1]}), encoding="utf-8")
    assert C.load_store(raw).lookup(C.config_hash({"dt": 0.0125, "x": [0.1]})) is not None
    bad = tmp_path / "bad.json"
    bad.write_text("3", encoding="utf-8")
    with pytest.raises(ValueError, match="config"):
        C.load_store(bad)


def test_algorithm_version_is_a_positive_integer():
    """E19: ``ALGORITHM_VERSION`` is an int the generators place in their configs."""
    assert isinstance(C.ALGORITHM_VERSION, int)
    assert C.ALGORITHM_VERSION >= 1
