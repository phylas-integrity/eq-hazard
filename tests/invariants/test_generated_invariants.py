"""Registry-wide generated invariants and the provenance rules (criterion P01-C02).

``test_invariant`` is generated from ``invariant_cases(registry.ALL)``: every registered transform claims
``provenance_propagation`` (KICKOFF non-negotiable 5), and the checker applies the transform to a motion carrying
each of the 5 tags and requires the exact ``is`` result of ``combine`` (never a decrease in rank). The remaining
tests check that a suite reports its mix, that ``Provenance`` is constructed only in readers and generators (an AST
scan that resolves aliases and covers positional, ``getattr``, ``setattr``, string and ``tree_at`` forms, with a
self-test on planted evasions), that every text reader requires an explicit tag, and that the synthetic-looking
guard refuses every low-rank tag.

Laws: provenance is the maximum on the measured-to-synthetic scale (``eqhazard.motion.provenance``); a transform
returns ``combine(tag)``. No reference key (definitional).
"""

import ast
import dataclasses
import inspect
import pathlib
from collections.abc import Iterator

import h5py
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import eqhazard
import eqhazard.io
from eqhazard import registry
from eqhazard.core.interfaces import ModelEntry, Motion, MotionSuite
from eqhazard.im.sdof import sdof_peaks_np
from eqhazard.io import hdf5
from eqhazard.io._common import SYNTHETIC_TOKENS, reject_synthetic_looking
from eqhazard.motion.provenance import Provenance, rank
from eqhazard.testing.invariants import CATALOG, case_id, invariant_cases
from eqhazard.testing.motions import sine_burst
from eqhazard.testing.strategies import synthetic_records
from eqhazard.testing.tolerances import assert_positive, assert_roundoff

pytestmark = pytest.mark.invariants

N_TAGS = len(Provenance)
EXPECTED_KEYS = (
    "motion.baseline.polynomial",
    "motion.filters.butterworth",
    "motion.resample.kaiser_sinc",
    "motion.rotate.pair",
    "motion.window.cosine_taper",
    "motion.window.time_window",
    "motion.window.zero_pad",
)
PHASE04_CASES = (
    ("source.area", "distance_ordering"),
    ("source.fault.planar", "distance_ordering"),
    ("source.fault.planar", "rupture_floating"),
    ("source.point", "distance_ordering"),
)
CASES = invariant_cases(registry.ALL)


def _smoke_motion(entry: ModelEntry) -> Motion:
    return entry.smoke_case()["provenance_propagation"].motion


IM_INVARIANTS = {
    "im.arias": ("amplitude_linearity", "time_shift_invariance"),
    "im.cav": ("amplitude_linearity", "time_shift_invariance"),
    "im.duration.significant": ("amplitude_linearity", "time_shift_invariance"),
    "im.fourier.konno_ohmachi": ("amplitude_linearity", "parseval", "time_shift_invariance"),
    "im.peak": ("amplitude_linearity", "time_shift_invariance"),
    "im.response_spectrum": ("amplitude_linearity", "time_shift_invariance"),
    "im.rotd": ("amplitude_linearity", "rotation_invariance", "time_shift_invariance"),
    "im.sa_avg": ("amplitude_linearity", "time_shift_invariance"),
}


def test_generated_cases_cover_every_registered_transform():
    """Generated cases: provenance_propagation per transform key, the claimed invariants per IM key and per source key.

    That is 7 transform keys x 5 tags = 35 checks, exactly the invariants each Phase 02 IM claims
    (8 im keys, 18 cases, contract phase-02 2.9) and the Phase 04 source claims (4 cases, contract phase-04).
    """
    transform_cases = [(e, n) for e, n in CASES if e.metadata.family == "transform"]
    keys = sorted(e.metadata.key for e, _ in transform_cases)
    assert keys == sorted(EXPECTED_KEYS)
    assert {name for _, name in transform_cases} == {"provenance_propagation"}
    assert sorted(e.metadata.key for e in registry.select(family="transform")) == sorted(EXPECTED_KEYS)
    assert len(transform_cases) * N_TAGS == 35
    im_cases = [(e.metadata.key, n) for e, n in CASES if e.metadata.family == "im"]
    expected_im = sorted((k, n) for k, names in IM_INVARIANTS.items() for n in names)
    assert sorted(im_cases) == expected_im
    assert len(im_cases) == 18
    source_cases = sorted((e.metadata.key, n) for e, n in CASES if e.metadata.key.startswith("source."))
    assert source_cases == sorted(PHASE04_CASES)
    assert len(CASES) == len(transform_cases) + len(im_cases) + len(source_cases)
    print(f"generated cases per entry: { {e.metadata.key: 1 for e, _ in transform_cases} }; tags per case {N_TAGS}")
    print(f"im cases: {len(im_cases)} over {len(IM_INVARIANTS)} keys; source cases: {len(source_cases)}")


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_invariant(case):
    """Each registered transform passes every invariant it claims; provenance_propagation checks all 5 tags."""
    entry, name = case
    out = CATALOG[name](entry, entry.smoke_case()[name])
    assert out
    if name == "provenance_propagation":
        assert out["n_tags"] == N_TAGS
        assert out["max_rank_gap"] == 0.0  # combine of a single tag is that tag: no rank change


@pytest.mark.parametrize("entry", registry.select(family="transform"), ids=lambda e: e.metadata.key)
def test_provenance_exact_identity_per_tag(entry):
    """For each of the 5 tags the output tag ``is`` the input tag, and the metadata fields are carried through."""
    model = entry.factory()
    base = _smoke_motion(entry)
    for tag in Provenance:
        out = model(dataclasses.replace(base, provenance=tag))
        assert out.provenance is tag, f"{entry.metadata.key}: {tag.name} -> {out.provenance.name}"
        assert rank(out.provenance) >= rank(tag)
        assert out.source.endswith(entry.metadata.key), out.source


@pytest.mark.parametrize("entry", registry.select(family="transform"), ids=lambda e: e.metadata.key)
def test_provenance_mix_reports_every_tag(entry):
    """One Motion per tag through the transform: the suite mix is exactly one of each tag, in scale order."""
    model = entry.factory()
    base = _smoke_motion(entry)
    outs = tuple(model(dataclasses.replace(base, provenance=tag)) for tag in Provenance)
    mix = MotionSuite(outs).provenance_mix()
    assert mix == {tag.name: 1 for tag in Provenance}
    assert list(mix) == [tag.name for tag in sorted(Provenance, key=rank)]


# ---------------------------------------------------------------------------------------------------------
# AST scan: Provenance is constructed only in readers and generators
# ---------------------------------------------------------------------------------------------------------
ALLOWED_PREFIXES = ("io/", "stochastic/", "physics/", "testing/")
ALLOWED_FILES = ("motion/provenance.py",)
TAG_NAMES = frozenset(t.name for t in Provenance)
CLASS_NAME = Provenance.__name__
DERIVE_FUNCS = frozenset({"combine", "after_scaling"})
MOTION_PROVENANCE_POS = [f.name for f in dataclasses.fields(Motion)].index("provenance")
FIELD = "provenance"
# The one sanctioned forwarder: ``Motion.create`` takes the tag as a required keyword and passes it to the constructor.
# Key: (path relative to src/eqhazard, enclosing function name); the value must be that function's own parameter.
FORWARDERS = frozenset({("core/interfaces.py", "create")})


@dataclasses.dataclass(frozen=True)
class Violation:
    """One finding of the provenance scanner."""

    path: str
    line: int
    rule: str

    def __str__(self) -> str:
        """Return ``path:line: rule``."""
        return f"{self.path}:{self.line}: {self.rule}"


def _descendant_ids(nodes: Iterator[ast.AST] | list[ast.AST]) -> set[int]:
    return {id(d) for n in nodes for d in ast.walk(n)}


def _annotation_ids(tree: ast.AST) -> set[int]:
    """Ids of every node inside an annotation (parameter, return or annotated assignment)."""
    roots: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            a = node.args
            params = [
                *a.posonlyargs,
                *a.args,
                *a.kwonlyargs,
                *([a.vararg] if a.vararg else []),
                *([a.kwarg] if a.kwarg else []),
            ]
            roots.extend(p.annotation for p in params if p.annotation is not None)
            if node.returns is not None:
                roots.append(node.returns)
        elif isinstance(node, ast.AnnAssign):
            roots.append(node.annotation)
    return _descendant_ids(roots)


def _isinstance_class_ids(tree: ast.AST) -> set[int]:
    """Ids of nodes in the class argument of ``isinstance`` and ``issubclass`` (the one permitted load)."""
    roots: list[ast.AST] = [
        node.args[1]
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("isinstance", "issubclass")
        and len(node.args) >= 2
    ]
    return _descendant_ids(roots)


class _Aliases:
    """Names bound by imports to the class, the derive functions, ``Motion`` and the provenance module."""

    def __init__(self, tree: ast.AST) -> None:
        self.cls: set[str] = set()
        self.derive: set[str] = set()
        self.motion: set[str] = set()
        self.modules: set[str] = set()
        self.star_import_lines: list[int] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    bound = a.asname or a.name
                    if a.name == "*" and (node.module or "").endswith(FIELD):
                        self.star_import_lines.append(node.lineno)
                    elif a.name == CLASS_NAME:
                        self.cls.add(bound)
                    elif a.name in DERIVE_FUNCS:
                        self.derive.add(bound)
                    elif a.name == Motion.__name__:
                        self.motion.add(bound)
                    elif a.name == FIELD:
                        self.modules.add(bound)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.endswith("." + FIELD) and a.asname:
                        self.modules.add(a.asname)

    def is_derive_call(self, node: ast.expr) -> bool:
        """Return whether ``node`` is a call of the resolved ``combine`` or ``after_scaling``."""
        if not isinstance(node, ast.Call):
            return False
        f = node.func
        if isinstance(f, ast.Name):
            return f.id in self.derive
        if isinstance(f, ast.Attribute) and f.attr in DERIVE_FUNCS:
            base = ast.unparse(f.value)
            return base in self.modules or base.endswith(FIELD)
        return False

    def is_motion(self, node: ast.expr) -> bool:
        """Return whether ``node`` names the ``Motion`` class (by alias or as a module attribute)."""
        if isinstance(node, ast.Name):
            return node.id in self.motion
        return isinstance(node, ast.Attribute) and node.attr == Motion.__name__


def _is_str(node: ast.AST | None, value: str) -> bool:
    return isinstance(node, ast.Constant) and node.value == value


def scan_source(source: str, path: str) -> list[Violation]:
    """Return every provenance-construction violation in ``source`` (no allowlist logic; the caller chooses files).

    Parameters
    ----------
    source : str
        Python source text.
    path : str
        Name used in the findings.

    Returns
    -------
    list of Violation
        Findings, in source order.
    """
    tree = ast.parse(source)
    al = _Aliases(tree)
    exempt = _annotation_ids(tree)
    exempt_cls = exempt | _isinstance_class_ids(tree)
    found: list[Violation] = []
    forwarded = _forwarded_ids(tree, path)

    def add(node: ast.AST, rule: str) -> None:
        found.append(Violation(path, getattr(node, "lineno", 0), rule))

    found.extend(Violation(path, line, "star import from the provenance module") for line in al.star_import_lines)
    for node in ast.walk(tree):
        if id(node) in exempt:
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in al.cls:
            if id(node) not in exempt_cls:
                add(node, "load of the Provenance class object")
        elif isinstance(node, ast.Attribute) and node.attr == CLASS_NAME and id(node) not in exempt_cls:
            add(node, "attribute access to the Provenance class object")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in TAG_NAMES:
            add(node, f"string constant equal to the tag name {node.value}")
        elif isinstance(node, ast.Dict) and any(_is_str(k, FIELD) for k in node.keys):
            add(node, "dict with a 'provenance' key (field injection)")
        elif isinstance(node, ast.Subscript) and _is_str(node.slice, CLASS_NAME):
            add(node, "string lookup of the Provenance class object")
        elif isinstance(node, ast.Call):
            _check_call(node, al, add, forwarded)
    return sorted(found, key=lambda v: v.line)


def _forwarded_ids(tree: ast.AST, path: str) -> set[int]:
    """Ids of ``provenance=provenance`` keyword values inside a sanctioned forwarder function."""
    out: set[int] = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and (path, fn.name) in FORWARDERS:
            own = {a.arg for a in [*fn.args.args, *fn.args.kwonlyargs]}
            for call in ast.walk(fn):
                if isinstance(call, ast.Call):
                    out.update(
                        id(k.value)
                        for k in call.keywords
                        if k.arg == FIELD and isinstance(k.value, ast.Name) and k.value.id == FIELD and FIELD in own
                    )
    return out


def _check_call(node: ast.Call, al: _Aliases, add, forwarded: set[int]) -> None:
    """Apply the call-site rules: field values, positional field, setattr, tree_at, class lookup by string."""
    func_name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
    for kw in node.keywords:
        if kw.arg == FIELD and id(kw.value) not in forwarded and not al.is_derive_call(kw.value):
            add(kw.value, "provenance argument is not a call of combine or after_scaling")
        if kw.arg is None and (al.is_motion(node.func) or func_name in ("replace", "create")):
            add(kw.value, "** unpacking into a Motion constructor can hide a provenance argument")
    if al.is_motion(node.func):
        if any(isinstance(a, ast.Starred) for a in node.args):
            add(node, "* unpacking into Motion can hide the positional provenance argument")
        elif len(node.args) > MOTION_PROVENANCE_POS and not al.is_derive_call(node.args[MOTION_PROVENANCE_POS]):
            add(
                node.args[MOTION_PROVENANCE_POS],
                "positional provenance argument is not a call of combine or after_scaling",
            )
    if func_name in ("setattr", "__setattr__") and len(node.args) >= 2:
        name_arg = node.args[1]
        if _is_str(name_arg, FIELD):
            add(node, "setattr of 'provenance'")
        elif not (isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str)):
            add(node, "setattr with a non-constant attribute name can set provenance")
    if func_name == "tree_at":
        where = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "where"), None)
        if not isinstance(where, ast.Lambda):
            add(node, "tree_at with a where argument that is not a lambda")
        elif any((isinstance(d, ast.Attribute) and d.attr == FIELD) or _is_str(d, FIELD) for d in ast.walk(where)):
            add(node, "tree_at where-function touches .provenance")
    for arg in [*node.args, *(k.value for k in node.keywords)]:
        if _is_str(arg, CLASS_NAME):
            add(arg, "string lookup of the Provenance class object")


def _is_allowed(rel: str) -> bool:
    return rel in ALLOWED_FILES or rel.startswith(ALLOWED_PREFIXES)


def test_provenance_constructed_only_in_readers_and_generators():
    """No file under src/eqhazard outside readers, generators, testing and provenance.py constructs a Provenance."""
    root = pathlib.Path(eqhazard.__file__).parent
    files = sorted(root.rglob("*.py"))
    assert files
    scanned: list[str] = []
    violations: list[Violation] = []
    for f in files:
        rel = f.relative_to(root).as_posix()
        if _is_allowed(rel):
            continue
        scanned.append(rel)
        violations.extend(scan_source(f.read_text(encoding="utf-8"), rel))
    print(f"scanned {len(scanned)} of {len(files)} files under {root}; violations: {len(violations)}")
    for v in violations:
        print(f"  {v}")
    assert "core/interfaces.py" in scanned
    assert "motion/baseline.py" in scanned
    assert not violations, "\n".join(str(v) for v in violations)


_HEAD = (
    "import dataclasses\n"
    "import equinox as eqx\n"
    "from eqhazard.core.interfaces import Motion\n"
    "from eqhazard.motion.provenance import {names}\n"
)
EVASIONS: dict[str, str] = {
    "class attribute": _HEAD.format(names="Provenance") + "tag = Provenance.MEASURED\n",
    "class call": _HEAD.format(names="Provenance") + "tag = Provenance('MEASURED')\n",
    "class subscript": _HEAD.format(names="Provenance") + "tag = Provenance['MEASURED']\n",
    "aliased import": _HEAD.format(names="Provenance as P") + "tag = P.MEASURED\n",
    "alias of the alias": _HEAD.format(names="Provenance as P") + "Q = P\n",
    "module alias": "import eqhazard.motion.provenance as m\ntag = m.Provenance.MEASURED\n",
    "from-package module alias": "from eqhazard.motion import provenance as pv\ntag = pv.Provenance.MEASURED\n",
    "dotted path": "import eqhazard.motion.provenance\ntag = eqhazard.motion.provenance.Provenance.MEASURED\n",
    "getattr on the class": _HEAD.format(names="Provenance") + "tag = getattr(Provenance, 'MEASURED')\n",
    "getattr by class name": "import eqhazard.motion.provenance as m\ncls = getattr(m, 'Provenance')\n",
    "members": _HEAD.format(names="Provenance") + "tags = Provenance.__members__\n",
    "list of the class": _HEAD.format(names="Provenance") + "tags = list(Provenance)\n",
    "for over the class": _HEAD.format(names="Provenance") + "for t in Provenance:\n    pass\n",
    "string tag name": "name = '{tag}'\n",
    "keyword argument": _HEAD.format(names="combine") + "m = Motion(1, 2, 3, 4, 5, 6, source='s', provenance=tag)\n",
    "positional argument": _HEAD.format(names="combine") + "m = Motion(a, b, n, s, c, 'm/s^2', tag, 'src')\n",
    "positional via alias": "from eqhazard.core.interfaces import Motion as M\nm = M(a, b, n, s, c, u, tag, 'src')\n",
    "star args into Motion": _HEAD.format(names="combine") + "m = Motion(*args)\n",
    "create keyword": _HEAD.format(names="combine") + "m = Motion.create(acc, dt, provenance=tag, source='s')\n",
    "dataclasses.replace": _HEAD.format(names="combine") + "m2 = dataclasses.replace(m, provenance=tag)\n",
    "replace through a dict key": _HEAD.format(names="combine")
    + "m2 = dataclasses.replace(m, **{'provenance': tag})\n",
    "setattr": "setattr(m, 'provenance', tag)\n",
    "object.__setattr__": "object.__setattr__(m, 'provenance', tag)\n",
    "setattr dynamic name": "setattr(m, name, tag)\n",
    "tree_at": "m2 = eqx.tree_at(lambda x: x.provenance, m, tag)\n",
    "tree_at bare name": "m2 = tree_at(lambda x: x.provenance, m, tag)\n",
    "tree_at opaque where": "m2 = eqx.tree_at(where_fn, m, tag)\n",
    "star import": "from eqhazard.motion.provenance import *\n",
    "dict injection": "d = {'provenance': tag}\n",
}
COMPLIANT: dict[str, str] = {
    "combine call": _HEAD.format(names="combine") + "m = Motion(a, b, n, s, c, u, combine(x.provenance), 'src')\n",
    "combine keyword": _HEAD.format(names="combine")
    + "m = Motion(acc=a, provenance=combine(x.provenance), source='s')\n",
    "aliased combine": _HEAD.format(names="combine as merge_tags")
    + "m = Motion.create(a, d, provenance=merge_tags(x, y), source='s')\n",
    "after_scaling": _HEAD.format(names="after_scaling")
    + "m = dataclasses.replace(m, provenance=after_scaling(m.provenance))\n",
    "module-qualified combine": "import eqhazard.motion.provenance as pv\nm = M(provenance=pv.combine(a, b))\n",
    "annotation only": _HEAD.format(names="Provenance")
    + "def f(p: Provenance, q: 'Provenance | None' = None) -> Provenance:\n    return p\n",
    "annotated assignment": _HEAD.format(names="Provenance") + "x: tuple[Provenance, ...] = ()\n",
    "isinstance": _HEAD.format(names="Provenance")
    + "ok = isinstance(t, Provenance) and issubclass(type(t), (Provenance, int))\n",
    "tree_at on another field": "m2 = eqx.tree_at(lambda x: x.acc, m, new)\n",
    "reading the tag": "t = motion.provenance\nrank(t)\n",
}


def test_provenance_forwarder_exemption_is_narrow():
    """Forwarding ``provenance=provenance`` passes only inside ``create`` of core/interfaces.py, not elsewhere."""
    src = (
        "def create(cls, acc, *, provenance, source):\n    return cls(acc=acc, provenance=provenance, source=source)\n"
    )
    assert scan_source(src, "core/interfaces.py") == []
    assert scan_source(src, "motion/window.py")
    assert scan_source(src.replace("def create", "def build"), "core/interfaces.py")
    leaked = "def create(cls, acc, *, source):\n    return cls(acc=acc, provenance=provenance, source=source)\n"
    assert scan_source(leaked, "core/interfaces.py")


def test_provenance_scanner_catches_evasions():
    """The scanner flags every planted evasion (alias, positional, getattr, ...); clean code passes."""
    evasions = {k: v.replace("{tag}", next(iter(TAG_NAMES))) for k, v in EVASIONS.items()}
    missed = [name for name, src in evasions.items() if not scan_source(src, f"<{name}>")]
    flagged_clean = {name: [str(v) for v in scan_source(src, f"<{name}>")] for name, src in COMPLIANT.items()}
    flagged_clean = {k: v for k, v in flagged_clean.items() if v}
    print(
        f"evasions flagged: {len(evasions) - len(missed)} of {len(evasions)}; compliant passing: "
        f"{len(COMPLIANT) - len(flagged_clean)} of {len(COMPLIANT)}"
    )
    assert not missed, f"scanner missed: {missed}"
    assert not flagged_clean, f"scanner flagged compliant code: {flagged_clean}"


# ---------------------------------------------------------------------------------------------------------
# Readers and the synthetic-looking guard
# ---------------------------------------------------------------------------------------------------------
def _public_readers() -> list[str]:
    return sorted(n for n in eqhazard.io.__all__ if n.startswith("read_") and n not in ("read_motion", "read_suite"))


def test_provenance_readers_require_explicit_tag():
    """Every public read_* of eqhazard.io except the HDF5 readers has a keyword-only ``provenance`` with no default."""
    names = _public_readers()
    assert names == ["read_at2", "read_cosmos", "read_mseed", "read_two_column"]
    for name in names:
        param = inspect.signature(getattr(eqhazard.io, name)).parameters.get("provenance")
        assert param is not None, name
        assert param.kind is inspect.Parameter.KEYWORD_ONLY, name
        assert param.default is inspect.Parameter.empty, name
        assert param.annotation in (Provenance, "Provenance"), name


LOW_RANK = [t for t in Provenance if rank(t) < rank(Provenance.SYNTHETIC_PHYSICS)]
HIGH_RANK = [t for t in Provenance if rank(t) >= rank(Provenance.SYNTHETIC_PHYSICS)]


def _stored_motion(tag: Provenance, source: str) -> Motion:
    base = registry.select(family="transform")[0].smoke_case()["provenance_propagation"].motion
    return dataclasses.replace(base, provenance=tag, source=source)


@pytest.mark.parametrize("tag", list(Provenance), ids=lambda t: t.name)
def test_provenance_guard_rejects_low_rank_tags(tag):
    """Tags below SYNTHETIC_PHYSICS are refused for every synthetic token, in any case; the others pass."""
    assert LOW_RANK
    assert HIGH_RANK
    for token in SYNTHETIC_TOKENS:
        for text in (f"header {token} text", f"header {token.upper()} text"):
            if tag in LOW_RANK:
                with pytest.raises(ValueError, match="synthetic-looking"):
                    reject_synthetic_looking([text], tag, source="unit")
            else:
                reject_synthetic_looking([text], tag, source="unit")
    reject_synthetic_looking(["a real record header"], tag, source="unit")


@pytest.mark.parametrize("tag", list(Provenance), ids=lambda t: t.name)
def test_provenance_hdf5_reader_applies_guard_to_stored_source(tag):
    """read_motion refuses a stored low-rank tag whose source reads 'analytic:'; high-rank tags round-trip."""
    motion = _stored_motion(tag, "analytic:hdf5-guard")
    with h5py.File(f"guard-{tag.name}", "w", driver="core", backing_store=False) as f:
        hdf5.write_motion(f, motion)
        if tag in LOW_RANK:
            with pytest.raises(ValueError, match="synthetic-looking"):
                hdf5.read_motion(f)
        else:
            assert hdf5.read_motion(f).provenance is tag


# ---------------------------------------------------------------------------------------------------------
# Phase 02 (contract phase-02, P02-C05 and P02-C07): intensity-measure invariants
# ---------------------------------------------------------------------------------------------------------
IM_PERIODS = (0.1, 0.5, 1.0, 2.0)
IM_DAMPING = 0.05
_STRICT_CHECKS = {"records": 0, "all_zero_pairs": 0, "strict": 0}


def test_every_registered_im_claims_linearity_and_shift():
    """P02-C07 guard: every ``registry.select(family="im")`` entry claims amplitude_linearity and time_shift_invariance.

    The selection raises ``EmptySelectionError`` when empty, equals the 8 keys of contract 2.9, and each entry yields a
    generated ``test_invariant`` case for both names, so "every registered IM" cannot pass vacuously.
    """
    entries = registry.select(family="im")
    assert sorted(e.metadata.key for e in entries) == sorted(IM_INVARIANTS)
    case_names = {(e.metadata.key, n) for e, n in CASES}
    for e in entries:
        for name in ("amplitude_linearity", "time_shift_invariance"):
            assert name in e.metadata.invariants, (e.metadata.key, name)
            assert (e.metadata.key, name) in case_names, (e.metadata.key, name)
    print(f"{len(entries)} im entries claim both invariants; {len(case_names)} generated cases in total")


@given(rec=synthetic_records(n_time=64), n_angles=st.sampled_from([4, 36, 180]))
def test_rotd100_ge_rotd50(rec, n_angles):
    """E15 (Boore 2010 RotD): RotD100 >= RotD50 exactly, and strictly for any pair that is not identically zero.

    RotD50 is the median of the angle peaks and RotD100 their maximum; the median is the mean of two values not above
    the maximum, so ``fl((x + y) / 2) <= max(x, y)`` and the exact inequality holds on every drawn record, all-zero
    ones included. Strict inequality (a sign condition through ``assert_positive``) is asserted only when the
    horizontal pair has a nonzero sample (one zero component gives peak_j = |cos theta_j| Sa_1, median < max for
    n_angles >= 2). No reference key (definitional; the quote test is reference_blocked).
    """
    from eqhazard.im.rotd import RotD

    out = RotD(kind="PSA", n_angles=n_angles)(rec, periods=jnp.asarray(IM_PERIODS), damping=IM_DAMPING)
    n_p = len(IM_PERIODS)
    v = np.asarray(out.values)
    rotd50, rotd100 = v[..., :n_p], v[..., n_p:]
    assert out.names[:n_p] == ("RotD50:PSA",) * n_p
    assert out.names[n_p:] == ("RotD100:PSA",) * n_p
    assert np.all(rotd100 >= rotd50)
    _STRICT_CHECKS["records"] += 1
    if np.any(np.asarray(rec.acc)[..., :2, : int(rec.n_valid)] != 0):
        assert_positive(rotd100 - rotd50, scale=float(np.max(rotd100)), label=f"RotD100 - RotD50 n_angles={n_angles}")
        _STRICT_CHECKS["strict"] += 1
    else:
        _STRICT_CHECKS["all_zero_pairs"] += 1


@pytest.mark.parametrize("n_angles", [2, 3, 4, 6, 10, 36, 90, 180])
@pytest.mark.parametrize("m", [0, 5, 13])
def test_rotd_linearly_polarized_equals_single_component(n_angles, m):
    """E15 / RU-2, RotD100 half: a1 = cos(phi) s, a2 = sin(phi) s with phi = m pi / n_angles on the angle grid.

    RotD100 (``RotD`` kind PSA) equals the single-component Sa of s from ``ResponseSpectrum`` and from
    ``sdof_peaks_np``. The RotD50 half (q50 Sa_s with q50 from the grid) is on hold until the contract verifier clears
    RU-2 (DECISIONS-02 item 3) and is not coded. No reference key.
    """
    import dataclasses

    from eqhazard.im.response_spectrum import ResponseSpectrum
    from eqhazard.im.rotd import RotD

    base = sine_burst(amplitude=1.0, frequency=2.0, cycles=3, dt=0.01, n=300, start=40)
    s = np.asarray(base.acc)[0]
    phi = m * np.pi / n_angles
    pair = dataclasses.replace(
        base, acc=jnp.asarray(np.stack([np.cos(phi) * s, np.sin(phi) * s])), components=("H1", "H2")
    )
    periods = jnp.asarray(IM_PERIODS)
    n_p = len(IM_PERIODS)
    rotd100 = np.asarray(RotD(kind="PSA", n_angles=n_angles)(pair, periods=periods, damping=IM_DAMPING).values)[n_p:]
    sa_rs = np.asarray(ResponseSpectrum(kinds=("PSA",))(base, periods=periods, damping=IM_DAMPING).values)
    sa_np = sdof_peaks_np(s, 300, 0.01, np.asarray(IM_PERIODS), np.asarray([IM_DAMPING]))["PSA"][:, 0]
    scale = float(np.max(sa_np))
    n_ops = 32 * 300 + 64 + 8
    for ref, name in ((sa_np, "sdof_peaks_np"), (sa_rs.reshape(-1), "ResponseSpectrum")):
        err = float(np.max(np.abs(rotd100 - ref)))
        assert_roundoff(err, scale=scale, n_ops=n_ops, dtype=np.float64, label=f"RotD100 vs {name} n={n_angles} m={m}")
    # non-vacuity: the RotD50 of this pair is strictly below Sa_s (RU-2), so equating RotD50 to Sa_s would fail
    rotd50 = np.asarray(RotD(kind="PSA", n_angles=n_angles)(pair, periods=periods, damping=IM_DAMPING).values)[:n_p]
    assert np.all(rotd50 < sa_np)
