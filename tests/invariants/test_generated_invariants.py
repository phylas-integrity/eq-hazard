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
    other_cases = [
        (e, n)
        for e, n in CASES
        if e.metadata.family not in ("transform", "im") and not e.metadata.key.startswith("source.")
    ]
    assert {e.metadata.family for e, _ in other_cases} <= {"gmm", "correlation", "stochastic"}
    assert len(CASES) == len(transform_cases) + len(im_cases) + len(source_cases) + len(other_cases)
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
# Files that rebuild only non-Motion dataclasses (rupture, site and IM contexts) with ``dataclasses.replace(**fields)``.
# The ``**`` rule is lifted for them only while the file never mentions ``Motion`` at all.
NON_MOTION_REPLACE_FILES = frozenset({"gmm/base.py"})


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
    motion_free = path in NON_MOTION_REPLACE_FILES and not _mentions_motion(tree)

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
            _check_call(node, al, add, forwarded, motion_free)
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


def _mentions_motion(tree: ast.AST) -> bool:
    """Return True when the code (not docstrings or comments) names ``Motion`` as an identifier, attribute or import."""
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id == "Motion":
            return True
        if isinstance(n, ast.Attribute) and n.attr == "Motion":
            return True
        if isinstance(n, ast.alias) and n.name.split(".")[-1] == "Motion":
            return True
    return False


def _check_call(node: ast.Call, al: _Aliases, add, forwarded: set[int], motion_free: bool = False) -> None:
    """Apply the call-site rules: field values, positional field, setattr, tree_at, class lookup by string."""
    func_name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
    for kw in node.keywords:
        if kw.arg == FIELD and id(kw.value) not in forwarded and not al.is_derive_call(kw.value):
            add(kw.value, "provenance argument is not a call of combine or after_scaling")
        if kw.arg is None and (al.is_motion(node.func) or (func_name in ("replace", "create") and not motion_free)):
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


# ----------------------------------------------------------------------------------------------------------
# Phase 03 sigma tests (contract phase-03 5.5, P03-C05). Selected by ``-k sigma``. No reference key is read
# here; marks come from ``tests/invariants/conftest.py``.
# ----------------------------------------------------------------------------------------------------------
GMM_ENTRIES = registry.select(family="gmm")


class _SumSigmaModel:
    """Wrap a GMM and return ``sigma = tau + phi`` instead of ``sqrt(tau^2 + phi^2)`` (the wrong assembly)."""

    def __init__(self, model):
        self._model = model

    def predict(self, rupture, site, im):
        p = self._model.predict(rupture, site, im)
        return dataclasses.replace(p, sigma=p.tau + p.phi)


@pytest.mark.parametrize("entry", GMM_ENTRIES, ids=lambda e: e.metadata.key)
def test_sigma_checker_rejects_wrong_assembly(entry):
    """``check_sigma_decomposition`` passes the model and fails ``sigma = tau + phi`` on the smoke grid (S3).

    Law: sigma^2 = tau^2 + phi^2 (S3); the wrong assembly violates it by 2 tau phi, far above round-off.
    No reference key.
    """
    from eqhazard.testing.invariants import check_sigma_decomposition
    from eqhazard.testing.tolerances import ToleranceError

    case = entry.smoke_case()["sigma_decomposition"]
    assert check_sigma_decomposition(entry, case)["max_abs_defect"] >= 0.0
    wrong = dataclasses.replace(entry, factory=lambda: _SumSigmaModel(entry.factory()))
    pred = entry.factory().predict(case.rupture, case.site, case.im)
    if float(jnp.max(jnp.abs(pred.tau))) == 0.0:
        # I14 publishes only the total SE (tau = 0, phi = SE): tau + phi equals sqrt(tau^2 + phi^2), so the wrong
        # assembly is not detectable by construction. Assert that this is the reason (not a silent pass).
        assert bool(jnp.all(pred.sigma == pred.phi))
        check_sigma_decomposition(wrong, case)
        return
    with pytest.raises(ToleranceError):
        check_sigma_decomposition(wrong, case)


def _validity_cases():
    """Return ``(entry, item, side)`` triples for every GMM entry; an entry without validity gives one failing case."""
    cases = []
    for entry in GMM_ENTRIES:
        if not entry.metadata.validity:
            cases.append((entry, None, "lo"))
            continue
        cases.extend(
            (entry, item, side)
            for item in entry.metadata.validity
            for side in ("lo", "hi")
            if np.isfinite(getattr(item, side))
        )
    return cases


_VALIDITY_FIELD = {
    "magnitude": ("rupture", "magnitude"),
    "rrup": ("rupture", "rrup"),
    "rjb": ("rupture", "rjb"),
    "vs30": ("site", "vs30"),
    "period": ("im", "periods"),
}


def _with_value(case, name, value):
    """Return the GMM case with every element of the input ``name`` set to ``value``."""
    owner, field = _VALIDITY_FIELD[name]
    part = getattr(case, owner)
    arr = jnp.full_like(getattr(part, field), value)
    return dataclasses.replace(case, **{owner: dataclasses.replace(part, **{field: arr})})


@pytest.mark.parametrize(
    ("entry", "item", "side"),
    _validity_cases(),
    ids=lambda x: x.metadata.key if isinstance(x, ModelEntry) else getattr(x, "name", x),
)
def test_sigma_models_reject_out_of_range_static_inputs(entry, item, side):
    """Each validity bound: ``lo - d`` and ``hi + d`` raise ValueError naming the input, the bound itself does not.

    Law: R2, an input outside the validity row raises (static inputs: ValueError). ``d = 1e-6 max(hi - lo, |hi|)``
    (test design choice); an item with an infinite side is tested on its finite side only; an entry with empty
    validity fails. No reference key.
    """
    assert item is not None, f"{entry.metadata.key}: empty validity, the check would be vacuous"
    case = entry.smoke_case()["sigma_positive"]
    model = entry.factory()
    bound = getattr(item, side)
    span = max(item.hi - item.lo, abs(item.hi)) if np.isfinite(item.hi) else max(abs(item.lo), 1.0)
    d = 1e-6 * span
    outside = bound - d if side == "lo" else bound + d
    with pytest.raises(ValueError, match=item.name):
        model.predict(**_predict_args(_with_value(case, item.name, outside)))
    on_bound = model.predict(**_predict_args(_with_value(case, item.name, bound)))
    assert bool(jnp.all(jnp.isfinite(on_bound.mean_ln)))


def _predict_args(case):
    return {"rupture": case.rupture, "site": case.site, "im": case.im}


# ---------------------------------------------------------------------------------------------------------
# P08-C06: seed reproducibility of the stochastic generators (contract phase-08 section 4, P08-C06).
# ``test_invariant[stochastic.boore_point::seed_reproducibility]`` and ``[stochastic.rdk::...]`` are generated above
# from ``invariant_cases(registry.ALL)``. The tests below add the interpreter, chunk, key, hash, batch and tag checks.
# Reference key: none read (design parameters only). Every id contains both "seed_reproducibility" and "stochastic".
# ---------------------------------------------------------------------------------------------------------
_STOCHASTIC_KINDS = ("boore_point", "rdk")
_C06_SEED = 20081211  # base key of the stochastic reproducibility tests (test design)
_C06_BUILD = '''
import numpy as np
import jax
import jax.numpy as jnp


def make(kind):
    """Return (simulator, params, capacity) of a design configuration with chunk_size 256 (test design values)."""
    c = jnp.asarray
    if kind == "rdk":
        from eqhazard.stochastic.rdk.model import RDKParams, RDKSimulator

        values = {"arias": 0.4, "d595": 2.0, "t_mid": 2.0, "t0": 0.0, "f_mid": 3.0, "f_slope": -0.1, "zeta_f": 0.3}
        sim = RDKSimulator(dt=0.05, fractions=(0.1, 0.5, 0.9), max_lag=None, chunk_size=256)
        return sim, RDKParams(**{k: c(v) for k, v in values.items()}), 128
    from eqhazard.stochastic.boore_point import BooreParams, BoorePointSimulator
    from eqhazard.stochastic.duration_model import BooreDuration
    from eqhazard.stochastic.path import BoorePath, PiecewiseSpreading, power_law_q
    from eqhazard.stochastic.site_amp import DiminutionSite, unit_amplification
    from eqhazard.stochastic.source_spectrum import BruneSource
    from eqhazard.stochastic.windows import SaragoniHart

    source = BruneSource(*(c(v) for v in (3.0e18, 2.0e7, 3300.0, 2700.0, 0.55, 0.7, 1.9, 1.5, 5.3e6)))
    path = BoorePath(PiecewiseSpreading(c([40.0]), c([0.5]), c(1.5)), power_law_q(c(180.0), c(0.5), c(3500.0)))
    params = BooreParams(
        source=source,
        path=path,
        site=DiminutionSite(unit_amplification(jnp.result_type(float)), c(0.03), c(jnp.inf)),
        duration=BooreDuration(c(0.5), c([0.0]), c([0.0]), c(0.05)),
        window=SaragoniHart(c(0.2), c(0.05), c(0.5), c(0.01)),
        r_km=c(25.0),
    )
    sim = BoorePointSimulator(dt=0.02, components=("H1",), normalization="realization", chunk_size=256)
    return sim, params, 128
'''
_C06_CHILD = """
import hashlib, json, sys
import jax
jax.config.update("jax_enable_x64", True)
{build}
sim, params, cap = make({kind!r})
motion = sim.simulate(params, jax.random.key({seed}), n=514, capacity=cap)
print(json.dumps({{str(r): hashlib.sha256(np.asarray(motion.acc[r]).tobytes()).hexdigest() for r in (0, 7, 513)}}))
"""


def _c06_make(kind: str):
    """Return ``(sim, params, capacity)`` of the design configuration of ``kind`` (same source as the child's)."""
    ns: dict = {}
    exec(_C06_BUILD, ns)  # why: one source text for the parent and the fresh child interpreter
    return ns["make"](kind)


def _c06_register(sim, params, cap):
    from eqhazard.stochastic._config import ConfigStore

    store = ConfigStore()
    return store, store.register(sim.config(params, capacity=cap))


@pytest.mark.parametrize("kind", _STOCHASTIC_KINDS)
def test_seed_reproducibility_stochastic_fresh_interpreter(kind):
    """Records 0, 7 and 513 (chunk_size 256) generated in a child interpreter equal ``regenerate`` here (sha256)."""
    import json
    import subprocess
    import sys

    import jax

    script = _C06_CHILD.format(build=_C06_BUILD, kind=kind, seed=_C06_SEED)
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=500, check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    child = json.loads(proc.stdout.strip().splitlines()[-1])
    sim, params, cap = _c06_make(kind)
    store, digest = _c06_register(sim, params, cap)
    key = jax.random.key(_C06_SEED)
    import hashlib

    for r in (0, 7, 513):
        mine = hashlib.sha256(np.asarray(sim.regenerate(store, digest, key, r).acc).tobytes()).hexdigest()
        assert mine == child[str(r)], f"{kind} record {r}: parent {mine} != child {child[str(r)]}"
    print(f"{kind}: records 0, 7, 513 digests equal across interpreters")


@pytest.mark.parametrize("kind", _STOCHASTIC_KINDS)
def test_seed_reproducibility_stochastic_chunk_independent(kind):
    """``simulate(n=1024)`` record r equals ``regenerate`` bitwise; a batch of one agrees at round-off (logged)."""
    import jax

    from eqhazard.stochastic._config import record_key
    from eqhazard.testing.tolerances import assert_array_roundoff

    sim, params, cap = _c06_make(kind)
    store, digest = _c06_register(sim, params, cap)
    key = jax.random.key(_C06_SEED)
    full = sim.simulate(params, key, n=1024, capacity=cap)
    for r in (0, 255, 256, 1023):
        one = sim.regenerate(store, digest, key, r)
        np.testing.assert_array_equal(np.asarray(full.acc[r]), np.asarray(one.acc), err_msg=f"{kind} record {r}")
    if kind == "rdk":
        from eqhazard.stochastic.rdk.model import synthesize as rdk_synthesize

        def alone(r):
            keys = jax.vmap(lambda i: record_key(key, i, 0))(jnp.asarray([r]))
            return rdk_synthesize(params, sim.fractions, keys, capacity=cap, dt=sim.dt, max_lag=sim.max_lag)[0]

        n_ops = 4 * cap
    else:
        from eqhazard.stochastic.boore_point import synthesize

        def alone(r):
            keys = jax.vmap(lambda i: record_key(key, i, 0))(jnp.asarray([r]))
            return synthesize(params, keys, capacity=cap, dt=sim.dt, normalization=sim.normalization)[0]

        n_ops = 4 * cap
    for r in (0, 256, 1023):
        ref = np.asarray(full.acc[r, 0])
        got = np.asarray(alone(r))
        print(f"{kind} record {r}: batch-of-one vs chunk max |diff| = {np.max(np.abs(got - ref)):.3e} (not bitwise)")
        assert_array_roundoff(
            got, ref, n_ops=n_ops, dtype=np.float64, label=f"{kind} batch of one vs chunk, record {r}"
        )


def _reordered(obj):
    """Return ``obj`` with every dict rebuilt in reversed insertion order (recursively)."""
    if isinstance(obj, dict):
        return {k: _reordered(obj[k]) for k in reversed(list(obj))}
    if isinstance(obj, list):
        return [_reordered(v) for v in obj]
    return obj


@pytest.mark.parametrize("kind", _STOCHASTIC_KINDS)
def test_seed_reproducibility_stochastic_key_and_hash_sensitivity(kind):
    """Another base key changes over 99 % of samples; one ulp in any params leaf changes the hash; order does not."""
    import jax

    from eqhazard.stochastic._config import config_hash

    sim, params, cap = _c06_make(kind)
    a = np.asarray(sim.simulate(params, jax.random.key(_C06_SEED), n=8, capacity=cap).acc)
    b = np.asarray(sim.simulate(params, jax.random.key(_C06_SEED + 1), n=8, capacity=cap).acc)
    changed = float(np.mean(a != b))
    print(f"{kind}: fraction of samples changed by another base key = {changed:.6f}")
    assert changed > 0.99
    cfg = sim.config(params, capacity=cap)
    base = config_hash(cfg)
    assert config_hash(_reordered(cfg)) == base
    leaves, treedef = jax.tree_util.tree_flatten(params)
    assert leaves
    for i, leaf in enumerate(leaves):
        moved = np.array(leaf, dtype=np.float64)
        flat = moved.reshape(-1)
        up = np.nextafter(flat[0], np.inf)
        flat[0] = up if up != flat[0] else np.nextafter(flat[0], -np.inf)  # an infinite leaf (f_max) moves down one ulp
        new = jax.tree_util.tree_unflatten(treedef, [*leaves[:i], jnp.asarray(moved), *leaves[i + 1 :]])
        assert config_hash(sim.config(new, capacity=cap)) != base, f"{kind}: leaf {i} one ulp did not change the hash"
    print(f"{kind}: {len(leaves)} leaves, each moved by one ulp, each changes the hash")


def _c06_batch(kind: str, out_dir):
    """Write a 3-chunk batch (12 records, chunk 4) of ``kind`` and return (sim, params, cap, key, store, digest)."""
    import dataclasses as dc

    import jax

    from eqhazard.stochastic import batch as B

    sim, params, cap = _c06_make(kind)
    sim = _with_chunk(sim, 4)
    store, digest = _c06_register(sim, params, cap)
    key = jax.random.key(_C06_SEED)
    full = sim.simulate(params, key, n=12, capacity=cap)

    def generator(i: int):
        s = slice(4 * i, 4 * i + 4)
        return dc.replace(full, acc=full.acc[s], n_valid=full.n_valid[s], scale_factor=full.scale_factor[s])

    spec = B.BatchSpec(
        model_key=f"stochastic.{kind}",
        config=sim.config(params, capacity=cap),
        base_key_data=tuple(int(v) for v in np.asarray(jax.random.key_data(key)).ravel()),
        key_impl=str(jax.random.key_impl(key)),
        n_total=12,
        chunk_size=4,
        memory_ceiling_bytes=1 << 30,
        baseline_bytes=0,
    )
    B.run_batch(spec, generator, out_dir)
    return sim, params, cap, key, store, digest


def _with_chunk(sim, chunk_size: int):
    """Return ``sim`` with ``chunk_size`` replaced (static field of an equinox module)."""
    cls = type(sim)
    kwargs = {f.name: getattr(sim, f.name) for f in dataclasses.fields(sim)}
    kwargs["chunk_size"] = chunk_size
    return cls(**kwargs)


@pytest.mark.parametrize("kind", _STOCHASTIC_KINDS)
def test_seed_reproducibility_stochastic_batch_roundtrip(kind, tmp_path):
    """A 3-chunk batch read back with ``read_record`` equals ``regenerate`` bitwise, tagged SYNTHETIC_STOCHASTIC."""
    from eqhazard.stochastic import batch as B

    out = tmp_path / "batch"
    sim, _, _, key, store, digest = _c06_batch(kind, out)
    for r in range(12):
        stored = B.read_record(out, r)
        again = sim.regenerate(store, digest, key, r)
        np.testing.assert_array_equal(np.asarray(stored.acc), np.asarray(again.acc), err_msg=f"{kind} record {r}")
        assert stored.provenance is Provenance.SYNTHETIC_STOCHASTIC
        assert stored.config_hash == digest


@pytest.mark.parametrize("kind", _STOCHASTIC_KINDS)
def test_seed_reproducibility_stochastic_outputs_tagged_motions(kind, tmp_path):
    """Every Motion from ``simulate``, ``regenerate``, ``read_record`` and the smoke case is SYNTHETIC_STOCHASTIC."""
    import jax

    from eqhazard.stochastic import batch as B

    out = tmp_path / "batch"
    sim, params, cap, key, store, digest = _c06_batch(kind, out)
    assert sim.simulate(params, key, n=3, capacity=cap).provenance is Provenance.SYNTHETIC_STOCHASTIC
    assert sim.regenerate(store, digest, key, 5).provenance is Provenance.SYNTHETIC_STOCHASTIC
    assert B.read_record(out, 11).provenance is Provenance.SYNTHETIC_STOCHASTIC
    entry = next(e for e in registry.ALL if e.metadata.key == f"stochastic.{kind}")
    case = entry.smoke_case()["seed_reproducibility"]
    assert case.generate(case.config_hash, jax.random.key(1)).provenance is Provenance.SYNTHETIC_STOCHASTIC


_TAG_MEMBER_OK = "SYNTHETIC_STOCHASTIC"


def _dotted(node: ast.AST, names: dict[str, str]) -> str | None:
    """Return the dotted name of a ``Name``/``Attribute`` chain with its root resolved through the import map."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    root = names.get(node.id, node.id)
    return ".".join([root, *reversed(parts)])


def _is_constant_expr(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) or (
        isinstance(node, ast.UnaryOp | ast.BinOp)
        and all(_is_constant_expr(c) for c in ast.iter_child_nodes(node) if isinstance(c, ast.expr))
    )


def scan_stochastic_source(source: str, path: str) -> list[Violation]:
    """Return the P08-C06 findings in ``source``: tags other than SYNTHETIC_STOCHASTIC, nondeterministic or fixed seeds.

    Rules (aliases resolved through the imports): a ``Provenance`` member other than ``SYNTHETIC_STOCHASTIC`` (by
    attribute or ``getattr`` string); a string constant equal to another tag name; ``numpy.random`` and the standard
    ``random`` module (import or use, ``default_rng`` included); a ``jax.random.key`` or ``PRNGKey`` call (also
    ``prng_key``) whose first argument is a constant expression.
    """
    tree = ast.parse(source)
    names: dict[str, str] = {}
    found: list[Violation] = []

    def add(node: ast.AST, rule: str) -> None:
        found.append(Violation(path, getattr(node, "lineno", 0), rule))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names[(a.asname or a.name).split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                if a.name == "random" or a.name.startswith("numpy.random"):
                    add(node, f"import of {a.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                names[a.asname or a.name] = f"{node.module}.{a.name}"
            if node.module == "random" or node.module.startswith("numpy.random"):
                add(node, f"import from {node.module}")
            if node.module == "numpy" and any(a.name == "random" for a in node.names):
                add(node, "import of numpy.random")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            full = _dotted(node, names) or ""
            on_class = full.split(".")[-2:-1] == [CLASS_NAME]
            if on_class and node.attr in TAG_NAMES and node.attr != _TAG_MEMBER_OK:
                add(node, f"Provenance member {node.attr}")
            if full.startswith(("numpy.random", "random.")) or full == "random":
                add(node, f"use of {full}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in TAG_NAMES and node.value != _TAG_MEMBER_OK:
                add(node, f"string constant equal to the tag name {node.value}")
        elif isinstance(node, ast.Call):
            full = _dotted(node.func, names) or ""
            seeded = full in ("jax.random.key", "jax.random.PRNGKey", "jax.random.prng_key")
            if seeded and node.args and _is_constant_expr(node.args[0]):
                add(node, f"{full} called with a constant argument")
    return sorted(found, key=lambda v: v.line)


def test_seed_reproducibility_stochastic_scanner_self_test():
    """The C06 scanner flags each forbidden form on snippets (lesson 7) and passes a clean one."""
    bad = {
        "other tag member": "from eqhazard.motion.provenance import Provenance\nx = Provenance.MEASURED\n",
        "aliased tag member": "from eqhazard.motion.provenance import Provenance as P\nx = P.MEASURED\n",
        "tag name string": "x = 'MEASURED'\n",
        "numpy.random": "import numpy as np\nx = np.random.normal()\n",
        "default_rng": "import numpy as np\nr = np.random.default_rng(1)\n",
        "from numpy.random": "from numpy.random import default_rng\n",
        "random module": "import random\nx = random.random()\n",
        "from random": "from random import randint\n",
        "constant key": "import jax\nk = jax.random.key(0)\n",
        "constant PRNGKey": "import jax\nk = jax.random.PRNGKey(3)\n",
        "aliased constant key": "from jax import random as jr\nk = jr.key(7)\n",
        "constant expression key": "import jax\nk = jax.random.key(2 * 3)\n",
    }
    for label, src in bad.items():
        assert scan_stochastic_source(src, "snippet.py"), f"scanner missed: {label}"
    clean = (
        "import jax\nfrom eqhazard.motion.provenance import Provenance\n"
        "tag = Provenance.SYNTHETIC_STOCHASTIC\n\ndef f(seed):\n    return jax.random.key(seed)\n"
    )
    assert scan_stochastic_source(clean, "snippet.py") == []


def test_seed_reproducibility_stochastic_sources_use_one_tag_and_no_hidden_randomness():
    """AST scan of ``src/eqhazard/stochastic/**/*.py``: one tag, no numpy.random / random, no constant-seeded keys."""
    root = pathlib.Path(eqhazard.__file__).parent / "stochastic"
    files = sorted(root.rglob("*.py"))
    assert len(files) >= 12
    findings: list[Violation] = []
    for f in files:
        findings.extend(scan_stochastic_source(f.read_text(encoding="utf-8"), f.relative_to(root.parent).as_posix()))
    print(f"scanned {len(files)} files, {len(findings)} findings")
    assert not findings, "\n".join(str(v) for v in findings)
