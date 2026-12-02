#!/usr/bin/env python3
"""License gate (KICKOFF A17): no GPL, AGPL or LGPL package, and no missing license, in the default closure.

The default dependency closure is resolved from ``uv.lock`` starting at the root package, following
``dependencies`` only (no extras, no dependency groups). Entries whose environment marker is false on
this interpreter are skipped, so packages that exist only on other platforms are checked by CI on
those platforms. The license of each package comes from installed metadata (``importlib.metadata``:
``License-Expression``, ``License``, ``Classifier: License ::``), falling back to any ``license``
field in the lock entry (uv.lock normally carries none, so a package that is not installed has a
missing license and fails the gate).

Exit status: 0 clean, 1 on any copyleft or missing license in the default closure.

Usage::

    uv run python scripts/license_gate.py              # check the default closure
    uv run python scripts/license_gate.py --all        # also dev group and extras, writes THIRD_PARTY_LICENSES.md
    uv run python scripts/license_gate.py --self-test  # inject a fake AGPL package, expect detection
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import pathlib
import re
import sys
import tempfile
import tomllib
from collections.abc import Callable
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOCK = ROOT / "uv.lock"
OUT = ROOT / "THIRD_PARTY_LICENSES.md"

COPYLEFT = re.compile(
    r"(?<![a-z])(agpl|lgpl|gpl)(?:v\d|(?![a-z]))|general\s+public\s+licen[sc]e|gnu\s+(lesser|affero)",
    re.IGNORECASE,
)
MISSING_WORDS = {"", "unknown", "none", "n/a", "not specified"}
MAX_SHOWN = 100
SHORT = 200


@dataclass(frozen=True)
class Finding:
    """One package of a closure with its resolved license text and verdict."""

    name: str
    version: str
    license: str
    problem: str  # "" when acceptable, else "copyleft" or "missing"
    note: str = ""


def norm(name: str) -> str:
    """PEP 503 normalized package name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def load_lock(path: pathlib.Path) -> dict:
    """Parse a uv.lock file."""
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _marker_ok(marker: str | None) -> bool:
    if not marker:
        return True
    try:
        from packaging.markers import Marker

        return Marker(marker).evaluate({"extra": ""})
    except ImportError:  # conservative: include everything when packaging is unavailable
        return True


def _index(lock: dict) -> dict[str, list[dict]]:
    idx: dict[str, list[dict]] = {}
    for pkg in lock.get("package", []):
        idx.setdefault(norm(pkg["name"]), []).append(pkg)
    return idx


def _resolve(idx: dict[str, list[dict]], ref: dict) -> dict | None:
    cands = idx.get(norm(ref["name"]), [])
    if "version" in ref:
        cands = [c for c in cands if c.get("version") == ref["version"]] or cands
    return cands[0] if cands else None


def closure(lock: dict, roots: list[dict]) -> list[dict]:
    """Return the lock entries reachable from dependency references ``roots`` (markers evaluated)."""
    idx = _index(lock)
    seen: dict[tuple[str, str], dict] = {}
    stack = [r for r in roots if _marker_ok(r.get("marker"))]
    while stack:
        pkg = _resolve(idx, stack.pop())
        if pkg is None:
            continue
        key = (norm(pkg["name"]), pkg.get("version", ""))
        if key in seen:
            continue
        seen[key] = pkg
        stack.extend(d for d in pkg.get("dependencies", []) if _marker_ok(d.get("marker")))
    return sorted(seen.values(), key=lambda p: (norm(p["name"]), p.get("version", "")))


def root_package(lock: dict) -> dict:
    """Return the editable root package (the project itself)."""
    for pkg in lock["package"]:
        src = pkg.get("source", {})
        if "editable" in src or "virtual" in src:
            return pkg
    raise SystemExit("license_gate: no root package (editable or virtual source) in uv.lock")


def resolve_sets(lock: dict) -> dict[str, list[dict]]:
    """Map set name to closure: ``default``, ``dev`` (dependency groups) and ``extra:<name>``."""
    root = root_package(lock)
    out = {"default": closure(lock, root.get("dependencies", []))}
    for group, refs in root.get("dev-dependencies", {}).items():
        out[f"group:{group}"] = closure(lock, refs)
    for extra, refs in root.get("optional-dependencies", {}).items():
        out[f"extra:{extra}"] = closure(lock, refs)
    return out


def installed_license(name: str) -> tuple[str, str] | None:
    """Return (declared license, long license text) for an installed distribution, or None if not installed.

    The declared license is ``License-Expression``, the ``License ::`` classifiers and a short ``License``
    field. A ``License`` field longer than ``SHORT`` characters is a bundled license text (wheels that ship
    third-party libraries put every notice there); it is the declared license only when nothing else is
    declared, and is otherwise reported as a note, never silently dropped.
    """
    try:
        meta = md.distribution(name).metadata
    except md.PackageNotFoundError:
        return None
    parts: list[str] = []
    expr = meta.get("License-Expression")
    if expr:
        parts.append(expr)
    long_text = ""
    lic = (meta.get("License") or "").strip()
    if len(lic) > SHORT:
        long_text = lic
    elif lic:
        parts.append(lic)
    parts.extend(c.split("::", 1)[1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::"))
    declared = " | ".join(p for p in parts if p.strip().lower() not in MISSING_WORDS)
    if not declared and long_text:
        declared = long_text[:SHORT]
    return declared, long_text


LicenseLookup = Callable[[dict], "str | tuple[str, str] | None"]


def default_lookup(pkg: dict) -> tuple[str, str] | str | None:
    """Installed metadata first, then a ``license`` field in the lock entry."""
    found = installed_license(pkg["name"])
    if found and found[0]:
        return found
    lock_lic = pkg.get("license")
    if isinstance(lock_lic, dict):
        lock_lic = lock_lic.get("text") or lock_lic.get("expression")
    return lock_lic or (found[0] if found else None)


def assess(pkgs: list[dict], lookup: LicenseLookup = default_lookup) -> list[Finding]:
    """Classify every package: acceptable, copyleft or missing."""
    out = []
    for pkg in pkgs:
        res = lookup(pkg)
        text, blob = res if isinstance(res, tuple) else (res, "")
        one_line = " ".join((text or "").split())
        shown = one_line if len(one_line) <= MAX_SHOWN else one_line[:MAX_SHOWN] + "..."
        note = ""
        if not one_line or one_line.lower() in MISSING_WORDS:
            problem = "missing"
            shown = "(not installed)" if res is None else "(none)"
        elif COPYLEFT.search(one_line):
            problem = "copyleft"
        else:
            problem = ""
            if blob and COPYLEFT.search(blob):
                note = "bundled license text mentions GPL-family licenses; declared license is clean"
        out.append(Finding(pkg["name"], pkg.get("version", "?"), shown, problem, note))
    return out


def run(lock_path: pathlib.Path, lookup: LicenseLookup = default_lookup, *, all_sets: bool = False) -> int:
    """Check ``lock_path``; return the exit status. With ``all_sets`` also report groups and extras."""
    lock = load_lock(lock_path)
    sets = resolve_sets(lock)
    default = assess(sets["default"], lookup)
    bad = [f for f in default if f.problem]
    for f in bad:
        print(f"FAIL {f.problem}: {f.name} {f.version}: {f.license}", file=sys.stderr)
    for f in default:
        if f.note:
            print(f"NOTE {f.name} {f.version}: {f.note}")
    print(f"license_gate: default closure {len(default)} packages, {len(bad)} offending")
    if all_sets:
        report = {"default": default}
        for name, pkgs in sets.items():
            if name == "default":
                continue
            found = assess(pkgs, lookup)
            report[name] = found
            for f in found:
                if f.problem:
                    print(f"INFO {name}: {f.problem}: {f.name} {f.version}: {f.license}")
            print(f"license_gate: {name}: {len(found)} packages, {sum(1 for f in found if f.problem)} flagged (info)")
        OUT.write_text(render(report), encoding="utf-8", newline="\n")
        print(f"wrote {OUT.name}")
    return 1 if bad else 0


def render(report: dict[str, list[Finding]]) -> str:
    """Markdown for THIRD_PARTY_LICENSES.md."""
    lines = [
        "# Third-party licenses",
        "",
        "Generated by `scripts/license_gate.py --all`.",
        "The default closure is what ships; groups and extras are informational.",
        "Markers are evaluated for the platform that ran the script.",
        "",
    ]
    for name, found in report.items():
        lines += [f"## {name}", "", "| package | version | license | flag |", "| --- | --- | --- | --- |"]
        for f in found:
            flag = (f.problem or "ok") + (f" ({f.note})" if f.note else "")
            lines.append(f"| {f.name} | {f.version} | {f.license.replace('|', '/')} | {flag} |")
        lines.append("")
    return "\n".join(lines)


def self_test() -> int:
    """Build a fake closure holding an AGPL package and a missing-license package; expect exit 1, then a clean one."""
    fake_lock = (
        'version = 1\n[[package]]\nname = "proj"\nversion = "0"\nsource = { editable = "." }\n'
        'dependencies = [{ name = "good-pkg" }, { name = "evil-pkg" }]\n'
        '[[package]]\nname = "good-pkg"\nversion = "1.0"\nsource = { registry = "x" }\n'
        '[[package]]\nname = "evil-pkg"\nversion = "2.0"\nsource = { registry = "x" }\n'
    )
    licenses = {"good-pkg": "MIT", "evil-pkg": "GNU Affero General Public License v3 (AGPLv3)"}

    def lookup(pkg: dict) -> str | None:
        return licenses.get(pkg["name"])

    with tempfile.TemporaryDirectory() as td:
        path = pathlib.Path(td) / "uv.lock"
        path.write_text(fake_lock, encoding="utf-8")
        if run(path, lookup) != 1:
            print("self-test FAILED: injected AGPL package not detected", file=sys.stderr)
            return 1
        licenses.pop("evil-pkg")
        if run(path, lookup) != 1:
            print("self-test FAILED: missing license not detected", file=sys.stderr)
            return 1
        licenses["evil-pkg"] = "Apache-2.0"
        if run(path, lookup) != 0:
            print("self-test FAILED: clean closure rejected", file=sys.stderr)
            return 1
    print("self-test ok: AGPL and missing license detected, clean closure accepted")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--all", action="store_true", help="also report dev group and extras; write THIRD_PARTY_LICENSES.md")
    p.add_argument("--self-test", action="store_true", help="inject a fake AGPL package and expect exit 1")
    p.add_argument("--lock", type=pathlib.Path, default=LOCK)
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    return run(a.lock, all_sets=a.all)


if __name__ == "__main__":
    sys.exit(main())
