#!/usr/bin/env python3
"""Integrity manifest for human-owned harness files (KICKOFF A12b, layer 2). Human-run.

``--update`` writes ``docs/decisions/protected.sha256`` (``<sha256>  <path>`` per line, sorted) for every
human-owned file that exists; files that do not exist yet are skipped. ``--check`` exits 1 if the manifest
is missing, if a file's hash differs, if a file listed in the manifest is gone, or if a human-owned file
that exists has no manifest entry. Hashes are taken over the file with CRLF normalized to LF, so a
Windows checkout with autocrlf does not trip the check.

Only the human runs ``--update``; an agent that edits a protected file makes ``--check`` fail.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = pathlib.Path("docs/decisions/protected.sha256")

SCRIPTS = ("gate.py", "guard_tests.py", "license_gate.py", "write_table.py", "regen_golden.py", "protect_manifest.py", "export_public.sh")
FIXED = (
    ".claude/settings.json",
    "src/eqhazard/testing/tolerances.py",
    "docs/decisions/tolerances.md",
    "docs/decisions/gates.md",
    "docs/decisions/harness.md",
    ".pre-commit-config.yaml",
    "init.sh",
    ".gitattributes",
    "CLAUDE.md",
)
TREES = (".claude/hooks", ".claude/agents", ".claude/skills", ".claude/rules")
SKIP_NAMES = {"__pycache__", ".DS_Store", "Thumbs.db"}


def protected_files(root: pathlib.Path) -> list[str]:
    """Return the sorted POSIX paths of human-owned files that exist under ``root``."""
    found: set[str] = set()
    for rel in (*FIXED, *(f"scripts/{s}" for s in SCRIPTS)):
        if (root / rel).is_file():
            found.add(rel)
    for tree in TREES:
        base = root / tree
        if base.is_dir():
            found.update(
                p.relative_to(root).as_posix()
                for p in base.rglob("*")
                if p.is_file() and not (set(p.parts) & SKIP_NAMES) and p.suffix != ".pyc"
            )
    found.update(p.name for p in root.glob("KICKOFF*.md") if p.is_file())
    return sorted(found)


def digest(path: pathlib.Path) -> str:
    """sha256 of the file with CRLF normalized to LF."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_manifest(root: pathlib.Path) -> dict[str, str] | None:
    """Parse the manifest into {path: sha256}; None when it does not exist."""
    path = root / MANIFEST
    if not path.is_file():
        return None
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            sha, _, rel = line.partition("  ")
            out[rel.strip()] = sha.strip()
    return out


def update(root: pathlib.Path) -> int:
    """Write the manifest for every existing human-owned file."""
    files = protected_files(root)
    text = "".join(f"{digest(root / rel)}  {rel}\n" for rel in files)
    (root / MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {MANIFEST.as_posix()} with {len(files)} files")
    return 0


def check(root: pathlib.Path) -> int:
    """Compare the working tree with the manifest; return 1 on any discrepancy."""
    manifest = read_manifest(root)
    if manifest is None:
        print(f"protect_manifest: {MANIFEST.as_posix()} is missing; the human runs --update", file=sys.stderr)
        return 1
    problems: list[str] = []
    for rel, sha in manifest.items():
        path = root / rel
        if not path.is_file():
            problems.append(f"missing: {rel} is in the manifest but gone from the tree")
        elif digest(path) != sha:
            problems.append(f"modified: {rel}")
    problems += [
        f"unlisted: {rel} is human-owned and exists but has no manifest entry"
        for rel in protected_files(root)
        if rel not in manifest
    ]
    for p in problems:
        print(f"protect_manifest: {p}", file=sys.stderr)
    if problems:
        print(
            "protect_manifest: FAIL; protected files change only by a human act followed by --update", file=sys.stderr
        )
        return 1
    print(f"protect_manifest: ok ({len(manifest)} files)")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--update", action="store_true", help="rewrite the manifest (human only)")
    g.add_argument("--check", action="store_true", help="exit 1 on any mismatch")
    p.add_argument("--root", type=pathlib.Path, default=ROOT, help="repository root (tests use a temporary tree)")
    a = p.parse_args(argv)
    return update(a.root) if a.update else check(a.root)


if __name__ == "__main__":
    sys.exit(main())
