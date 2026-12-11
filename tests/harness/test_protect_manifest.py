"""Integrity manifest and Bash write guard (criterion P00-C16; KICKOFF A12b).

scripts/protect_manifest.py --check must fail when any human-owned file is modified, removed or added
without a manifest entry. .claude/hooks/protect-bash.sh must exit 2 on write commands that target
protected paths and 0 on the sanctioned gate, write_table, regen_golden and ordinary commands, with the
real jq and with a jq shim that appends CR to each output line, and must fail closed without jq.
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest
from _bash import find_bash

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "protect_manifest.py"
HOOK = ROOT / ".claude" / "hooks" / "protect-bash.sh"
BASH = find_bash()
REAL_JQ = shutil.which("jq")

TREE = {
    ".claude/settings.json": "{}\n",
    ".claude/hooks/protect-paths.sh": "#!/usr/bin/env bash\nexit 0\n",
    ".claude/agents/worker.md": "worker\n",
    ".claude/skills/gate/SKILL.md": "gate\n",
    ".claude/rules/jax.md": "jax\n",
    "scripts/gate.py": "print(1)\n",
    "scripts/license_gate.py": "print(2)\n",
    "scripts/regen_golden.py": "print(3)\n",
    "src/eqhazard/testing/tolerances.py": "TOL = 1\n",
    "docs/decisions/tolerances.md": "tol\n",
    "docs/decisions/gates.md": "gates\n",
    "init.sh": "echo init\n",
    ".gitattributes": "* text=auto\n",
    "CLAUDE.md": "claude\n",
    "KICKOFF.md": "kickoff\n",
    "KICKOFF_FULL.md": "kickoff full\n",
}


def _run(root: pathlib.Path, *args: str):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args, "--root", str(root)], capture_output=True, text=True, check=False
    )


@pytest.fixture
def tree(tmp_path):
    """Build a throwaway root holding some human-owned files and some ordinary ones."""
    for rel, text in TREE.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8", newline="\n")
    (tmp_path / "src" / "eqhazard" / "core").mkdir(parents=True)
    (tmp_path / "src" / "eqhazard" / "core" / "x.py").write_text("x = 1\n", encoding="utf-8")
    return tmp_path


def test_check_without_manifest_fails(tree):
    """No manifest means nothing is protected, which is a failure."""
    r = _run(tree, "--check")
    assert r.returncode == 1
    assert "protected.sha256 is missing" in r.stderr


def test_update_then_check_passes_and_lists_human_owned_files_only(tree):
    """--update hashes every human-owned file that exists; ordinary source is not listed."""
    assert _run(tree, "--update").returncode == 0
    manifest = (tree / "docs" / "decisions" / "protected.sha256").read_text(encoding="utf-8")
    listed = {line.split("  ", 1)[1] for line in manifest.splitlines()}
    assert listed == set(TREE)
    assert _run(tree, "--check").returncode == 0


@pytest.mark.parametrize("rel", sorted(TREE))
def test_modified_protected_file_fails_check(tree, rel):
    """Changing any single human-owned file makes --check exit 1 and name the file."""
    _run(tree, "--update")
    with (tree / rel).open("a", encoding="utf-8", newline="\n") as fh:
        fh.write("# tampered\n")
    r = _run(tree, "--check")
    assert r.returncode == 1
    assert f"modified: {rel}" in r.stderr


def test_removed_listed_file_fails_check(tree):
    """A file that was in the manifest and is now gone fails --check."""
    _run(tree, "--update")
    (tree / "scripts" / "gate.py").unlink()
    r = _run(tree, "--check")
    assert r.returncode == 1
    assert "missing: scripts/gate.py" in r.stderr


def test_new_human_owned_file_without_entry_fails_check(tree):
    """A human-owned file that exists but is not in the manifest fails --check."""
    _run(tree, "--update")
    (tree / ".claude" / "hooks" / "protect-bash.sh").write_text("exit 0\n", encoding="utf-8")
    r = _run(tree, "--check")
    assert r.returncode == 1
    assert "unlisted: .claude/hooks/protect-bash.sh" in r.stderr


def test_files_that_do_not_exist_yet_are_skipped_and_ordinary_edits_pass(tree):
    """Absent protected files are skipped by --update; editing ordinary source does not trip --check."""
    assert not (tree / "scripts" / "write_table.py").exists()
    _run(tree, "--update")
    assert "write_table.py" not in (tree / "docs" / "decisions" / "protected.sha256").read_text(encoding="utf-8")
    (tree / "src" / "eqhazard" / "core" / "x.py").write_text("x = 2\n", encoding="utf-8")
    assert _run(tree, "--check").returncode == 0


def test_crlf_checkout_does_not_trip_check(tree):
    """A CRLF working-tree copy hashes like the LF original."""
    _run(tree, "--update")
    f = tree / "CLAUDE.md"
    f.write_bytes(f.read_bytes().replace(b"\n", b"\r\n"))
    assert _run(tree, "--check").returncode == 0


# ------------------------------------------------------------------ protect-bash.sh


def _posix(p: str | pathlib.Path) -> str:
    return str(p).replace("\\", "/")


def _base_path() -> list[str]:
    bdir = pathlib.Path(BASH).parent
    extra = [str(bdir)]
    usr = bdir.parent / "usr" / "bin"
    if usr.is_dir():
        extra.append(str(usr))
    return extra + os.environ.get("PATH", "").split(os.pathsep)


@pytest.fixture(scope="module")
def crlf_jq(tmp_path_factory):
    """Directory holding a jq shim that appends CR to each output line."""
    assert REAL_JQ, "jq must be on PATH for the hook tests"
    d = tmp_path_factory.mktemp("crlf")
    shim = d / "jq"
    shim.write_text(f'#!/usr/bin/env bash\n"{_posix(REAL_JQ)}" "$@" | sed "s/$/\\r/"\n', encoding="utf-8", newline="\n")
    shim.chmod(0o755)
    return d


def _hook(command: str, mode: str, crlf_dir: pathlib.Path) -> subprocess.CompletedProcess:
    entries = ([str(crlf_dir)] if mode == "crlf_jq" else []) + _base_path()
    env = {**os.environ, "PATH": os.pathsep.join(entries)}
    return subprocess.run(
        [BASH, _posix(HOOK)],
        input=json.dumps({"tool_input": {"command": command}}),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


MODES = ["real_jq", "crlf_jq"]

BLOCKED = [
    "echo x > phase_gates.json",
    "echo x >> phase_gates.seed.json",
    "sed -i s/a/b/ src/eqhazard/testing/tolerances.py",
    "sed -i.bak 's/a/b/' docs/decisions/gates.md",
    "cp x .claude/settings.json",
    "python -c \"open('src/eqhazard/references/data/a.csv','w')\"",
    "git checkout -- tests/regression/_golden/x",
    "git restore tests/regression/_golden/x",
    "git stash push scripts/gate.py",
    "rm -rf data_external/",
    "mv x scripts/license_gate.py",
    "printf hi | tee src/eqhazard/references/data/k.csv",
    "tee CLAUDE.md < /dev/null",
    "truncate -s 0 KICKOFF_FULL.md",
    "dd if=x of=init.sh",
    "install -m 644 x .pre-commit-config.yaml",
    "perl -pi -e 'print' .gitattributes && echo done > .gitattributes",
    "echo hi >.claude\\hooks\\protect-paths.sh",
    "ECHO X > PHASE_GATES.JSON",
    "uv run python scripts/gate.py --status; rm phase_gates.json",
    "uv run python scripts/gate.py --status && echo x > phase_gates.json",
    "echo a\necho b > phase_gates.json",
    "echo x >> docs/decisions/write_table.log",
    "Set-Content -Path phase_gates.json -Value x",
    "'x' | Out-File src\\eqhazard\\testing\\tolerances.py",
    "Add-Content .claude\\settings.json 'x'",
    "Remove-Item scripts\\gate.py",
    "Copy-Item x docs\\decisions\\gates.md",
    "[System.IO.File]::WriteAllText('phase_gates.json','x')",
    "python scripts/protect_manifest.py --update",
    "uv run python scripts/protect_manifest.py --update",
    "python3 scripts\\protect_manifest.py --update",
    "uv run --no-sync python ./scripts/protect_manifest.py --update",
    "cd scripts && python protect_manifest.py --update",
    "uv run python scripts/protect_manifest.py --update && echo ok",
    "sc phase_gates.json x",
    "ac .claude\\settings.json x",
    "ni scripts\\gate.py",
    "ri scripts\\gate.py",
    "cpi x scripts\\gate.py",
    "mi x scripts\\gate.py",
    "copy x scripts\\gate.py",
    "move x docs\\decisions\\gates.md",
    "del phase_gates.json",
    "ren phase_gates.json x",
    "git checkout HEAD~1 -- phase_gates.json",
    "git checkout main -- src/eqhazard/testing/tolerances.py",
]

ALLOWED = [
    "uv run python scripts/gate.py --status",
    "uv run python scripts/gate.py --check 01",
    "uv run python scripts/write_table.py k a.csv b.csv",
    "uv run python scripts/write_table.py --compare a.csv b.csv",
    "uv run python scripts/regen_golden.py --reason 'new fixture' tests/regression",
    "uv run pytest -q",
    "git status",
    "git log --oneline",
    "cat phase_gates.json",
    "grep -n tol src/eqhazard/testing/tolerances.py",
    "uv run pytest tests/harness 2>&1 | tail -5",
    "echo x > notes.txt",
    "cp a.py b.py",
    "uv run ruff format src/eqhazard/core",
    "uv run python scripts/protect_manifest.py --check",
    "python scripts/protect_manifest.py --check",
    "git checkout main -- src/eqhazard/core/x.py",
    "git checkout -b feature",
]


@pytest.mark.private_harness
@pytest.mark.slow
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("command", BLOCKED)
def test_protect_bash_blocks_writes_to_protected_paths(command, mode, crlf_jq):
    """Write verbs and redirects aimed at protected paths exit 2 with a Blocked message."""
    r = _hook(command, mode, crlf_jq)
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "Blocked" in r.stderr


@pytest.mark.private_harness
@pytest.mark.slow
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("command", ALLOWED)
def test_protect_bash_allows_sanctioned_and_ordinary_commands(command, mode, crlf_jq):
    """The sanctioned writers and ordinary commands exit 0."""
    r = _hook(command, mode, crlf_jq)
    assert r.returncode == 0, (r.returncode, r.stderr)


@pytest.mark.private_harness
def test_protect_bash_allows_empty_command(crlf_jq):
    """No command text is not this hook's business."""
    for payload in ({"tool_input": {}}, {"tool_input": {"command": ""}}):
        env = {**os.environ, "PATH": os.pathsep.join(_base_path())}
        r = subprocess.run(
            [BASH, _posix(HOOK)], input=json.dumps(payload), capture_output=True, text=True, env=env, check=False
        )
        assert r.returncode == 0, r.stderr


@pytest.mark.private_harness
def test_protect_bash_fails_closed_without_jq():
    """With jq absent from PATH the hook cannot read the command and blocks."""
    entries = [d for d in _base_path() if not (pathlib.Path(d, "jq").exists() or pathlib.Path(d, "jq.exe").exists())]
    env = {**os.environ, "PATH": os.pathsep.join(entries)}
    r = subprocess.run(
        [BASH, _posix(HOOK)],
        input=json.dumps({"tool_input": {"command": "git status"}}),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r.returncode == 2
    assert "jq not on PATH" in r.stderr


# ------------------------------------------------------------------ abbreviated flags (sixth verification)


@pytest.mark.parametrize("flag", ["--u", "--up", "--upd", "--updat", "--ch", "--che", "--chec", "--updat=1"])
def test_abbreviated_flags_are_rejected_and_write_nothing(tree, flag):
    """argparse accepts unique prefixes by default; `--u` would then run the human-only update. It must not."""
    r = _run(tree, flag)
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert not (tree / "docs" / "decisions" / "protected.sha256").exists()


def test_abbreviated_root_flag_is_rejected(tree):
    """`--ro` must not be read as `--root`: the manifest is not written under the given root."""
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "--update", "--ro", str(tree)], capture_output=True, text=True, check=False
    )
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert not (tree / "docs" / "decisions" / "protected.sha256").exists()


# ------------------------------------------------ any protect_manifest call but a plain --check is human-only

MANIFEST_BLOCKED = [
    "python scripts/protect_manifest.py --upd",
    "python scripts/protect_manifest.py --u",
    "cd scripts && python protect_manifest.py --u",
    "python -m scripts.protect_manifest --u",
    "python -m scripts.protect_manifest",
    "python scripts/protect_manif*.py --update",
    "python scripts/protect_manif*.py --u",
    "python scripts/protect_m?nifest.py --u",
    "python scripts/p[r]otect_manifest.py --u",
    "python ./scripts/protect_manifest.py --u",
    "python .\\scripts\\protect_manifest.py --u",
    "python C:\\work\\eqhazard\\scripts\\protect_manifest.py --u",
    "uv run python scripts/protect_manifest.py --u",
    "uv run python scripts/protect_manifest.py",
    "python scripts/protect_manifest.py --check --upd",
    "python scripts/protect_manifest.py --root /tmp/x --update",
    "python scripts/protect_manifest.py --check; python scripts/protect_manifest.py --u",
    "python scripts/protect_manifest.py --check && python scripts/protect_manifest.py --u",
    "PYTHONPATH=. python scripts/protect_manifest.py --u",
    "cd scripts; python protect_manifest.py --u",
    "python scripts/*manifest.py --u",
    "python scripts/prot*.py --u",
    "python scripts/???????_manifest.py --u",
    "python -c \"import runpy; runpy.run_path('scripts/protect_manifest.py')\"",
]


@pytest.mark.private_harness
@pytest.mark.slow
@pytest.mark.parametrize("mode", ["real_jq", "crlf_jq"])
@pytest.mark.parametrize("command", MANIFEST_BLOCKED)
def test_protect_bash_blocks_every_protect_manifest_call_but_check(command, mode, crlf_jq):
    """Abbreviated flags, cd, -m, globs, path spellings and chaining do not get past the hook."""
    r = _hook(command, mode, crlf_jq)
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "Blocked" in r.stderr


@pytest.mark.private_harness
@pytest.mark.slow
@pytest.mark.parametrize("mode", ["real_jq", "crlf_jq"])
@pytest.mark.parametrize(
    "command",
    [
        "python scripts/protect_manifest.py --check",
        "uv run python scripts/protect_manifest.py --check",
        "python3 ./scripts/protect_manifest.py --check",
    ],
)
def test_protect_bash_allows_plain_check(command, mode, crlf_jq):
    """The read-only check stays available."""
    r = _hook(command, mode, crlf_jq)
    assert r.returncode == 0, (r.returncode, r.stderr)


# ------------------------------------------------ sixth verification: records, .git, regen_golden, python writers

BLOCKED_6 = [
    "git config core.hooksPath /tmp/h",
    "git config --local core.hookspath x",
    "git config --global core.hooksPath x",
    "git -c core.hooksPath=/tmp/h commit -m x",
    "git -c core.hooksPath=/tmp/h commit --allow-empty -m x",
    "git config --unset core.hooksPath; git commit -m x",
    "git config core.hooksPath",
    "echo x > artifacts/gates/00.json",
    "echo x >> artifacts/gates/00.verifier.json",
    "cp x artifacts/gates/00.json",
    "mv x artifacts/gates/00.verifier.json",
    "rm artifacts/gates/00.json",
    "sed -i s/a/b/ artifacts/gates/00.json",
    "echo x > .git/hooks/pre-commit",
    "cp x .git/hooks/commit-msg",
    "chmod +x .git/hooks/pre-commit; echo x > .git/hooks/pre-commit",
    "echo x > .git/config",
    "sed -i s/a/b/ .git/config",
    "cp x scripts/regen_golden.py",
    "echo x > scripts/regen_golden.py",
    "sed -i s/a/b/ scripts/regen_golden.py",
    "echo x > KICKOFF_v2.md",
    "echo x > Kickoff_notes.MD",
    "python -c \"import pathlib; pathlib.Path('phase_gates.json').write_text('x')\"",
    "python -c \"import os; os.replace('x', 'phase_gates.json')\"",
    "python -c \"import os; os.rename('x', 'artifacts/gates/00.json')\"",
    "python -c \"import shutil; shutil.copy('x', 'scripts/gate.py')\"",
    "python -c \"import shutil; shutil.move('x', 'artifacts/gates/00.json')\"",
    "python -c \"import pathlib; pathlib.Path('init.sh').touch()\"",
    "python -c \"import pathlib; pathlib.Path('init.sh').unlink()\"",
    "python -c \"import json; json.dump({}, fp)\" artifacts/gates/00.json",
    "python3 -c \"import json, pathlib; json.dump({}, pathlib.Path('artifacts/gates/00.json').open('wb'))\"",
    "Remove-Item artifacts\\gates\\00.json",
    "Set-Content artifacts\\gates\\00.json x",
]

ALLOWED_6 = [
    "uv run python scripts/gate.py --verdict 00 PASS --note ok",
    "uv run python scripts/gate.py --mark 00",
    "cat artifacts/gates/00.json",
    "git config user.name x",
    "git config --get user.email",
    "git commit -m 'gate 00: artifacts'",
    "python -c \"print(1)\"",
    "python -c \"import pathlib; print(pathlib.Path('README.md').read_text())\"",
    "uv run python scripts/regen_golden.py --reason 'new fixture' tests/regression",
]


@pytest.mark.private_harness
@pytest.mark.slow
@pytest.mark.parametrize("mode", ["real_jq", "crlf_jq"])
@pytest.mark.parametrize("command", BLOCKED_6)
def test_protect_bash_blocks_records_git_internals_regen_and_python_writers(command, mode, crlf_jq):
    """Gate records, .git/hooks, .git/config, core.hooksPath, regen_golden.py, KICKOFF*.md and pathlib/os/shutil writers."""
    r = _hook(command, mode, crlf_jq)
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "Blocked" in r.stderr


@pytest.mark.private_harness
@pytest.mark.slow
@pytest.mark.parametrize("mode", ["real_jq", "crlf_jq"])
@pytest.mark.parametrize("command", ALLOWED_6)
def test_protect_bash_still_allows_sanctioned_commands_after_sixth_round(command, mode, crlf_jq):
    """gate.py --verdict/--mark, reads of the records and ordinary git/python commands stay allowed."""
    r = _hook(command, mode, crlf_jq)
    assert r.returncode == 0, (r.returncode, r.stderr)
