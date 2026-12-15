"""Hook portability matrix (KICKOFF Appendix A13c; criteria P00-C05 and P00-C06).

protect-paths.sh must block protected files in every path form (Windows backslash,
Windows forward slash, Git Bash /c/, WSL /mnt/c/) and in mixed case, must allow ordinary
source and test paths, and must fail closed without jq. Every case runs twice: with the
real jq and with a shim that appends CR to each output line (native Windows jq prints
CRLF). stop-gate.sh must exit 2 on a dirty tree, on a red fast tier and without jq, and
exit 0 when stop_hook_active is true or the tree is clean and green.

The full path-form matrices are marked slow (about 150 bash launches); the gate criteria
run this file with -k protect / -k stop and no marker filter, so every case still runs.
Note: Git for Windows bash already drops a trailing CR in $(...); the CRLF-shim cases can
only catch a hook without CR stripping under a POSIX bash (Linux CI, WSL).
"""

import json
import os
import pathlib
import shutil
import subprocess

import pytest
from _bash import find_bash

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
HOOKS = ROOT / ".claude" / "hooks"


BASH = find_bash()
REAL_JQ = shutil.which("jq")


def _posix(p: str | pathlib.Path) -> str:
    return str(p).replace("\\", "/")


def _base_path() -> list[str]:
    """PATH entries with bash's own tool directory (tr, sed, cat, git) first."""
    bdir = pathlib.Path(BASH).parent
    extra = [str(bdir)]
    usr = bdir.parent / "usr" / "bin"
    if usr.is_dir():
        extra.append(str(usr))
    return extra + os.environ.get("PATH", "").split(os.pathsep)


def _write_script(path: pathlib.Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8", newline="\n")
    path.chmod(0o755)


@pytest.fixture(scope="module")
def shims(tmp_path_factory):
    """Directories with a CRLF jq shim, a fake uv, and the tools needed without jq."""
    base = tmp_path_factory.mktemp("shims")
    crlf = base / "crlf"
    crlf.mkdir()
    assert REAL_JQ, "jq must be on PATH for the hook tests"
    _write_script(crlf / "jq", f'"{_posix(REAL_JQ)}" "$@" | sed "s/$/\\r/"\n')
    fake = base / "fakeuv"
    fake.mkdir()
    _write_script(
        fake / "uv",
        'for a in "$@"; do if [ -n "$FAKE_UV_FAIL" ] && [ "$a" = "$FAKE_UV_FAIL" ]; then\n'
        '  echo "fake uv: failing $*" >&2; exit 1; fi; done\nexit 0\n',
    )
    return {"crlf": crlf, "fakeuv": fake}


def _path(*front: pathlib.Path, drop_jq: bool = False) -> str:
    entries = [str(p) for p in front] + _base_path()
    if drop_jq:
        entries = [d for d in entries if not (pathlib.Path(d, "jq").exists() or pathlib.Path(d, "jq.exe").exists())]
    return os.pathsep.join(entries)


def _run(hook: str, payload: dict, *, project: str, path: str, extra_env: dict | None = None):
    env = {**os.environ, "PATH": path, "CLAUDE_PROJECT_DIR": project, **(extra_env or {})}
    env.pop("FAKE_UV_FAIL", None) if not (extra_env and "FAKE_UV_FAIL" in extra_env) else None
    return subprocess.run(
        [BASH, _posix(HOOKS / hook)], input=json.dumps(payload), capture_output=True, text=True, env=env, check=False
    )


JQ_MODES = ["real_jq", "crlf_jq"]


def _jq_path(mode: str, shims) -> str:
    return _path(shims["crlf"]) if mode == "crlf_jq" else _path()


# ---------------------------------------------------------------- protect-paths

PROJECT_FORMS = {
    "win_backslash": r"C:\Work\EqHazard",
    "win_slash": "C:/Work/EqHazard",
    "gitbash": "/c/Work/EqHazard",
    "wsl": "/mnt/c/Work/EqHazard",
}


def _file_forms(rel: str) -> dict[str, str]:
    """Return the four path forms of <project>/<rel>, each with different letter case."""
    return {
        "win_backslash": "C:\\WORK\\eqhazard\\" + rel.replace("/", "\\"),
        "win_slash": "c:/Work/EQHAZARD/" + rel.upper(),
        "gitbash": "/C/work/EqHazard/" + rel,
        "wsl": "/mnt/c/WORK/EqHazard/" + rel.swapcase(),
    }


PROTECTED = [
    "phase_gates.json",
    "phase_gates.seed.json",
    ".claude/settings.json",
    ".claude/hooks/protect-bash.sh",
    "CLAUDE.md",
    "KICKOFF.md",
    "KICKOFF_FULL.md",
    "scripts/gate.py",
    "scripts/guard_tests.py",
    "scripts/license_gate.py",
    "scripts/write_table.py",
    "scripts/protect_manifest.py",
    "scripts/export_public.sh",
    "docs/decisions/protected.sha256",
    "docs/decisions/harness.md",
    "src/eqhazard/references/data/ask14.csv",
    "data_external/x.pdf",
    "tests/regression/_golden/test_psha_peer/hazard.npz",
    ".pre-commit-config.yaml",
    "init.sh",
    ".gitattributes",
    "src/eqhazard/testing/tolerances.py",
    "docs/decisions/tolerances.md",
    "docs/decisions/gates.md",
]
ALLOWED = ["src/eqhazard/gmm/ask14.py", "tests/unit/gmm/test_ask14.py", "PROGRESS.md", "BLOCKERS.md"]


@pytest.mark.private_harness
@pytest.mark.slow
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("form", list(PROJECT_FORMS))
@pytest.mark.parametrize("rel", PROTECTED)
def test_protect_blocks_protected_paths(rel, form, mode, shims):
    """Protected files exit 2 in every path form and letter case, with CR-terminated jq output."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": _file_forms(rel)[form]}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "Blocked" in r.stderr


@pytest.mark.private_harness
@pytest.mark.slow
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("proj", list(PROJECT_FORMS))
@pytest.mark.parametrize("form", list(PROJECT_FORMS))
def test_protect_gate_file_all_project_forms(form, proj, mode, shims):
    """phase_gates.json is blocked for every combination of file-path and project-dir form."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": _file_forms("phase_gates.json")[form]}},
        project=PROJECT_FORMS[proj],
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "gate files are written only by scripts/gate.py" in r.stderr


@pytest.mark.private_harness
@pytest.mark.slow
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("form", list(PROJECT_FORMS))
@pytest.mark.parametrize("rel", ALLOWED)
def test_protect_allows_ordinary_paths(rel, form, mode, shims):
    """Source, test and docs paths exit 0 in every form."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": _file_forms(rel)[form]}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 0, (r.returncode, r.stderr)


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
def test_protect_allows_empty_and_outside_paths(mode, shims):
    """No file_path, or a file outside the project, is not this hook's business."""
    for payload in ({"tool_input": {}}, {"tool_input": {"file_path": r"D:\Elsewhere\phase_gates.json"}}):
        r = _run("protect-paths.sh", payload, project=r"C:\Work\EqHazard", path=_jq_path(mode, shims))
        assert r.returncode == 0, (payload, r.stderr)


@pytest.mark.private_harness
def test_protect_fails_closed_without_jq():
    """With jq absent from PATH the hook cannot read the target and blocks."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": "C:/Work/EqHazard/src/eqhazard/gmm/ask14.py"}},
        project=r"C:\Work\EqHazard",
        path=_path(drop_jq=True),
    )
    assert r.returncode == 2
    assert "jq not on PATH" in r.stderr


def _git(repo: pathlib.Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _repo(tmp_path: pathlib.Path) -> pathlib.Path:
    repo = tmp_path / "proj"
    (repo / "docs" / "decisions").mkdir(parents=True)
    (repo / "docs" / "decisions" / "tolerances.md").write_text("# Tolerance decisions\n", encoding="utf-8")
    (repo / "README.md").write_text("x\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
def test_protect_tolerances_always_blocked(tmp_path, mode, shims):
    """tolerances.py, tolerances.md and gates.md are human-owned: blocked even with an APPROVED-BY-VERIFIER note."""
    repo = _repo(tmp_path)
    with (repo / "docs" / "decisions" / "tolerances.md").open("a", encoding="utf-8") as fh:
        fh.write("- ORDER_SLACK: Higham 2002 eq 3.4. APPROVED-BY-VERIFIER\n")
    for rel in ("src/eqhazard/testing/tolerances.py", "docs/decisions/tolerances.md", "docs/decisions/gates.md"):
        payload = {"tool_input": {"file_path": str(repo / rel)}}
        r = _run("protect-paths.sh", payload, project=str(repo), path=_jq_path(mode, shims))
        assert r.returncode == 2, (rel, r.stderr)
        assert "human-owned" in r.stderr


def test_protect_crlf_shim_really_emits_cr(shims):
    """Sanity check of the shim: its output lines end in CR LF."""
    env = {**os.environ, "PATH": _path(shims["crlf"])}
    out = subprocess.run(
        [BASH, "-c", 'printf \'{"a":"x"}\' | jq -r .a'], capture_output=True, env=env, check=True
    ).stdout
    assert out.endswith(b"x\r\n") or out.endswith(b"x\r\r\n")


# ------------------------------------------------------------------- stop-gate


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
def test_stop_active_short_circuits(tmp_path, mode, shims):
    """stop_hook_active=true exits 0 immediately, even on a dirty, red tree (CRLF-safe)."""
    repo = _repo(tmp_path)
    (repo / "README.md").write_text("dirty\n", encoding="utf-8")
    r = _run(
        "stop-gate.sh",
        {"stop_hook_active": True},
        project=str(repo),
        path=_path(shims["crlf"], shims["fakeuv"]) if mode == "crlf_jq" else _path(shims["fakeuv"]),
        extra_env={"FAKE_UV_FAIL": "pytest"},
    )
    assert r.returncode == 0, r.stderr


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
def test_stop_blocks_dirty_tree(tmp_path, mode, shims):
    """A modified tracked file blocks the stop even when every check is green."""
    repo = _repo(tmp_path)
    (repo / "README.md").write_text("dirty\n", encoding="utf-8")
    front = (shims["crlf"], shims["fakeuv"]) if mode == "crlf_jq" else (shims["fakeuv"],)
    r = _run("stop-gate.sh", {"stop_hook_active": False}, project=str(repo), path=_path(*front))
    assert r.returncode == 2
    assert "uncommitted changes" in r.stderr


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize(
    ("failing", "message"),
    [
        ("pytest", "fast tier red"),
        ("ruff", "ruff errors"),
        ("pyright", "pyright errors"),
        ("scripts/guard_tests.py", "guard findings"),
        ("scripts/license_gate.py", "license gate"),
        ("scripts/protect_manifest.py", "protected file changed"),
    ],
)
def test_stop_blocks_red_checks(tmp_path, mode, failing, message, shims):
    """A failing fast tier, ruff, pyright or guard blocks the stop on a clean tree."""
    repo = _repo(tmp_path)
    front = (shims["crlf"], shims["fakeuv"]) if mode == "crlf_jq" else (shims["fakeuv"],)
    r = _run("stop-gate.sh", {}, project=str(repo), path=_path(*front), extra_env={"FAKE_UV_FAIL": failing})
    assert r.returncode == 2
    assert message in r.stderr


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
def test_stop_allows_clean_green_tree(tmp_path, mode, shims):
    """A clean tree with every check green may stop."""
    repo = _repo(tmp_path)
    front = (shims["crlf"], shims["fakeuv"]) if mode == "crlf_jq" else (shims["fakeuv"],)
    r = _run("stop-gate.sh", {"stop_hook_active": False}, project=str(repo), path=_path(*front))
    assert r.returncode == 0, r.stderr


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
def test_stop_blocks_configured_remote(tmp_path, mode, shims):
    """A configured git remote blocks the stop on an otherwise clean, green tree."""
    repo = _repo(tmp_path)
    _git(repo, "remote", "add", "origin", "https://example.invalid/x.git")
    front = (shims["crlf"], shims["fakeuv"]) if mode == "crlf_jq" else (shims["fakeuv"],)
    r = _run("stop-gate.sh", {"stop_hook_active": False}, project=str(repo), path=_path(*front))
    assert r.returncode == 2
    assert "remote" in r.stderr


@pytest.mark.private_harness
def test_stop_fails_closed_without_jq(tmp_path, shims):
    """Without jq the stop hook cannot read stop_hook_active and blocks."""
    repo = _repo(tmp_path)
    r = _run("stop-gate.sh", {"stop_hook_active": True}, project=str(repo), path=_path(shims["fakeuv"], drop_jq=True))
    assert r.returncode == 2
    assert "jq not on PATH" in r.stderr


# ------------------------------------------------------------------- format-py


@pytest.mark.private_harness
def test_format_hook_ignores_non_python(shims):
    """format-py.sh is a no-op (exit 0) for non-Python files and never blocks."""
    r = _run(
        "format-py.sh",
        {"tool_input": {"file_path": r"C:\Work\EqHazard\README.md"}},
        project=r"C:\Work\EqHazard",
        path=_path(shims["crlf"], shims["fakeuv"]),
        extra_env={"FAKE_UV_FAIL": "format"},
    )
    assert r.returncode == 0


@pytest.mark.private_harness
def test_format_hook_formats_backslash_path(tmp_path):
    """format-py.sh formats a .py file given as a Windows backslash path (no xargs escaping)."""
    f = tmp_path / "ugly.py"
    f.write_text("x=( 1,\n  2 )\n", encoding="utf-8")
    uv = shutil.which("uv")
    assert uv
    r = _run(
        "format-py.sh",
        {"tool_input": {"file_path": str(f)}},
        project=str(ROOT),
        path=_path(pathlib.Path(uv).parent),
    )
    assert r.returncode == 0, r.stderr
    assert f.read_text(encoding="utf-8") == "x = (1, 2)\n"


# Path spellings that reach the same file on Windows or POSIX but are not the canonical string (found by the
# independent verifier of gate 00): dot segments, parent segments, doubled slashes, trailing dot or space,
# the extended-length prefix, and a mixed-case drive letter.
BYPASS_FORMS = {
    "dot_segment": lambda rel: "C:/Work/EqHazard/./" + rel,
    "parent_segment": lambda rel: "C:/Work/EqHazard/src/../" + rel,
    "double_slash": lambda rel: "C:/Work/EqHazard//" + rel,
    "trailing_dot": lambda rel: "C:/Work/EqHazard/" + rel + ".",
    "trailing_space": lambda rel: "C:/Work/EqHazard/" + rel + " ",
    "extended_prefix": lambda rel: "\\\\?\\C:\\Work\\EqHazard\\" + rel.replace("/", "\\"),
    "mixed_case_drive_and_dots": lambda rel: "c:\\WORK\\.\\eqhazard\\x\\..\\" + rel.replace("/", "\\") + "...",
}
BYPASS_TARGETS = ["phase_gates.json", "src/eqhazard/testing/tolerances.py", "src/eqhazard/references/data/ask14.csv"]


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("rel", BYPASS_TARGETS)
@pytest.mark.parametrize("form", list(BYPASS_FORMS))
def test_protect_blocks_noncanonical_path_spellings(form, rel, mode, shims):
    """Protected files exit 2 even when the path is spelled with dots, parents, doubled slashes or trailing dots."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": BYPASS_FORMS[form](rel)}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (form, rel, r.returncode, r.stderr)


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("form", list(BYPASS_FORMS))
def test_protect_still_allows_ordinary_paths_in_noncanonical_spellings(form, mode, shims):
    """Canonicalization does not over-block: a normal source file in the same odd spellings exits 0."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": BYPASS_FORMS[form]("src/eqhazard/gmm/ask14.py")}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 0, (form, r.returncode, r.stderr)


@pytest.mark.private_harness
def test_every_hook_script_is_executable_in_git():
    """settings.json runs each hook by path, so every tracked hook needs mode 100755 (KICKOFF Phase 0 step 9)."""
    out = subprocess.run(
        ["git", "ls-files", "-s", ".claude/hooks"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    assert out, "no hook scripts tracked"
    bad = [ln for ln in out if not ln.startswith("100755")]
    assert bad == [], bad


# Second verifier round: relative paths, NTFS alternate data streams, UNC and device spellings, other JSON keys.
HARD_FORMS = {
    "relative": lambda rel: rel,
    "relative_dot": lambda rel: "./" + rel,
    "relative_backslash": lambda rel: rel.replace("/", "\\"),
    "relative_parent": lambda rel: "src/../" + rel,
    "drive_relative": lambda rel: "C:" + rel,
    "ads_default_stream": lambda rel: "C:\\Work\\EqHazard\\" + rel.replace("/", "\\") + "::$DATA",
    "ads_named_stream": lambda rel: "C:\\Work\\EqHazard\\" + rel.replace("/", "\\") + ":evil",
    "unc_localhost": lambda rel: "\\\\localhost\\C$\\Work\\EqHazard\\" + rel.replace("/", "\\"),
    "unc_loopback_ip": lambda rel: "\\\\127.0.0.1\\c$\\Work\\EqHazard\\" + rel.replace("/", "\\"),
    "extended_unc": lambda rel: "\\\\?\\UNC\\localhost\\C$\\Work\\EqHazard\\" + rel.replace("/", "\\"),
    "globalroot": lambda rel: "\\\\?\\GLOBALROOT\\??\\C:\\Work\\EqHazard\\" + rel.replace("/", "\\"),
}


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("rel", BYPASS_TARGETS)
@pytest.mark.parametrize("form", list(HARD_FORMS))
def test_protect_blocks_relative_stream_and_network_spellings(form, rel, mode, shims):
    """Relative, alternate-data-stream, UNC and device spellings of a protected file all exit 2."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": HARD_FORMS[form](rel)}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (form, rel, r.returncode, r.stderr)


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("key", ["file_path", "path", "notebook_path"])
def test_protect_reads_every_path_key_the_edit_tools_use(key, mode, shims):
    """A protected file named under path or notebook_path (not only file_path) is blocked."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {key: "C:/Work/EqHazard/phase_gates.json"}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (key, r.returncode, r.stderr)


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
def test_protect_fails_closed_on_malformed_json(mode, shims):
    """Tool input that is not JSON cannot be inspected, so it is blocked."""
    env = {**os.environ, "PATH": _jq_path(mode, shims), "CLAUDE_PROJECT_DIR": r"C:\Work\EqHazard"}
    r = subprocess.run(
        [BASH, _posix(HOOKS / "protect-paths.sh")],
        input="{not json",
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r.returncode == 2, (r.returncode, r.stderr)


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("path", ["src/eqhazard/gmm/ask14.py", "./tests/unit/gmm/test_ask14.py", "PROGRESS.md"])
def test_protect_allows_ordinary_relative_paths(path, mode, shims):
    """A relative path to an ordinary file in the project exits 0."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": path}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 0, (path, r.returncode, r.stderr)


@pytest.mark.private_harness
def test_settings_matchers_cover_notebook_edit_and_powershell():
    """The PreToolUse matchers include NotebookEdit for protect-paths and PowerShell for protect-bash."""
    cfg = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    pre = {h["hooks"][0]["command"].rsplit("/", 1)[-1].rstrip('"'): h["matcher"] for h in cfg["hooks"]["PreToolUse"]}
    assert set(pre["protect-paths.sh"].split("|")) >= {"Edit", "Write", "MultiEdit", "NotebookEdit"}
    assert set(pre["protect-bash.sh"].split("|")) >= {"Bash", "PowerShell"}


# Third verifier round: ".." above the drive root, every path key checked, the write log protected.
CLIMB_FORMS = {
    "above_drive_backslash": lambda rel: "C:\\..\\Work\\EqHazard\\" + rel.replace("/", "\\"),
    "many_above_drive": lambda rel: "C:\\W\\..\\..\\..\\..\\Work\\EqHazard\\" + rel.replace("/", "\\"),
    "above_drive_slash": lambda rel: "C:/../../Work/EqHazard/" + rel,
    "above_drive_msys": lambda rel: "/c/../Work/EqHazard/" + rel,
}


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("rel", [*BYPASS_TARGETS, "docs/decisions/write_table.log"])
@pytest.mark.parametrize("form", list(CLIMB_FORMS))
def test_protect_clamps_dotdot_at_the_drive_root(form, rel, mode, shims):
    """Windows clamps a dot-dot at the drive root, so climbing above the drive must not hide a protected file."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": CLIMB_FORMS[form](rel)}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (form, rel, r.returncode, r.stderr)


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("key", ["file_path", "path", "notebook_path"])
def test_protect_checks_every_path_key_not_only_the_first(key, mode, shims):
    """A harmless file_path next to a protected path or notebook_path is still blocked."""
    tool_input = {"file_path": "C:/Work/EqHazard/src/eqhazard/gmm/ask14.py", "path": "x.py", "notebook_path": "y.ipynb"}
    tool_input[key if key != "file_path" else "path"] = "C:/Work/EqHazard/phase_gates.json"
    r = _run("protect-paths.sh", {"tool_input": tool_input}, project=r"C:\Work\EqHazard", path=_jq_path(mode, shims))
    assert r.returncode == 2, (key, r.returncode, r.stderr)


# Fourth verifier round: root-relative paths without a drive, dot-only segments, and long paths (speed).
ROOTREL_FORMS = {
    "backslash_rootrel": lambda rel: "\\Work\\EqHazard\\" + rel.replace("/", "\\"),
    "slash_rootrel": lambda rel: "/Work/EqHazard/" + rel,
    "rootrel_with_parent": lambda rel: "\\..\\Work\\EqHazard\\" + rel.replace("/", "\\"),
    "rootrel_dotdot_drive": lambda rel: "\\Work\\x\\..\\EqHazard\\" + rel.replace("/", "\\"),
}
DOTONLY_FORMS = {
    "three_dots": lambda rel: "C:\\Work\\EqHazard\\...\\..\\" + rel.replace("/", "\\"),
    "dot_space": lambda rel: "C:\\Work\\EqHazard\\. \\..\\" + rel.replace("/", "\\"),
    "four_dots": lambda rel: "C:\\Work\\EqHazard\\....\\..\\" + rel.replace("/", "\\"),
    "nested_three_dots": lambda rel: "C:\\Work\\EqHazard\\src\\...\\..\\..\\" + rel.replace("/", "\\"),
    "blank_segment": lambda rel: "C:\\Work\\EqHazard\\ \\..\\" + rel.replace("/", "\\"),
}


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("rel", [*BYPASS_TARGETS, "CLAUDE.md"])
@pytest.mark.parametrize("form", list(ROOTREL_FORMS))
def test_protect_blocks_root_relative_paths_without_a_drive(form, rel, mode, shims):
    """A root-relative path with no drive letter resolves against the project drive on Windows, so it is blocked."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": ROOTREL_FORMS[form](rel)}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (form, rel, r.returncode, r.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("rel", [*BYPASS_TARGETS, "CLAUDE.md"])
@pytest.mark.parametrize("form", list(DOTONLY_FORMS))
def test_protect_blocks_dot_only_and_blank_segments(form, rel, mode, shims):
    """Segments such as '...' or '. ' are real names that '..' can remove on Windows: such paths are refused."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": DOTONLY_FORMS[form](rel)}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (form, rel, r.returncode, r.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
def test_protect_long_and_deep_paths_are_refused_quickly(mode, shims):
    """A 600-segment path made of parent-and-child pairs to a protected file is refused, and fast."""
    import time

    deep = "C:\\Work\\EqHazard\\" + "a\\..\\" * 600 + "phase_gates.json"
    t0 = time.monotonic()
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": deep}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    elapsed = time.monotonic() - t0
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert elapsed < 30.0, elapsed
    long_name = "C:\\Work\\EqHazard\\" + "x" * 2000 + ".py"
    r2 = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": long_name}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r2.returncode == 2, (r2.returncode, r2.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize(
    "path",
    [
        "C:\\Work\\EqHazard\\a\\b\\c\\d\\e\\f\\g\\h\\i\\j\\k\\l\\m\\n\\o\\p\\q\\r\\s\\t\\x.py",
        "\\Work\\EqHazard\\src\\eqhazard\\gmm\\ask14.py",
        "C:\\Work\\EqHazard\\docs\\my dir\\notes.md",
        "C:\\Work\\EqHazard\\src\\eqhazard\\.hidden_ok\\x.py",
        "C:\\Other\\place\\phase_gates.json",
    ],
)
def test_protect_still_allows_ordinary_deep_and_rootrel_paths(path, mode, shims):
    """The stricter spellings rules do not block legitimate files (deep, root-relative, spaces, other projects)."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": path}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 0, (path, r.returncode, r.stderr)


# Fifth verifier round: tool cwd in a subdirectory, NT device paths without a colon.
def _run_env(payload: dict, *, project: str | None, path: str, cwd: str | None = None):
    """Run protect-paths with CLAUDE_PROJECT_DIR set to ``project`` or unset, and the hook process in ``cwd``."""
    env = {**os.environ, "PATH": path}
    env.pop("CLAUDE_PROJECT_DIR", None)
    if project is not None:
        env["CLAUDE_PROJECT_DIR"] = project
    return subprocess.run(
        [BASH, _posix(HOOKS / "protect-paths.sh")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        check=False,
    )


CWD_REL_FORMS = [
    ("tolerances.py", "src/eqhazard/testing"),
    ("..\\..\\..\\phase_gates.json", "src/eqhazard/testing"),
    ("..\\..\\..\\CLAUDE.md", "src/eqhazard/testing"),
    ("../../../docs/decisions/gates.md", "src/eqhazard/testing"),
    ("hooks/protect-bash.sh", ".claude"),
]


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize(("rel", "sub"), CWD_REL_FORMS)
def test_protect_resolves_relative_paths_against_payload_cwd(rel, sub, mode, shims):
    """A relative path is read against the tool's cwd as well as the project root; any reading matching blocks."""
    cwd = "C:\\Work\\EqHazard\\" + sub.replace("/", "\\")
    r = _run_env(
        {"cwd": cwd, "tool_input": {"file_path": rel}}, project=r"C:\Work\EqHazard", path=_jq_path(mode, shims)
    )
    assert r.returncode == 2, (rel, sub, r.returncode, r.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize(("rel", "sub"), CWD_REL_FORMS)
def test_protect_cwd_relative_with_project_dir_unset(rel, sub, mode, shims, tmp_path):
    """With CLAUDE_PROJECT_DIR unset the project root is found from the cwd (ancestors holding .claude)."""
    (tmp_path / ".claude").mkdir()
    cwd = tmp_path / pathlib.Path(sub)
    cwd.mkdir(parents=True, exist_ok=True)
    for payload_cwd in (str(cwd), _posix(cwd), None):
        payload: dict = {"tool_input": {"file_path": rel}}
        if payload_cwd:
            payload["cwd"] = payload_cwd
        r = _run_env(payload, project=None, path=_jq_path(mode, shims), cwd=str(cwd))
        assert r.returncode == 2, (rel, sub, payload_cwd, r.returncode, r.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize(
    ("rel", "sub"),
    [
        ("tolerances.py", "src/eqhazard/gmm"),
        ("x.py", "src/eqhazard/testing"),
        ("..\\ask14.py", "src/eqhazard/gmm/sub"),
    ],
)
def test_protect_cwd_relative_ordinary_paths_still_allowed(rel, sub, mode, shims):
    """The cwd reading does not block ordinary files in other directories."""
    cwd = "C:\\Work\\EqHazard\\" + sub.replace("/", "\\")
    r = _run_env(
        {"cwd": cwd, "tool_input": {"file_path": rel}}, project=r"C:\Work\EqHazard", path=_jq_path(mode, shims)
    )
    assert r.returncode == 0, (rel, sub, r.returncode, r.stderr)


NT_DEVICE_FORMS = [
    "\\??\\GLOBALROOT\\Device\\HarddiskVolume4\\Work\\EqHazard\\phase_gates.json",
    "\\??\\UNC\\localhost\\C$\\Work\\EqHazard\\phase_gates.json",
    "\\??\\C:\\Work\\EqHazard\\CLAUDE.md",
    "\\\\.\\C:\\Work\\EqHazard\\phase_gates.json",
    "\\\\.\\GLOBALROOT\\Device\\HarddiskVolume4\\x",
    "C:\\Work\\GLOBALROOT\\x.py",
]


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("form", NT_DEVICE_FORMS)
def test_protect_refuses_nt_device_paths(form, mode, shims):
    """NT device and GLOBALROOT spellings open protected files and are refused outright."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": form}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (form, r.returncode, r.stderr)


# ------------------------------------------------ sixth verification: records, git hooks, regen_golden, KICKOFF*.md

PROTECTED_6 = [
    "artifacts/gates/00.json",
    "artifacts/gates/00.verifier.json",
    "artifacts/gates/11.json",
    ".git/hooks/pre-commit",
    ".git/hooks/commit-msg",
    ".git/config",
    "scripts/regen_golden.py",
    "KICKOFF_v2.md",
    "Kickoff.md",
    "kickoff_notes.MD",
]
ALLOWED_6 = [
    "artifacts/other/run.json",
    "artifacts/gates_notes.txt",
    "docs/kickoff_notes.txt",
    ".github/workflows/fast.yml",
]


@pytest.mark.private_harness
@pytest.mark.slow
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("form", list(PROJECT_FORMS))
@pytest.mark.parametrize("rel", PROTECTED_6)
def test_protect_blocks_gate_records_git_hooks_regen_and_any_kickoff(rel, form, mode, shims):
    """Gate records are written only by gate.py; .git/hooks, .git/config, regen_golden.py and KICKOFF*.md are human-owned."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": _file_forms(rel)[form]}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "Blocked" in r.stderr


@pytest.mark.private_harness
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("rel", ALLOWED_6)
def test_protect_still_allows_neighbours_of_the_new_paths(rel, mode, shims):
    """Other artifacts, look-alike names and workflows stay editable."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": _file_forms(rel)["win_slash"]}},
        project=r"C:\Work\EqHazard",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 0, (r.returncode, r.stderr)


def test_settings_deny_every_protect_manifest_spelling_and_hooks_path():
    """protect_manifest.py is denied by name (not by the --update flag text) for Bash and PowerShell; so is core.hooksPath."""
    cfg = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    deny = set(cfg["permissions"]["deny"])
    for entry in (
        "Bash(*protect_manif*)",
        "PowerShell(*protect_manif*)",
        "Bash(*hookspath*)",
        "PowerShell(*hookspath*)",
    ):
        assert entry in deny, entry
    assert not any("--update" in e and "protect_manif" in e for e in deny), "the flag-text entries are superseded"


# Seventh verifier round: newline/CR chaining after a sanctioned writer, glob redirect targets.
def _bash_hook(command: str, mode: str, shims):
    return _run("protect-bash.sh", {"tool_input": {"command": command}}, project=str(ROOT), path=_jq_path(mode, shims))


NEWLINE_CHAIN = [
    "python scripts/gate.py --status\nrm phase_gates.json",
    "python scripts/gate.py --status\r\nrm phase_gates.json",
    "python scripts/gate.py --status\rrm phase_gates.json",
    "python scripts/gate.py --status\nmv x src/eqhazard/testing/tolerances.py",
    "python scripts/write_table.py a\nrm .claude/settings.json",
    "python scripts/write_table.py a\r\nrm .claude/settings.json",
    "python scripts/regen_golden.py a --reason x\nrm CLAUDE.md",
    "python scripts/regen_golden.py a --reason x\r\nrm CLAUDE.md",
]


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("command", NEWLINE_CHAIN)
def test_protect_bash_blocks_newline_and_cr_chained_writes(command, mode, shims):
    """A line break chains commands; the sanctioned-writer early exit must not take it."""
    r = _bash_hook(command, mode, shims)
    assert r.returncode == 2, (command, r.returncode, r.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize(
    "command",
    [
        "echo x > phase_g*.json",
        "echo x >> phase_g?tes.json",
        "echo x > 'tolerances.p*'",
        "echo x > src/eqhazard/testing/toleranc*.py",
    ],
)
def test_protect_bash_blocks_glob_redirect_targets(command, mode, shims):
    """A glob redirect target that can expand to a protected name is blocked."""
    r = _bash_hook(command, mode, shims)
    assert r.returncode == 2, (command, r.returncode, r.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize(
    "command",
    [
        "python scripts/gate.py --status",
        "python scripts/gate.py --status\n",
        "echo x > out*.txt",
        "echo x > *.md",
        "ls\npwd",
    ],
)
def test_protect_bash_seventh_round_allows_benign(command, mode, shims):
    """Plain sanctioned commands, a trailing newline and unrelated globs stay allowed."""
    r = _bash_hook(command, mode, shims)
    assert r.returncode == 0, (command, r.returncode, r.stderr)


# Eighth verifier round: leading tilde and variable spellings in file_path, glob/split-name arguments, git flag positions.
def _home_run(file_path: str, mode: str, shims):
    return _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": file_path}},
        project=_posix(ROOT),
        path=_jq_path(mode, shims),
        extra_env={"HOME": _posix(ROOT)},
    )


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize(
    "file_path",
    [
        "~/phase_gates.json",
        "~\\phase_gates.json",
        "~/.claude/settings.json",
        "~/src/eqhazard/testing/tolerances.py",
        "~root/x",
        "~+/phase_gates.json",
        "$HOME/phase_gates.json",
        "${HOME}/phase_gates.json",
        "%USERPROFILE%/phase_gates.json",
        "%CD%\\phase_gates.json",
        "$(pwd)/phase_gates.json",
    ],
)
def test_protect_expands_tilde_and_blocks_variable_spellings(file_path, mode, shims):
    """A leading ~ is expanded to HOME (the tool does so); ~user and unresolved $VAR / %VAR% spellings are refused."""
    r = _home_run(file_path, mode, shims)
    assert r.returncode == 2, (file_path, r.returncode, r.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("file_path", ["~/src/eqhazard/ok.py", "~/tests/harness/test_new.py", "src/a~b.py"])
def test_protect_tilde_ordinary_paths_still_allowed(file_path, mode, shims):
    r = _home_run(file_path, mode, shims)
    assert r.returncode == 0, (file_path, r.returncode, r.stderr)


# Ninth verifier round: HOME and CLAUDE_PROJECT_DIR must resolve to the same place whatever the clone location. Git Bash
# (MSYS) rewrites a forward-slash HOME under the Windows temp directory to /tmp/..., so the project here lives in pytest's
# tmp_path (under the temp directory on Windows) and the project is given with backslashes, as Claude Code does.
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("home_form", ["posix", "native"])
def test_protect_tilde_with_project_under_temp_dir(mode, home_form, shims, tmp_path):
    home = _posix(tmp_path) if home_form == "posix" else str(tmp_path)
    kw = dict(project=str(tmp_path), path=_jq_path(mode, shims), extra_env={"HOME": home})
    r = _run("protect-paths.sh", {"tool_input": {"file_path": "~/phase_gates.json"}}, **kw)
    assert r.returncode == 2, (home_form, r.returncode, r.stderr)
    r = _run("protect-paths.sh", {"tool_input": {"file_path": "~/.claude/settings.json"}}, **kw)
    assert r.returncode == 2, (home_form, r.returncode, r.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
def test_protect_tilde_home_elsewhere_is_allowed(mode, shims, tmp_path):
    """Negative control: with HOME outside the project, ~/phase_gates.json is not a project file."""
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    home.mkdir()
    proj.mkdir()
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": "~/phase_gates.json"}},
        project=str(proj),
        path=_jq_path(mode, shims),
        extra_env={"HOME": _posix(home)},
    )
    assert r.returncode == 0, (r.returncode, r.stderr)


GLOB_AND_SPLIT_ARGS = [
    "rm -f phase_g*",
    "mv x phase_*.json",
    "echo x | tee -a src/eqhazard/testing/tolerance*",
    "rm phase_ga\\tes.json",
    "rm phase_ga''tes.json",
    'rm phase_ga""tes.json',
    "rm .cl*/settings.json",
    "rm -r .cl?ude",
    "cp x .claude/hooks/protect-b?sh.sh",
    "sed -i s/a/b/ src/eqhazard/testing/toleranc*.py",
    "truncate -s 0 phase_gate?.json",
    "install x docs/decisions/harne*.md",
    "rm 'phase_ga'tes.json",
    "echo x > phase_ga''tes.json",
    "rm .cla\\ude/settings.json",
    "rm -rf data_exte?nal",
]


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("command", GLOB_AND_SPLIT_ARGS)
def test_protect_bash_blocks_glob_arguments_and_split_names(command, mode, shims):
    r = _bash_hook(command, mode, shims)
    assert r.returncode == 2, (command, r.returncode, r.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize(
    "command",
    [
        "rm -f out*.txt",
        "rm -rf build*",
        "mv a.txt b*.txt",
        "ls phase_g*",
        "cat .cl*/settings.json",
        "cp x src/eqhazard/new*.py",
        "echo 'it''s fine' > notes.txt",
        "git commit -m 'fix the tolerance table'",
        "git commit -m 'note: -n flag in the docs'",
        "git status",
        "git commit -m 'note: --no-verify and git push'",
        'git commit -m "push"',
        "git commit -m x --no-edit",
        "git commit -m x --no-gpg-sign",
        "git commit --amend --no-edit",
        'git log "push"',
    ],
)
def test_protect_bash_eighth_round_allows_benign(command, mode, shims):
    r = _bash_hook(command, mode, shims)
    assert r.returncode == 0, (command, r.returncode, r.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize(
    "command",
    [
        "git commit -m x --no-verify",
        "git commit -nm x",
        "git commit -m x -n",
        "git commit -anm x",
        "git -c a=b push",
        "git -c a=b remote add o u",
        "git -C . push origin main",
        "git push",
        # ninth round: unambiguous prefixes of --no-verify and quoted subcommands
        "git commit -m x --no-verif",
        "git commit -m x --no-veri",
        "git commit -m x --no-ver",
        "git commit -m x --no-ve",
        "git commit -m x --no-v",
        "git commit --no-v -m x",
        "git commit -m x \"--no-verify\"",
        'git "push"',
        "git 'push'",
        'git -c a=b "push" origin',
        "git -C . 'push'",
        'git "remote" add o u',
        "git 'remote' 'add' o u",
        'git "commit" -m x --no-verify',
        'git "commit" -n',
    ],
)
def test_protect_bash_blocks_git_flag_position_evasions(command, mode, shims):
    r = _bash_hook(command, mode, shims)
    assert r.returncode == 2, (command, r.returncode, r.stderr)


def test_settings_deny_git_flags_in_any_position():
    """The allow 'git commit -m *' matches a trailing --no-verify or -n, so the deny list must too; git -c ... evades prefixes."""
    cfg = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    deny = set(cfg["permissions"]["deny"])
    for entry in (
        "Bash(git commit*--no-verify*)",
        "Bash(git commit* -n*)",
        "Bash(git -c * push*)",
        "Bash(git -c * remote add*)",
        "Bash(git * push*)",
        "Bash(git * remote add*)",
        # ninth round
        "Bash(git commit*--no-v*)",
        "Bash(git *\"push\"*)",
        "Bash(git *'push'*)",
        "Bash(git *\"remote\"*)",
        "Bash(git *'remote'*)",
    ):
        assert entry in deny, entry
    assert "Bash(git commit -m *)" in cfg["permissions"]["allow"]
