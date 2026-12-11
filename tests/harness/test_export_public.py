"""scripts/export_public.sh on a throwaway clone (criterion P00-C14; KICKOFF A21).

The script must refuse a dirty tree, exclude the private agent and process files (.claude/, CLAUDE.md,
AGENTS.md, GEMINI.md, KICKOFF*.md, PROGRESS*.md, BLOCKERS.md, init.sh), data_external/, .venv, cache
directories and every artifacts/ file outside artifacts/gates/, write one trailer-free orphan commit on
branch `public` whose message names the short sha and the latest gate tag with its title, and never push.
The same exclusions hold in --stack mode.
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
SCRIPT = ROOT / "scripts" / "export_public.sh"
BASH = find_bash()

GATES = {
    "phases": [
        {"id": "00", "title": "Harness and foundations", "status": "passed"},
        {"id": "01", "title": "Ground motions, I/O and provenance", "status": "passed_with_blocks"},
    ]
}
FILES = {
    "README.md": "readme\n",
    "src/eqhazard/__init__.py": "",
    "scripts/gate.py": "print('stub')\n",
    ".claude/settings.json": "{}\n",
    ".claude/hooks/h.sh": "exit 0\n",
    "CLAUDE.md": "private\n",
    "data_external/papers/x.pdf": "licensed\n",
    "artifacts/gates/phase_00.json": "{}\n",
    "artifacts/sessions/session_1.json": "{}\n",
    "artifacts/oracle/out.csv": "1\n",
    "KICKOFF.md": "Never add Co-Authored-By trailers.\n",
    "KICKOFF_FULL.md": "full spec\n",
    "AGENTS.md": "agents\n",
    "GEMINI.md": "gemini\n",
    "PROGRESS.md": "progress\n",
    "BLOCKERS.md": "blockers\n",
    "init.sh": "echo init\n",
    "docs/dev/PROGRESS_TEMPLATE.md": "template\n",
    "docs/index.md": "docs\n",
    ".venv/pyvenv.cfg": "home = x\n",
    "src/eqhazard/__pycache__/m.cpython-313.pyc": "x\n",
    ".pytest_cache/README.md": "cache\n",
    ".ruff_cache/CACHEDIR.TAG": "cache\n",
}
# Every one of these must be absent from an export, in both orphan and --stack mode.
EXCLUDED = (
    ".claude/settings.json",
    ".claude/hooks/h.sh",
    "CLAUDE.md",
    "AGENTS.md",
    "GEMINI.md",
    "KICKOFF.md",
    "KICKOFF_FULL.md",
    "PROGRESS.md",
    "BLOCKERS.md",
    "init.sh",
    "docs/dev/PROGRESS_TEMPLATE.md",
    "data_external/papers/x.pdf",
    ".venv/pyvenv.cfg",
    "src/eqhazard/__pycache__/m.cpython-313.pyc",
    ".pytest_cache/README.md",
    ".ruff_cache/CACHEDIR.TAG",
    "artifacts/sessions/session_1.json",
    "artifacts/oracle/out.csv",
)
KEPT = ("README.md", "artifacts/gates/phase_00.json", "scripts/gate.py", "docs/index.md", "src/eqhazard/__init__.py")
BANNED_WORDS = ("claude", "agents", "gemini", "kickoff", "progress", "blockers", "init.sh")
GITIGNORE = "artifacts/*\n!artifacts/gates/\n!artifacts/gates/**\n*.pyc\ndata_external/\n"


def _posix(p: str | pathlib.Path) -> str:
    return str(p).replace("\\", "/")


def _env() -> dict[str, str]:
    bdir = pathlib.Path(BASH).parent
    extra = [str(bdir)]
    usr = bdir.parent / "usr" / "bin"
    if usr.is_dir():
        extra.append(str(usr))
    return {
        **os.environ,
        "PATH": os.pathsep.join([*extra, os.environ.get("PATH", "")]),
        # Hermetic line endings: the user's global core.autocrlf=true (Windows) made `git status` in the stacked
        # public clone report CRLF-only changes on some runs; the repository's .gitattributes is not in these fixtures.
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "core.autocrlf",
        "GIT_CONFIG_VALUE_0": "false",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }


def _assert_public_tree(files: list[str]) -> None:
    """Each excluded path is gone, each kept path is present, and no excluded name survives anywhere."""
    for rel in EXCLUDED:
        assert rel not in files, rel
    for rel in KEPT:
        assert rel in files, rel
    for f in files:
        low = f.lower()
        for word in BANNED_WORDS:
            assert word not in low, f
        assert not low.startswith((".venv/", "data_external/")), f
        assert "__pycache__" not in low, f
        assert "_cache/" not in low, f
        assert not f.startswith("artifacts/") or f.startswith("artifacts/gates/"), f


def git(repo: pathlib.Path, *args: str) -> str:
    """Run git in ``repo`` and return stripped stdout."""
    r = subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
        env=_env(),
    )
    return r.stdout.strip()


def _write(repo: pathlib.Path, rel: str, text: str) -> None:
    f = repo / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8", newline="\n")


def run_script(repo: pathlib.Path, *args: str) -> subprocess.CompletedProcess:
    """Run the real export script from inside ``repo``."""
    return subprocess.run(
        [BASH, _posix(SCRIPT), *args], cwd=repo, capture_output=True, text=True, env=_env(), check=False
    )


@pytest.fixture(autouse=True)
def _need_tools():
    assert shutil.which("jq"), "jq must be on PATH"
    assert shutil.which("git"), "git must be on PATH"


@pytest.fixture
def clone(tmp_path):
    """Build a throwaway clone (with an origin it must never push to) holding excluded and kept files."""
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True, env=_env())
    work = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(origin), str(work)], check=True, capture_output=True, env=_env())
    git(work, "checkout", "-q", "-B", "main")
    for rel, text in FILES.items():
        _write(work, rel, text)
    _write(work, ".gitignore", GITIGNORE)
    _write(work, "phase_gates.json", json.dumps(GATES))
    git(work, "add", "-f", "-A")
    git(work, "commit", "-q", "-m", "initial fixture")
    git(work, "tag", "gate-00")
    git(work, "tag", "gate-01")
    git(work, "push", "-q", "origin", "main")
    return work, origin


def test_exports_single_trailer_free_orphan_snapshot_without_private_paths(clone):
    """Exclusions hold, the branch is one parentless commit with the specified message, and nothing is pushed."""
    work, origin = clone
    head = git(work, "rev-parse", "HEAD")
    short = git(work, "rev-parse", "--short", "HEAD")
    r = run_script(work)
    assert r.returncode == 0, r.stderr

    files = git(work, "ls-tree", "-r", "--name-only", "public").splitlines()
    _assert_public_tree(files)
    assert git(work, "rev-list", "--count", "public") == "1"
    assert git(work, "rev-list", "--max-parents=0", "public") == git(work, "rev-parse", "public")

    body = git(work, "log", "-1", "--format=%B", "public")
    assert body == f"eq-hazard: snapshot of main at {short} (gate-01 Ground motions, I/O and provenance)"
    for banned in ("co-authored-by", "generated with", "signed-off-by"):
        assert banned not in body.lower()

    assert git(work, "rev-parse", "HEAD") == head
    assert git(work, "branch", "--show-current") == "main"
    assert git(work, "status", "--porcelain") == ""
    assert git(work, "worktree", "list").count("\n") == 0
    heads = git(origin, "for-each-ref", "--format=%(refname)", "refs/heads")
    assert heads == "refs/heads/main", "export must never push"
    assert "git push" in r.stdout


def test_script_never_executes_a_push():
    """No line of the script runs git push; the only mention is inside echo text."""
    for ln in SCRIPT.read_text(encoding="utf-8").splitlines():
        stripped = ln.strip()
        if "git push" in stripped and not stripped.startswith("#"):
            assert stripped.startswith('echo "'), ln


def test_dirty_tree_is_refused_and_no_branch_is_created(clone):
    """An untracked or modified file stops the export."""
    work, _ = clone
    _write(work, "stray.txt", "x\n")
    r = run_script(work)
    assert r.returncode != 0
    assert "dirty" in r.stderr
    assert git(work, "branch", "--list", "public") == ""
    (work / "stray.txt").unlink()
    _write(work, "README.md", "changed\n")
    assert "dirty" in run_script(work).stderr


def test_non_terminal_phase_is_refused_unless_allowed(clone):
    """A phase that is neither passed nor passed_with_blocks needs --allow-partial."""
    work, _ = clone
    gates = {"phases": [*GATES["phases"], {"id": "02", "title": "Open", "status": "in_progress"}]}
    _write(work, "phase_gates.json", json.dumps(gates))
    git(work, "commit", "-q", "-am", "open phase")
    refused = run_script(work)
    assert refused.returncode != 0
    assert "phase 02" in refused.stderr
    assert git(work, "branch", "--list", "public") == ""
    allowed = run_script(work, "--allow-partial", "02")
    assert allowed.returncode == 0, allowed.stderr
    assert git(work, "rev-list", "--count", "public") == "1"


def test_existing_public_branch_needs_replace(clone):
    """A second export refuses until --replace, then leaves exactly one commit."""
    work, _ = clone
    assert run_script(work).returncode == 0
    again = run_script(work)
    assert again.returncode != 0
    assert "--replace" in again.stderr
    _write(work, "NEW.md", "n\n")
    git(work, "add", "NEW.md")
    git(work, "commit", "-q", "-m", "more")
    assert run_script(work, "--replace").returncode == 0
    assert git(work, "rev-list", "--count", "public") == "1"
    assert "NEW.md" in git(work, "ls-tree", "-r", "--name-only", "public")


def test_session_url_and_ignored_tracked_files_abort(clone):
    """A Claude session URL, or a tracked file matching .gitignore, aborts the export."""
    work, _ = clone
    url = "https://claude.ai/code/" + "session_01AbCdEf"
    _write(work, "NOTES.md", f"see {url}\n")
    git(work, "add", "NOTES.md")
    git(work, "commit", "-q", "-m", "notes")
    r = run_script(work)
    assert r.returncode != 0
    assert "session URL" in r.stderr
    assert git(work, "branch", "--list", "public") == ""
    git(work, "rm", "-q", "NOTES.md")
    _write(work, "junk.pyc", "x\n")
    git(work, "add", "-f", "junk.pyc")
    git(work, "commit", "-q", "-m", "ignored file tracked")
    r = run_script(work)
    assert r.returncode != 0
    assert ".gitignore" in r.stderr


def test_rule_text_naming_trailers_and_session_prefix_is_allowed(clone):
    """KICKOFF-style rule text that names Co-Authored-By or the bare session prefix does not abort."""
    work, _ = clone
    _write(work, "CONTRIBUTING.md", "no `Co-Authored-By`; links look like `claude.ai/code/" + "session_`\n")
    git(work, "add", "CONTRIBUTING.md")
    git(work, "commit", "-q", "-m", "rules")
    r = run_script(work)
    assert r.returncode == 0, r.stderr


def test_no_gate_tag_still_exports(clone):
    """Without any gate tag the label says so."""
    work, _ = clone
    git(work, "tag", "-d", "gate-00")
    git(work, "tag", "-d", "gate-01")
    assert run_script(work).returncode == 0
    assert git(work, "log", "-1", "--format=%s", "public").endswith("(no gate tag)")


def test_stack_mode_adds_fast_forward_snapshots_and_skips_unchanged(clone, tmp_path):
    """--stack DIR: snapshots stack linearly in a separate clone, exclusions hold, no change means no commit."""
    work, origin = clone
    pub = tmp_path / "public-clone"
    subprocess.run(["git", "init", "-q", "-b", "main", str(pub)], check=True, env=_env())

    first = run_script(work, "--stack", _posix(pub))
    assert first.returncode == 0, first.stderr
    assert git(pub, "rev-list", "--count", "HEAD") == "1"
    files = git(pub, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    _assert_public_tree(files)
    assert git(pub, "status", "--porcelain") == ""

    again = run_script(work, "--stack", _posix(pub))
    assert again.returncode == 0, again.stderr
    assert "nothing to commit" in again.stdout
    assert git(pub, "rev-list", "--count", "HEAD") == "1"

    _write(work, "NEW.md", "n\n")
    (work / "README.md").unlink()
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", "more")
    third = run_script(work, "--stack", _posix(pub))
    assert third.returncode == 0, third.stderr
    assert git(pub, "rev-list", "--count", "HEAD") == "2"
    files = git(pub, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    assert "NEW.md" in files
    assert "README.md" not in files
    assert git(pub, "rev-list", "--max-parents=0", "HEAD") != git(pub, "rev-parse", "HEAD")
    for body in git(pub, "log", "--format=%B").split("\n\n"):
        for banned in ("co-authored-by", "generated with", "signed-off-by"):
            assert banned not in body.lower()
    assert git(origin, "for-each-ref", "--format=%(refname)", "refs/heads") == "refs/heads/main"
    assert git(work, "branch", "--list", "public") == ""


def test_stack_mode_refuses_this_repository_as_target(clone):
    """The publish clone must be a different repository from the one being exported."""
    work, _ = clone
    r = run_script(work, "--stack", _posix(work))
    assert r.returncode != 0


@pytest.mark.parametrize("stack", [False, True])
def test_unlisted_file_with_an_excluded_name_aborts_both_modes(clone, tmp_path, stack):
    """The final git ls-files guard stops a file whose name carries an excluded word but escapes the exclusions."""
    work, _ = clone
    _write(work, "notes/claude_tips.txt", "x\n")
    git(work, "add", "notes/claude_tips.txt")
    git(work, "commit", "-q", "-m", "stray private note")
    args: list[str] = []
    pub = tmp_path / "public-clone"
    if stack:
        subprocess.run(["git", "init", "-q", "-b", "main", str(pub)], check=True, env=_env())
        args = ["--stack", _posix(pub)]
    r = run_script(work, *args)
    assert r.returncode != 0
    assert "excluded names still tracked" in r.stderr
    assert "notes/claude_tips.txt" in r.stderr
    assert git(work, "branch", "--list", "public") == ""
    if stack:
        head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=pub, capture_output=True, check=False)
        assert head.returncode != 0, "no snapshot commit may be written"
