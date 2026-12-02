"""No commit message carries a trailer and no git remote exists (criterion P00-C13; non-negotiables 7 and 8).

Trailers are checked in commit messages only; rule text inside KICKOFF files is not scanned here.
"""

import pathlib
import re
import subprocess

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]

# Built from parts so this file never contains a literal session URL.
SESSION = "claude" + r"\.ai/code/" + "session_"
PATTERNS = {
    "Co-Authored-By trailer": re.compile(r"^\s*co-authored-by\s*:", re.IGNORECASE | re.MULTILINE),
    "Signed-off-by trailer": re.compile(r"^\s*signed-off-by\s*:", re.IGNORECASE | re.MULTILINE),
    "Generated with line": re.compile(r"generated\s+with", re.IGNORECASE),
    "session link": re.compile(SESSION, re.IGNORECASE),
}


def violations(message: str) -> list[str]:
    """Return the names of the forbidden patterns found in one commit message."""
    return [name for name, pat in PATTERNS.items() if pat.search(message)]


def _git(repo: pathlib.Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return r.stdout


def _messages(repo: pathlib.Path) -> list[tuple[str, str]]:
    """Return (sha, full message) for every commit reachable from any ref."""
    out = _git(repo, "log", "--all", "--format=%H%x1f%B%x1e")
    pairs = []
    for rec in out.split("\x1e"):
        if rec.strip():
            sha, _, body = rec.partition("\x1f")
            pairs.append((sha.strip(), body))
    return pairs


def test_no_commit_message_in_the_repository_carries_a_trailer():
    """Every reachable commit message is free of Co-Authored-By, Generated with and session links."""
    bad = {sha[:10]: v for sha, msg in _messages(ROOT) if (v := violations(msg))}
    assert bad == {}, f"commit messages with forbidden trailers: {bad}"


def test_no_git_remote_is_configured():
    """Publishing is a human step through scripts/export_public.sh; the working repo has no remote."""
    assert _git(ROOT, "remote").strip() == ""


def test_detector_flags_each_forbidden_form():
    """The scanner catches each form, in any letter case, and passes a clean message."""
    session_url = "https://claude." + "ai/code/" + "session_01Abc"
    cases = {
        "msg\n\nCo-Authored-By: Someone <a@b.c>": "Co-Authored-By trailer",
        "msg\n\nco-authored-by: x": "Co-Authored-By trailer",
        "msg\n\nSigned-off-by: x <y@z>": "Signed-off-by trailer",
        "msg\n\nGenerated with [Tool](http://x)": "Generated with line",
        f"msg\n\n{session_url}": "session link",
    }
    for message, expected in cases.items():
        assert expected in violations(message), message
    assert violations("phase0/foundation: import harness | tests: green | evidence: 3 passed\n") == []


def test_scanner_reads_real_history_of_a_scratch_repo(tmp_path):
    """A scratch repo with one clean and one trailer commit is scanned correctly end to end."""
    cfg = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "f").write_text("1", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "f"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), *cfg, "commit", "-q", "-m", "clean"], check=True)
    (tmp_path / "f").write_text("2", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(tmp_path), *cfg, "commit", "-q", "-a", "-m", "dirty", "-m", "Co-Authored-By: X <x@y.z>"],
        check=True,
    )
    flagged = [msg for _, msg in _messages(tmp_path) if violations(msg)]
    assert len(flagged) == 1
    assert flagged[0].startswith("dirty")
