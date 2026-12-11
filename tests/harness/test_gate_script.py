"""scripts/gate.py refuses invalid transitions (criterion P00-C08).

The module is loaded from its path and pointed at a temporary seed, gate file and
artifacts directory; pytest invocations are replaced by a recorded fake.
"""

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "gate.py"

SHA = "a" * 40  # a full commit sha, as git rev-parse HEAD prints it

SEED = {
    "schema": 1,
    "phases": [
        {
            "id": "00",
            "title": "Base",
            "depends_on": [],
            "criteria": [
                {"id": "P00-C01", "desc": "a", "test": "tests/a.py"},
                {"id": "P00-C02", "desc": "b", "test": "tests/b.py -k x", "env": "gpu"},
            ],
        },
        {
            "id": "01",
            "title": "Next",
            "depends_on": ["00"],
            "criteria": [{"id": "P01-C01", "desc": "c", "test": "tests/c.py"}],
        },
    ],
}


@pytest.fixture
def gate(tmp_path, monkeypatch):
    """Load scripts/gate.py against a temporary seed, gate file and artifacts dir, with a fake pytest runner."""
    spec = importlib.util.spec_from_file_location("gate_under_test", SCRIPT)
    assert spec
    assert spec.loader
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    (tmp_path / "phase_gates.seed.json").write_text(json.dumps(SEED))
    (tmp_path / "BLOCKERS.md").write_text("# Blockers\n")
    monkeypatch.setattr(g, "ROOT", tmp_path)
    monkeypatch.setattr(g, "GATES", tmp_path / "phase_gates.json")
    monkeypatch.setattr(g, "SEED", tmp_path / "phase_gates.seed.json")
    monkeypatch.setattr(g, "ART", tmp_path / "artifacts" / "gates")
    monkeypatch.setattr(g, "head", lambda: SHA)
    monkeypatch.setattr(g, "tree_clean", lambda: True)
    g.since = {}
    monkeypatch.setattr(g, "changed_since", lambda sha: g.since.get(sha))
    g.calls = []
    g.fail_ids = set()

    def fake_run(cmd, cwd=None, capture_output=False, text=False, **kw):
        g.calls.append(cmd)
        target = cmd[-1] if "-k" not in cmd else cmd[-3]
        rc = 1 if any(target.endswith(f) for f in g.fail_ids) else 0
        return subprocess.CompletedProcess(cmd, rc, stdout=f"{target} rc={rc}\n", stderr="")

    monkeypatch.setattr(g.subprocess, "run", fake_run)
    return g


def _exit(fn, *args):
    with pytest.raises(SystemExit) as e:
        fn(*args)
    return e.value.code


def test_init_defaults_and_refuses_overwrite(gate, capsys):
    """--init adds passes/blocked/evidence and env=cpu, then refuses to overwrite the gate file."""
    gate.cmd_init()
    assert "initialized phase_gates.json with 3 criteria" in capsys.readouterr().out
    d = json.loads(gate.GATES.read_text())
    c1, c2 = d["phases"][0]["criteria"]
    assert (c1["passes"], c1["blocked"], c1["block_reason"], c1["evidence"], c1["env"]) == (
        False,
        False,
        None,
        None,
        "cpu",
    )
    assert c2["env"] == "gpu"
    assert c1["reference_keys"] == []
    assert "refusing to overwrite" in _exit(gate.cmd_init)


def test_check_runs_only_cpu_criteria(gate, capsys):
    """--check runs each CPU criterion's pytest target, writes artifacts/gates/NN.json, and passes."""
    gate.cmd_init()
    assert _exit(gate.cmd_check, "00") == 0
    assert len(gate.calls) == 1
    assert gate.calls[0][:3] == ["uv", "run", "pytest"]
    assert gate.calls[0][-1] == "tests/a.py"
    out = json.loads((gate.ART / "00.json").read_text())
    assert out["sha"] == SHA
    assert [r["id"] for r in out["results"]] == ["P00-C01"]
    assert capsys.readouterr().out.strip().endswith("GATE 00 PASS")


def test_check_fails_on_red_or_red_deps(gate, capsys):
    """A failing criterion, or unmet dependencies, make --check print GATE FAIL and exit 1."""
    gate.cmd_init()
    gate.fail_ids = {"tests/a.py"}
    assert _exit(gate.cmd_check, "00") == 1
    assert "GATE 00 FAIL" in capsys.readouterr().out
    gate.fail_ids = set()
    assert _exit(gate.cmd_check, "01") == 1
    out = capsys.readouterr().out
    assert "dependencies not green" in out
    assert "GATE 01 FAIL" in out


def test_verdict_validates(gate):
    """--verdict accepts only PASS or FAIL and records the sha."""
    assert "verdict must be PASS or FAIL" in _exit(gate.cmd_verdict, "00", "MAYBE", "")
    gate.cmd_verdict("00", "FAIL", "found a gap")
    rec = json.loads((gate.ART / "00.verifier.json").read_text())
    assert (rec["verdict"], rec["note"], rec["sha"]) == ("FAIL", "found a gap", SHA)


def test_mark_refuses_invalid_transitions(gate):
    """--mark needs check results, a PASS verdict, all-green results, green deps and every criterion."""
    gate.cmd_init()
    assert "missing check results" in _exit(gate.cmd_mark, "00")
    gate.fail_ids = {"tests/a.py"}
    _exit(gate.cmd_check, "00")
    gate.cmd_verdict("00", "PASS", "")
    assert "check results contain failures" in _exit(gate.cmd_mark, "00")
    gate.fail_ids = set()
    _exit(gate.cmd_check, "00")
    gate.cmd_verdict("00", "FAIL", "")
    assert "verifier verdict is not PASS" in _exit(gate.cmd_mark, "00")
    gate.cmd_verdict("00", "PASS", "")
    res = json.loads((gate.ART / "00.json").read_text())
    res["results"] = []
    (gate.ART / "00.json").write_text(json.dumps(res))
    assert "P00-C01 missing from check results" in _exit(gate.cmd_mark, "00")
    _exit(gate.cmd_check, "00")
    gate.cmd_mark("00")
    d = json.loads(gate.GATES.read_text())
    ph = d["phases"][0]
    assert ph["status"] == "passed"
    assert ph["criteria"][0]["passes"] is True
    assert ph["criteria"][0]["evidence"]["sha"] == SHA
    assert ph["criteria"][1]["passes"] is False


def test_mark_refuses_red_dependencies(gate):
    """A phase cannot be marked while a dependency has a failing CPU criterion."""
    gate.cmd_init()
    (gate.ART).mkdir(parents=True)
    (gate.ART / "01.json").write_text(
        json.dumps({"sha": SHA, "results": [{"id": "P01-C01", "passed": True, "tail": ""}]})
    )
    gate.cmd_verdict("01", "PASS", "")
    assert "dependencies not green" in _exit(gate.cmd_mark, "01")


def test_block_requires_blockers_entry(gate, capsys):
    """--block refuses without a BLOCKERS.md entry naming the criterion, and unknown ids."""
    gate.cmd_init()
    assert "add a BLOCKERS.md entry for P01-C01 first" in _exit(gate.cmd_block, "01", "P01-C01", "why")
    (gate.ROOT / "BLOCKERS.md").write_text("# Blockers\n## P01-C01 (2026-11-16)\n## P01-C99 (2026-11-16)\n")
    assert "unknown criterion P01-C99" in _exit(gate.cmd_block, "01", "P01-C99", "why")
    gate.cmd_block("01", "P01-C01", "reference unverified")
    c = json.loads(gate.GATES.read_text())["phases"][1]["criteria"][0]
    assert (c["blocked"], c["block_reason"], c["passes"]) == (True, "reference unverified", False)


def test_ingest_only_non_cpu(gate, tmp_path):
    """--ingest marks passing gpu/oracle criteria only; CPU criteria need --check and --mark."""
    gate.cmd_init()
    res = tmp_path / "gpu.json"
    res.write_text(
        json.dumps(
            {
                "sha": "g",
                "results": [
                    {"id": "P00-C01", "passed": True, "tail": ""},
                    {"id": "P00-C02", "passed": True, "tail": "ok"},
                ],
            }
        )
    )
    gate.cmd_ingest("00", str(res))
    c1, c2 = json.loads(gate.GATES.read_text())["phases"][0]["criteria"]
    assert c1["passes"] is False
    assert c2["passes"] is True
    assert c2["evidence"]["env"] == "gpu"


def test_all_cpu_resolved(gate):
    """--all-cpu-resolved exits 0 only when every CPU criterion passes or is blocked."""
    gate.cmd_init()
    assert _exit(gate.cmd_all_cpu_resolved) == 1
    d = json.loads(gate.GATES.read_text())
    for ph in d["phases"]:
        for c in ph["criteria"]:
            if c["env"] == "cpu":
                c["blocked"] = True
    gate.save(d)
    assert _exit(gate.cmd_all_cpu_resolved) == 0


def test_status_on_real_gate_file():
    """--status on the committed gate file lists every phase of the seed (00 to 11) with their CPU counts."""
    r = subprocess.run([sys.executable, str(SCRIPT), "--status"], capture_output=True, text=True, cwd=ROOT, check=False)
    assert r.returncode == 0, r.stderr
    rows = r.stdout.strip().splitlines()
    assert rows[0].startswith("phase")
    seed = json.loads((ROOT / "phase_gates.seed.json").read_text(encoding="utf-8"))
    assert len(rows) == 1 + len(seed["phases"])
    assert [r[:2] for r in rows[1:]] == [p["id"] for p in seed["phases"]]
    assert rows[1].startswith("00")


REG_UNVERIFIED = '[k1]\nvalue = nan\nstatus = "UNVERIFIED"\nquote = ""\nlocator = "l"\nsource = "s"\n'
REG_VERIFIED = '[k1]\nvalue = 1.0\nstatus = "VERIFIED"\nquote = "q"\nlocator = "l"\nsource = "s"\n'


def _with_reference_criterion(gate, registry_text):
    """Init, add a second CPU criterion P00-C03 with reference key k1 to phase 00, and write a registry."""
    gate.cmd_init()
    d = json.loads(gate.GATES.read_text())
    d["phases"][0]["criteria"].append(
        {
            "id": "P00-C03",
            "desc": "r",
            "test": "tests/r.py",
            "env": "cpu",
            "reference_keys": ["k1"],
            "passes": False,
            "blocked": False,
            "block_reason": None,
            "evidence": None,
        }
    )
    gate.save(d)
    reg = gate.ROOT / "src" / "eqhazard" / "references" / "registry.toml"
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(registry_text)
    (gate.ROOT / "BLOCKERS.md").write_text("# Blockers\n## P00-C03 (2026-11-19)\n## P00-C01 (2026-11-19)\n")


def test_reference_block_needs_unverified_key(gate):
    """--block --kind reference refuses a criterion without an UNVERIFIED reference key; kind is validated."""
    _with_reference_criterion(gate, REG_VERIFIED)
    assert "needs an UNVERIFIED reference key" in _exit(gate.cmd_block, "00", "P00-C03", "why", "reference")
    assert "needs an UNVERIFIED reference key" in _exit(gate.cmd_block, "00", "P00-C01", "why", "reference")
    assert "block kind must be" in _exit(gate.cmd_block, "00", "P00-C03", "why", "maybe")
    (gate.ROOT / "src" / "eqhazard" / "references" / "registry.toml").write_text(REG_UNVERIFIED)
    gate.cmd_block("00", "P00-C03", "k1 unverified", "reference")
    c = json.loads(gate.GATES.read_text())["phases"][0]["criteria"][2]
    assert (c["blocked"], c["block_kind"], c["passes"]) == (True, "reference", False)


def test_passed_with_blocks_is_green_for_dependents(gate, capsys):
    """Human rule 3: a reference-blocked criterion makes the phase passed_with_blocks and green for dependents.

    Even with its test failing, --check passes and --mark sets passed_with_blocks; the criterion stays
    unpassed and blocked.
    """
    _with_reference_criterion(gate, REG_UNVERIFIED)
    gate.cmd_block("00", "P00-C03", "k1 unverified", "reference")
    gate.fail_ids = {"tests/r.py"}
    assert _exit(gate.cmd_check, "00") == 0
    out = capsys.readouterr().out
    assert "P00-C03    FAIL  rc=1  (blocked: unverified reference)" in out
    assert "GATE 00 PASS" in out
    gate.cmd_verdict("00", "PASS", "")
    gate.cmd_mark("00")
    d = json.loads(gate.GATES.read_text())
    ph = d["phases"][0]
    assert ph["status"] == "passed_with_blocks"
    c1, _, c3 = ph["criteria"]
    assert (c1["passes"], c3["passes"], c3["blocked"], c3["evidence"]) == (True, False, True, None)
    assert gate.deps_green(d, d["phases"][1])
    gate.cmd_status()
    row = next(r for r in capsys.readouterr().out.splitlines() if r.startswith("00"))
    assert "1/2" in row
    assert "passed_with_blocks" in row
    assert _exit(gate.cmd_all_cpu_resolved) == 1


def test_non_reference_block_keeps_dependents_red(gate):
    """A block for any other reason fails --check if its test fails, refuses --mark, and keeps dependents red."""
    _with_reference_criterion(gate, REG_UNVERIFIED)
    gate.cmd_block("00", "P00-C03", "bad numerics", "other")
    gate.fail_ids = {"tests/r.py"}
    assert _exit(gate.cmd_check, "00") == 1
    gate.fail_ids = set()
    assert _exit(gate.cmd_check, "00") == 0
    gate.cmd_verdict("00", "PASS", "")
    assert "blocked for a non-reference reason" in _exit(gate.cmd_mark, "00")
    d = json.loads(gate.GATES.read_text())
    d["phases"][0]["status"] = "passed_with_blocks"
    d["phases"][0]["criteria"][0]["passes"] = True
    gate.save(d)
    assert not gate.deps_green(json.loads(gate.GATES.read_text()), d["phases"][1])


def test_stale_reference_block_and_unblock(gate):
    """Once the key is VERIFIED, --mark refuses the stale block; --unblock clears it and the phase marks passed."""
    _with_reference_criterion(gate, REG_UNVERIFIED)
    gate.cmd_block("00", "P00-C03", "k1 unverified", "reference")
    (gate.ROOT / "src" / "eqhazard" / "references" / "registry.toml").write_text(REG_VERIFIED)
    _exit(gate.cmd_check, "00")
    gate.cmd_verdict("00", "PASS", "")
    assert "reference keys are VERIFIED; --unblock" in _exit(gate.cmd_mark, "00")
    gate.cmd_unblock("00", "P00-C03")
    c = json.loads(gate.GATES.read_text())["phases"][0]["criteria"][2]
    assert (c["blocked"], c["block_reason"], "block_kind" in c) == (False, None, False)
    assert "is not blocked" in _exit(gate.cmd_unblock, "00", "P00-C03")
    assert "unknown criterion" in _exit(gate.cmd_unblock, "00", "P00-C99")
    gate.cmd_mark("00")
    assert json.loads(gate.GATES.read_text())["phases"][0]["status"] == "passed"


def test_reference_block_needs_blockers_entry_at_mark(gate):
    """--mark refuses passed_with_blocks if the BLOCKERS.md entry for the blocked criterion is gone."""
    _with_reference_criterion(gate, REG_UNVERIFIED)
    gate.cmd_block("00", "P00-C03", "k1 unverified", "reference")
    _exit(gate.cmd_check, "00")
    gate.cmd_verdict("00", "PASS", "")
    (gate.ROOT / "BLOCKERS.md").write_text("# Blockers\n")
    assert "P00-C03 has no BLOCKERS.md entry" in _exit(gate.cmd_mark, "00")


REG_SPLIT_PARTIAL = (
    '[k1.a]\nvalue = 1.0\nstatus = "VERIFIED"\nquote = "q"\nlocator = "l"\nsource = "s"\n'
    '[k1.b]\nvalue = nan\nstatus = "UNVERIFIED"\nquote = ""\nlocator = "l"\nsource = "s"\n'
)


def test_split_reference_key_is_verified_only_when_all_sub_keys_are(gate):
    """A reference key split into sub-keys is UNVERIFIED while any sub-key is; VERIFIED once all are."""
    _with_reference_criterion(gate, REG_SPLIT_PARTIAL)
    c = json.loads(gate.GATES.read_text())["phases"][0]["criteria"][2]
    assert gate.unverified_keys(c) == ["k1"]
    gate.cmd_block("00", "P00-C03", "k1.b unverified", "reference")
    reg = gate.ROOT / "src" / "eqhazard" / "references" / "registry.toml"
    reg.write_text(
        REG_SPLIT_PARTIAL.replace('nan\nstatus = "UNVERIFIED"\nquote = ""', '2.0\nstatus = "VERIFIED"\nquote = "q"')
    )
    assert gate.unverified_keys(c) == []
    _exit(gate.cmd_check, "00")
    gate.cmd_verdict("00", "PASS", "")
    assert "reference keys are VERIFIED; --unblock" in _exit(gate.cmd_mark, "00")
    reg.write_text("[k1]\n")
    assert gate.unverified_keys(c) == ["k1"]


# ------------------------------------------------ --mark binds the records to HEAD and a clean tree (sixth verification)


def _ready(gate):
    """Init, run --check and a PASS verdict at HEAD: everything --mark needs."""
    gate.cmd_init()
    _exit(gate.cmd_check, "00")
    gate.cmd_verdict("00", "PASS", "")


def _forge(gate, name, **fields):
    path = gate.ART / name
    rec = json.loads(path.read_text())
    rec.update(fields)
    path.write_text(json.dumps(rec))


def test_mark_refuses_forged_records_with_a_foreign_sha(gate):
    """A hand-written check record and PASS verdict carrying sha 0000 do not mark the gate."""
    _ready(gate)
    _forge(gate, "00.json", sha="0" * 40)
    _forge(gate, "00.verifier.json", sha="0" * 40)
    assert "does not match HEAD" in _exit(gate.cmd_mark, "00")
    assert json.loads(gate.GATES.read_text())["phases"][0].get("status") is None


@pytest.mark.parametrize("name", ["00.json", "00.verifier.json"])
def test_mark_refuses_either_record_at_another_sha(gate, name):
    """Each record is checked on its own: a stale check or a stale verdict is refused."""
    _ready(gate)
    _forge(gate, name, sha="b" * 40)
    out = _exit(gate.cmd_mark, "00")
    assert "does not match HEAD" in out
    assert name in out


@pytest.mark.parametrize("sha", ["deadbeef", "", "A" * 40, "g" * 40, 7])
def test_mark_refuses_a_sha_that_is_not_a_full_commit_id(gate, sha):
    """Abbreviated, empty, upper-case, non-hex or non-string shas are not accepted, even if they equal head()."""
    _ready(gate)
    _forge(gate, "00.json", sha=sha)
    assert "does not match HEAD" in _exit(gate.cmd_mark, "00")


def test_mark_refuses_a_dirty_tree(gate, monkeypatch):
    """Uncommitted changes to tracked files mean the records describe something other than the tree."""
    _ready(gate)
    monkeypatch.setattr(gate, "tree_clean", lambda: False)
    assert "working tree is not clean" in _exit(gate.cmd_mark, "00")


def test_mark_accepts_records_one_artifact_only_commit_behind(gate):
    """Committing artifacts/gates/*.json moves HEAD without changing code: records at the parent still count."""
    _ready(gate)
    parent = "c" * 40
    _forge(gate, "00.json", sha=parent)
    _forge(gate, "00.verifier.json", sha=parent)
    gate.since[parent] = ["artifacts/gates/00.json", "artifacts/gates/00.verifier.json"]
    gate.cmd_mark("00")
    assert json.loads(gate.GATES.read_text())["phases"][0]["status"] == "passed"


@pytest.mark.parametrize("changed", [["src/eqhazard/x.py"], ["artifacts/gates/00.json", "phase_gates.json"], []])
def test_mark_refuses_records_behind_a_commit_that_changed_other_files(gate, changed):
    """Only artifacts/gates may differ between the recorded sha and HEAD; an unknown commit (None) is refused too."""
    _ready(gate)
    parent = "c" * 40
    _forge(gate, "00.json", sha=parent)
    _forge(gate, "00.verifier.json", sha=parent)
    gate.since[parent] = changed
    if changed == []:
        del gate.since[parent]
    assert "does not match HEAD" in _exit(gate.cmd_mark, "00")


def test_pass_verdict_needs_a_clean_tree_and_a_real_sha(gate, monkeypatch):
    """A PASS verdict records the sha it verified, so it refuses a dirty tree; FAIL may be recorded anyway."""
    monkeypatch.setattr(gate, "tree_clean", lambda: False)
    assert "working tree is not clean" in _exit(gate.cmd_verdict, "00", "PASS", "")
    assert not (gate.ART / "00.verifier.json").exists()
    gate.cmd_verdict("00", "FAIL", "dirty is fine for a FAIL")
    monkeypatch.setattr(gate, "tree_clean", lambda: True)
    monkeypatch.setattr(gate, "head", lambda: "")
    assert "cannot read HEAD" in _exit(gate.cmd_verdict, "00", "PASS", "")


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True, capture_output=True, text=True
    )


def test_real_git_helpers_head_clean_and_changed_since(tmp_path):
    """head, tree_clean and changed_since against a real repository."""
    spec = importlib.util.spec_from_file_location("gate_real_git", SCRIPT)
    assert spec
    assert spec.loader
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    g.ROOT = tmp_path
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a\n")
    (tmp_path / "artifacts" / "gates").mkdir(parents=True)
    (tmp_path / "artifacts" / "gates" / "00.json").write_text("{}\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "one")
    first = g.head()
    assert len(first) == 40
    assert g.tree_clean()
    (tmp_path / "untracked.txt").write_text("u\n")
    assert g.tree_clean(), "untracked files do not make the tree dirty"
    (tmp_path / "artifacts" / "gates" / "00.json").write_text('{"x": 1}\n')
    assert g.tree_clean(), "gate.py's own records under artifacts/gates are exempt"
    (tmp_path / "a.txt").write_text("changed\n")
    assert not g.tree_clean()
    (tmp_path / "a.txt").write_text("a\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "artifacts only")
    assert g.changed_since(first) == ["artifacts/gates/00.json", "untracked.txt"]
    assert g.changed_since("0" * 40) is None
    assert g.changed_since("not a sha") is None
