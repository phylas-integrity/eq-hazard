# Golden file changes

Goldens under `tests/regression/_golden/` change only through

```text
uv run python scripts/regen_golden.py <node id> --reason "<physics or numerics change>"
```

which appends an entry to this file with per-key maximum absolute and relative changes, the reason, the git SHA
before regeneration and the date. The verifier approves each entry in the next gate review. Editing a golden by
hand to make a test pass is forbidden (KICKOFF.md, non-negotiable 1).

Entry format:

```text
## <YYYY-MM-DD> <test node id>
- Reason: <physics or numerics change>
- Git SHA before regeneration: <sha>
- Verifier approval: <APPROVED (gate review reference) | PENDING>
- `<golden file>`
  - <key>: max_abs=<..> max_rel=<..>
```

No goldens exist yet (Phase 0).
