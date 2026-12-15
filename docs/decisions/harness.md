# Harness import record

Imported from `phylas-integrity/cfdlab` at commit `0284b8e5b74661884684eac0eb8ec644f40fb418` (fetched with `git fetch --depth 1`; the pinned commit was fetchable, so no fallback to main).
The sha256 column is the hash of the adapted eq-hazard file (raw bytes) at the end of Phase 0.
Substitutions applied (A0): `src/cfdlab/` to `src/eqhazard/`, `cfdlab.`/`import cfdlab`/`"cfdlab"` to `eqhazard`, `CFDLAB_` to `EQHAZARD_`,
`openfoam` to `oracle`, remaining `cfdlab` to `eqhazard`; then the hand edits listed below.

| destination | cfdlab source | source SHA | sha256 |
|---|---|---|---|
| `scripts/gate.py` | `scripts/gate.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `8b491cc9c28357f422057a15204434da6e4ca3b8c49c86f0c5aa3d73b515fa2d` |
| `scripts/guard_tests.py` | `scripts/guard_tests.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `b92c0eb091b8b61105066f5cf47686df35466f981f544deb3df2ca8c4da90a63` |
| `scripts/regen_golden.py` | `scripts/regen_golden.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `3cda5341edd15dc78e17b1b21aec133720f857fe545ec42b70e7931a97a9c0d9` |
| `scripts/vast/run_queue.sh` | `scripts/vast/run_queue.sh` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `f84166f6f9040f4df06b65945fac10a465fb0add803cdaaa7237c34a3e0f02fa` |
| `src/eqhazard/testing/tolerances.py` | `src/cfdlab/testing/tolerances.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `fa0c7fea6b8ba36f71254f538219ac0034d14a48a49db7c757a9ee1461856366` |
| `src/eqhazard/testing/provenance.py` | `src/cfdlab/testing/provenance.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `19dd8b2a21d9b9f17a00850ab4d8a0b45a252fbe2628832427fd1a44393db8ff` |
| `src/eqhazard/testing/jaxprs.py` | `src/cfdlab/testing/jaxprs.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `926cfcc0fe20e3ee9b136fe523f514eded454050a449b0541d27810b0cf96f8d` |
| `tests/conftest.py` | `tests/conftest.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `137c0e46e561b2b2d4fe8fedce34274e480abedc028ce1432d6c0b69b78753fe` |
| `tests/harness/_bash.py` | `tests/harness/_bash.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `57af1e14cd8b8bdcdcd42516ce94b72a31dab124aa55938050e14848bc4aee6f` |
| `tests/harness/test_gate_script.py` | `tests/harness/test_gate_script.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `fd3751141a9519799f1cb8f871e5e7ebbcc4346ceb7348bdce03a8ee077dfde7` |
| `tests/harness/test_guard_selftest.py` | `tests/harness/test_guard_selftest.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `2b189aeaae97b9446ee8582a5b55eaec3adb4c012016d89e1758b1c25e3c7a2b` |
| `tests/harness/test_hooks.py` | `tests/harness/test_hooks.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `0ce919b17889c456cca330a01354961018b04ab0820acc7d99609a517f1608e4` |
| `tests/harness/test_init.py` | `tests/harness/test_init.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `0066d81e81f368d691c9ec0334b1571abcc7cd717a5d32f90960ef36c126e4e6` |
| `tests/harness/test_jaxtyping_hook.py` | `tests/harness/test_jaxtyping_hook.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `b132753b14880e945efa1c663fae49f1f1462d02ca8d6ad27016d2cccc2c1d3f` |
| `tests/harness/test_provenance.py` | `tests/harness/test_provenance.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `6ff99fa0dacc47a9cf5870f480fd004bd47965b92c3c1bde436a17a33878923e` |
| `tests/harness/test_regen_golden.py` | `tests/harness/test_regen_golden.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `69046af46ed7554a94895e948909fc4a7fed3952edd30eed394c69b734d84813` |
| `tests/harness/test_docs_build.py` | `tests/harness/test_docs_build.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `2e5c0f4aba79d2a0940cb4206aa6afdfefe19f958aa011cba5ebcc5e64622b31` |
| `tests/harness/test_wheel.py` | `tests/harness/test_wheel.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `90c05b2a0e418be6af5fdadcc0d1f2636999fbe76b2d74c2ae73445d5bc03209` |
| `tests/unit/testing/test_tolerances.py` | `tests/unit/testing/test_tolerances.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `9c4611f7c757f2698139c4ba4800750401b4523d30606b179aac0263eefb2493` |
| `tests/unit/testing/test_jaxprs.py` | `tests/unit/testing/test_jaxprs.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `e0c2e3e8458536274534f3266936e8b704a54258d948777f8e58b749ea7da05f` |
| `.pre-commit-config.yaml` | `.pre-commit-config.yaml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `4c3c427e2d376f9809df2266dd9435a23f6ecf3187716903b31190f7638ebfb4` |
| `.gitattributes` | `.gitattributes` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `da0523dfd3c5b7ff875df97e19706aa71b46e5cb0e7427bc509faee725bea7c2` |
| `.python-version` | `.python-version` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `02e735b3dfe1c32833eb550b7ff8ffa17f5f2bc3fa1e7bae61a8f5a3883ce398` |
| `docs/conf.py` | `docs/conf.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `d10b85bed2daca04f49701ed2dff91cf09f7d206bf09d52203b022347c82ac9d` |
| `docs/dev/PROGRESS_TEMPLATE.md` | `docs/dev/PROGRESS_TEMPLATE.md` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `1ab44386a7c8f6732a60ddfa3e0e7f1c96edfb6676ec63bb699ade47a3f04eaa` |
| `docs/dev/CODING_STANDARDS.md` | `docs/dev/CODING_STANDARDS.md` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `a1039d5bc54cc1d507ed57bc776ba93979857f5d25b0653666d04d2113827791` |
| `docs/dev/TESTING_STANDARDS.md` | `docs/dev/TESTING_STANDARDS.md` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `d04fef2236a3770e2d54d9ae3ea439df934ba61c47890acfc2df956985e6258a` |
| `.github/workflows/fast.yml` | `.github/workflows/fast.yml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `905178ac937aa08ec9d8e481bb4d72b8ebbdf91d627c31846ad0f3826a053e14` |
| `.github/workflows/nightly.yml` | `.github/workflows/nightly.yml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `2664b579ce09e98ae50d31529dfd20b329726294bc0f6e1d675aa9ad5ce66cd5` |
| `.github/workflows/docs.yml` | `.github/workflows/docs.yml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `dbfed5e9d8a4f14f8c2ca2f0852a96b17c99890c44d92467efc65ca6103b85a9` |

## Hand edits to imported files (assumptions fixed in eq-hazard, harness logic unchanged)

Imported scripts `scripts/gate.py`, `scripts/guard_tests.py`, `scripts/regen_golden.py` and
`src/eqhazard/testing/{tolerances,provenance,jaxprs}.py` carry only the mechanical substitutions.

- `tests/harness/test_provenance.py`: `SEED_KEYS` is the 32 eq-hazard registry keys (cfdlab had 26);
  `VERIFIED_KEYS`, `ADDED_KEYS` and `SPLIT_KEYS` start empty (A0 step 5). Seed-test logic unchanged.
- `tests/harness/test_hooks.py`: project name unified to `EqHazard` in the path fixtures (the cfdlab file mixed two
  spellings); `PROTECTED` rebuilt from the A13c list plus the human-owned files in A12; `ALLOWED` is
  `gmm/ask14.py`, `tests/unit/gmm/test_ask14.py`, `PROGRESS.md`, `BLOCKERS.md`.
  `test_protect_tolerances_requires_approval` is replaced by `test_protect_tolerances_always_blocked`
  (tolerances.py, tolerances.md and gates.md are human-owned after Phase 0). Stop cases name the exact failing
  script (guard_tests, license_gate, protect_manifest) so each check is tested separately; new
  `test_stop_blocks_configured_remote`.
- `tests/harness/test_wheel.py`: criterion id P11-C02; subset is core, testing, registry; removed the
  cfdlab-only reference CSV, benchmark runner and `exponax` assertions; asserts `registry.toml` ships in the wheel.
- `tests/harness/test_gate_script.py`: `test_status_on_real_gate_file` reads `phase_gates.seed.json` instead of a
  hard-coded 17 phases and 18 rows (eq-hazard has phases 00 to 11).
- `tests/harness/test_init.py`: expected JAX line uses `jax.__version__` instead of a hard-coded string.
- `tests/harness/test_jaxtyping_hook.py`: uses `IMVector` and a `ToyIM` instead of cfdlab's `LinearSolution`.
- `tests/harness/test_docs_build.py`: criteria P00-C11 and P11-C03; also checks every stub chapter renders.
- `docs/conf.py`: dropped cfdlab's part-number hook, `BOOK_PARTS` and Binder/Colab buttons; flat toctree;
  `nb_execution_mode = "off"`; added `jupyter_execute` and `.jupyter_cache` to `exclude_patterns`.
- `docs/dev/CODING_STANDARDS.md`, `TESTING_STANDARDS.md`: edited per D2 and D3.
- `.github/workflows/*.yml`: eq-hazard fast-tier selector (adds `licensed_data`), license gate and manifest steps,
  nightly oracle job, Pages target `phylas-integrity.github.io/eq-hazard`.
- `.claude/rules/hazard.md` (not imported, written from A2b): the spec sentence "loaded through
  `reference(key).table()`" is changed to `reference(key).value` because the imported `provenance.py` returns the
  table as the `value` ndarray.
- `scripts/write_table.py` registry fields: uses `data` and `sha256` (what the imported `provenance.py` reads), not
  the `table` field named in C10.

## Other recorded decisions

- Local uv: `uv==0.13.8` is required by `pyproject.toml`; the standalone install at `C:\Users\visha\.local\bin` is used,
  not the anaconda copy (0.6.12).
- The 10 DOIs in `licensing.md` and the theory stubs were checked against Crossref (title and year match the cited
  paper); this verifies bibliographic identity only, not any equation or coefficient.
- `.gitattributes`: `* text=auto` became `* text=auto eol=lf`. With `core.autocrlf=true` on Windows a fresh clone
  checked out `.yml`, `.yaml`, `.python-version` and `.gitattributes` with CRLF, so the raw-byte sha256 values in this
  file did not match (found by P00-C01, `init.sh` on a fresh clone, which runs `test_harness_import`).
- `tests/harness/test_init.py`: the fresh clone removes its `origin` remote after cloning, because a clone always
  has one and P00-C13 requires that the working repo has no remote. The remote test itself is unchanged.

## Changes after the first independent verification of gate 00 (verifier verdict FAIL, three blockers)

- `.claude/hooks/protect-paths.sh`: A12 matched only the canonical spelling of a path. The verifier showed these all
  exited 0: `./` segments, `src/../`, `//`, a trailing dot, a trailing space, the `\?\` extended prefix.
  Paths are now canonicalized (collapse `.`, `..` and `//`; strip trailing dots and spaces per component; strip
  `\?\`) before matching. New tests: `test_protect_blocks_noncanonical_path_spellings` (7 spellings x 3 targets x
  real and CR jq) and `test_protect_still_allows_ordinary_paths_in_noncanonical_spellings`.
  Known limits, not fixed: 8.3 short names, symlinks and junctions. `protect_manifest.py --check` does not cover
  `phase_gates.json`, `references/data/` or goldens (they change legitimately), so for those the hook plus the
  `test_tables.py` hash check are the controls.
- `.claude/hooks/protect-bash.sh`: mode was 100644 in git, so `settings.json` could not run it on Linux. Now 100755;
  new test `test_every_hook_script_is_executable_in_git`.
- `.github/workflows/nightly.yml`: the weekly `mutation` job (mutmut on the tolerance helpers, Sunday cron) from
  cfdlab was dropped when the oracle job was added; Appendix H says to add the oracle job, not replace. Restored.
- `docs/dev/TESTING_STANDARDS.md`: the example now calls `harmonic(...)`, the real function.

## Changes after the second independent verification of gate 00 (verdict FAIL, three blockers)

- `.claude/hooks/protect-paths.sh` (regression found by the verifier): the first canonicalization always prefixed
  `/`, so a relative `file_path` such as `phase_gates.json` matched nothing. Relative paths are now resolved against
  the project directory. Windows spellings that really write the file were also open: NTFS alternate data streams
  (`file::$DATA`, `file:stream`), drive-relative `C:file`, `\localhost\C$\...`, `\127.0.0.1\c$\...`,
  `\?\UNC\...` and `\?\GLOBALROOT\??\C:\...`. These are blocked outright (fail closed) because no legitimate edit
  uses them; a `:` anywhere after the drive letter blocks. The hook also reads `path` and `notebook_path`, and a tool
  input that is not a JSON object is blocked. The first attempt exited inside a command substitution (the deny
  printed but exit status stayed 0); found by probing each spelling, fixed with `|| exit 2` after each `norm` call.
- `.claude/settings.json`: the protect-paths matcher now includes `NotebookEdit`; the protect-bash matcher now
  includes `PowerShell` (this machine's second shell). `protect-bash.sh` gained the PowerShell write verbs
  (`Set-Content`, `Add-Content`, `Out-File`, `New-Item`, `Remove-Item`, `Copy-Item`, `Move-Item`, `Rename-Item`,
  `[IO.File]`, `WriteAll`). New tests for all of these.
- `tests/harness/test_tables.py` (`check_tables`): P00-C15 now also flags a nested file under `data/`, any stray file
  under `references/` other than `registry.toml` and `__init__.py`, and a registry `data` path that is not directly
  `data/<name>`. `reference()` loads any path under `references/`, so those were routes around `write_table.py`.
- Known limits that remain, by design or cost: 8.3 short names, symlinks and junctions; `protect-bash.sh` is a
  heuristic (a `python -c` write whose code contains `;` can slip past it; `protect_manifest.py --check` is the
  control for human-owned files); `phase_gates.json`, `references/data/` and goldens change legitimately so the
  manifest does not pin them; a user-created `.claude/settings.local.json` is outside the manifest;
  `write_table.py` writes the table before the registry (a failure between them leaves a stray file that
  `test_tables` catches).

## Changes after the third independent verification of gate 00 (verdict FAIL, three blockers)

- `protect-paths.sh`: `..` above the drive root is clamped like Windows (`C:\..\Users\x` is `C:\Users\x`); the first version treated the drive letter as an ordinary component and `..` removed it, so the path no longer matched.
  Every path key (`file_path`, `path`, `notebook_path`) is now checked, not only the first non-null one. `docs/decisions/write_table.log` is protected from Edit and Write (the `write_table.py` last-line check relied on it).
- `check_tables` (P00-C15): file names in `data/` and registry `data` paths must match `[A-Za-z0-9_][A-Za-z0-9_.-]*\.csv` (this rejects dotfiles, backslashes, `..`, NTFS streams and sub-directories); dotfiles are scanned instead of skipped; two registry entries sharing one data path are flagged. `reference()` still loads any path under `references/`; the check, not the loader, is the control.
- `docs/dev/PROGRESS_TEMPLATE.md` (imported): `levels_or_n` and a `Session cost` line were added as A20 requires; this edit was missing from the list above.
- Not fixed, by cost: symlink routes could not be tested (the account lacks the privilege to create them).

## Changes after the fourth independent verification of gate 00 (verdict FAIL, three blockers; the gate tests themselves passed)

- `.claude/hooks/protect-paths.sh`:
  - Root-relative paths with no drive (`\Users\x`, `/Users/x`, `\..\Users\x`) resolve against the current drive on Windows. They are now checked both as given and under the
    project's drive; either reading matching blocks.
  - A path segment made only of dots or blanks other than `.` and `..` (`...`, `. `, `....`, a lone blank) is a real name that `..` can remove on Windows; the earlier
    canonicalizer dropped it. Such paths are now refused outright.
  - The canonicalizer started one `sed` per path segment, so one edit took 8 to 14 seconds here and a 600-segment path ran past 150 seconds, beyond any hook timeout. It now uses
    bash builtins only, and refuses paths longer than 1024 characters or deeper than 100 segments (no legitimate edit has them).
  - New tests: root-relative forms (4 spellings x 4 targets x 2 jq modes), dot-only and blank segments (5 x 4 x 2), the 600-segment path and a 2000-character name, and legitimate
    deep, root-relative, space-containing and other-project paths that must still pass.

## Changes after the fifth independent verification of gate 00 (four blockers)

- `.claude/hooks/protect-paths.sh`: a relative `file_path` was resolved against the project root only, so with the tool's cwd in a
  subdirectory (`src/eqhazard/testing`) `tolerances.py`, `..\..\..\phase_gates.json` and `..\..\..\CLAUDE.md` reached protected files.
  A relative path is now read against the project root, the payload `cwd` field and the hook's own cwd; a match under any reading blocks.
  With `CLAUDE_PROJECT_DIR` unset the project roots are the hook's cwd and every ancestor holding a `.claude` directory.
  Tests: `test_protect_resolves_relative_paths_against_payload_cwd`, `test_protect_cwd_relative_with_project_dir_unset`,
  `test_protect_cwd_relative_ordinary_paths_still_allowed`.
- `.claude/hooks/protect-paths.sh`: `\??\GLOBALROOT\...` and `\??\UNC\localhost\C$\...` (NT device paths without a colon) opened the file in Python and
  exited 0. Any path starting with `\??\` or `\\.\`, or containing `GLOBALROOT`, is now refused. Test: `test_protect_refuses_nt_device_paths`.
- `tests/harness/test_tables.py` (`check_tables`): a second registry key with `data = "data/ALPHA.csv"` (case alias of `alpha.csv`, same sha256)
  returned no problem and loads alpha's bytes on Windows. The duplicate-path check, the file/registry cross-check and the log-line key
  check now compare casefolded. Tests: `test_case_alias_of_a_registered_table_is_flagged`,
  `test_case_variant_registry_path_and_log_key_are_matched_case_insensitively`.
- `.claude/hooks/protect-bash.sh`, `.claude/settings.json`: `python scripts/protect_manifest.py --update` and `uv run python scripts/protect_manifest.py --update`
  passed the hook (the settings deny matched one spelling). The hook now blocks any command containing `protect_manifest` and `--update`;
  settings.json gained the `python`, `python3`, wildcard and `PowerShell` deny spellings. `gate.py --mark/--verdict/--block` stay allowed
  (the documented policy sanctions `scripts/gate.py`), so they were not widened. The user authorised the manifest refresh for this round.
- Non-blocking, done: `protect-bash.sh` write verbs now include the PowerShell aliases `sc ac ni ri cpi mi copy move del ren`, and
  `git checkout <ref> -- <file>`.
- Known heuristic limits, not fixed: `touch`, `perl -pi`, `node -e`, `curl -o`, and `cd <dir>` followed by a redirect with a relative
  target. `protect-bash.sh` stays a heuristic; `protect_manifest.py --check` is the control for human-owned files.

## Changes after the sixth independent verification of gate 00 (verdict FAIL)

- `scripts/protect_manifest.py`: argparse ran with abbreviations on, so `--u` and `--upd` were `--update` and passed the hook, which looked for the literal text.
  The parser now uses `allow_abbrev=False`; any abbreviated flag exits 2 and writes nothing. `scripts/regen_golden.py` joined the human-owned set (manifest, protect-paths, protect-bash).
- `.claude/hooks/protect-bash.sh`: the rule is by name, not by flag. Any command that names `protect_manif...`, or has a token whose glob can expand to
  `protect_manifest(.py)` (basename pattern with at least 5 literal characters), is blocked unless the whole command is
  `[uv run [--no-sync]] python [./][scripts/]protect_manifest.py --check`. This closes `--u`, `cd scripts && ...`, `python -m scripts.protect_manifest`, `protect_manif*.py`, `./scripts/...`, runpy, and chaining.
  `.claude/settings.json` now denies `*protect_manif*` and `*hookspath*` for Bash and PowerShell (the old flag-text entries are gone). Consequence: an agent cannot run `--check` through the tool; `init.sh`, the stop hook and CI run it.
- The same hook blocks any mention of `hookspath` (`git config core.hooksPath`, `git -c core.hooksPath=...`), treats `artifacts/gates/`, `.git/hooks` and `.git/config` as protected targets,
  and recognises more Python writers next to a protected path (`os.replace/rename/remove/link/symlink/system`, `shutil.*`, `.touch/.unlink/.rename/.replace/.truncate()`, `json.dump`, `pickle.dump`);
  the Python verb pattern no longer stops at `;`, `&` or `|`, so `python -c "import x; x.write_text(...)"` is seen.
- `.claude/hooks/protect-paths.sh`: `artifacts/gates/*` (check and verdict records; only `gate.py`, which runs as a script, writes them), `.git/hooks/*`, `.git/config`,
  `scripts/regen_golden.py`, and any `kickoff*.md` (case-insensitive, as the manifest's `KICKOFF*.md` glob) are blocked for Edit, Write and NotebookEdit.
- `scripts/gate.py`: `--mark` now requires that the check record and the verifier record each carry a full 40-hex sha that is HEAD, or a commit from which HEAD differs only under
  `artifacts/gates/` (so the records can be committed), and that tracked files are clean (untracked files and `artifacts/gates/` are exempt). A forged record with sha `0000...` is refused.
  A PASS `--verdict` needs a readable HEAD and the same clean tree; FAIL verdicts can be recorded anywhere. The test fixture uses a full sha and a fake `tree_clean`/`changed_since`; one test uses a real repository.
- `init.sh` and `.claude/hooks/stop-gate.sh`: the fast-tier selector now ends `and not reference_blocked`, equal to CI's (DECISIONS-03 D2). `tests/harness/test_selectors.py` compares both with `fast.yml`.
  P00-C01 failed on a fresh clone because the YC85 AD test reads an UNVERIFIED key and fails by design.
- Known limits, not fixed: a command can build the script name at run time (`"protect_"manifest`, `$(...)`, base64), and a glob token with fewer than 5 literal characters (`p*.py`) is not read as naming it;
  `protect-bash.sh` is still a heuristic, and `protect_manifest.py --check` stays the control (an agent that edits a protected file and cannot run `--update` fails `--check`).
  `GIT_CONFIG_COUNT`/`GIT_CONFIG_PARAMETERS` can set `core.hooksPath` through the environment. In a linked worktree `.git` is a file and the hooks live in the main repository's `.git/`, outside the project root, so `.git/hooks` protection does not reach them.
  `python -c` writers that build the path from pieces are not seen. A forged record whose sha is an older commit that differs from HEAD only under `artifacts/gates/` is accepted by design (the code is the same); the records themselves are now path-protected.
- The import table's sha256 column was refreshed for `scripts/gate.py`, `tests/harness/test_gate_script.py` and `tests/harness/test_hooks.py`, which this round edited
  (`test_real_harness_record_matches_working_tree` compares them). The manifest was refreshed twice in this round: once before that table was refreshed, once after; the final state is `--check` clean.

## Changes after the seventh independent verification of gate 00

- `.claude/hooks/protect-bash.sh`: the hook turned newlines into spaces before testing for chain characters, so `python scripts/gate.py --status` followed by a line break and
  `rm phase_gates.json` looked like one plain sanctioned command and took the early exit 0. CR is now converted to a line break (it used to be deleted, which joined the two lines),
  and a line break in the command disables the sanctioned-writer early exit, exactly as `;` does. CRLF and lone-CR variants are covered.
- Same hook: a redirect whose target is a glob (`> phase_g*.json`, `> src/eqhazard/testing/toleranc*.py`, quoted or not) is blocked when its basename (at least 5 literal characters)
  can match a protected basename (`phase_gates.json`, `tolerances.py`, `claude.md`, `settings.json`, the sanctioned scripts and so on). `> *.md` and `> out*.txt` stay allowed.
- New tests in `tests/harness/test_hooks.py` (red first: 24 failed against the old hook): newline/CR chained writes after `gate.py`, `write_table.py` and `regen_golden.py`, glob redirect targets, and benign controls.
- The import table's sha256 for `tests/harness/test_hooks.py` was refreshed; the manifest was refreshed once, at the end of the round.

## Changes after the eighth independent verification of gate 00

Fixed (each with a red-first test in `tests/harness/test_hooks.py`):

- `.claude/hooks/protect-paths.sh`: a leading `~` was not expanded, so `~/eq-hazard/phase_gates.json` passed while the absolute form was blocked. A leading `~` or `~/` (and `~\`)
  is now expanded to `$HOME` before normalisation. Any other tilde-led segment (`~user`, `~+`, `~-`), any `$VAR`, `${VAR}`, `$(cmd)` or backtick, and any `%VAR%` spelling in a path
  is refused, because the hook cannot resolve it and no legitimate edit uses it. `~` with `HOME` unset is refused. Tests: `test_protect_expands_tilde_and_blocks_variable_spellings`,
  `test_protect_tilde_ordinary_paths_still_allowed`.
- `.claude/hooks/protect-bash.sh`: shell quote removal. Every check (protect_manifest by name, protected paths, redirect targets, write verbs, globs) now runs on three readings of the command:
  as written, with quotes removed, and with quotes and backslashes removed. `rm phase_ga''tes.json`, `rm "phase_ga"tes.json` and `rm phase_ga\tes.json` are blocked.
- Same hook: the glob rule (at least 5 literal basename characters that, as a pattern, match a protected basename) now covers every argument of a write-capable command, not only redirect targets:
  `rm -f phase_g*`, `mv x phase_*.json`, `tee -a src/eqhazard/testing/tolerance*`, `rm .cl*/settings.json`, `sed -i ... toleranc*.py`, `truncate`, `install`, `cp`. Protected directory names
  (`.claude`, `data_external`) are matched the same way (`rm -r .cl?ude`). The verb list gained `ln`, `chmod`, `chown`. Unrelated globs (`rm -f out*.txt`, `ls phase_g*`, `cat .cl*/settings.json`) stay allowed.
- Same hook: `git commit` with `--no-verify`, or a short-option cluster containing `n` (`-n`, `-nm`, `-anm`), in any position, and `git push` / `git remote add` behind global options
  (`git -c a=b push`, `git -C . push`) are blocked. Quoted strings are removed first, so a commit message that mentions `-n` or `git push` is not misread.
- `.claude/settings.json`: deny entries `git commit*--no-verify*`, `git commit* -n*`, `git -c * push*`, `git -c * remote add*`, `git * push*`, `git * remote add*`. The allow
  `git commit -m *` is unchanged. Test: `test_settings_deny_git_flags_in_any_position`. The broad `git * push*` pattern also denies a commit whose message text contains " push";
  the hook (which strips quoted text) does not, and a human can approve that one call.

Known limits, documented and not fixed (this is the last verification round):

- 8.3 short names (`PHASE_~1.JSO`) and symlinks/junctions: unchanged, as before; a `~` inside a name is not read as a short name.
- Names built at run time: `$VAR` / `%CD%` expansions, `$(...)`, base64, `printf` into a variable. The path hook refuses `$` and `%VAR%` in `file_path` but the bash hook cannot evaluate a command.
- `git apply`, `git revert`, `git reset <ref> -- file`, `git cherry-pick`, `git merge` and `git am` that rewrite a protected file without naming it; `git checkout`/`restore` are covered only
  when a protected path is named.
- In-process writes from `node -e`, `perl -pi`, `python -c` with a path built from pieces, `curl -o`, `touch`, and `cd <dir>` followed by a redirect with a relative target.
- A glob with fewer than 5 literal basename characters (`p*.json`), a glob in a directory component only (`.c*/settings.json` is caught through the basename; `ph*/x` is not), and brace expansion
  (`phase_{gates,x}.json`).
- A commit option cluster that is the commit message argument written unquoted (`git commit -m fix -none`) is blocked by the hook as a false positive; the settings pattern ` -n*` likewise
  matches a message containing " -n".
- `protect_manifest.py --check` remains the control: a protected file edited by any route fails the manifest check.

## Changes after the ninth independent verification of gate 00

Fixed (each with a red-first test in `tests/harness/test_hooks.py`):

- P00-C01 fresh-clone failure: the tilde cases of `test_protect_expands_tilde_and_blocks_variable_spellings` passed in the main tree and failed in a clone under the Windows temp directory.
  Cause: Git Bash (MSYS) rewrites a forward-slash `HOME` under the temp directory to `/tmp/...` but leaves a backslash `CLAUDE_PROJECT_DIR` as `C:\Users\...\Temp\...`, so `~/phase_gates.json`
  resolved to a path that never matched the project root. `.claude/hooks/protect-paths.sh` now reads a `/tmp/...` spelling of `HOME` or of the project directory in its Windows form
  (`cygpath -m`, when present) before comparing. Tests: `test_protect_tilde_with_project_under_temp_dir` (project in pytest's `tmp_path`, `HOME` in posix and native spelling, backslash
  project) and the negative control `test_protect_tilde_home_elsewhere_is_allowed` (`HOME` outside the project is allowed); the existing helper now gives project and `HOME` the same spelling.
- `.claude/hooks/protect-bash.sh`: `git commit` options that are prefixes of `--no-verify` (`--no-v`, `--no-ve`, `--no-ver`, `--no-veri`, `--no-verif`) are blocked, as are quoted single-word
  arguments that the shell joins (`git "push"`, `git 'push'`, `git "remote" add`, `git "commit" -n`, `"--no-verify"`). Quoted single words are unquoted before multi-word quoted strings are dropped.
  `--no-edit`, `--no-gpg-sign` and commit messages that mention `push` or `--no-verify` stay allowed.
- `.claude/settings.json`: deny entries `git commit*--no-v*`, `git *"push"*`, `git *'push'*`, `git *"remote"*`, `git *'remote'*`. Test: `test_settings_deny_git_flags_in_any_position`.

Known limits, documented and not fixed (this is the last verification round):

- Git aliases defined on the command line (`git -c alias.x='push' x`, `git -c alias.p=push p`) or by `git config alias.x ...` and then used (`git x`): the subcommand never appears under its own name.
  `core.hooksPath` is blocked by name; alias definitions are not.
- Other abbreviations and spellings of git options and subcommands that this hook does not enumerate (for example `--no-verify` written through a response file, an environment variable such as
  `GIT_CONFIG_PARAMETERS`, or a subcommand built from variables).
- The `/tmp` handling relies on `cygpath`; without it a project under the temp directory with a `/tmp`-form `HOME` is not recognised (fails open for `~/` paths only in that mismatched spelling).
- `protect_manifest.py --check` remains the control.
