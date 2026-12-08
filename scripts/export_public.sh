#!/usr/bin/env bash
# Human-run only (denied to agents in settings.json). KICKOFF A21.
# Builds a single orphan snapshot commit of HEAD on the local branch `public`, without the private
# agent and process files (.claude/, CLAUDE.md, AGENTS.md, GEMINI.md, KICKOFF*.md, PROGRESS*.md,
# BLOCKERS.md, init.sh), data_external/, .venv and cache directories, and any artifacts/ file outside
# artifacts/gates/. It never pushes: it prints the command for the human to run.
#
# Usage: scripts/export_public.sh [--allow-partial NN[,NN...]] [--replace] [--stack DIR]
#   --allow-partial  phase ids that may be in a non-terminal state (default: none)
#   --replace        delete an existing local `public` branch first (it is a snapshot, not history)
#   --stack DIR      stacked mode: DIR is a separate publish clone (it holds the remote, this repo never does).
#                    The same exclusions and checks apply; the snapshot becomes one new commit on top of the
#                    previous snapshot in DIR, so a push is a fast-forward. No commit if nothing changed.
set -euo pipefail

ALLOW=""
REPLACE=0
STACK=""
while [ $# -gt 0 ]; do
  case "$1" in
    --allow-partial) ALLOW="${2:-}"; shift 2 ;;
    --replace) REPLACE=1; shift ;;
    --stack) STACK="${2:-}"; [ -n "$STACK" ] || { echo "--stack needs a directory" >&2; exit 2; }; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

die() { echo "export_public: $*" >&2; exit 1; }
command -v git >/dev/null 2>&1 || die "git not on PATH"
command -v jq >/dev/null 2>&1 || die "jq not on PATH"

TOP=$(git rev-parse --show-toplevel) || die "not inside a git repository"
cd "$TOP"

# 1. Clean tree.
[ -z "$(git status --porcelain)" ] || die "working tree is dirty; commit or stash first"

# 2. Every phase terminal (passed or passed_with_blocks) unless the human allows it.
[ -f phase_gates.json ] || die "phase_gates.json not found"
OPEN=$(jq -r '.phases[] | select((.status // "") != "passed" and (.status // "") != "passed_with_blocks") | .id' phase_gates.json | tr -d '\r')
for id in $OPEN; do
  case ",${ALLOW}," in
    *",${id},"*) echo "export_public: phase $id is not terminal; allowed by --allow-partial" ;;
    *) die "phase $id is not in a terminal state (use --allow-partial $id to export anyway)" ;;
  esac
done

# 3. Branch must not exist unless replacing.
if [ -z "$STACK" ] && git show-ref --verify --quiet refs/heads/public; then
  [ "$REPLACE" = 1 ] || die "branch 'public' exists; pass --replace to discard the old snapshot"
fi

SHA=$(git rev-parse --short HEAD)
TAG=$(git tag --list 'gate-*' --sort=-version:refname | head -n 1 | tr -d '\r')
if [ -n "$TAG" ]; then
  PID=${TAG#gate-}
  TITLE=$(jq -r --arg id "$PID" '.phases[] | select(.id == $id) | .title' phase_gates.json | tr -d '\r')
  LABEL="${TAG} ${TITLE}"
else
  LABEL="no gate tag"
fi
MSG="eq-hazard: snapshot of main at ${SHA} (${LABEL})"

WT=$(mktemp -d)
cleanup() { git worktree remove --force "$WT/wt" >/dev/null 2>&1 || true; rm -rf "$WT"; }
trap cleanup EXIT

# Paths excluded from every export (case-insensitive, at any depth). PROGRESS*.md also covers
# docs/dev/PROGRESS_TEMPLATE.md, the private handoff template (already outside the Sphinx build).
EXCL_RE='(^|/)(\.claude|data_external|\.venv|__pycache__|\.pytest_cache|\.ruff_cache|\.mypy_cache|\.jupyter_cache|\.ipynb_checkpoints|\.hypothesis)(/|$)|(^|/)(claude\.md|agents\.md|gemini\.md|kickoff[^/]*\.md|progress[^/]*\.md|blockers\.md|init\.sh)$'
# Final guard on the exported file list: none of these names may survive, whatever the path.
LEAK_RE='claude|agents|gemini|kickoff|progress|blockers|init\.sh|(^|/)\.venv/|__pycache__|_cache/|(^|/)data_external/'
assert_exported() {
  local leak
  leak=$(git ls-files | grep -Ei "$LEAK_RE" || true)
  [ -z "$leak" ] || die "excluded names still tracked in the exported tree: $leak"
  leak=$(git ls-files -- artifacts | grep -v '^artifacts/gates/' || true)
  [ -z "$leak" ] || die "artifacts outside artifacts/gates/ still tracked: $leak"
}
assert_no_trailers() {
  if git log -1 --format=%B | grep -Eiq 'co-authored-by|signed-off-by|generated with'; then
    die "snapshot commit message carries a trailer"
  fi
}

git worktree add --detach "$WT/wt" HEAD >/dev/null
cd "$WT/wt"
git checkout --orphan public-export >/dev/null 2>&1

# 4. Exclusions.
git ls-files | { grep -Ei "$EXCL_RE" || true; } | while IFS= read -r f; do
  git rm -q -f --cached -- "$f"
done
git ls-files -- artifacts | { grep -v '^artifacts/gates/' || true; } | while IFS= read -r f; do
  git rm -q -f --cached -- "$f"
done
# Remove the now-untracked files from the worktree so the later scans see the exported tree only.
git clean -fdxq >/dev/null
assert_exported

# 5. No tracked file may match a .gitignore pattern, and no Claude session URL (a real id) may remain.
IGN=$(git ls-files -ci --exclude-standard)
[ -z "$IGN" ] || die "tracked files match .gitignore patterns: $IGN"
SESS=$(git grep -lIE 'claude\.ai/code/session_[A-Za-z0-9]' -- . || true)
[ -z "$SESS" ] || die "Claude session URL found in: $SESS"

# 6. Commit.
if [ -n "$STACK" ]; then
  # Stacked mode: write the exported tree into the publish clone and commit on top of its history.
  [ -d "$STACK/.git" ] || die "--stack: $STACK is not a git clone"
  [ "$(cd "$STACK" && git rev-parse --show-toplevel)" != "$TOP" ] || die "--stack must not be this repository"
  OUT=$(cd "$STACK" && pwd)
  ( cd "$OUT" && git ls-files -z | xargs -0 -r git rm -q -f --cached -- >/dev/null 2>&1 || true
    find . -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} + )
  git checkout-index -a -f --prefix="$OUT/"
  cd "$OUT"
  git add -A
  assert_exported
  if git diff --cached --quiet; then
    echo "export_public: no change since the last snapshot in $OUT; nothing to commit"
    cd "$TOP"; exit 0
  fi
  printf '%s
' "$MSG" > "$WT/msg.txt"
  git commit -q -F "$WT/msg.txt"
  assert_no_trailers
  cd "$TOP"
  echo "export_public: new snapshot commit in $OUT: $MSG"
  echo "export_public: push it (fast-forward) with: git -C \"$OUT\" push origin HEAD"
  exit 0
fi

# One orphan commit, message without trailers.
printf '%s
' "$MSG" > "$WT/msg.txt"
git commit -q -F "$WT/msg.txt"
assert_no_trailers
if git show-ref --verify --quiet refs/heads/public; then git branch -q -D public; fi
git branch -q -m public-export public
cd "$TOP"

echo "export_public: branch 'public' is one orphan commit: $MSG"
echo "export_public: review it, then push it yourself, for example:"
echo "  git push <public-repo-url> public:main"
