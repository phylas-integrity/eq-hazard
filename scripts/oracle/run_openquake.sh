#!/usr/bin/env bash
# Run the pinned OpenQuake oracle image on one case (KICKOFF C11). OpenQuake is AGPL: it is used only as
# an external oracle through Docker; the only thing that crosses back into eq-hazard is a CSV.
#
# Usage: scripts/oracle/run_openquake.sh <case>     (<case> is a directory name under scripts/oracle/cases/,
#                                                    or a path to a case directory)
# A case directory holds run.sh, which runs inside the container with the case mounted read-only at /case
# and an output directory mounted at /out, and writes /out/<case>.csv (hazard curves or GMM predictions).
# Result: artifacts/oracle/<case>.csv
#
# The image is pinned by digest: docs/decisions/deps.md must contain a line
#   openquake_image_digest = sha256:<64 hex digits>
# and the image reference is ${EQHAZARD_OQ_IMAGE:-eqhazard-openquake-oracle}@<digest>.
# Exits non-zero if Docker is unavailable, the digest is missing or a placeholder, or no CSV was produced.
set -euo pipefail

die() { echo "run_openquake: $*" >&2; exit 1; }

[ $# -eq 1 ] || die "usage: scripts/oracle/run_openquake.sh <case>"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"

CASE_ARG=$1
if [ -d "$CASE_ARG" ]; then CASE_DIR=$(cd "$CASE_ARG" && pwd); else CASE_DIR="$ROOT/scripts/oracle/cases/$CASE_ARG"; fi
[ -d "$CASE_DIR" ] || die "case directory not found: $CASE_DIR"
[ -f "$CASE_DIR/run.sh" ] || die "case has no run.sh: $CASE_DIR"
CASE=$(basename "$CASE_DIR")

command -v docker >/dev/null 2>&1 || die "docker not found on PATH; the oracle needs Docker"
docker info >/dev/null 2>&1 || die "docker daemon is not reachable"

DEPS=docs/decisions/deps.md
[ -f "$DEPS" ] || die "$DEPS not found"
DIGEST=$(grep -E '^[[:space:]]*openquake_image_digest[[:space:]]*=' "$DEPS" | head -n 1 | sed -E 's/^[^=]*=[[:space:]]*//; s/[[:space:]`]+$//; s/^`//' | tr -d '\r' || true)
[ -n "$DIGEST" ] || die "$DEPS has no line 'openquake_image_digest = <digest>'"
printf '%s' "$DIGEST" | grep -Eq '^sha256:[0-9a-f]{64}$' || die "openquake_image_digest is a placeholder or malformed: '$DIGEST'"
case "$DIGEST" in sha256:0000000000000000000000000000000000000000000000000000000000000000) die "openquake_image_digest is all zeros" ;; esac

IMAGE="${EQHAZARD_OQ_IMAGE:-eqhazard-openquake-oracle}@${DIGEST}"
OUT="$ROOT/artifacts/oracle"
mkdir -p "$OUT"
rm -f "$OUT/$CASE.csv"

# MSYS_NO_PATHCONV stops Git Bash from rewriting the container-side paths.
MSYS_NO_PATHCONV=1 docker run --rm --network none \
  -v "$CASE_DIR:/case:ro" -v "$OUT:/out" "$IMAGE"

[ -s "$OUT/$CASE.csv" ] || die "no artifacts/oracle/$CASE.csv produced"
echo "run_openquake: wrote artifacts/oracle/$CASE.csv from $IMAGE"
