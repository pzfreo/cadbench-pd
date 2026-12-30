#!/usr/bin/env bash
# Fetch the pinned official CADBench scorer (CADBenchEval/) plus the published
# claude4.7 per-sample logs (used as a paired CadQuery baseline) into .cadbench/.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${CADBENCH_REPO:-https://github.com/anniedoris/CADBench.git}"
REV="${CADBENCH_REV:-3cf8d0b377049c1f1e93e234878eca6a6e6f1a9d}"
DST="$HERE/.cadbench"

[[ -d "$DST/.git" ]] || git init -q "$DST"
cd "$DST"
git config remote.origin.url "$REPO"
git config remote.origin.promisor true
git config remote.origin.partialclonefilter blob:none
git sparse-checkout set --no-cone '/CADBenchEval/' '/tested_models/claude4.7/**/*_logs.json' '/tested_models/claude4.7/**/results_summary.txt'
git fetch -q --depth 1 --filter=blob:none origin "$REV"
git checkout -q --detach FETCH_HEAD
echo "Official CADBench scorer: $(git rev-parse HEAD)"
