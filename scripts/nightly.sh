#!/bin/sh
# Nightly entry point for cron. Runs from the repository root, keeps a log per run.
#   mount check -> Qdrant snapshot -> PhotoPrism DB backup -> photoprism index
#   -> enrichment worker (captions, labels, both embeddings, payload)
# A second invocation while one is running exits immediately (shared lock).
set -eu
umask 077
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
mkdir -p state/logs
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
PYTHON=${PYTHON:-"$ROOT/.venv/bin/python"}
exec "$PYTHON" -u -m photosearch nightly --apply --limit "${NIGHTLY_LIMIT:-10000}" \
    >"state/logs/nightly-$STAMP.log" 2>&1
