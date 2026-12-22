#!/usr/bin/env bash
set -euo pipefail
python3 /tests/independent_scenario_verifier.py \
  --couchdb-url "${COUCHDB_URL:-http://couchdb:5984}" \
  --username "${COUCHDB_ADMIN_USER:-admin}" \
  --password "${COUCHDB_ADMIN_PASSWORD:-admin}" \
  --contract-json /tests/groundtruth.json \
  --workspace-share "${WORKSPACE_SHARE:-/workspace-share}" \
  --verifier-log-dir "${VERIFIER_LOG_DIR:-/logs/verifier}"
