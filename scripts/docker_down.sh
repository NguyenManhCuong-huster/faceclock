#!/usr/bin/env bash
# Stop and remove every Find My Friend container: both colors and the proxy.
# Images, mlflow.db, mlartifacts/, raw/ and logs/ are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
for c in blue green; do COLOR=$c docker compose -p "fmf-$c" down 2>/dev/null || true; done
docker compose --env-file .env -f deploy/proxy.compose.yml down 2>/dev/null || true
docker compose --env-file .env -f deploy/trainer.compose.yml down 2>/dev/null || true
rm -f deploy/active_color deploy/nginx/active.inc
echo "Stopped. Start again with: bash scripts/deploy.sh"
