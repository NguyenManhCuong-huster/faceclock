#!/usr/bin/env bash
# Build and start (or update) MLflow + API + app with zero downtime.
# Kept for the old command name - the work is done by scripts/deploy.sh.
#   MLFLOW_PORT=5050 bash scripts/docker_up.sh    use another laptop port if 5000 is taken
set -euo pipefail
exec bash "$(dirname "$0")/deploy.sh" deploy
