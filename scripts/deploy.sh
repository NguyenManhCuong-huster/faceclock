#!/usr/bin/env bash
# Zero-downtime blue-green deploy of the whole system (MLflow + API + app).
#
#   bash scripts/deploy.sh             build + start the idle color, check it, switch, stop the old one
#   bash scripts/deploy.sh rollback    switch back to the previous color (its containers are kept)
#   bash scripts/deploy.sh status      which color is live, and the state of every container
#
# The training service (deploy/trainer.compose.yml, the Train button) is started
# after the switch and is not part of a color, so a deploy never stops a training.
#
# The nginx proxy (deploy/proxy.compose.yml) owns ports 5000 / 8000 / 8501.
# A new color only gets traffic after:
#   1. every image builds,
#   2. mlflow, api and app all report "healthy",
#   3. a request through app -> api -> mlflow returns loaded models,
#   4. nginx accepts the new config (nginx -t).
# If any step fails, the new color is removed and the live color keeps serving.
# The switch itself is "nginx -s reload": requests in flight finish on the old
# color, new requests go to the new one, and the ports never close.
set -euo pipefail
cd "$(dirname "$0")/.."

ACTIVE_FILE=deploy/active_color
NGINX_INC=deploy/nginx/active.inc
SERVICES=(mlflow api app)
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-300}"     # seconds to wait for a color to become healthy
DRAIN_SECONDS="${DRAIN_SECONDS:-10}"        # let requests on the old color finish before stopping it

step() { echo -e "\n==> $*"; }
die()  { echo -e "\nDEPLOY FAILED: $*" >&2; exit 1; }
other() { [ "$1" = blue ] && echo green || echo blue; }
project() { echo "fmf-$1"; }
compose() { local c=$1; shift; COLOR=$c docker compose -p "$(project "$c")" "$@"; }
active_color() { [ -f "$ACTIVE_FILE" ] && cat "$ACTIVE_FILE" || echo none; }

write_env() {
  # Same MLflow version as the training environment, so the containers can open mlflow.db.
  local py=python
  [ -x .venv/Scripts/python.exe ] && py=.venv/Scripts/python.exe
  [ -x .venv/bin/python ] && py=.venv/bin/python
  local ver
  ver=$("$py" -c "import mlflow; print(mlflow.__version__)" 2>/dev/null || echo "3.17.2")
  cat > .env << EOF
MLFLOW_VERSION=$ver
HOST_UID=$(id -u)
HOST_GID=$(id -g)
MLFLOW_PORT=${MLFLOW_PORT:-5000}
API_PORT=${API_PORT:-8000}
APP_PORT=${APP_PORT:-8501}
EOF
}

# Wait until every service of a color is healthy. Fails fast on unhealthy / exited.
wait_healthy() {
  local c=$1 deadline=$((SECONDS + HEALTH_TIMEOUT))
  for svc in "${SERVICES[@]}"; do
    local name="fmf-$c-$svc-1" state
    while :; do
      state=$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$name" 2>/dev/null || echo missing)
      case $state in
        healthy) echo "  $name: healthy"; break ;;
        unhealthy|exited|dead|missing) echo "  $name: $state"; return 1 ;;
      esac
      [ $SECONDS -ge $deadline ] && { echo "  $name: still $state after ${HEALTH_TIMEOUT}s"; return 1; }
      sleep 2
    done
  done
}

# End-to-end check inside the new color: app -> api -> mlflow must return models.
smoke_test() {
  local c=$1
  docker exec "fmf-$c-app-1" python -c '
import json, sys, urllib.request
d = json.load(urllib.request.urlopen("http://127.0.0.1:8501/api/health", timeout=20))
models = d.get("models") or {}
print("  app -> api -> mlflow:", ", ".join(f"{m} v{v}" for m, v in models.items()) or "no models")
if d.get("errors"):
    print("  errors:", d["errors"])
sys.exit(0 if d.get("status") == "ok" and models else 1)
'
}

ensure_proxy() {
  docker network inspect fmf-net >/dev/null 2>&1 || docker network create fmf-net >/dev/null
  if [ "$(docker inspect -f '{{.State.Running}}' fmf-proxy 2>/dev/null)" != true ]; then
    step "Starting the proxy (ports ${MLFLOW_PORT:-5000}, ${API_PORT:-8000}, ${APP_PORT:-8501})"
    docker compose --env-file .env -f deploy/proxy.compose.yml up -d
  fi
}

# Training service (outside the colors). Rebuilt only while no training runs,
# so a deploy never kills a job.
trainer_state() {
  docker exec fmf-trainer python -c "import json,urllib.request;print(json.load(urllib.request.urlopen('http://127.0.0.1:8600/health',timeout=5))['state'])" 2>/dev/null || echo down
}

ensure_trainer() {
  local state
  state=$(trainer_state)
  if [ "$state" = running ]; then
    echo "  trainer is training - left as it is (rebuild it on the next deploy)"
    return 0
  fi
  docker compose --env-file .env -f deploy/trainer.compose.yml up -d --build 2>&1 | grep -E 'ERROR|error' || true
  for _ in $(seq 60); do
    [ "$(docker inspect -f '{{.State.Health.Status}}' fmf-trainer 2>/dev/null)" = healthy ] && { echo "  fmf-trainer: healthy"; return 0; }
    sleep 2
  done
  echo "  WARNING: trainer is not healthy - the Train button will not work (serving is not affected)"
}

# Point nginx at a color. nginx -t checks the new config (including that the
# new containers resolve) before the graceful reload; on failure the old file is restored.
switch_to() {
  local c=$1 backup=""
  [ -f "$NGINX_INC" ] && backup=$(cat "$NGINX_INC")
  cat > "$NGINX_INC" << EOF
# Written by scripts/deploy.sh - live color: $c
upstream fmf_mlflow { server fmf-$c-mlflow-1:5000; }
upstream fmf_api    { server fmf-$c-api-1:8000; }
upstream fmf_app    { server fmf-$c-app-1:8501; }
map \$host \$fmf_color { default $c; }
EOF
  ensure_proxy
  if ! docker exec fmf-proxy nginx -t >/dev/null 2>&1; then
    docker exec fmf-proxy nginx -t || true
    if [ -n "$backup" ]; then echo "$backup" > "$NGINX_INC"; else rm -f "$NGINX_INC"; fi
    return 1
  fi
  docker exec fmf-proxy nginx -s reload >/dev/null
  echo "$c" > "$ACTIVE_FILE"
  # confirm the proxy now serves the new color
  for _ in $(seq 20); do
    [ "$(docker exec fmf-proxy wget -qO- http://127.0.0.1:8080/active 2>/dev/null)" = "$c" ] && return 0
    sleep 0.5
  done
  return 1
}

# Containers from the old single-project setup (scripts/docker_up.sh) hold the ports.
legacy_running() { docker ps -q --filter name='^fmf-(mlflow|api|app)$' | grep -q .; }

status() {
  echo "Live color: $(active_color)"
  docker ps -a --filter name='^fmf-' --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
}

deploy() {
  [ -f mlflow.db ] || die "mlflow.db not found - train the models first (dvc repro)."
  [ -d mlartifacts ] || die "mlartifacts/ not found - train the models first (dvc repro)."
  # a deploy builds images and runs two stacks side by side - on a small Docker VM that
  # plus training runs out of RAM and the kernel kills the training (exit 137)
  if [ "$(trainer_state)" = running ] && [ "${FORCE:-0}" != 1 ]; then
    die "training is running - deploy after it finishes (or FORCE=1 bash scripts/deploy.sh)."
  fi
  mkdir -p logs raw
  [ -f assets/face_recognition_sface_2021dec.onnx ] || bash scripts/download_face_model.sh
  write_env
  docker network inspect fmf-net >/dev/null 2>&1 || docker network create fmf-net >/dev/null
  docker volume inspect fmf-appdata >/dev/null 2>&1 || docker volume create fmf-appdata >/dev/null

  local live new
  live=$(active_color)
  new=$( [ "$live" = none ] && echo blue || other "$live")
  echo "Live: $live   Deploying: $new"

  step "1/4 Building $new (the live system is not touched)"
  compose "$new" build || die "build failed - $live keeps serving."

  step "2/4 Starting $new next to $live"
  compose "$new" down --remove-orphans >/dev/null 2>&1 || true     # leftovers from an older deploy
  if ! compose "$new" up -d --no-build || ! wait_healthy "$new"; then
    compose "$new" logs --tail 30 || true
    compose "$new" down >/dev/null 2>&1 || true
    die "$new did not become healthy - removed it, $live keeps serving."
  fi

  step "3/4 Smoke test of $new"
  if ! smoke_test "$new"; then
    compose "$new" down >/dev/null 2>&1 || true
    die "smoke test failed - removed $new, $live keeps serving."
  fi

  if legacy_running; then
    step "Stopping the old single-project containers so the proxy can take the ports (one-time)"
    docker compose -p find-my-friend down 2>/dev/null || docker rm -f fmf-mlflow fmf-api fmf-app >/dev/null
  fi

  step "4/4 Switching traffic to $new"
  if ! switch_to "$new"; then
    compose "$new" down >/dev/null 2>&1 || true
    die "proxy did not accept $new - $live keeps serving."
  fi
  echo "  proxy now serves $new"

  if [ "$live" != none ]; then
    echo "  waiting ${DRAIN_SECONDS}s for requests on $live to finish"
    sleep "$DRAIN_SECONDS"
    compose "$live" stop >/dev/null      # stopped, not removed: 'deploy.sh rollback' restarts it
    echo "  stopped $live (kept for rollback)"
  fi

  step "Training service"
  ensure_trainer

  step "Done - $new is live"
  status
  cat << EOF

MLflow UI + registry : http://127.0.0.1:${MLFLOW_PORT:-5000}
Model API docs       : http://127.0.0.1:${API_PORT:-8000}/docs
Real-time app        : http://127.0.0.1:${APP_PORT:-8501}
EOF
}

rollback() {
  local live prev
  live=$(active_color)
  [ "$live" = none ] && die "nothing is deployed yet."
  prev=$(other "$live")
  docker inspect "fmf-$prev-api-1" >/dev/null 2>&1 || die "no $prev containers to roll back to."
  write_env

  step "Starting $prev again"
  if ! compose "$prev" start >/dev/null || ! wait_healthy "$prev" || ! smoke_test "$prev"; then
    compose "$prev" stop >/dev/null 2>&1 || true
    die "$prev is not healthy - $live keeps serving."
  fi
  step "Switching traffic back to $prev"
  switch_to "$prev" || die "proxy did not accept $prev - $live keeps serving."
  sleep "$DRAIN_SECONDS"
  compose "$live" stop >/dev/null
  step "Rolled back - $prev is live, $live is stopped"
  status
}

# one deploy/rollback at a time: two at once would fight over the same color
lock() {
  local dir=deploy/.deploy.lock
  if ! mkdir "$dir" 2>/dev/null; then
    echo "Another deploy is running (pid $(cat "$dir/pid" 2>/dev/null || echo ?))."
    echo "If it is not, remove $dir and try again."
    exit 1
  fi
  echo $$ > "$dir/pid"
  trap 'rm -rf "'"$dir"'"' EXIT
}

case "${1:-deploy}" in
  deploy|rollback) lock ;;
esac

case "${1:-deploy}" in
  deploy)   deploy ;;
  rollback) rollback ;;
  status)   status ;;
  *) echo "Usage: $0 [deploy|rollback|status]"; exit 1 ;;
esac
