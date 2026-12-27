#!/usr/bin/env bash
# Monitoring stack (Prometheus + Grafana + exporters), deploy/monitoring.compose.yml.
#
#   bash scripts/monitoring.sh up        start or update (rebuilds the docker exporter, regenerates the dashboard)
#   bash scripts/monitoring.sh down      stop and remove the containers; collected data stays in the volumes
#   bash scripts/monitoring.sh status    containers + Prometheus targets
#   bash scripts/monitoring.sh reload    re-read prometheus.yml / alerts.yml without a restart
#
# Independent of blue-green: it can run or not, deploys work the same.
set -euo pipefail
cd "$(dirname "$0")/.."

F=deploy/monitoring.compose.yml
ENVF=()
[ -f .env ] && ENVF=(--env-file .env)
mc() { docker compose "${ENVF[@]}" -f "$F" "$@"; }
port() { grep -E "^$1=" .env 2>/dev/null | cut -d= -f2 || true; }
GRAFANA="http://127.0.0.1:$(p=$(port GRAFANA_PORT); echo "${p:-3300}")"
PROM="http://127.0.0.1:$(p=$(port PROMETHEUS_PORT); echo "${p:-9090}")"

targets() {
  curl -s --max-time 5 "$PROM/api/v1/targets?state=active" | python -c '
import json, sys
for t in json.load(sys.stdin)["data"]["activeTargets"]:
    lab = t["labels"]
    print("  %-12s %-6s %-5s %s" % (lab["job"], lab.get("color", ""), t["health"], t["scrapeUrl"]))
' 2>/dev/null || echo "  Prometheus is not answering at $PROM"
}

case "${1:-up}" in
  up)
    docker network inspect fmf-net >/dev/null 2>&1 || docker network create fmf-net >/dev/null
    python deploy/monitoring/grafana/make_dashboard.py >/dev/null 2>&1 \
      || echo "  (python not found - using the dashboard JSON already in Git)"
    mc up -d --build
    echo "waiting for Prometheus and Grafana..."
    for _ in $(seq 1 30); do
      [ "$(docker inspect -f '{{.State.Health.Status}}' fmf-grafana 2>/dev/null)" = healthy ] && break
      sleep 2
    done
    echo
    echo "  Grafana     $GRAFANA   (6 pages: Faceclock · 1. Tổng quan ...)"
    echo "  Prometheus  $PROM   (alerts: $PROM/alerts)"
    echo
    echo "Targets (the color that is not deployed is expected to be down):"
    sleep 16; targets
    ;;
  down)
    mc down
    ;;
  status)
    mc ps
    echo; echo "Targets:"; targets
    ;;
  reload)
    curl -s -X POST "$PROM/-/reload" && echo "Prometheus reloaded"
    ;;
  *)
    echo "Usage: $0 [up|down|status|reload]"; exit 1 ;;
esac
