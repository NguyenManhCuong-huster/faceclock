#!/usr/bin/env bash
# Sends training photos to the running app, like a camera at the door, so the
# Grafana dashboards have data to show (demo, screenshots for the report).
#
#   bash scripts/demo_traffic.sh                 10 minutes, one photo every 2 s, NO check-ins
#   MINUTES=30 INTERVAL=1 bash scripts/demo_traffic.sh
#   CHECKIN=1 bash scripts/demo_traffic.sh       also write check-ins (goes into the attendance database!)
#
# Photos are picked at random from raw/ (employees and unknown/), so the
# dashboards show recognised people, strangers ("unknown") and confidence.
set -euo pipefail
cd "$(dirname "$0")/.."

APP_URL="${APP_URL:-http://127.0.0.1:$(grep -E '^APP_PORT=' .env 2>/dev/null | cut -d= -f2 || true)}"
[ "$APP_URL" = "http://127.0.0.1:" ] && APP_URL=http://127.0.0.1:8501
MINUTES="${MINUTES:-10}"
INTERVAL="${INTERVAL:-2}"
CHECKIN="${CHECKIN:-0}"

mapfile -t PHOTOS < <(find raw -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | sort)
[ "${#PHOTOS[@]}" -gt 0 ] || { echo "no photos in raw/"; exit 1; }
curl -sf "$APP_URL/api/health" >/dev/null || { echo "app not reachable at $APP_URL"; exit 1; }

query="model=all"
[ "$CHECKIN" = 1 ] && query="$query&checkin=1" && echo "CHECKIN=1: check-ins are written to the attendance database"
end=$(( $(date +%s) + MINUTES * 60 ))
n=0; fail=0
echo "sending a photo every ${INTERVAL}s for ${MINUTES} min to $APP_URL (${#PHOTOS[@]} photos)..."
while [ "$(date +%s)" -lt "$end" ]; do
  f="${PHOTOS[RANDOM % ${#PHOTOS[@]}]}"
  code=$(curl -s -o /dev/null -w '%{http_code}' -F "file=@$f" "$APP_URL/api/predict?$query" || echo 000)
  n=$((n + 1)); [ "$code" = 200 ] || fail=$((fail + 1))
  [ $((n % 30)) -eq 0 ] && echo "  $n sent, $fail failed"
  sleep "$INTERVAL"
done
echo "done: $n sent, $fail failed"
