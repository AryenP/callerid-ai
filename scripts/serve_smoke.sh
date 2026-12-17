#!/usr/bin/env bash
# Start the service with a checkpoint, wait for /healthz, replay N synthetic Twilio calls, stop the service.
# Usage: scripts/serve_smoke.sh checkpoints/<run>/best.pt [calls] [seconds]
set -uo pipefail
CKPT=${1:?checkpoint}; CALLS=${2:-2}; DUR=${3:-25}
cd "$(dirname "$0")/.."
stop_service() { tmux kill-session -t serve 2>/dev/null; docker stop callerid-serve >/dev/null 2>&1; true; }
stop_service
tmux new -d -s serve "DK_NAME=callerid-serve scripts/dk.sh -p -- python -u -m callerid.serve.app --checkpoint $CKPT --host 0.0.0.0 --port 8000 2>&1 | tee results/logs/serve_smoke.log"
h=""
for i in $(seq 1 36); do
  sleep 5
  h=$(curl -s --max-time 3 http://localhost:8000/healthz || true)
  if [ -n "$h" ]; then echo "healthy after $((i * 5)) s: $h"; break; fi
done
if [ -z "$h" ]; then
  echo "service not healthy after 180 s; log tail:"
  grep -vE "httpx|Copyright|NVIDIA|=====|All rights|GOVERNING|found at|Various files|PyTorch Version|Container image|^\s*$|UNEXPECTED|MISSING|Notes:|^- " results/logs/serve_smoke.log | tail -15 | cut -c1-200
  stop_service; exit 1
fi
"$HOME/venvs/cid/bin/python" -m callerid.bench.replay_client --url ws://localhost:8000/ws/twilio --calls "$CALLS" --duration "$DUR" --synthetic --out results/raw/replay_smoke.json 2>&1 | tail -15
curl -s --max-time 3 http://localhost:8000/healthz; echo
stop_service
