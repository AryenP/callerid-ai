#!/usr/bin/env bash
# Serving benchmark on an otherwise idle GPU: L1 offline model latency, then the service with the given
# checkpoint replayed at each concurrency (synthetic Twilio calls). Writes results/raw/latency_offline_<run>.json
# and results/raw/replay_<run>_c<N>.json; `python -m callerid.bench.to_results` turns them into results.csv rows.
# Usage: scripts/bench_serve.sh <run> [calls...]      e.g. scripts/bench_serve.sh r1_wavlm_la19 1 4 16 64
# BACKEND=torch (default, the checkpoint in bf16) | trt:<fp32 .onnx or engine> | onnx:<.onnx> selects what is served;
# non-torch backends tag their files, e.g. replay_<run>_trt_fp16_c16.json.
set -uo pipefail
RUN=${1:?run name}; shift
CALLS=("$@"); [ ${#CALLS[@]} -eq 0 ] && CALLS=(1 4 16)
DUR=${DUR:-60}
cd "$(dirname "$0")/.."
CKPT="checkpoints/$RUN/best.pt"
[ -f "$CKPT" ] || { echo "missing $CKPT"; exit 1; }
BACKEND=${BACKEND:-torch}
case "$BACKEND" in
  torch) SRC=(--checkpoint "$CKPT"); LAT=(--checkpoint "$CKPT"); TAG="" ;;
  trt:*) SRC=(--trt "${BACKEND#trt:}"); LAT=(--trt "${BACKEND#trt:}" --batch 1 16 --samples 64000); TAG="_trt_fp16" ;;
  onnx:*) SRC=(--onnx "${BACKEND#onnx:}"); LAT=(--onnx "${BACKEND#onnx:}" --batch 1 16 --samples 64000); TAG="_onnx" ;;
  *) echo "unknown BACKEND=$BACKEND"; exit 2 ;;
esac
mkdir -p results/raw results/logs
log() { echo "$(date -Is) $*"; }

if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then
  log "GPU is busy; refusing to benchmark"; exit 1
fi

log "L1 offline latency ($RUN, $BACKEND)"
scripts/dk.sh -- python -m callerid.bench.latency_offline "${LAT[@]}" --warmup 50 --timed 500 --repeats 3 \
  --out "results/raw/latency_offline_${RUN}${TAG}.json" 2>&1 | tail -3

log "starting service"
stop_service() { tmux kill-session -t serve 2>/dev/null; docker stop callerid-serve >/dev/null 2>&1; true; }
stop_service
tmux new -d -s serve "DK_NAME=callerid-serve scripts/dk.sh -p -- python -u -m callerid.serve.app ${SRC[*]} --host 0.0.0.0 --port 8000 2>&1 | tee results/logs/serve_bench.log"
h=""
for i in $(seq 1 72); do  # a first --trt start builds the engine
  sleep 5
  h=$(curl -s --max-time 3 http://localhost:8000/healthz || true)
  [ -n "$h" ] && { log "healthy after $((i * 5)) s"; break; }
done
if [ -z "$h" ]; then
  log "service not healthy after 360 s"; stop_service; exit 1
fi

status=0
for c in "${CALLS[@]}"; do
  log "replay $c calls x ${DUR}s"
  "$HOME/venvs/cid/bin/python" -m callerid.bench.replay_client --url ws://localhost:8000/ws/twilio --calls "$c" \
    --duration "$DUR" --synthetic --out "results/raw/replay_${RUN}${TAG}_c${c}.json" >/dev/null 2>results/logs/replay_err.log \
    || { status=1; log "replay at $c calls failed: $(tail -2 results/logs/replay_err.log)"; }
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('  L3 p50/p95', d['l3_ms']['p50'], d['l3_ms']['p95'], 'ms; L2', d['l2_server_ms']['p50'], d['l2_server_ms']['p95'], '; L1', d['l1_inference_ms']['p50'], d['l1_inference_ms']['p95'], '; dropped', d['windows_dropped_server'], '; pacing late p95', d['pacing_late_ms']['p95'])" "results/raw/replay_${RUN}${TAG}_c${c}.json" 2>/dev/null
  sleep 5
done
stop_service
log "done (status $status)"
exit $status
