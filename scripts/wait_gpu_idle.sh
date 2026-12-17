#!/usr/bin/env bash
# Block until the GPU has been idle (< MAX_UTIL % utilisation, no other heavy user) for IDLE_SECS seconds.
# Training or benchmarking while a game or another benchmark runs on the same GPU wrecks both.
MAX_UTIL="${MAX_UTIL:-10}"; IDLE_SECS="${IDLE_SECS:-120}"; POLL=15
SMI=/usr/lib/wsl/lib/nvidia-smi; [ -x "$SMI" ] || SMI=nvidia-smi
idle=0
while [ "$idle" -lt "$IDLE_SECS" ]; do
  util=$($SMI --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  if [ -n "$util" ] && [ "$util" -lt "$MAX_UTIL" ]; then idle=$((idle + POLL)); else idle=0; echo "$(date +%H:%M:%S) GPU busy (${util:-?}%), waiting"; fi
  sleep $POLL
done
echo "$(date +%H:%M:%S) GPU idle for ${IDLE_SECS}s"
