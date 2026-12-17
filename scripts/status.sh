#!/usr/bin/env bash
# One-screen status of the pipeline: downloads, queued/running GPU jobs, latest epoch rows, results.
cd "$(dirname "$0")/.."
echo "== disk (C:) ==";   df -h /mnt/c | tail -1
echo "== download ==";    tail -2 "$HOME/data/asvspoof/fetch.log" 2>/dev/null; ls "$HOME/data/asvspoof/done" 2>/dev/null | wc -l | xargs echo "archives done:"
echo "== tmux ==";        tmux ls 2>/dev/null || echo "none"
echo "== gpu ==";         /usr/lib/wsl/lib/nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null
for f in results/logs/train_*.csv results/logs/*/train_log.csv; do [ -f "$f" ] && { echo "== $f =="; tail -3 "$f"; }; done
echo "== results.csv ==";  [ -f results/results.csv ] && cut -d, -f1 results/results.csv | sort | uniq -c | grep -v "^ *1 run$"
