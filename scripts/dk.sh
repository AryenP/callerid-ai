#!/usr/bin/env bash
# Run a command inside the GPU container with the repo, data and the Hugging Face cache mounted.
# Usage: scripts/dk.sh [-p] -- <command...>     (-p publishes port 8000 for the service)
IMG="${IMG:-callerid:dev}"
PORT=""; [ "${1:-}" = "-p" ] && { PORT="-p 8000:8000"; shift; }
[ "${1:-}" = "--" ] && shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TTY=""; [ -t 0 ] && TTY="-it"
mkdir -p "$HOME/.cache/huggingface"
exec docker run --rm $TTY --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 $PORT \
  -e CALLERID_DATA=/data/asvspoof -e HF_TOKEN -e ASVSPOOF5_PKG=/src/asvspoof5/evaluation-package \
  -v "$ROOT":/workspace/callerid-ai -v "$HOME/data/asvspoof":/data/asvspoof \
  -v "$HOME/.cache/huggingface":/root/.cache/huggingface -v "$HOME/src":/src \
  -w /workspace/callerid-ai "$IMG" "$@"
