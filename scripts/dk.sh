#!/usr/bin/env bash
# Run a command inside the GPU container with the repo, data and the Hugging Face cache mounted.
# Runs as the host user so files written into the repo stay editable; DK_ROOT=1 runs as root.
# Usage: scripts/dk.sh [-p] -- <command...>     (-p publishes port 8000 for the service)
# DK_NAME=<name> names the container, so a script can `docker stop` it: killing the tmux pane that runs
# `docker run` ends the client, not the container, which then keeps holding GPU memory.
IMG="${IMG:-callerid:dev}"
PORT=""; [ "${1:-}" = "-p" ] && { PORT="-p 8000:8000"; shift; }
[ "${1:-}" = "--" ] && shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TTY=""; [ -t 0 ] && TTY="-it"
USER_FLAG="--user $(id -u):$(id -g)"; [ "${DK_ROOT:-0}" = "1" ] && USER_FLAG=""
NAME=""; [ -n "${DK_NAME:-}" ] && NAME="--name $DK_NAME"
mkdir -p "$HOME/.cache/huggingface"
exec docker run --rm $TTY --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 $PORT $USER_FLAG $NAME \
  -e CALLERID_DATA=/data/asvspoof -e HF_HOME=/hf -e HF_TOKEN -e ASVSPOOF5_PKG=/src/asvspoof5/evaluation-package \
  -e HOME=/tmp -e MPLCONFIGDIR=/tmp/mpl \
  -v "$ROOT":/workspace/callerid-ai -v "$HOME/data/asvspoof":/data/asvspoof \
  -v "$HOME/.cache/huggingface":/hf -v "$HOME/src":/src \
  -w /workspace/callerid-ai "$IMG" "$@"
