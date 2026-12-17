#!/usr/bin/env bash
# Host-side (WSL) developer setup: reference repos for porting and parity checks, and a CPU venv for unit tests.
# GPU work runs in the container (docker/Dockerfile); this is only for code that must be read or tested without it.
set -euo pipefail
SRC="${SRC:-$HOME/src}"; VENV="${VENV:-$HOME/venvs/cid}"
mkdir -p "$SRC"
for repo in clovaai/aasist TakHemlata/SSL_Anti-spoofing TakHemlata/RawBoost-antispoofing asvspoof-challenge/asvspoof5; do
  d="$SRC/$(basename "$repo")"
  [ -d "$d/.git" ] || git clone -q --depth 1 "https://github.com/$repo.git" "$d"
done
touch "$SRC/.clones_done"
if [ ! -f "$VENV/.ready" ]; then
  uv venv "$VENV" --python 3.12
  uv pip install --python "$VENV/bin/python" torch --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python "$VENV/bin/python" numpy scipy soundfile pandas pyyaml pytest pytest-asyncio fastapi "uvicorn[standard]" \
      websockets httpx scikit-learn matplotlib transformers safetensors huggingface_hub ruff
  touch "$VENV/.ready"
fi
echo "dev setup complete: $SRC, $VENV"
