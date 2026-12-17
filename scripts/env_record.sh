#!/usr/bin/env bash
# Records the environment every number in results/ was measured in.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/env
{ echo "# host"; nvidia-smi.exe --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null || /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  echo "# wsl"; uname -r; nproc; free -g | head -2; df -h "$HOME" | tail -1
  echo "# docker"; docker --version; docker image inspect --format '{{.RepoDigests}} {{.Id}}' callerid:dev
} > results/env/gpu_check.txt
scripts/dk.sh -- bash -c 'python - <<PY
import json, subprocess, sys, torch, transformers, platform
info = {"python": sys.version, "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
        "bf16": torch.cuda.is_bf16_supported(), "platform": platform.platform(),
        "ffmpeg": subprocess.run(["ffmpeg","-version"],capture_output=True,text=True).stdout.splitlines()[0],
        "pip_freeze": subprocess.run([sys.executable,"-m","pip","freeze"],capture_output=True,text=True).stdout.splitlines()}
json.dump(info, open("results/env/env.json","w"), indent=1)
print(info["torch"], info["transformers"], info["gpu"], info["ffmpeg"])
PY'
