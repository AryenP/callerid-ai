FROM nvcr.io/nvidia/pytorch:26.11-py3
# ffmpeg with the extra codec libraries (GSM, G.726; AMR/Opus/Speex only for optional eval-side checks).
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg libavcodec-extra libsndfile1 aria2 tmux && rm -rf /var/lib/apt/lists/*
# transformers is installed without dependencies so pip cannot replace the NGC PyTorch build.
RUN pip install --no-cache-dir --no-deps "transformers>=5.27,<5.28" \
 && pip install --no-cache-dir "huggingface_hub>=2.4,<3" tokenizers safetensors regex filelock packaging pyyaml tqdm requests \
      soundfile scikit-learn matplotlib pandas tensorboard \
      "fastapi>=0.168,<0.169" "uvicorn[standard]>=0.56,<0.57" "websockets>=17,<18" httpx \
      nvidia-ml-py pytest pytest-asyncio ruff \
 && python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
# ONNX export/parity and TensorRT FP16. ModelOpt AutoCast (in the NGC image) needs its [onnx] extra; that extra pins
# onnxruntime-gpu and cupy for CUDA 12, so the CPU onnxruntime and the pure-Python parts are installed instead. Kept in
# its own layer and checked against the NGC torch/numpy so pip cannot have replaced them.
RUN pip install --no-cache-dir "onnx~=1.21.0" "onnxruntime>=1.18" "onnx-graphsurgeon>=0.6.1" "onnxslim>=0.1.76" \
      lief ml_dtypes cppimport "onnxconverter-common~=1.16.0" onnxscript "polygraphy>=0.53.4" \
 && python -c "import torch, numpy, onnx, onnxruntime, tensorrt, modelopt.onnx.autocast; print(torch.__version__, numpy.__version__, onnx.__version__, onnxruntime.__version__, tensorrt.__version__)"
# Deliberately not installed: torchaudio (codec APIs removed, ABI risk vs the NGC torch), fairseq (archived), pydub (needs audioop).
WORKDIR /workspace/callerid-ai
ENV PYTHONPATH=/workspace/callerid-ai CALLERID_DATA=/data/asvspoof HF_HOME=/root/.cache/huggingface
