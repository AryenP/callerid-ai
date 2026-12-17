"""TensorRT FP16 runner: the ``ModelRunner`` protocol over an engine built from a ``callerid.export`` fp32 ONNX file.

Path choice. The service image is ``nvcr.io/nvidia/pytorch:26.11-py3``, whose release notes list TensorRT 11.5,
Torch-TensorRT and TensorRT Model Optimizer (ModelOpt) 0.47 on CUDA 13.5. Three ways onto TensorRT were weighed:

- ONNX Runtime's ``TensorrtExecutionProvider``: the documented ``onnxruntime-gpu`` wheels are built for CUDA 12 and
  TensorRT 10.x, so in this image they would bring a second CUDA/TensorRT stack and a version matrix to keep in
  step with NGC releases; its ``trt_fp16_enable`` switch is also the weak-typing flag TensorRT 11 removed.
- Torch-TensorRT: compiles the ``nn.Module``, so serving would need the checkpoint and model code again, which the
  ONNX sidecar exists to avoid.
- The native ``tensorrt`` Python API over the existing ONNX export (chosen): no new runtime dependency, the same
  graph and sidecar as the ONNX backend, and an engine file that ``trtexec`` can inspect.

TensorRT 11 networks are always strongly typed (``BuilderFlag.FP16`` is gone), so FP16 means converting the graph
first. ``to_fp16_onnx`` uses ModelOpt AutoCast, NVIDIA's documented replacement: nodes whose reference outputs or
initialisers would overflow FP16 stay FP32 and the graph I/O stays FP32, so the engine is mixed precision with FP16
as the default and this runner binds FP32 buffers. Device buffers and the CUDA stream come from torch, already in the
image, rather than a separate CUDA binding.

Engines are cached on disk under ``engine_cache_key``: ONNX file hash, TensorRT version, GPU name, batch profile,
window length and the build recipe, because an engine is only valid for the TensorRT build and GPU it was made on.
Every engine gets a ``<engine>.json`` sidecar (the ONNX sidecar plus build facts) so an engine path serves on its own.
The time axis is fixed to the sidecar's ``window_samples`` (the export's window); batch is dynamic in 1..max_batch.
The engine reuses the fp32 calibration and thresholds: ``scripts/build_trt.py`` gates every engine on raw scores
within 0.05 of torch fp32, which is what makes that valid (unlike int8, which needs its own calibration).

``tensorrt``, ``torch`` and ``modelopt`` are imported only when an engine is built or run, so this module imports on
a CPU-only machine and the helpers above are testable there.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from .model_runner import DEFAULT_THRESHOLDS, WINDOW_SAMPLES

log = logging.getLogger(__name__)

PRECISION = "trt-fp16"
ENGINE_SUFFIX = ".engine"
BUILD_RECIPE = 1  # bump when to_fp16_onnx or build_engine settings change, so cached engines are rebuilt
MISSING_TENSORRT = ("the TensorRT backend needs the `tensorrt` Python package and a CUDA GPU; both ship in the NGC "
                    "PyTorch image (run through scripts/dk.sh). Use --onnx for CPU inference.")
MISSING_MODELOPT = ("FP16 conversion needs TensorRT Model Optimizer (`modelopt.onnx.autocast`, in the NGC PyTorch "
                    "image) together with `onnx` and `onnxruntime`.")


def file_sha256(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def engine_cache_key(onnx_sha256: str, trt_version: str, gpu_name: str, max_batch: int,
                     window_samples: int) -> str:
    """Filesystem-safe key: readable GPU/TRT/profile parts plus a digest that also covers the ONNX hash and recipe."""
    gpu = re.sub(r"[^A-Za-z0-9]+", "-", gpu_name).strip("-").lower() or "gpu"
    fields = json.dumps([onnx_sha256, trt_version, gpu_name, int(max_batch), int(window_samples), BUILD_RECIPE])
    digest = hashlib.sha256(fields.encode()).hexdigest()[:12]
    trt = re.sub(r"[^0-9.]+", "", trt_version) or "unknown"
    return f"{gpu}.trt{trt}.b{int(max_batch)}.t{int(window_samples)}.{digest}"


def engine_cache_path(onnx_path: str | Path, key: str, cache_dir: str | Path | None = None) -> Path:
    """``<cache_dir>/<onnx stem>.<key>.engine``; the cache sits next to the ONNX file in ``trt_cache/`` by default."""
    onnx_path = Path(onnx_path)
    root = Path(cache_dir) if cache_dir is not None else onnx_path.parent / "trt_cache"
    return root / f"{onnx_path.stem}.{key}{ENGINE_SUFFIX}"


def describe(path: str | Path, meta: dict[str, Any] | None) -> dict[str, Any]:
    """Name, window, calibration and thresholds from an ONNX or engine sidecar, with OnnxRunner's fallbacks."""
    path = Path(path)
    meta = meta or {}
    run = meta.get("run", path.name.split(".")[0])
    a, b = meta.get("calibration", (1.0, 0.0))
    return {
        "name": f"{run}@{str(meta.get('git_sha', 'unknown'))[:8]}+{PRECISION}",
        "window_samples": int(meta.get("window_samples", WINDOW_SAMPLES)),
        "calibration": (float(a), float(b)),
        "thresholds": {k: float(v) for k, v in meta.get("thresholds", DEFAULT_THRESHOLDS).items()},
    }


def read_meta(path: str | Path) -> dict[str, Any] | None:
    sidecar = Path(str(path) + ".json")
    return json.loads(sidecar.read_text()) if sidecar.exists() else None


def engine_meta(onnx_meta: dict[str, Any] | None, *, onnx_sha256: str, trt_version: str, gpu_name: str,
                max_batch: int, window_samples: int, build_s: float) -> dict[str, Any]:
    """The engine sidecar: everything the ONNX sidecar says, plus what the engine is tied to."""
    return {**(onnx_meta or {}), "window_samples": int(window_samples), "precision": PRECISION,
            "onnx_sha256": onnx_sha256, "trt_version": trt_version, "gpu": gpu_name, "max_batch": int(max_batch),
            "build_recipe": BUILD_RECIPE, "build_s": round(build_s, 1)}


def import_tensorrt() -> Any:
    try:
        import tensorrt
    except ImportError as exc:
        raise ImportError(MISSING_TENSORRT) from exc
    return tensorrt


def to_fp16_onnx(onnx_path: str | Path, out_path: str | Path) -> Path:
    """fp32 ONNX -> mixed FP16 ONNX by ModelOpt AutoCast (default overflow thresholds), keeping FP32 graph I/O."""
    try:
        import onnx
        from modelopt.onnx.autocast import convert_to_mixed_precision
    except ImportError as exc:
        raise ImportError(MISSING_MODELOPT) from exc
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = convert_to_mixed_precision(onnx_path=str(onnx_path), low_precision_type="fp16", keep_io_types=True)
    onnx.save(model, str(out_path))
    return out_path


def build_engine(fp16_onnx_path: str | Path, engine_path: str | Path, *, max_batch: int, window_samples: int,
                 opt_batch: int | None = None, workspace_gib: float = 4.0) -> Path:
    """Strongly typed TensorRT engine for ``wave [1..max_batch, window_samples]``, written atomically."""
    trt = import_tensorrt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # TensorRT 10 needs the flag for a strongly typed network; 11 is always strongly typed and may not define it.
    strongly_typed = getattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED", None)
    network = builder.create_network(0 if strongly_typed is None else 1 << int(strongly_typed))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(fp16_onnx_path)):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse {fp16_onnx_path}: {errors}")
    if network.num_inputs != 1:
        raise RuntimeError(f"expected one input (wave), got {network.num_inputs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib * (1 << 30)))
    profile = builder.create_optimization_profile()
    opt = min(max_batch, opt_batch or max_batch)
    profile.set_shape(network.get_input(0).name, (1, window_samples), (opt, window_samples),
                      (max_batch, window_samples))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT engine build failed for {fp16_onnx_path} (see the TensorRT log above)")

    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = engine_path.with_name(f"{engine_path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(bytes(serialized))
    os.replace(tmp, engine_path)  # a concurrent builder never sees a half-written engine
    return engine_path


def ensure_engine(onnx_path: str | Path, *, max_batch: int = 16, cache_dir: str | Path | None = None,
                  gpu_name: str | None = None) -> Path:
    """Cached engine for an fp32 ONNX export, building it (AutoCast, then TensorRT) on a cache miss."""
    trt = import_tensorrt()
    onnx_path = Path(onnx_path)
    onnx_meta = read_meta(onnx_path)
    window = describe(onnx_path, onnx_meta)["window_samples"]
    if gpu_name is None:
        import torch

        gpu_name = torch.cuda.get_device_name()
    sha = file_sha256(onnx_path)
    engine_path = engine_cache_path(onnx_path, engine_cache_key(sha, trt.__version__, gpu_name, max_batch, window),
                                    cache_dir)
    # The sidecar is written last, so an engine without one is an interrupted build and is rebuilt.
    if engine_path.exists() and Path(str(engine_path) + ".json").exists():
        log.info("TensorRT engine cache hit: %s", engine_path)
        return engine_path

    log.info("building TensorRT FP16 engine for %s (batch 1..%d, window %d); this takes minutes", onnx_path,
             max_batch, window)
    t0 = time.perf_counter()
    fp16 = to_fp16_onnx(onnx_path, engine_path.with_suffix(".fp16.onnx"))
    build_engine(fp16, engine_path, max_batch=max_batch, window_samples=window)
    meta = engine_meta(onnx_meta, onnx_sha256=sha, trt_version=trt.__version__, gpu_name=gpu_name,
                       max_batch=max_batch, window_samples=window, build_s=time.perf_counter() - t0)
    Path(str(engine_path) + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    log.info("built %s in %.0f s", engine_path, meta["build_s"])
    return engine_path


class TrtRunner:
    """``name`` is ``<run>@<sha8>+trt-fp16``. Given an ``.onnx`` file it builds or reuses a cached engine; given an
    ``.engine`` it loads it with its ``<engine>.json`` sidecar. Inputs longer than the engine's batch profile are
    scored in chunks; each window must have exactly ``window_samples`` samples."""

    def __init__(self, engine_or_onnx_path: str | Path, max_batch: int = 16, cache_dir: str | Path | None = None,
                 device: int = 0, warmup_batches: int = 10):
        trt = import_tensorrt()
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("the TensorRT backend needs a CUDA GPU; use --onnx for CPU inference")
        torch.cuda.set_device(device)
        self._torch = torch
        self.device = torch.device("cuda", device)  # latency_offline times CUDA-resident runners with CUDA events

        path = Path(engine_or_onnx_path)
        if path.suffix == ".onnx":
            path = ensure_engine(path, max_batch=max_batch, cache_dir=cache_dir)
        meta = read_meta(path)
        if meta is None:
            log.warning("%s: no sidecar JSON; using identity calibration and default thresholds", path)
        elif meta.get("trt_version") not in (None, trt.__version__):
            log.warning("%s was built with TensorRT %s, running %s", path, meta["trt_version"], trt.__version__)
        info = describe(path, meta)
        self.name, self.calibration, self.thresholds = info["name"], info["calibration"], info["thresholds"]

        self._logger = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(self._logger).deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not load {path}; engines only load on the TensorRT version and GPU that built "
                               "them, so rebuild it from the ONNX file")
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(f"{path}: expected one input and one output tensor, got {inputs} and {outputs}")
        self._in, self._out = inputs[0], outputs[0]
        _, _, max_shape = self.engine.get_tensor_profile_shape(self._in, 0)
        self.window_samples = int(max_shape[1])
        if meta and int(meta.get("window_samples", self.window_samples)) != self.window_samples:
            raise RuntimeError(f"{path}: engine window {self.window_samples} != sidecar {meta['window_samples']}")
        if max_batch > max_shape[0]:
            log.warning("%s: engine profile stops at batch %d; chunking at that size", path, max_shape[0])
        self.max_batch = min(int(max_batch), int(max_shape[0]))

        dtypes = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        n_out = int(self.engine.get_tensor_shape(self._out)[1])
        self._input = torch.empty((self.max_batch, self.window_samples), device=self.device,
                                  dtype=dtypes[self.engine.get_tensor_dtype(self._in)])
        self._output = torch.empty((self.max_batch, n_out), device=self.device,
                                   dtype=dtypes[self.engine.get_tensor_dtype(self._out)])
        self._context = self.engine.create_execution_context()
        self._context.set_tensor_address(self._in, self._input.data_ptr())
        self._context.set_tensor_address(self._out, self._output.data_ptr())
        # A dedicated stream: enqueueV3 on the legacy default stream adds implicit synchronisation.
        self._stream = torch.cuda.Stream(device=self.device)

        rng = np.random.default_rng(0)
        for i in range(warmup_batches):
            self.score(rng.standard_normal((self.max_batch if i % 2 else 1, self.window_samples),
                                           dtype=np.float32) * 0.1)

    def score(self, waves: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(np.atleast_2d(waves), dtype=np.float32)
        if x.shape[1] != self.window_samples:
            raise ValueError(f"{self.name} expects windows of {self.window_samples} samples, got {x.shape[1]}")
        logits = np.concatenate([self._run(x[i:i + self.max_batch]) for i in range(0, len(x), self.max_batch)])
        return (logits[:, 1] - logits[:, 0]).astype(np.float32)

    def _run(self, chunk: np.ndarray) -> np.ndarray:
        torch = self._torch
        n = len(chunk)
        caller = torch.cuda.current_stream(self.device)
        # Ordered against the caller's stream both ways, so CUDA events recorded there bracket the whole call.
        self._stream.wait_stream(caller)
        with torch.cuda.stream(self._stream):
            self._input[:n].copy_(torch.from_numpy(chunk))
            self._context.set_input_shape(self._in, (n, self.window_samples))
            if not self._context.execute_async_v3(self._stream.cuda_stream):
                raise RuntimeError(f"{self.name}: TensorRT execution failed")
        caller.wait_stream(self._stream)
        return self._output[:n].float().cpu().numpy()
