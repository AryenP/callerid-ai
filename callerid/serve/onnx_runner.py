"""ONNX Runtime runner: the ``ModelRunner`` protocol over a file from ``callerid.export`` (fp32 or int8), CPU by
default, no torch import. Name, window length, calibration and thresholds come from the ``<path>.json`` sidecar;
without one the runner still works, with the file stem as the run name, identity calibration and default thresholds.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .model_runner import DEFAULT_THRESHOLDS, WINDOW_SAMPLES

log = logging.getLogger(__name__)


class OnnxRunner:
    """``name`` is ``<run>@<sha8>+onnx`` or ``+onnx-int8``; int8 is read from the sidecar or an ``.int8.`` in the
    filename. ``threads`` bounds ORT intra-op parallelism; inputs longer than ``max_batch`` are scored in chunks."""

    def __init__(self, onnx_path: str | Path, providers: tuple[str, ...] = ("CPUExecutionProvider",),
                 threads: int = 4, max_batch: int = 16, warmup_batches: int = 2):
        import onnxruntime as ort

        from callerid.export.onnx_export import read_sidecar

        path = Path(onnx_path)
        meta = read_sidecar(path)
        if meta is None:
            log.warning("%s: no sidecar JSON; using identity calibration and default thresholds", path)
            meta = {}
        self.int8 = bool(meta.get("int8", ".int8." in path.name))
        run = meta.get("run", path.stem.removesuffix(".int8"))
        self.name = f"{run}@{str(meta.get('git_sha', 'unknown'))[:8]}+onnx" + ("-int8" if self.int8 else "")
        a, b = meta.get("calibration", (1.0, 0.0))
        self.calibration = (float(a), float(b))
        self.thresholds = {k: float(v) for k, v in meta.get("thresholds", DEFAULT_THRESHOLDS).items()}
        self.max_batch = max_batch

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), opts, providers=list(providers))
        (wave,) = self.session.get_inputs()
        self.input_name = wave.name
        self.time_fixed = isinstance(wave.shape[1], int)
        self.window_samples = int(meta.get("window_samples", wave.shape[1] if self.time_fixed else WINDOW_SAMPLES))

        rng = np.random.default_rng(0)
        for i in range(warmup_batches):
            self.score(rng.standard_normal((max_batch if i % 2 else 1, self.window_samples), dtype=np.float32) * 0.1)

    def score(self, waves: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(np.atleast_2d(waves), dtype=np.float32)
        if self.time_fixed and x.shape[1] != self.window_samples:
            raise ValueError(f"{self.name} expects windows of {self.window_samples} samples, got {x.shape[1]}")
        logits = np.concatenate([self.session.run(None, {self.input_name: x[i:i + self.max_batch]})[0]
                                 for i in range(0, len(x), self.max_batch)])
        return (logits[:, 1] - logits[:, 0]).astype(np.float32)
