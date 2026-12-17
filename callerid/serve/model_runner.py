"""Model runners: the inference boundary between the streaming server and a checkpoint.

Score convention follows the rest of the repo (higher = more likely bona fide). The server turns a raw
score into ``llr = a * score + b`` with the runner's calibration and reports ``p_synthetic = sigmoid(-llr)``;
``thresholds`` are on that probability: ``p >= thresholds["synthetic"]`` -> likely_synthetic,
``p >= thresholds["uncertain"]`` -> uncertain, else likely_real.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

log = logging.getLogger(__name__)

WINDOW_SAMPLES = 64_000
DEFAULT_THRESHOLDS: dict[str, float] = {"synthetic": 0.7, "uncertain": 0.3}
_DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": None, "float32": None}


@runtime_checkable
class ModelRunner(Protocol):
    name: str
    window_samples: int
    calibration: tuple[float, float]
    thresholds: dict[str, float]

    def score(self, waves: np.ndarray) -> np.ndarray: ...


def calibrated_llr(scores: np.ndarray | float, calibration: tuple[float, float]) -> np.ndarray:
    a, b = calibration
    return a * np.asarray(scores, dtype=np.float64) + b


def p_synthetic(llr: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(llr, -50.0, 50.0)))


def decide(p_syn: float, thresholds: dict[str, float]) -> str:
    if p_syn >= thresholds["synthetic"]:
        return "likely_synthetic"
    if p_syn >= thresholds["uncertain"]:
        return "uncertain"
    return "likely_real"


class DummyRunner:
    """Spectral-flatness heuristic standing in for a model.

    Deterministic and dependency-free so the tests and the bench harness run without a checkpoint.
    Tonal input (sine tones, harmonic synthetic calls) has low flatness and scores spoof-like; broadband
    noise has flatness ~0.56 and scores bona fide. Calibration is the identity and thresholds are the
    defaults unless given.
    """

    name = "dummy@0000000"

    def __init__(self, window_samples: int = WINDOW_SAMPLES, calibration: tuple[float, float] = (1.0, 0.0),
                 thresholds: dict[str, float] | None = None):
        self.window_samples = window_samples
        self.calibration = calibration
        self.thresholds = dict(thresholds or DEFAULT_THRESHOLDS)

    def score(self, waves: np.ndarray) -> np.ndarray:
        waves = np.atleast_2d(np.asarray(waves, dtype=np.float32))
        power = np.abs(np.fft.rfft(waves, axis=1)) ** 2 + 1e-12
        flatness = np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1)
        return (8.0 * (flatness - 0.3)).astype(np.float32)


class TorchRunner:
    """SSLAASIST checkpoint (DESIGN.md layout) under inference_mode + autocast, warmed up at construction.

    Calibration and thresholds come from the checkpoint's ``dev_metrics`` when it carries them, otherwise
    from ``<checkpoint>.calib.json`` written by ``callerid.evaluate`` (keys ``a``, ``b``, ``p_thresholds`` or
    raw-score ``thresholds``), otherwise the identity calibration with default thresholds and a warning.
    """

    def __init__(self, checkpoint_path: str | Path, device: str = "cuda", dtype: str | Any | None = "bf16",
                 warmup_batches: int = 20, max_batch: int = 16):
        import torch

        from callerid.models.ssl_cm import SSLAASIST, score_from_logits

        self._torch = torch
        self._score_from_logits = score_from_logits
        path = Path(checkpoint_path)
        state = torch.load(path, map_location="cpu", weights_only=False)
        cfg = state.get("config", {})
        self.device = torch.device(device)
        self.dtype = _resolve_dtype(torch, dtype)
        self.window_samples = int(cfg.get("crop_samples", WINDOW_SAMPLES))
        self.name = f"{cfg.get('run', path.stem)}@{str(state.get('git_sha', 'unknown'))[:8]}"

        model = SSLAASIST(cfg.get("front_end", "microsoft/wavlm-base"),
                          layer_weighting=cfg.get("layer_weighting", True),
                          freeze_feature_encoder=cfg.get("freeze_feature_encoder", True),
                          autocast_backend=cfg.get("autocast_backend", False))
        model.load_state_dict(state["model"])
        self.model = model.to(self.device).eval()

        self.calibration, self.thresholds = load_calibration(path, state)

        rng = np.random.default_rng(0)
        for i in range(warmup_batches):
            self.score(rng.standard_normal((max_batch if i % 2 else 1, self.window_samples), dtype=np.float32) * 0.1)

    def score(self, waves: np.ndarray) -> np.ndarray:
        torch = self._torch
        x = torch.from_numpy(np.ascontiguousarray(waves, dtype=np.float32)).to(self.device, non_blocking=True)
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=self.dtype,
                                                    enabled=self.dtype is not None):
            logits = self.model(x)
        return self._score_from_logits(logits.float()).cpu().numpy()


def load_calibration(checkpoint_path: str | Path, state: dict) -> tuple[tuple[float, float], dict[str, float]]:
    """``((a, b), thresholds)`` for a loaded checkpoint dict, by the TorchRunner lookup order (docstring above).

    Shared with ``callerid.export`` so an ONNX sidecar carries exactly what the torch runner would have used.
    """
    path = Path(checkpoint_path)
    calib = _calibration_from_metrics(state.get("dev_metrics")) or _calibration_from_sidecar(path)
    if calib is None:
        log.warning("%s: no calibration found; using identity calibration and default thresholds", path)
        calib = ((1.0, 0.0), dict(DEFAULT_THRESHOLDS))
    return calib


def _resolve_dtype(torch: Any, dtype: str | Any | None) -> Any | None:
    if isinstance(dtype, str):
        name = _DTYPES[dtype]
        return getattr(torch, name) if name else None
    return dtype


def _thresholds_on_p(raw: dict[str, Any], calibration: tuple[float, float]) -> dict[str, float] | None:
    if isinstance(raw.get("p_thresholds"), dict):
        return {k: float(v) for k, v in raw["p_thresholds"].items()}
    if isinstance(raw.get("thresholds"), dict):
        return {k: float(p_synthetic(calibrated_llr(v, calibration))) for k, v in raw["thresholds"].items()}
    return None


def _calibration_from_metrics(metrics: dict | None) -> tuple[tuple[float, float], dict[str, float]] | None:
    if not isinstance(metrics, dict):
        return None
    block = metrics.get("calibration") if isinstance(metrics.get("calibration"), dict) else metrics
    if "a" in block and "b" in block:
        ab = (float(block["a"]), float(block["b"]))
    elif "calib_a" in block and "calib_b" in block:
        ab = (float(block["calib_a"]), float(block["calib_b"]))
    else:
        return None
    return ab, _thresholds_on_p(block, ab) or dict(DEFAULT_THRESHOLDS)


def _calibration_from_sidecar(checkpoint_path: Path) -> tuple[tuple[float, float], dict[str, float]] | None:
    sidecar = Path(str(checkpoint_path) + ".calib.json")
    if not sidecar.exists():
        return None
    raw = json.loads(sidecar.read_text())
    ab = (float(raw["a"]), float(raw["b"]))
    return ab, _thresholds_on_p(raw, ab) or dict(DEFAULT_THRESHOLDS)
