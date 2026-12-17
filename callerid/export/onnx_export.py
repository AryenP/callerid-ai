"""SSLAASIST -> ONNX: fp32 export with a dynamic batch axis, ORT int8 dynamic quantisation, torch/ONNX parity.

Every ``.onnx`` written here gets a sidecar ``<path>.json`` (``SIDECAR_KEYS``) so ``callerid.serve.onnx_runner``
needs neither torch nor the checkpoint: the run name, front end, window length, calibration and thresholds travel
with the graph. Time is a fixed axis by default (``window_samples``), which is what Qualcomm AI Hub compiles best;
``dynamic_time=True`` exports ``[batch, time]`` for ORT-only use.
"""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from callerid.eval.metrics import eer
from callerid.models.ssl_cm import SSLAASIST
from callerid.serve.model_runner import DEFAULT_THRESHOLDS, WINDOW_SAMPLES, load_calibration

log = logging.getLogger(__name__)

SIDECAR_KEYS = ("run", "front_end", "window_samples", "opset", "exporter", "git_sha", "calibration", "thresholds",
                "int8")
MAX_ABS_DIFF = 0.05  # parity gate on raw scores, per utterance


def sidecar_path(onnx_path: str | Path) -> Path:
    return Path(str(onnx_path) + ".json")


def read_sidecar(onnx_path: str | Path) -> dict[str, Any] | None:
    path = sidecar_path(onnx_path)
    return json.loads(path.read_text()) if path.exists() else None


def model_from_checkpoint(state: dict) -> SSLAASIST:
    """Rebuild the SSLAASIST a checkpoint dict (DESIGN.md layout) was saved from, on CPU in eval mode."""
    cfg = state.get("config", {})
    model = SSLAASIST(cfg.get("front_end", "microsoft/wavlm-base"),
                      layer_weighting=cfg.get("layer_weighting", True),
                      freeze_feature_encoder=cfg.get("freeze_feature_encoder", True),
                      autocast_backend=cfg.get("autocast_backend", False))
    model.load_state_dict(state["model"])
    return model.eval()


def sidecar_from_checkpoint(state: dict, checkpoint_path: str | Path) -> dict[str, Any]:
    """The checkpoint-derived sidecar fields; calibration and thresholds by the same lookup as TorchRunner."""
    cfg = state.get("config", {})
    (a, b), thresholds = load_calibration(checkpoint_path, state)
    return {
        "run": cfg.get("run", Path(checkpoint_path).stem),
        "front_end": cfg.get("front_end", "microsoft/wavlm-base"),
        "window_samples": int(cfg.get("crop_samples", WINDOW_SAMPLES)),
        "git_sha": str(state.get("git_sha", "unknown")),
        "calibration": [float(a), float(b)],
        "thresholds": {k: float(v) for k, v in thresholds.items()},
    }


def export_onnx(model: SSLAASIST, path: str | Path, window_samples: int = WINDOW_SAMPLES, opset: int = 17,
                dynamo: bool = False, dynamic_time: bool = False, meta: dict[str, Any] | None = None) -> Path:
    """fp32 ``wave [batch, T] -> logits [batch, 2]`` with a dynamic batch axis; writes ``<path>.json``.

    ``dynamo=True`` tries the torch.export-based exporter first and falls back to the TorchScript one when it
    raises; the sidecar's ``exporter`` records which produced the file and ``opset`` the opset actually written
    (the dynamo exporter may refuse to downgrade). ``meta`` overrides the sidecar defaults, normally
    ``sidecar_from_checkpoint(...)``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    # batch 2, not 1: torch.export specialises a size-1 example dimension to a constant
    example = torch.zeros(2, window_samples, dtype=torch.float32)
    exporter = "legacy"
    with torch.inference_mode():
        if dynamo:
            try:
                _export_dynamo(model, example, path, opset, dynamic_time)
                exporter = "dynamo"
            except Exception as exc:
                log.warning("dynamo ONNX export failed (%s: %s); falling back to the TorchScript exporter",
                            type(exc).__name__, str(exc).splitlines()[0][:200])
        if exporter == "legacy":
            _export_legacy(model, example, path, opset, dynamic_time)

    sidecar = {
        "run": path.stem,
        "front_end": model.ssl_name,
        "window_samples": int(window_samples),
        "git_sha": "unknown",
        "calibration": [1.0, 0.0],
        "thresholds": dict(DEFAULT_THRESHOLDS),
        **(meta or {}),
        "opset": _opset_of(path),
        "exporter": exporter,
        "int8": False,
    }
    sidecar_path(path).write_text(json.dumps({k: sidecar[k] for k in SIDECAR_KEYS}, indent=2) + "\n")
    return path


def _export_legacy(model: SSLAASIST, example: torch.Tensor, path: Path, opset: int, dynamic_time: bool) -> None:
    axes = {"wave": {0: "batch"}, "logits": {0: "batch"}}
    if dynamic_time:
        axes["wave"][1] = "time"
    with warnings.catch_warnings():
        # The deprecation notices are for choosing this exporter on purpose; the tracer warnings are shape-derived
        # constants (GraphPool's top-k count, WavLM's relative-position buckets) that the batch-dynamic parity
        # tests cover.
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        torch.onnx.export(model, (example,), str(path), dynamo=False, input_names=["wave"], output_names=["logits"],
                          dynamic_axes=axes, opset_version=opset, do_constant_folding=True)


def _export_dynamo(model: SSLAASIST, example: torch.Tensor, path: Path, opset: int, dynamic_time: bool) -> None:
    dims: dict[int, Any] = {0: torch.export.Dim("batch")}
    if dynamic_time:
        dims[1] = torch.export.Dim("time")
    with warnings.catch_warnings():
        # The constant folder evaluates WavLM's relative-position buckets with numpy: log(0) for the zero offset
        # and its cast to int64, both masked by the model's ``where`` exactly as in torch.
        warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"onnx\.reference\.ops")
        torch.onnx.export(model, (example,), str(path), dynamo=True, dynamic_shapes={"wave": dims},
                          input_names=["wave"], output_names=["logits"], opset_version=opset, external_data=False,
                          verbose=False)


def _opset_of(path: Path) -> int:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    return int(next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")))


def export_checkpoint(checkpoint_path: str | Path, out_path: str | Path, **kw) -> Path:
    """Checkpoint (DESIGN.md layout) -> fp32 ONNX plus a sidecar filled from the checkpoint. ``kw`` -> export_onnx."""
    checkpoint_path = Path(checkpoint_path)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    meta = sidecar_from_checkpoint(state, checkpoint_path)
    kw.setdefault("window_samples", meta["window_samples"])
    return export_onnx(model_from_checkpoint(state), out_path, meta=meta, **kw)


def quantize_int8(onnx_path: str | Path, out_path: str | Path | None = None) -> Path:
    """ORT dynamic quantisation: uint8 MatMul/Gemm weights, activations quantised at run time; default
    ``<stem>.int8.onnx``. The sidecar is copied alongside with ``int8`` set."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    onnx_path = Path(onnx_path)
    out_path = Path(out_path) if out_path is not None else onnx_path.with_suffix(".int8.onnx")
    quantize_dynamic(str(onnx_path), str(out_path), weight_type=QuantType.QUInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])
    sidecar = read_sidecar(onnx_path)
    if sidecar is None:
        log.warning("%s has no sidecar; %s gets none either", onnx_path, out_path)
    else:
        sidecar["int8"] = True
        sidecar_path(out_path).write_text(json.dumps(sidecar, indent=2) + "\n")
    return out_path


def parity(torch_scores: np.ndarray, onnx_scores: np.ndarray, labels: np.ndarray | None = None,
           max_abs_tol: float = MAX_ABS_DIFF) -> dict[str, Any]:
    """Per-utterance score agreement and, with labels (1 = bona fide, 0 = spoof), EER agreement to 2 decimals.

    ``pass`` is the brief's gate: every |torch - onnx| < ``max_abs_tol`` and, when labels are given, equal EERs
    after rounding the percentage to 2 dp (``eer_*`` themselves stay fractions).
    """
    t = np.asarray(torch_scores, dtype=np.float64).ravel()
    o = np.asarray(onnx_scores, dtype=np.float64).ravel()
    if t.shape != o.shape:
        raise ValueError(f"score shapes differ: {t.shape} vs {o.shape}")
    diff = np.abs(t - o)
    out: dict[str, Any] = {
        "n": int(t.size),
        "max_abs_diff": float(diff.max()) if t.size else 0.0,
        "mean_abs_diff": float(diff.mean()) if t.size else 0.0,
    }
    ok = bool(np.all(np.isfinite(o))) and out["max_abs_diff"] < max_abs_tol
    if labels is not None:
        y = np.asarray(labels).ravel()
        if y.shape != t.shape:
            raise ValueError(f"labels shape {y.shape} does not match scores {t.shape}")
        bona, spoof = y == 1, y == 0
        if not (bona.any() and spoof.any()):
            raise ValueError("labels must contain both classes for an EER")
        out["eer_torch"] = eer(t[bona], t[spoof])[0]
        out["eer_onnx"] = eer(o[bona], o[spoof])[0]
        out["eer_match_2dp"] = round(100 * out["eer_torch"], 2) == round(100 * out["eer_onnx"], 2)  # EER in %
        ok = ok and out["eer_match_2dp"]
    out["pass"] = ok
    return out
