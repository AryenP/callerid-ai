"""The ``<model>.onnx.json`` sidecar that travels with every ONNX export: where it lives, how it is read and written,
and which calibration in it belongs to which file.

Plain json and pathlib on purpose. ``callerid.export`` writes sidecars and needs torch for the exporter, but the
readers, ``callerid.serve.onnx_runner`` and the demo Space, run on CPU boxes without torch, so the format lives here
and ``callerid.export`` re-exports it.

One sidecar can hold a calibration per export variant. ``calibration`` and ``thresholds`` belong to the fp32 graph;
``calibration_<variant>`` and ``thresholds_<variant>`` (``calibration_int8``) to the file ``<run>.<variant>.onnx``.
A variant needs its own pair because int8 dynamic quantisation keeps the ranking of utterances (the EER) but moves
the raw scores, so the fp32 map ``llr = a * score + b`` would misplace its probabilities and its thresholds.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .model_runner import DEFAULT_THRESHOLDS

VARIANTS = ("int8",)  # the ``.<variant>.onnx`` suffixes this repo writes (``callerid.export.quantize_int8``)


def sidecar_path(onnx_path: str | Path) -> Path:
    return Path(str(onnx_path) + ".json")


def read_sidecar(onnx_path: str | Path) -> dict[str, Any] | None:
    path = sidecar_path(onnx_path)
    return json.loads(path.read_text()) if path.exists() else None


def write_sidecar(onnx_path: str | Path, meta: dict[str, Any]) -> Path:
    path = sidecar_path(onnx_path)
    path.write_text(json.dumps(meta, indent=2) + "\n")
    return path


def export_variant(onnx_path: str | Path) -> str | None:
    """``"int8"`` for ``r4.int8.onnx``; ``None`` for the fp32 ``r4.onnx`` and for any suffix not in ``VARIANTS``,
    so a dotted run name such as ``r4_v1.2.onnx`` is still fp32."""
    suffixes = Path(onnx_path).suffixes
    if len(suffixes) >= 2 and suffixes[-1] == ".onnx" and suffixes[-2][1:] in VARIANTS:
        return suffixes[-2][1:]
    return None


def variant_keys(variant: str | None) -> tuple[str, str]:
    """The sidecar keys of ``variant``'s calibration and thresholds."""
    return ("calibration", "thresholds") if variant is None else (f"calibration_{variant}", f"thresholds_{variant}")


def calibration_for(meta: dict[str, Any], variant: str | None
                    ) -> tuple[tuple[float, float], dict[str, float], str | None]:
    """``((a, b), thresholds, key)`` for ``variant``: its own pair when the sidecar has one, else the fp32 pair, else
    the identity calibration with default thresholds. ``key`` names the calibration key used (``None`` for the
    defaults), so a caller can tell an int8 file that fell back to the fp32 calibration.

    A variant's calibration and thresholds are fitted together on the same dev scores, so a sidecar holding only one
    of them is malformed and raises ``ValueError`` rather than mixing two operating points.
    """
    cal_key, thr_key = variant_keys(variant)
    if variant is not None and cal_key not in meta and thr_key not in meta:
        cal_key, thr_key = variant_keys(None)
    if (cal_key in meta) != (thr_key in meta):
        raise ValueError(f"sidecar has {cal_key if cal_key in meta else thr_key} without "
                         f"{thr_key if cal_key in meta else cal_key}")
    if cal_key not in meta:
        return (1.0, 0.0), dict(DEFAULT_THRESHOLDS), None
    a, b = meta[cal_key]
    return (float(a), float(b)), {k: float(v) for k, v in meta[thr_key].items()}, cal_key


def with_calibration(meta: dict[str, Any], variant: str, calibration: tuple[float, float],
                     thresholds: dict[str, float], **provenance: Any) -> dict[str, Any]:
    """A copy of ``meta`` holding ``variant``'s calibration and thresholds, plus ``provenance`` (dev set, counts,
    EER) under ``calibration_<variant>_dev``. The fp32 pair is never touched: it comes from the checkpoint."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown export variant {variant!r}; expected one of {VARIANTS}")
    cal_key, thr_key = variant_keys(variant)
    return {**meta, cal_key: [float(calibration[0]), float(calibration[1])],
            thr_key: {k: float(v) for k, v in thresholds.items()}, f"{cal_key}_dev": provenance}
