"""The torch-free sidecar format (callerid.serve.sidecar), the per-variant calibration lookup, the dev fit behind
``python -m callerid.serve.onnx_runner``, and the guarantee that the CPU serving path never imports torch."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from callerid.serve.model_runner import DEFAULT_THRESHOLDS, calibrated_llr, p_synthetic
from callerid.serve.onnx_runner import fit_calibration
from callerid.serve.sidecar import (
    calibration_for,
    export_variant,
    read_sidecar,
    sidecar_path,
    variant_keys,
    with_calibration,
    write_sidecar,
)

ROOT = Path(__file__).resolve().parents[1]
FP32 = {"calibration": [2.0, -1.0], "thresholds": {"synthetic": 0.8, "uncertain": 0.3}}
INT8 = {"calibration_int8": [0.5, 0.25], "thresholds_int8": {"synthetic": 0.9, "uncertain": 0.4}}


def test_serving_modules_import_without_torch():
    probe = ("import sys, callerid.serve.onnx_runner, callerid.serve.sidecar; "
             "loaded = [m for m in ('torch', 'callerid.export') if m in sys.modules]; assert not loaded, loaded")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(("name", "variant"), [("r4.int8.onnx", "int8"), ("export/r4.onnx", None),
                                               ("r4_v1.2.onnx", None), ("r4.int8.onnx.json", None)])
def test_export_variant_reads_the_suffix(name, variant):
    assert export_variant(name) == variant
    assert export_variant(Path(name)) == variant


def test_read_write_round_trip(tmp_path):
    onnx = tmp_path / "m.int8.onnx"
    assert sidecar_path(onnx) == tmp_path / "m.int8.onnx.json"
    assert read_sidecar(onnx) is None
    assert write_sidecar(onnx, {**FP32, **INT8}) == sidecar_path(onnx)
    assert read_sidecar(onnx) == {**FP32, **INT8}
    assert sidecar_path(onnx).read_text().endswith("}\n")


def test_calibration_for_picks_the_variant_pair_then_fp32_then_identity():
    meta = {**FP32, **INT8}
    assert calibration_for(meta, None) == ((2.0, -1.0), FP32["thresholds"], "calibration")
    assert calibration_for(meta, "int8") == ((0.5, 0.25), INT8["thresholds_int8"], "calibration_int8")
    assert calibration_for(FP32, "int8") == ((2.0, -1.0), FP32["thresholds"], "calibration")  # the fallback
    assert calibration_for({}, "int8") == ((1.0, 0.0), DEFAULT_THRESHOLDS, None)
    _, thresholds, _ = calibration_for({}, None)
    thresholds["synthetic"] = 0.0
    assert DEFAULT_THRESHOLDS["synthetic"] == 0.7  # callers get a copy


@pytest.mark.parametrize("half", [{"calibration_int8": [1.0, 0.0]}, {"thresholds_int8": {"synthetic": 0.9}}])
def test_calibration_for_refuses_half_a_pair(half):
    with pytest.raises(ValueError, match="without"):
        calibration_for({**FP32, **half}, "int8")
    with pytest.raises(ValueError, match="without"):
        calibration_for({"calibration": [1.0, 0.0]}, None)


def test_with_calibration_adds_the_variant_pair_and_keeps_fp32():
    meta = {"run": "r", **FP32}
    out = with_calibration(meta, "int8", (0.5, 0.25), {"synthetic": 0.9, "uncertain": 0.4}, dev_set="asv5_dev", n=10)
    assert meta == {"run": "r", **FP32}  # not mutated
    assert out == {"run": "r", **FP32, **INT8, "calibration_int8_dev": {"dev_set": "asv5_dev", "n": 10}}
    assert variant_keys("int8") == ("calibration_int8", "thresholds_int8")
    with pytest.raises(ValueError, match="unknown export variant"):
        with_calibration(meta, "fp16", (1.0, 0.0), DEFAULT_THRESHOLDS)


def test_fit_calibration_matches_the_evaluate_operating_points():
    rng = np.random.default_rng(0)
    bona, spoof = rng.normal(2.0, 1.0, 1000), rng.normal(-2.0, 1.0, 3000)
    (a, b), thresholds, info = fit_calibration(bona, spoof)
    assert a > 0 and np.isfinite(b)
    assert thresholds["synthetic"] > thresholds["uncertain"]
    assert info["n_bona"] == 1000 and info["n_spoof"] == 3000 and 0.0 < info["eer"] < 0.1
    p_bona = p_synthetic(calibrated_llr(bona, (a, b)))
    # threshold_at_bona_far's tie convention: the bona fide score at the threshold itself is flagged too
    assert np.mean(p_bona >= thresholds["synthetic"]) <= 0.01 + 1 / len(bona)
    assert np.mean(p_bona >= thresholds["uncertain"]) <= 0.05 + 1 / len(bona)
    for key, raw in info["raw_thresholds"].items():
        assert thresholds[key] == pytest.approx(float(p_synthetic(calibrated_llr(raw, (a, b)))))
