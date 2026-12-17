import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from callerid.bench import latency_offline
from callerid.serve import app as serve_app
from callerid.serve import trt_runner
from callerid.serve.model_runner import DEFAULT_THRESHOLDS, WINDOW_SAMPLES, DummyRunner
from callerid.serve.trt_runner import (
    MISSING_TENSORRT,
    TrtRunner,
    describe,
    engine_cache_key,
    engine_cache_path,
    engine_meta,
    file_sha256,
    read_meta,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_trt as cli  # noqa: E402

HAS_TRT = importlib.util.find_spec("tensorrt") is not None
SIDECAR = {"run": "r1_wavlm_la19", "front_end": "microsoft/wavlm-base", "window_samples": 64_000, "opset": 17,
           "exporter": "legacy", "git_sha": "0123456789abcdef", "calibration": [1.5, -0.25],
           "thresholds": {"synthetic": 0.8, "uncertain": 0.4}, "int8": False}
KEY_ARGS = dict(onnx_sha256="ab" * 32, trt_version="11.5.0.46", gpu_name="NVIDIA GeForce RTX 5090", max_batch=16,
                window_samples=64_000)


class _Recorder:
    """Stands in for TrtRunner where only the wiring is under test."""

    def __init__(self, path, max_batch=16, **kw):
        self.path, self.max_batch, self.kw = path, max_batch, kw


def test_cache_key_is_stable_and_safe():
    key = engine_cache_key(**KEY_ARGS)
    assert key == engine_cache_key(**KEY_ARGS)
    assert key.startswith("nvidia-geforce-rtx-5090.trt11.5.0.46.b16.t64000.")
    assert all(c.isalnum() or c in ".-" for c in key)


@pytest.mark.parametrize("field,value", [("onnx_sha256", "cd" * 32), ("trt_version", "11.5.1.2"),
                                         ("gpu_name", "NVIDIA H100"), ("max_batch", 32), ("window_samples", 32_000)])
def test_cache_key_changes_with_every_input(field, value):
    assert engine_cache_key(**{**KEY_ARGS, field: value}) != engine_cache_key(**KEY_ARGS)


def test_cache_key_covers_the_onnx_hash_through_the_digest():
    # The readable prefix is identical, so only the digest can tell two exports apart.
    a, b = engine_cache_key(**KEY_ARGS), engine_cache_key(**{**KEY_ARGS, "onnx_sha256": "cd" * 32})
    assert a.rsplit(".", 1)[0] == b.rsplit(".", 1)[0]


def test_cache_path_defaults_next_to_the_onnx(tmp_path):
    onnx = tmp_path / "export" / "r1.onnx"
    assert engine_cache_path(onnx, "k") == tmp_path / "export" / "trt_cache" / "r1.k.engine"
    assert engine_cache_path(onnx, "k", tmp_path / "c") == tmp_path / "c" / "r1.k.engine"


def test_file_sha256(tmp_path):
    f = tmp_path / "x.onnx"
    f.write_bytes(b"graph" * 1000)
    assert file_sha256(f, chunk=7) == hashlib.sha256(b"graph" * 1000).hexdigest()


def test_describe_from_sidecar(tmp_path):
    onnx = tmp_path / "r1.onnx"
    Path(str(onnx) + ".json").write_text(json.dumps(SIDECAR))
    info = describe(onnx, read_meta(onnx))
    assert info == {"name": "r1_wavlm_la19@01234567+trt-fp16", "window_samples": 64_000,
                    "calibration": (1.5, -0.25), "thresholds": {"synthetic": 0.8, "uncertain": 0.4}}


def test_describe_without_sidecar(tmp_path):
    engine = tmp_path / "r1.nvidia.trt11.5.0.46.b16.t64000.abc.engine"
    assert read_meta(engine) is None
    info = describe(engine, None)
    assert info["name"] == "r1@unknown+trt-fp16"
    assert info["window_samples"] == WINDOW_SAMPLES
    assert info["calibration"] == (1.0, 0.0) and info["thresholds"] == DEFAULT_THRESHOLDS


def test_engine_sidecar_keeps_onnx_calibration():
    meta = engine_meta(SIDECAR, build_s=12.34, **KEY_ARGS)
    assert {k: meta[k] for k in SIDECAR if k != "window_samples"} == {k: v for k, v in SIDECAR.items()
                                                                       if k != "window_samples"}
    assert meta["precision"] == "trt-fp16" and meta["gpu"] == KEY_ARGS["gpu_name"] and meta["build_s"] == 12.3
    assert describe("r1.x.engine", meta)["name"] == describe("r1.onnx", SIDECAR)["name"]


def test_missing_tensorrt_is_a_clear_import_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "tensorrt", None)  # makes `import tensorrt` raise ImportError
    with pytest.raises(ImportError, match="--onnx"):
        TrtRunner(tmp_path / "r1.engine")
    with pytest.raises(ImportError, match="tensorrt"):
        trt_runner.ensure_engine(tmp_path / "r1.onnx")


def test_build_trt_cli_reports_missing_tensorrt(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    assert cli.main(["--onnx", str(tmp_path / "r1.onnx"), "--parity", "0"]) == 2
    assert MISSING_TENSORRT in capsys.readouterr().err


def test_build_trt_cli_needs_checkpoint_for_parity(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["--onnx", str(tmp_path / "r1.onnx"), "--parity", "8"])
    assert cli.default_out("r1") == Path("results/raw/trt_parity_r1.json")


def test_serve_build_runner_trt(monkeypatch):
    monkeypatch.setattr(trt_runner, "TrtRunner", _Recorder)
    runner = serve_app.build_runner(argparse.Namespace(dummy=False, onnx=None, trt="e.engine", checkpoint=None,
                                                       max_batch=8))
    assert isinstance(runner, _Recorder) and runner.path == "e.engine" and runner.max_batch == 8
    with pytest.raises(SystemExit, match="--trt"):
        serve_app.build_runner(argparse.Namespace(dummy=False, onnx=None, trt=None, checkpoint=None, max_batch=8))


def test_serve_cli_trt_flag(monkeypatch):
    seen = {}

    def fake_build(args):
        seen["args"] = args
        raise RuntimeError("stop before uvicorn")

    monkeypatch.setattr(serve_app, "build_runner", fake_build)
    with pytest.raises(RuntimeError, match="stop before uvicorn"):
        serve_app.main(["--trt", "export/r1.onnx", "--max-batch", "4"])
    assert seen["args"].trt == "export/r1.onnx" and seen["args"].checkpoint is None
    with pytest.raises(SystemExit):  # one backend at a time
        serve_app.main(["--trt", "a.engine", "--onnx", "a.onnx"])


def test_latency_offline_trt(monkeypatch):
    monkeypatch.setattr(trt_runner, "TrtRunner", _Recorder)
    args = argparse.Namespace(dummy=False, onnx=None, trt="e.engine", checkpoint=None, batch=[1, 16], threads=4)
    runner = latency_offline.build_runner(args)
    assert isinstance(runner, _Recorder) and runner.max_batch == 16

    monkeypatch.setattr(latency_offline, "build_runner", lambda a: DummyRunner(window_samples=1_600))
    report = latency_offline.run_once(argparse.Namespace(**vars(args), device="cuda", dtype="bf16", samples=[1_600],
                                                         warmup=1, timed=2))
    assert report["dtype"] == "trt-fp16" and report["device"] == "cuda"


# GPU: build an engine from a tiny export and hold it to the parity gate against torch fp32.
gpu = pytest.mark.skipif(not HAS_TRT or importlib.util.find_spec("modelopt") is None,
                         reason="needs tensorrt, modelopt and a CUDA GPU")


@pytest.fixture(scope="module")
def tiny_engine(tmp_path_factory):
    import torch
    from conftest import tiny_model

    from callerid.export import export_onnx

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    model = tiny_model().eval()
    root = tmp_path_factory.mktemp("trt")
    onnx = export_onnx(model, root / "tiny.onnx", window_samples=16_000)
    return model, onnx, TrtRunner(onnx, max_batch=4, warmup_batches=2)


@pytest.mark.slow
@gpu
def test_trt_runner_matches_torch(tiny_engine):
    import torch

    from callerid.export import parity
    from callerid.models.ssl_cm import score_from_logits

    model, _, runner = tiny_engine
    assert runner.name == "tiny@unknown+trt-fp16" and runner.window_samples == 16_000
    waves = np.random.default_rng(1).standard_normal((7, 16_000), dtype=np.float32) * 0.1  # 7 > max_batch: chunks
    with torch.inference_mode():
        ref = score_from_logits(model(torch.from_numpy(waves))).numpy()
    scores = runner.score(waves)
    assert scores.shape == (7,) and scores.dtype == np.float32
    assert parity(ref, scores)["pass"]
    np.testing.assert_allclose(runner.score(waves[:1]), scores[:1], atol=1e-2)  # batch size does not change a score
    with pytest.raises(ValueError, match="16000"):
        runner.score(waves[:, :8_000])


@pytest.mark.slow
@gpu
def test_engine_cache_is_reused(tiny_engine):
    _, onnx, runner = tiny_engine
    engines = list((onnx.parent / "trt_cache").glob("*.engine"))
    assert len(engines) == 1 and read_meta(engines[0])["max_batch"] == 4
    mtime = engines[0].stat().st_mtime_ns
    assert trt_runner.ensure_engine(onnx, max_batch=4) == engines[0]
    assert engines[0].stat().st_mtime_ns == mtime
    assert TrtRunner(engines[0], max_batch=4, warmup_batches=0).name == runner.name
