import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import tiny_model

from callerid.export import (
    SIDECAR_KEYS,
    export_checkpoint,
    export_onnx,
    parity,
    quantize_int8,
    read_sidecar,
    sidecar_from_checkpoint,
    sidecar_path,
)
from callerid.models.ssl_cm import score_from_logits
from callerid.serve import onnx_runner, sidecar
from callerid.serve.app import build_runner
from callerid.serve.model_runner import DEFAULT_THRESHOLDS, ModelRunner
from callerid.serve.onnx_runner import OnnxRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import export_onnx as cli  # noqa: E402

# find_spec, not importorskip: importing onnxruntime starts a native thread, and at collection time that would make
# test_data's fork-based worker test warn about forking a multi-threaded process.
pytestmark = pytest.mark.skipif(importlib.util.find_spec("onnxruntime") is None, reason="onnxruntime not installed")

WINDOW = 16_000  # 1 s windows keep the tiny exports fast; the graph is the same as at 64 000


def _waves(n: int, seed: int, t: int = WINDOW) -> np.ndarray:
    return (torch.randn(n, t, generator=torch.Generator().manual_seed(seed)) * 0.1).numpy()


def _torch_logits(model, waves: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        return model(torch.from_numpy(waves)).numpy()


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    model = tiny_model().eval()
    path = export_onnx(model, tmp_path_factory.mktemp("onnx") / "tiny.onnx", window_samples=WINDOW)
    return model, path


def _session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def test_fp32_export_matches_torch_logits(exported):
    model, path = exported
    sess = _session(path)
    assert [i.name for i in sess.get_inputs()] == ["wave"]
    assert sess.get_inputs()[0].shape == ["batch", WINDOW]
    for b, seed in ((1, 1), (3, 2)):
        waves = _waves(b, seed)
        onnx_logits = sess.run(None, {"wave": waves})[0]
        assert onnx_logits.shape == (b, 2)
        np.testing.assert_allclose(onnx_logits, _torch_logits(model, waves), atol=1e-4, rtol=0)


def test_sidecar_round_trip(exported):
    _, path = exported
    assert sidecar_path(path) == Path(str(path) + ".json")
    meta = read_sidecar(path)
    assert set(meta) == set(SIDECAR_KEYS)
    assert meta["exporter"] in ("legacy", "dynamo")
    assert meta["opset"] >= 17
    assert meta["window_samples"] == WINDOW
    assert meta["front_end"] == "wavlm"
    assert meta["calibration"] == [1.0, 0.0]
    assert meta["thresholds"] == DEFAULT_THRESHOLDS
    assert meta["int8"] is False
    assert json.loads(sidecar_path(path).read_text()) == meta
    assert read_sidecar(path.with_name("missing.onnx")) is None


def test_export_from_meta_overrides_defaults(tmp_path):
    meta = {"run": "r9", "git_sha": "abcdef1234", "calibration": [2.0, -0.5],
            "thresholds": {"synthetic": 0.8, "uncertain": 0.2}}
    path = export_onnx(tiny_model(), tmp_path / "r9.onnx", window_samples=WINDOW, meta=meta)
    got = read_sidecar(path)
    assert {k: got[k] for k in meta} == meta
    assert got["exporter"] == "legacy"


def test_dynamo_falls_back_to_legacy(tmp_path, monkeypatch, caplog):
    from callerid.export import onnx_export

    def boom(*_, **__):
        raise RuntimeError("unsupported op")

    monkeypatch.setattr(onnx_export, "_export_dynamo", boom)
    with caplog.at_level("WARNING", logger="callerid.export.onnx_export"):
        path = export_onnx(tiny_model(), tmp_path / "fb.onnx", window_samples=WINDOW, dynamo=True)
    assert read_sidecar(path)["exporter"] == "legacy"
    assert "falling back" in caplog.text
    assert _session(path).run(None, {"wave": _waves(2, 5)})[0].shape == (2, 2)


def test_dynamo_export(tmp_path):
    pytest.importorskip("onnxscript")
    model = tiny_model().eval()
    path = export_onnx(model, tmp_path / "dyn.onnx", window_samples=WINDOW, dynamo=True)
    meta = read_sidecar(path)
    assert meta["exporter"] == "dynamo"
    assert meta["opset"] >= 17  # the dynamo exporter writes 18 and refuses to downgrade; the sidecar says which
    sess = _session(path)
    for b, seed in ((1, 6), (3, 7)):
        waves = _waves(b, seed)
        np.testing.assert_allclose(sess.run(None, {"wave": waves})[0], _torch_logits(model, waves), atol=1e-4, rtol=0)


def test_int8_quantization(exported):
    model, fp32 = exported
    int8 = quantize_int8(fp32)
    assert int8 == fp32.with_suffix(".int8.onnx")
    assert read_sidecar(int8)["int8"] is True
    assert {k: v for k, v in read_sidecar(int8).items() if k != "int8"} == {
        k: v for k, v in read_sidecar(fp32).items() if k != "int8"}
    size_fp32, size_int8 = os.path.getsize(fp32), os.path.getsize(int8)
    print(f"\ntiny ONNX size fp32 {size_fp32:,} B -> int8 {size_int8:,} B")
    assert size_int8 < size_fp32

    waves = _waves(4, 3)
    scores = OnnxRunner(int8, threads=2, warmup_batches=0).score(waves)
    assert scores.shape == (4,) and scores.dtype == np.float32
    assert np.isfinite(scores).all()
    ref = score_from_logits(torch.from_numpy(_torch_logits(model, waves))).numpy()
    # Weights are random, so the tiny model's scores barely move with the input; only sanity, no tolerance.
    assert np.abs(scores - ref).max() < 1.0


def test_parity_pass_and_fail():
    # 10 bona fide just above 0.5, 10 spoof just below: perfectly separated, EER 0
    scores = np.concatenate([0.5 + 0.01 * np.arange(1, 11), 0.5 - 0.01 * np.arange(1, 11)])
    labels = np.repeat([1, 0], 10)

    same = parity(scores, scores + 1e-3, labels)
    assert same["pass"] and same["eer_match_2dp"] and same["n"] == 20
    assert same["max_abs_diff"] == pytest.approx(1e-3)
    assert same["mean_abs_diff"] == pytest.approx(1e-3)
    assert same["eer_torch"] == same["eer_onnx"] == 0.0

    drift = scores.copy()
    drift[7] += 0.06
    assert not parity(scores, drift)["pass"]
    assert parity(scores, drift, max_abs_tol=0.1)["pass"]

    swapped = scores.copy()
    swapped[0] -= 0.04  # inside the per-utterance gate, but the lowest bona fide now sits under two spoofs
    report = parity(scores, swapped, labels)
    assert not report["pass"] and not report["eer_match_2dp"] and report["eer_onnx"] > 0.0
    assert parity(scores, swapped)["pass"]

    assert not parity(scores, np.full_like(scores, np.nan))["pass"]
    with pytest.raises(ValueError):
        parity(scores, scores[:-1])
    with pytest.raises(ValueError):
        parity(scores, scores, np.ones_like(labels))
    assert parity(np.zeros(0), np.zeros(0))["pass"]


def test_onnx_runner_protocol_and_name(exported):
    model, fp32 = exported
    runner = OnnxRunner(fp32, threads=2, max_batch=2, warmup_batches=2)
    assert isinstance(runner, ModelRunner)
    assert runner.name == "tiny@unknown+onnx"
    assert runner.window_samples == WINDOW
    assert runner.calibration == (1.0, 0.0) and runner.thresholds == DEFAULT_THRESHOLDS
    assert not runner.int8

    waves = _waves(5, 4)  # > max_batch: scored in chunks
    scores = runner.score(waves)
    assert scores.shape == (5,) and scores.dtype == np.float32
    ref = score_from_logits(torch.from_numpy(_torch_logits(model, waves))).numpy()
    np.testing.assert_allclose(scores, ref, atol=1e-4, rtol=0)
    np.testing.assert_allclose(runner.score(waves[0]), scores[:1], atol=1e-5, rtol=0)
    with pytest.raises(ValueError):
        runner.score(_waves(1, 0, t=WINDOW + 160))

    int8 = OnnxRunner(quantize_int8(fp32, fp32.with_name("tiny_q.int8.onnx")), threads=2, warmup_batches=0)
    assert int8.name == "tiny@unknown+onnx-int8" and int8.int8


def test_onnx_runner_without_sidecar(exported, tmp_path):
    _, fp32 = exported
    bare = tmp_path / "bare.int8.onnx"
    bare.write_bytes(fp32.read_bytes())
    runner = OnnxRunner(bare, threads=2, warmup_batches=0)
    assert runner.name == "bare@unknown+onnx-int8"
    assert runner.window_samples == WINDOW
    assert runner.calibration == (1.0, 0.0) and runner.thresholds == DEFAULT_THRESHOLDS


def test_sidecar_helpers_are_re_exported_from_the_torch_free_module():
    assert read_sidecar is sidecar.read_sidecar and sidecar_path is sidecar.sidecar_path


def test_onnx_runner_scores_fp32_and_int8_without_torch(exported, tmp_path):
    _, fp32 = exported
    int8 = quantize_int8(fp32, tmp_path / "tiny.int8.onnx")
    probe = ("import sys, numpy as np; from callerid.serve.onnx_runner import OnnxRunner; "
             f"runners = [OnnxRunner(p, threads=1, warmup_batches=1) for p in ({str(fp32)!r}, {str(int8)!r})]; "
             f"assert all(r.score(np.zeros((2, {WINDOW}), np.float32)).shape == (2,) for r in runners); "
             "assert 'torch' not in sys.modules, 'torch was imported'")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    done = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


def test_onnx_runner_picks_the_calibration_by_suffix(exported, tmp_path, caplog):
    _, fp32 = exported
    fp32_pair = {"calibration": [2.0, -1.0], "thresholds": {"synthetic": 0.8, "uncertain": 0.3}}
    int8_pair = {"calibration_int8": [0.5, 0.25], "thresholds_int8": {"synthetic": 0.9, "uncertain": 0.4}}
    model = tmp_path / "m.onnx"
    model.write_bytes(fp32.read_bytes())
    sidecar.write_sidecar(model, {**read_sidecar(fp32), **fp32_pair})
    int8 = quantize_int8(model)

    with caplog.at_level("WARNING", logger="callerid.serve.onnx_runner"):
        fallback = OnnxRunner(int8, threads=2, warmup_batches=0)
    assert fallback.calibration == (2.0, -1.0) and fallback.calibration_key == "calibration"
    assert "no calibration_int8" in caplog.text

    sidecar.write_sidecar(int8, {**read_sidecar(int8), **int8_pair})
    caplog.clear()
    with caplog.at_level("WARNING", logger="callerid.serve.onnx_runner"):
        own = OnnxRunner(int8, threads=2, warmup_batches=0)
    assert (own.variant, own.calibration_key, own.calibration, own.thresholds) == \
        ("int8", "calibration_int8", (0.5, 0.25), int8_pair["thresholds_int8"])
    assert "calibration_int8" not in caplog.text

    sidecar.write_sidecar(model, {**read_sidecar(model), **int8_pair})  # an fp32 file ignores the int8 pair
    plain = OnnxRunner(model, threads=2, warmup_batches=0)
    assert (plain.variant, plain.calibration, plain.thresholds) == (None, (2.0, -1.0), fp32_pair["thresholds"])


def test_fit_calibration_cli_writes_the_int8_pair(exported, tmp_path, monkeypatch, capsys):
    import pandas as pd
    import soundfile as sf

    from callerid.data import protocols

    _, fp32 = exported
    model = tmp_path / "m.onnx"
    model.write_bytes(fp32.read_bytes())
    sidecar.write_sidecar(model, {**read_sidecar(fp32), "calibration": [2.0, -1.0],
                                  "thresholds": {"synthetic": 0.8, "uncertain": 0.3}})
    int8 = quantize_int8(model)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(10):  # lengths either side of one window, so both crop and repeat-pad are exercised
        path = tmp_path / f"u{i}.flac"
        sf.write(path, (rng.standard_normal(WINDOW // 2 + i * WINDOW // 4) * 0.1).astype(np.float32), 16_000)
        rows.append({"utt_id": f"u{i}", "path": str(path), "label": i % 2, "key": ("spoof", "bonafide")[i % 2]})
    monkeypatch.setattr(protocols, "load_protocol", lambda dataset, split: pd.DataFrame(rows))

    args = [str(int8), "--dev", "toy:dev", "--threads", "2"]
    assert onnx_runner.main(args) == 0
    meta = read_sidecar(int8)
    assert meta["calibration"] == [2.0, -1.0]  # the fp32 pair is left alone
    assert len(meta["calibration_int8"]) == 2 and set(meta["thresholds_int8"]) == {"synthetic", "uncertain"}
    assert meta["calibration_int8_dev"]["dev_set"] == "toy_dev"
    assert (meta["calibration_int8_dev"]["n_bona"], meta["calibration_int8_dev"]["n_spoof"]) == (5, 5)
    assert meta["calibration_int8_dev"]["window_samples"] == WINDOW
    runner = OnnxRunner(int8, threads=2, warmup_batches=0)
    assert runner.calibration == tuple(meta["calibration_int8"]) and runner.calibration_key == "calibration_int8"

    scores = Path(f"{int8}.toy_dev.tsv")
    table = pd.read_csv(scores, sep="\t")
    assert table.utt_id.tolist() == [r["utt_id"] for r in rows]
    waves = np.stack([np.resize(sf.read(r["path"], dtype="float32")[0], WINDOW) for r in rows])  # resize repeats
    # one window per run, as the command scores: int8 scores shift with their batch-mates
    np.testing.assert_allclose(table.score, [runner.score(w)[0] for w in waves], atol=1e-5)

    capsys.readouterr()
    assert onnx_runner.main(args) == 0  # resumes: nothing left to score, same table, same fit
    assert "10 already scored, 0 to go" in capsys.readouterr().out
    assert len(pd.read_csv(scores, sep="\t")) == len(rows) and read_sidecar(int8) == meta

    with pytest.raises(SystemExit):
        onnx_runner.main([str(model), "--dev", "toy:dev"])  # fp32 is calibrated from the checkpoint


def test_build_runner_onnx(exported):
    _, fp32 = exported
    args = argparse.Namespace(dummy=False, checkpoint=None, onnx=str(fp32), threads=2, max_batch=4)
    runner = build_runner(args)
    assert isinstance(runner, OnnxRunner)
    assert runner.max_batch == 4
    with pytest.raises(SystemExit):
        build_runner(argparse.Namespace(dummy=False, checkpoint=None, onnx=None, max_batch=4))


def test_sidecar_from_checkpoint_uses_torch_runner_calibration(tmp_path):
    state = {
        "model": {},
        "config": {"run": "r1", "front_end": "microsoft/wavlm-base", "crop_samples": 64_000},
        "git_sha": "0123456789abcdef",
        "dev_metrics": {"calibration": {"a": 1.5, "b": -0.25, "thresholds": {"synthetic": 0.0, "uncertain": 1.0}}},
    }
    meta = sidecar_from_checkpoint(state, tmp_path / "best.pt")
    assert meta["run"] == "r1" and meta["git_sha"] == "0123456789abcdef" and meta["window_samples"] == 64_000
    assert meta["calibration"] == [1.5, -0.25]
    # raw-score thresholds are mapped onto p_synthetic exactly as TorchRunner does
    assert meta["thresholds"]["synthetic"] == pytest.approx(1 / (1 + np.exp(-0.25)))
    assert meta["thresholds"]["uncertain"] == pytest.approx(1 / (1 + np.exp(1.25)))

    plain = {"model": {}, "config": {}}
    calib = {"a": 2.0, "b": 0.0, "p_thresholds": {"synthetic": 0.9, "uncertain": 0.1}}
    (tmp_path / "last.pt.calib.json").write_text(json.dumps(calib))
    meta = sidecar_from_checkpoint(plain, tmp_path / "last.pt")
    assert meta["run"] == "last" and meta["calibration"] == [2.0, 0.0]
    assert meta["thresholds"] == {"synthetic": 0.9, "uncertain": 0.1}

    meta = sidecar_from_checkpoint(plain, tmp_path / "none.pt")
    assert meta["calibration"] == [1.0, 0.0] and meta["thresholds"] == DEFAULT_THRESHOLDS


def test_cli_parity_helpers_on_tiny_model(exported):
    model, fp32 = exported
    waves = cli.random_windows(6, WINDOW)
    assert waves.shape == (6, WINDOW) and waves.dtype == np.float32
    np.testing.assert_array_equal(waves, cli.random_windows(6, WINDOW))
    report = parity(cli.score_torch(model, waves, batch=4), cli.score_onnx(fp32, waves, threads=2))
    assert report["pass"] and report["n"] == 6 and report["max_abs_diff"] < 1e-4


@pytest.mark.slow
def test_export_checkpoint_cli_real(tmp_path):
    checkpoint = os.environ.get("CALLERID_CKPT")
    if not checkpoint or not Path(checkpoint).exists():
        pytest.skip("set CALLERID_CKPT to an SSLAASIST checkpoint")
    out = tmp_path / "real.onnx"
    assert cli.main(["--checkpoint", checkpoint, "--out", str(out), "--int8", "--parity", "4", "--threads", "4"]) == 0
    assert export_checkpoint(checkpoint, tmp_path / "again.onnx") == tmp_path / "again.onnx"
    assert read_sidecar(out)["git_sha"] != "unknown"


def test_int8_score_does_not_depend_on_batch_companions(exported):
    _, fp32 = exported
    int8 = quantize_int8(fp32)
    runner = OnnxRunner(int8, threads=2, warmup_batches=0)
    assert runner.chunk == 1
    waves = _waves(4, 5)
    loud = waves.copy()
    loud[1:] *= 20.0  # change every companion of window 0, and their activation ranges with them
    assert runner.score(waves)[0] == runner.score(loud)[0]

