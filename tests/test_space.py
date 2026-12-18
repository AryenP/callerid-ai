"""The demo Space (space/app.py) and its publisher (scripts/publish_hf.py), without Gradio, the Hub or a real model.

The pure functions run everywhere; the ONNX checks need onnxruntime (and torch for the tiny export), and the UI check
needs Gradio, which only the Space's own environment has.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from callerid.serve.model_runner import DEFAULT_THRESHOLDS, calibrated_llr, p_synthetic

ROOT = Path(__file__).resolve().parents[1]
HAS_ORT = importlib.util.find_spec("onnxruntime") is not None  # find_spec: importing it at collection starts threads


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


app = _load("space_app", ROOT / "space" / "app.py")
publish = _load("publish_hf", ROOT / "scripts" / "publish_hf.py")

SR = app.SAMPLE_RATE


class StubRunner:
    """1 s windows; the score is 10 x the window mean, so a window's offset picks its score."""

    name = "stub@00000000+onnx"
    window_samples = SR
    calibration = (1.0, 0.0)
    thresholds = {"synthetic": 0.7, "uncertain": 0.3}

    def __init__(self):
        self.calls = 0

    def score(self, waves):
        self.calls += 1
        return (10.0 * np.asarray(waves).mean(axis=1)).astype(np.float32)


def _noise(seconds: float, level: float = 0.1, offset: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * SR)) * level + offset).astype(np.float32)


def _tone(hz: float, seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


# --- audio preparation ---------------------------------------------------------------------------------------------

def test_to_mono_16k_scales_int16_averages_channels_and_resamples():
    stereo = np.stack([np.full(8000, 16384, np.int16), np.full(8000, -16384, np.int16) // 2], axis=1)
    x, truncated = app.to_mono_16k(8000, stereo)
    assert x.dtype == np.float32 and x.shape == (16000,) and not truncated
    np.testing.assert_allclose(x[2000:14000], 0.125, atol=1e-3)  # (0.5 - 0.25) / 2, away from the filter edges


def test_to_mono_16k_centres_unsigned_and_keeps_float():
    x, _ = app.to_mono_16k(SR, np.full(100, 128, np.uint8))
    np.testing.assert_allclose(x, 0.0)
    y = np.linspace(-2, 2, 50)
    x, _ = app.to_mono_16k(SR, y)
    np.testing.assert_allclose(x, np.clip(y, -1, 1), atol=1e-7)


def test_to_mono_16k_truncates_to_max_seconds():
    x, truncated = app.to_mono_16k(SR, np.zeros(5 * SR, np.float32), max_seconds=2)
    assert truncated and len(x) == 2 * SR
    with pytest.raises(ValueError):
        app.to_mono_16k(SR, np.zeros((2, 2, 2)))


def test_phone_line_is_deterministic_narrowband_and_keeps_length():
    x = _tone(1000) + _tone(6000) + _tone(100)
    y = app.phone_line(x)
    assert y.shape == x.shape and y.dtype == np.float32
    np.testing.assert_array_equal(y, app.phone_line(x))
    spec = np.abs(np.fft.rfft(y[SR // 2:-SR // 2]))
    freqs = np.fft.rfftfreq(SR, 1 / SR)
    level = {hz: spec[np.argmin(np.abs(freqs - hz))] for hz in (100, 1000, 6000)}
    assert level[6000] < 0.01 * level[1000]  # above the 4 kHz Nyquist of the 8 kHz line
    assert level[100] < 0.1 * level[1000]  # below the 300 Hz band edge


# --- windowing and scoring -----------------------------------------------------------------------------------------

def test_frame_windows_hops_and_drops_the_tail():
    starts, waves = app.frame_windows(_noise(3.5), SR, SR // 2)
    np.testing.assert_allclose(starts, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    assert waves.shape == (6, SR) and waves.dtype == np.float32


def test_frame_windows_repeat_pads_a_short_clip_and_skips_silence():
    short = _noise(0.3)
    starts, waves = app.frame_windows(short, SR, SR)
    assert starts.tolist() == [0.0]
    np.testing.assert_array_equal(waves[0, :len(short)], short)
    np.testing.assert_array_equal(waves[0, len(short):2 * len(short)], short)

    clip = np.concatenate([np.zeros(SR, np.float32), _noise(1.0)])
    starts, _ = app.frame_windows(clip, SR, SR)
    assert starts.tolist() == [1.0]
    for empty in (np.zeros(0, np.float32), np.zeros(3 * SR, np.float32)):
        starts, waves = app.frame_windows(empty, SR, SR)
        assert len(starts) == 0 and waves.shape == (0, SR)
    with pytest.raises(ValueError):
        app.frame_windows(clip, SR, 0)


def test_score_clip_calibrates_and_reads_the_first_voiced_window():
    clip = np.concatenate([np.zeros(SR, np.float32), _noise(1, offset=-0.2), _noise(1, offset=0.2, seed=1)])
    result = app.score_clip(StubRunner(), clip)
    assert result.starts_s.tolist() == [1.0, 2.0]
    windows = clip.reshape(3, SR)[1:]
    expected = p_synthetic(calibrated_llr(10.0 * windows.mean(axis=1), (1.0, 0.0)))
    np.testing.assert_allclose(result.p, expected, rtol=1e-5)
    assert result.decisions == ["likely_synthetic", "likely_real"]
    assert result.verdict == "likely_synthetic" and result.headline_p == pytest.approx(expected[0], rel=1e-5)
    assert [r[2] for r in result.rows()] == ["Likely synthetic", "Likely real"]


def test_score_clip_with_nothing_voiced_does_not_call_the_model():
    runner = StubRunner()
    result = app.score_clip(runner, np.zeros(2 * SR, np.float32))
    assert runner.calls == 0 and result.verdict is None and result.headline_p is None and result.rows() == []


# --- formatting and the button -------------------------------------------------------------------------------------

def test_fmt_p_keeps_tiny_thresholds_readable():
    assert app.fmt_p(0.97312) == "0.973"
    assert app.fmt_p(0.00017073) == "1.71e-04"


def test_format_verdict_names_verdict_probability_operating_point_and_context():
    clip = np.concatenate([_noise(1, offset=0.02), _noise(1, offset=-0.3, seed=1)])
    result = app.score_clip(StubRunner(), clip)
    text = app.format_verdict(result, phone=True, truncated=True, max_seconds=30)
    assert text.startswith(f"### {app.LABELS[result.verdict]}")
    assert f"P(synthetic) = {app.fmt_p(result.headline_p)}" in text
    assert "*likely synthetic* at P >= 0.700" in text and "*uncertain* at P >= 0.300" in text
    assert f"highest P = {app.fmt_p(float(result.p.max()))} at 1 s" in text
    assert "simulated phone line" in text and "first 30 s" in text and "stub@00000000+onnx" in text


def test_format_verdict_without_speech():
    text = app.format_verdict(app.score_clip(StubRunner(), np.zeros(SR, np.float32)))
    assert text.startswith("### No speech found") and "phone line" not in text


def test_analyse_end_to_end_with_a_stub_runner():
    assert app.analyse(None, False, StubRunner()) == ("Upload or record a clip first.", [])
    pcm = (np.clip(_noise(2.5, offset=-0.1), -1, 1) * 32767).astype(np.int16)
    text, rows = app.analyse((8000, pcm), True, StubRunner())  # 40,000 samples at 8 kHz: five 1 s windows
    assert len(rows) == 5 and all(len(r) == len(app.COLUMNS) for r in rows)
    assert "simulated phone line" in text


def test_plot_rows_draw_both_thresholds_under_every_window():
    rows = [(0.0, 0.9, "Likely synthetic"), (1.0, 0.1, "Likely real")]
    out = app.plot_rows(rows, {"synthetic": 0.7, "uncertain": 0.3})
    assert out[:2] == [(0.0, 0.9, "P(synthetic)"), (1.0, 0.1, "P(synthetic)")]
    assert sorted(out[2:]) == [(0.0, 0.3, "uncertain threshold"), (0.0, 0.7, "likely-synthetic threshold"),
                               (1.0, 0.3, "uncertain threshold"), (1.0, 0.7, "likely-synthetic threshold")]
    assert app.plot_rows([], {"synthetic": 0.7, "uncertain": 0.3}) == []


def test_disclaimer_says_screening_not_evidence_and_no_storage():
    for phrase in ("not evidence", "do not use it to accuse", "keeps no copy of your audio"):
        assert phrase in app.DISCLAIMER


# --- the ONNX runner -----------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_export(tmp_path_factory):
    pytest.importorskip("torch")
    if not HAS_ORT:
        pytest.skip("onnxruntime not installed")
    from conftest import tiny_model

    from callerid.export import export_onnx

    meta = {"run": "tiny", "git_sha": "0123456789", "calibration": [0.5, 1.0],
            "thresholds": {"synthetic": 0.6, "uncertain": 0.2}}
    return export_onnx(tiny_model().eval(), tmp_path_factory.mktemp("onnx") / "tiny.onnx", window_samples=SR,
                       meta=meta)


def test_load_runner_is_the_serving_runner_with_the_dev_operating_point(tiny_export):
    from callerid.serve.onnx_runner import OnnxRunner

    runner = app.load_runner(tiny_export, max_batch=2)
    assert isinstance(runner, OnnxRunner) and runner.max_batch == 2
    assert (runner.name, runner.calibration, runner.thresholds, runner.window_samples) == \
        ("tiny@01234567+onnx", (0.5, 1.0), {"synthetic": 0.6, "uncertain": 0.2}, SR)
    assert app.score_clip(runner, _noise(3)).decisions  # end to end through the real graph


def test_load_runner_refuses_what_the_serving_runner_only_warns_about(tiny_export, tmp_path):
    meta = json.loads(Path(f"{tiny_export}.json").read_text())

    def copy(name: str, sidecar: dict | None) -> Path:
        path = tmp_path / name
        path.write_bytes(Path(tiny_export).read_bytes())
        if sidecar is not None:
            Path(f"{path}.json").write_text(json.dumps(sidecar))
        return path

    with pytest.raises(FileNotFoundError):
        app.load_runner(copy("bare.onnx", None))
    with pytest.raises(ValueError, match="identity calibration"):
        app.load_runner(copy("identity.onnx", {**meta, "calibration": [1.0, 0.0], "thresholds": DEFAULT_THRESHOLDS}))
    with pytest.raises(ValueError, match="no calibration_int8"):
        app.load_runner(copy("q.int8.onnx", {**meta, "int8": True}))
    own = {"calibration_int8": [0.25, -2.0], "thresholds_int8": {"synthetic": 0.9, "uncertain": 0.4}}
    runner = app.load_runner(copy("own.int8.onnx", {**meta, "int8": True, **own}))
    assert runner.calibration == (0.25, -2.0) and runner.thresholds == own["thresholds_int8"]


def test_resolve_model_path_prefers_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CALLERID_ONNX", "/models/x.onnx")
    assert app.resolve_model_path(tmp_path / "absent.json") == Path("/models/x.onnx")
    monkeypatch.delenv("CALLERID_ONNX")
    with pytest.raises(FileNotFoundError, match="CALLERID_ONNX"):
        app.resolve_model_path(tmp_path / "absent.json")


# --- the publisher -------------------------------------------------------------------------------------------------

def test_space_readme_points_models_at_the_model_repo():
    text = (ROOT / "space" / "README.md").read_text()
    out = publish.space_readme(text, "someone/other-model")
    assert "models:\n  - someone/other-model\n" in out and out.count("models:") == 1
    assert "sdk: gradio" in out and "license: apache-2.0" in out
    with pytest.raises(ValueError):
        publish.space_readme("---\ntitle: x\n---\n", "a/b")


def test_space_requirements_are_pinned_and_leave_gradio_to_the_sdk():
    lines = [ln for ln in (ROOT / "space" / "requirements.txt").read_text().splitlines()
             if ln and not ln.startswith("#")]
    assert lines and all("==" in ln for ln in lines)
    assert not any(ln.startswith("gradio") or ln.startswith("torch") for ln in lines)
    assert "onnxruntime==" in "\n".join(lines) and "onnxruntime-gpu" not in "\n".join(lines)
    readme = (ROOT / "space" / "README.md").read_text()
    assert "sdk_version: " in readme


def test_staged_space_imports_without_torch_or_the_repo(tmp_path):
    items = publish.space_items(ROOT, "someone/model", "onnx/r.onnx", "abc123")
    publish.materialise(items, tmp_path)
    assert json.loads((tmp_path / "model.json").read_text()) == \
        {"repo_id": "someone/model", "filename": "onnx/r.onnx", "revision": "abc123"}
    # Every bundled module, not only what app.py pulls in today: none of them may need torch or the repo checkout.
    modules = [rel.removesuffix(".py").removesuffix("/__init__").replace("/", ".") for rel in publish.SPACE_MODULES]
    probe = (f"import sys, importlib; sys.path.insert(0, {str(tmp_path)!r}); import numpy as np, app, callerid; "
             f"assert callerid.__file__.startswith({str(tmp_path)!r}), callerid.__file__; "
             f"[importlib.import_module(m) for m in {modules!r}]; "
             "from callerid.serve.onnx_runner import OnnxRunner; assert app.OnnxRunner is OnnxRunner; "
             "assert 'torch' not in sys.modules; assert app.phone_line(np.zeros(16000, np.float32)).shape == (16000,)")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run([sys.executable, "-I", "-c", probe], cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr


def _fake_run(tmp_path: Path, card_text: str) -> list[str]:
    onnx = tmp_path / "r.onnx"
    ckpt = tmp_path / "best.pt"
    card = tmp_path / "card.md"
    for path, data in ((onnx, b"onnx"), (Path(f"{onnx}.json"), b'{"git_sha": "abc"}'), (ckpt, b"pt"),
                       (Path(f"{ckpt}.calib.json"), b"{}")):
        path.write_bytes(data)
    card.write_text(card_text)
    return ["--run", "r", "--onnx", str(onnx), "--checkpoint", str(ckpt), "--card", str(card)]


def test_dry_run_lists_everything_and_never_pushes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(publish, "push", lambda *a, **k: pytest.fail("dry run pushed"))
    monkeypatch.setenv("HF_TOKEN", "hf_secret_test_value")
    assert publish.main(_fake_run(tmp_path, "card") + ["--stage", str(tmp_path / "stage")]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "hf_secret_test_value" not in out
    for path in ("README.md", "onnx/r.onnx", "onnx/r.onnx.json", "checkpoint/best.pt", "checkpoint/best.pt.calib.json",
                 "app.py", "callerid/serve/model_runner.py", "callerid/serve/onnx_runner.py",
                 "callerid/serve/sidecar.py", "callerid/aug/g711.py", "model.json", "LICENSE"):
        assert f"  {path} " in out
    assert (tmp_path / "stage" / "app.py").is_file()


def test_missing_files_fail_the_dry_run(tmp_path, capsys):
    args = _fake_run(tmp_path, "card")
    (tmp_path / "r.onnx.json").unlink()
    assert publish.main(args + ["--no-checkpoint"]) == 1
    captured = capsys.readouterr()
    assert "MISSING" in captured.out and "onnx/r.onnx.json" in captured.err
    assert "checkpoint/" not in captured.out


def test_push_refuses_a_pending_model_card(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(publish, "push", lambda *a, **k: pytest.fail("pushed a PENDING card"))
    assert publish.main(_fake_run(tmp_path, "EER PENDING") + ["--push"]) == 1
    assert "PENDING" in capsys.readouterr().err


def test_push_uploads_the_model_then_pins_it_in_the_space(tmp_path, monkeypatch):
    calls = []

    def fake_push(items, repo_id, repo_type, private, message):
        calls.append((repo_type, repo_id, private, {i.path_in_repo: i.source for i in items}))
        return "f" * 40

    monkeypatch.setattr(publish, "push", fake_push)
    assert publish.main(_fake_run(tmp_path, "done") + ["--push", "--model-repo", "a/m", "--space-repo", "a/s"]) == 0
    (model_type, model_repo, private, _), (space_type, space_repo, _, space_files) = calls
    assert (model_type, model_repo, private, space_type, space_repo) == ("model", "a/m", True, "space", "a/s")
    assert json.loads(space_files["model.json"])["revision"] == "f" * 40


def test_model_card_has_front_matter_and_a_value_in_every_metric_row():
    card = (ROOT / "MODEL_CARD.md").read_text()
    assert card.startswith("---\nlicense: cc-by-sa-3.0\n")
    rows = [ln for ln in card.splitlines() if ln.startswith("| ASVspoof") or ln.startswith("| ONNX")]
    values = [ln.split("|")[3].strip() for ln in rows]
    # Each row is either still PENDING or filled from results.csv, and names the rows it came from.
    assert rows and all(v == "PENDING" or any(c.isdigit() for c in v) for v in values)
    assert all("`" in ln.split("|")[4] for ln in rows)


# --- the UI --------------------------------------------------------------------------------------------------------

def test_build_demo_constructs_without_launching():
    pytest.importorskip("gradio")
    pytest.importorskip("pandas")
    demo = app.build_demo()
    assert demo.title.startswith("CallerID-AI")
