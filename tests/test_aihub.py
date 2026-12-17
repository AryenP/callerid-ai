"""scripts/aihub_profile.py against a fake qai_hub: the real client is not installed and no token may be used."""
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conftest import tiny_model

from callerid.report.results import COLUMNS, read_results

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import aihub_profile as aihub  # noqa: E402

WINDOW = 16_000  # 1 s keeps the tiny exports fast; the graph is the same at 64 000
PROFILE = {
    "execution_summary": {
        "estimated_inference_time": 12_345,  # microseconds
        "estimated_inference_peak_memory": 50 * 2**20,  # bytes
        "all_inference_times": [12_000, 12_345, 13_000, 20_000],
    },
    "execution_detail": [
        {"name": "conv0", "type": "Conv", "compute_unit": "NPU"},
        {"name": "attn", "type": "MatMul", "compute_unit": "NPU"},
        {"name": "pool_topk", "type": "TopK", "compute_unit": "CPU"},
        {"name": "gelu", "type": "Gelu", "compute_unit": "GPU"},
    ],
}


@dataclass
class FakeStatus:
    success: bool = True
    message: str | None = None

    @property
    def code(self) -> str:
        return "SUCCESS" if self.success else "FAILED"


@dataclass
class FakeJob:
    job_id: str
    status: FakeStatus
    target: Any = None
    profile: dict = field(default_factory=dict)

    @property
    def url(self) -> str:
        return f"https://hub.invalid/jobs/{self.job_id}"

    def wait(self) -> FakeStatus:
        return self.status

    def get_target_model(self) -> Any:
        return self.target

    def download_profile(self) -> dict:
        return self.profile


@dataclass(frozen=True)
class FakeDevice:
    name: str


class FakeHub:
    """Records every call; ``fail`` maps (device, runtime) to the stage that should fail."""

    __version__ = "0.0-fake"
    Device = FakeDevice

    def __init__(self, fail: dict[tuple[str, str], str] | None = None):
        self.fail = fail or {}
        self.uploads: list[str] = []
        self.compiles: list[dict] = []
        self.profiles: list[dict] = []

    def upload_model(self, path: str) -> str:
        self.uploads.append(path)
        return "uploaded-model"

    def submit_compile_job(self, **kw) -> FakeJob:
        key = (kw["device"].name, kw["options"].split()[-1])
        if self.fail.get(key) == "submit":
            raise RuntimeError("Device not found\nsecond line")
        self.compiles.append(kw)
        n = len(self.compiles)
        if self.fail.get(key) == "compile":
            return FakeJob(f"c{n}", FakeStatus(False, "Failed to compile op TopK"))
        return FakeJob(f"c{n}", FakeStatus(), target=f"target-{n}")

    def submit_profile_job(self, **kw) -> FakeJob:
        self.profiles.append(kw)
        n = len(self.profiles)
        key = (kw["device"].name, kw["name"].split()[-1])
        if self.fail.get(key) == "profile":
            return FakeJob(f"p{n}", FakeStatus(False, "device disconnected"))
        return FakeJob(f"p{n}", FakeStatus(), profile=PROFILE)


def _report(entries: list[dict], run: str = "rx", device: str = "Phone A") -> dict:
    return {"run": run, "model": f"{run}@abc1234", "front_end": "microsoft/wavlm-base", "variant": "full",
            "window_samples": 64_000, "device": device, "entries": entries}


def _entry(runtime: str = "tflite", **kw) -> dict:
    job = {"device": "Phone A", "runtime": runtime}
    return {**aihub._empty_entry(job), "profile_job_id": "p1", **aihub.summarize_profile(PROFILE), **kw}


def test_summarize_profile_units_and_off_npu_ops():
    s = aihub.summarize_profile(PROFILE)
    assert s["inference_ms"] == 12.345
    assert s["inference_ms_all"] == [12.0, 12.345, 13.0, 20.0]
    assert s["peak_memory_mb"] == 50.0
    assert s["compute_units"] == {"NPU": 2, "GPU": 1, "CPU": 1}
    assert s["n_layers"] == 4
    assert [op["name"] for op in s["off_npu_ops"]] == ["pool_topk", "gelu"]
    assert s["off_npu_op_types"] == {"TopK": 1, "Gelu": 1}


def test_summarize_profile_missing_metrics_are_none():
    s = aihub.summarize_profile({"execution_summary": {"estimated_inference_time": 0,
                                                       "estimated_inference_peak_memory": None}})
    assert s["inference_ms"] is None and s["peak_memory_mb"] is None
    assert s["compute_units"] == {"NPU": 0, "GPU": 0, "CPU": 0} and s["off_npu_ops"] == []


def test_job_submission_arguments(tmp_path):
    hub = FakeHub()
    plan = aihub.job_plan(["Phone A", "Phone B"], ["tflite", "qnn_dlc"], WINDOW, "callerid rx full")
    entries = aihub.run_jobs(hub, tmp_path / "m.onnx", plan)

    assert hub.uploads == [str(tmp_path / "m.onnx")]  # uploaded once, compiled four times
    assert [(c["device"].name, c["options"]) for c in hub.compiles] == [
        ("Phone A", "--target_runtime tflite"), ("Phone A", "--target_runtime qnn_dlc"),
        ("Phone B", "--target_runtime tflite"), ("Phone B", "--target_runtime qnn_dlc")]
    for c in hub.compiles:
        assert c["model"] == "uploaded-model"
        assert c["input_specs"] == {"wave": (1, WINDOW)}
    assert [p["model"] for p in hub.profiles] == ["target-1", "target-2", "target-3", "target-4"]
    assert [p["device"].name for p in hub.profiles] == ["Phone A", "Phone A", "Phone B", "Phone B"]
    assert all(e["failure"] is None and e["inference_ms"] == 12.345 for e in entries)
    assert entries[0]["compile_url"] == "https://hub.invalid/jobs/c1"
    assert entries[3]["profile_job_id"] == "p4"


def test_failures_are_recorded_per_entry_and_do_not_stop_the_rest(tmp_path):
    hub = FakeHub({("A", "tflite"): "submit", ("A", "qnn_dlc"): "compile", ("B", "tflite"): "profile"})
    plan = aihub.job_plan(["A", "B"], ["tflite", "qnn_dlc"], WINDOW, "x")
    entries = aihub.run_jobs(hub, tmp_path / "m.onnx", plan)
    assert entries[0]["failure"] == "compile submit: RuntimeError: Device not found"
    assert entries[0]["compile_job_id"] is None
    assert entries[1]["failure"] == "compile: Failed to compile op TopK" and entries[1]["profile_job_id"] is None
    assert entries[2]["failure"] == "profile: device disconnected" and entries[2]["inference_ms"] is None
    assert entries[3]["failure"] is None and entries[3]["inference_ms"] == 12.345
    assert len(hub.profiles) == 2


def test_reports_are_written_one_per_device(tmp_path):
    entries = [_entry("tflite"), _entry("qnn_dlc"), {**_entry("tflite"), "device": "Samsung Galaxy S25 (Family)"}]
    header = {"run": "rx", "variant": "frontend", "window_samples": WINDOW}
    paths = [aihub.write_report(r, tmp_path) for r in aihub.device_reports(entries, header)]
    assert [p.name for p in paths] == ["aihub_rx_frontend_phone-a.json",
                                       "aihub_rx_frontend_samsung-galaxy-s25-family.json"]
    first = json.loads(paths[0].read_text())
    assert first["device"] == "Phone A" and [e["runtime"] for e in first["entries"]] == ["tflite", "qnn_dlc"]
    assert aihub.report_path(tmp_path, "rx", "Phone A").name == "aihub_rx_phone-a.json"


def test_rows_match_results_schema(tmp_path):
    report = _report([_entry("tflite"), _entry("qnn_dlc", failure="compile: x", inference_ms=None)])
    rows = aihub.aihub_rows(report, commit="deadbee")
    assert [r["metric"] for r in rows] == ["latency", "peak_memory_mb", "layers_off_npu"]
    latency = rows[0]
    assert latency["scope"] == "L1-device" and latency["value"] == 12.345
    assert latency["model"] == "rx@abc1234+aihub-tflite" and latency["subset"] == "model"
    assert latency["condition"] == "B1 x 64000 samples, tflite fp32, Phone A"
    assert latency["p50_ms"] == round(float(np.percentile([12.0, 12.345, 13.0, 20.0], 50)), 3)
    assert rows[2]["value"] == 2

    csv = tmp_path / "results.csv"
    from callerid.report.results import append_rows

    append_rows(csv, rows)
    df = read_results(csv)
    assert list(df.columns) == COLUMNS and len(df) == 3
    assert set(df["scope"]) == {"L1-device"} and df["value"].iloc[0] == 12.345


def test_rows_for_run_ignore_runs_sharing_a_prefix(tmp_path):
    for run in ("rx", "rx_norb"):
        aihub.write_report(_report([_entry()], run=run), tmp_path)
    rows = aihub.aihub_rows_for_run(tmp_path, "rx", "deadbee")
    assert {r["run"] for r in rows} == {"rx"} and len(rows) == 3


def test_token_configured(tmp_path):
    ini = tmp_path / "client.ini"
    env = {"QAIHUB_CLIENT_INI": str(ini)}
    assert not aihub.token_configured(env)
    ini.write_text("[api]\napi_token = \napi_url = https://hub.invalid\n")
    assert not aihub.token_configured(env)
    ini.write_text("[api]\napi_token = not-a-real-token\n")
    assert aihub.token_configured(env)


def test_frontend_matches_backend_input():
    model = tiny_model().eval()
    seen = {}
    model.backend.register_forward_hook(lambda mod, args, out: seen.update(x=args[0]))
    wave = torch.randn(2, WINDOW) * 0.1
    with torch.inference_mode():
        model(wave)
        feats = aihub.FrontEnd(model)(wave)
    torch.testing.assert_close(feats, seen["x"])


needs_ort = pytest.mark.skipif(importlib.util.find_spec("onnxruntime") is None, reason="onnxruntime not installed")


@needs_ort
def test_frontend_only_export_shape(tmp_path):
    model = tiny_model().eval()
    path = aihub.export_for_aihub(model, {}, tmp_path / "fe.onnx", WINDOW, frontend_only=True)
    with torch.inference_mode():
        expected = list(aihub.FrontEnd(model)(torch.zeros(1, WINDOW)).shape)
    assert expected[0] == 1 and expected[2] == 32  # (batch, frames, tiny hidden size)
    assert aihub.ort_output_shape(path, WINDOW) == expected


@pytest.fixture
def tiny_checkpoint(tmp_path, monkeypatch):
    """A checkpoint file for the tiny model; ``model_from_checkpoint`` would download WavLM, so it is stubbed."""
    model = tiny_model().eval()
    path = tmp_path / "ckpt" / "best.pt"
    path.parent.mkdir()
    torch.save({"config": {"run": "rtiny", "front_end": "microsoft/wavlm-base", "crop_samples": WINDOW},
                "model": model.state_dict(), "git_sha": "abc1234"}, path)
    monkeypatch.setattr(aihub, "model_from_checkpoint", lambda state: model)
    return path


@needs_ort
def test_dry_run_without_token_submits_nothing(tiny_checkpoint, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("QAIHUB_CLIENT_INI", str(tmp_path / "absent.ini"))
    monkeypatch.setitem(sys.modules, "qai_hub", None)  # any import of the client would raise
    raw, results = tmp_path / "raw", tmp_path / "results.csv"
    assert aihub.main(["--checkpoint", str(tiny_checkpoint), "--raw", str(raw), "--results", str(results),
                       "--device", "Phone A"]) == 0
    out = capsys.readouterr().out
    plan = json.loads(out[:out.rindex("}") + 1])
    assert plan["dry_run"] is True and plan["token_configured"] is False
    assert plan["ort_output_shape"] == [1, 2]
    assert [(j["device"], j["runtime"]) for j in plan["jobs"]] == [("Phone A", "tflite"), ("Phone A", "qnn_dlc")]
    assert plan["jobs"][0]["input_specs"] == {"wave": [1, WINDOW]}
    assert Path(plan["onnx"]) == tiny_checkpoint.parent / f"aihub_full_b1_{WINDOW}.onnx"
    assert "nothing submitted" in out
    assert not raw.exists() and not results.exists()


@needs_ort
def test_token_alone_does_not_submit(tiny_checkpoint, tmp_path, monkeypatch, capsys):
    ini = tmp_path / "client.ini"
    ini.write_text("[api]\napi_token = not-a-real-token\n")
    monkeypatch.setenv("QAIHUB_CLIENT_INI", str(ini))
    monkeypatch.setitem(sys.modules, "qai_hub", None)
    assert aihub.main(["--checkpoint", str(tiny_checkpoint), "--raw", str(tmp_path / "raw"), "--device", "A"]) == 0
    out = capsys.readouterr().out
    assert '"token_configured": true' in out and "add --submit" in out
    assert "not-a-real-token" not in out


def test_submit_without_token_or_client_fails_before_export(tiny_checkpoint, tmp_path, monkeypatch):
    monkeypatch.setenv("QAIHUB_CLIENT_INI", str(tmp_path / "absent.ini"))
    with pytest.raises(SystemExit):
        aihub.main(["--checkpoint", str(tiny_checkpoint), "--submit"])
    ini = tmp_path / "client.ini"
    ini.write_text("[api]\napi_token = not-a-real-token\n")
    monkeypatch.setenv("QAIHUB_CLIENT_INI", str(ini))
    monkeypatch.setitem(sys.modules, "qai_hub", None)
    with pytest.raises(SystemExit):
        aihub.main(["--checkpoint", str(tiny_checkpoint), "--submit"])
    assert not list(tiny_checkpoint.parent.glob("*.onnx"))


@needs_ort
def test_full_run_with_fake_client_writes_json_and_rows(tiny_checkpoint, tmp_path, monkeypatch):
    ini = tmp_path / "client.ini"
    ini.write_text("[api]\napi_token = not-a-real-token\n")
    monkeypatch.setenv("QAIHUB_CLIENT_INI", str(ini))
    hub = FakeHub({("Phone A", "qnn_dlc"): "compile"})
    monkeypatch.setitem(sys.modules, "qai_hub", hub)
    raw, results = tmp_path / "raw", tmp_path / "results.csv"
    assert aihub.main(["--checkpoint", str(tiny_checkpoint), "--raw", str(raw), "--results", str(results),
                       "--device", "Phone A", "--frontend-only", "--submit"]) == 0
    report = json.loads((raw / "aihub_rtiny_frontend_phone-a.json").read_text())
    assert report["variant"] == "frontend" and report["model"] == "rtiny@abc1234"
    assert [e["failure"] for e in report["entries"]] == [None, "compile: Failed to compile op TopK"]
    assert hub.uploads == [str(tiny_checkpoint.parent / f"aihub_frontend_b1_{WINDOW}.onnx")]
    df = read_results(results)
    assert list(df["metric"]) == ["latency", "peak_memory_mb", "layers_off_npu"]
    assert set(df["subset"]) == {"frontend"} and set(df["run"]) == {"rtiny"}


def test_from_json_converts_existing_reports(tmp_path, capsys):
    path = aihub.write_report(_report([_entry()]), tmp_path)
    results = tmp_path / "results.csv"
    assert aihub.main(["--from-json", str(path), "--results", str(results)]) == 0
    assert len(read_results(results)) == 3
    assert aihub.main(["--from-json", str(path), "--no-results", "--results", str(results)]) == 0
    assert len(read_results(results)) == 3 and "L1-device" in capsys.readouterr().out
