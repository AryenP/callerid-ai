import json

from callerid.bench.to_results import gpu_window, main, offline_rows, parse_gpu_samples, replay_rows
from callerid.report.results import read_results

SAMPLES = """2026/12/17 04:08:45.152, 41 %, 2846 MiB
2026/12/17 04:08:46.157, 18 %, 2846 MiB
garbage line
2026/12/17 04:08:47.160, 90 %, 5000 MiB
"""


def _summary(calls: int = 4) -> dict:
    pct = {"p50": 10.0, "p95": 20.0, "p99": 30.0, "max": 40.0, "n": 100}
    return {"url": "ws://x", "calls": calls, "duration_s": 60.0, "warmup_s": 10.0, "wall_s": 61.0,
            "model": "r1@abc", "frames_sent": 1, "windows_received": 120, "windows_measured": 100,
            "windows_dropped_server": 2, "l3_ms": pct, "l2_server_ms": {**pct, "p50": 5.0},
            "l1_inference_ms": {**pct, "p50": 3.0}, "pacing_late_ms": {**pct, "p95": 0.7}, "alerts": 0,
            "health_after": {}}


def test_parse_and_window():
    s = parse_gpu_samples(SAMPLES)
    assert len(s) == 3 and s[0][1] == 41.0 and s[2][2] == 5000.0
    t_end = s[2][0]
    w = gpu_window(s, t_end, wall_s=2.5, pad_s=0.0)
    assert w == {"gpu_util": round((41 + 18 + 90) / 3, 1), "gpu_mem_peak_mb": 5000.0, "n_samples": 3}
    assert gpu_window(s, t_end + 100, wall_s=1.0) is None


def test_replay_rows_have_three_scopes_and_counters():
    rows = replay_rows(_summary(), "r1", "abc1234", gpu={"gpu_util": 55.5, "gpu_mem_peak_mb": 6000.0, "n_samples": 9},
                       gpu_name="RTX")
    by = {(r["metric"], r["scope"]): r for r in rows}
    assert {k for k in by} == {("latency", "L1"), ("latency", "L2"), ("latency", "L3"), ("windows_dropped", "server"),
                               ("pacing_late_p95_ms", "client"), ("gpu_util", "server"), ("gpu_mem_peak_mb", "server")}
    assert by[("latency", "L1")]["p50_ms"] == 3.0 and by[("latency", "L3")]["p95_ms"] == 20.0
    assert all(r["concurrency"] == 4 and r["eval_set"] == "synthetic_calls" and r["gpu"] == "RTX" for r in rows)
    assert by[("windows_dropped", "server")]["value"] == 2 and by[("gpu_util", "server")]["value"] == 55.5
    # Without GPU samples the GPU rows are simply absent.
    assert len(replay_rows(_summary(), "r1", "abc1234")) == 5


def test_offline_rows_have_no_concurrency():
    report = {"model": "m", "dtype": "bf16", "repeats": 3,
              "configs": [{"batch": 16, "samples": 64000, "timer": "cuda_events", "p50_ms": 80.0, "p95_ms": 90.0,
                           "p99_ms": 95.0, "per_window_p50_ms": 5.0}]}
    (row,) = offline_rows(report, "r1", "abc")
    assert row["scope"] == "L1-offline" and "concurrency" not in row and row["value"] == 5.0
    assert row["condition"] == "B16 x 64000 samples"


def test_main_appends_rows_in_concurrency_order(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for c in (16, 1, 4):
        (raw / f"replay_r1_c{c}.json").write_text(json.dumps(_summary(c)))
    results = tmp_path / "results.csv"
    assert main(["--run", "r1", "--raw", str(raw), "--results", str(results)]) == 0
    df = read_results(results)
    assert list(df[df.metric == "latency"].concurrency.astype(int)) == [1, 1, 1, 4, 4, 4, 16, 16, 16]
    assert set(df.scope) == {"L1", "L2", "L3", "server", "client"}
    assert main(["--run", "none", "--raw", str(raw), "--results", str(results)]) == 1


def test_parity_rows_cover_each_variant_and_record_the_gate():
    from callerid.bench.to_results import parity_rows

    report = {
        "parity_data": {"dataset": "asv5", "split": "dev", "n": 800, "n_bona": 400},
        "fp32": {"max_abs_diff": 8e-5, "mean_abs_diff": 1e-5, "eer_torch": 0.0275, "eer_onnx": 0.0275, "pass": True},
        "int8": {"max_abs_diff": 3.5, "mean_abs_diff": 0.29, "eer_torch": 0.0275, "eer_onnx": 0.0275, "pass": False},
    }
    rows = parity_rows(report, "r4d", "abc1234")
    assert {r["model"] for r in rows} == {"onnx-fp32", "onnx-int8"}
    assert len(rows) == 6 and all(r["subset"] == "export_parity" and r["eval_set"] == "asv5_dev" for r in rows)
    int8_max = next(r for r in rows if r["model"] == "onnx-int8" and r["metric"] == "max_abs_score_diff")
    assert int8_max["value"] == 3.5 and int8_max["notes"] == "gate fail" and int8_max["n_spoof"] == 400
    trt = parity_rows({"parity_data": report["parity_data"], "trt_fp16": report["fp32"]}, "r4d", "abc1234")
    assert {r["model"] for r in trt} == {"trt-fp16"}

