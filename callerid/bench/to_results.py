"""Turn serving-benchmark JSON (``replay_client`` summaries, ``latency_offline`` reports) into results.csv rows.

Replay summaries carry no wall-clock stamps, so the GPU utilisation and peak memory for a run are taken from an
``nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used -l 1`` log over the window
``[mtime - wall_s, mtime]`` of the summary file (the client writes it when the run ends). Rows carry
``scope`` L1/L2/L3 and ``concurrency`` for Table 5; offline rows have scope ``L1-offline`` and no concurrency,
so the table ignores them and the write-up can still quote them.

Usage:
    python -m callerid.bench.to_results --run r1_wavlm_la19 [--gpu-samples results/raw/gpu_samples_<run>.csv]
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

from callerid.report.results import append_rows

ROOT = Path(__file__).resolve().parents[2]
SCOPES = (("L1", "l1_inference_ms"), ("L2", "l2_server_ms"), ("L3", "l3_ms"))


def git_sha(root: Path = ROOT) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_gpu_samples(text: str) -> list[tuple[float, float, float]]:
    """``(epoch_seconds_local, util_percent, mem_mib)`` per nvidia-smi line; malformed lines are skipped."""
    out = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            ts = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            out.append((ts, float(parts[1].rstrip(" %")), float(parts[2].split()[0])))
        except ValueError:
            continue
    return out


def gpu_window(samples: list[tuple[float, float, float]], t_end: float, wall_s: float,
               pad_s: float = 1.0) -> dict[str, float] | None:
    """Mean utilisation and peak memory over ``[t_end - wall_s - pad, t_end + pad]``; None without samples."""
    lo, hi = t_end - wall_s - pad_s, t_end + pad_s
    inside = [(u, m) for ts, u, m in samples if lo <= ts <= hi]
    if not inside:
        return None
    return {"gpu_util": round(sum(u for u, _ in inside) / len(inside), 1),
            "gpu_mem_peak_mb": round(max(m for _, m in inside), 0), "n_samples": len(inside)}


def replay_rows(summary: dict, run: str, commit: str, gpu: dict[str, float] | None = None,
                gpu_name: str = "") -> list[dict]:
    calls = int(summary["calls"])
    base = {"run": run, "model": summary.get("model") or "", "eval_set": "synthetic_calls", "subset": "serve",
            "condition": f"{calls} calls x {summary.get('duration_s')}s", "concurrency": calls, "gpu": gpu_name,
            "clocks_locked": False, "commit": commit,
            "notes": f"replay_client, synthetic mu-law calls, {summary.get('windows_measured')} windows measured "
                     f"after {summary.get('warmup_s')}s warm-up; L3 includes the loopback socket"}
    rows = []
    for scope, key in SCOPES:
        pct = summary[key]
        if pct.get("n", 0):
            rows.append({**base, "metric": "latency", "scope": scope, "p50_ms": pct["p50"], "p95_ms": pct["p95"],
                         "p99_ms": pct["p99"], "value": pct["p50"]})
    rows.append({**base, "metric": "windows_dropped", "scope": "server",
                 "value": summary.get("windows_dropped_server")})
    rows.append({**base, "metric": "pacing_late_p95_ms", "scope": "client", "value": summary["pacing_late_ms"]["p95"]})
    if gpu is not None:
        rows.append({**base, "metric": "gpu_util", "scope": "server", "value": gpu["gpu_util"]})
        rows.append({**base, "metric": "gpu_mem_peak_mb", "scope": "server", "value": gpu["gpu_mem_peak_mb"]})
    return rows


def offline_rows(report: dict, run: str, commit: str, gpu_name: str = "") -> list[dict]:
    rows = []
    for cfg in report["configs"]:
        rows.append({"run": run, "model": report.get("model") or "", "eval_set": "synthetic_windows", "subset": "model",
                     "condition": f"B{cfg['batch']} x {cfg['samples']} samples", "metric": "latency",
                     "scope": "L1-offline", "p50_ms": cfg["p50_ms"], "p95_ms": cfg["p95_ms"], "p99_ms": cfg["p99_ms"],
                     "value": cfg.get("per_window_p50_ms"), "gpu": gpu_name, "clocks_locked": False, "commit": commit,
                     "notes": f"latency_offline, {report.get('dtype')}, {cfg.get('timer')}, median of "
                              f"{report.get('repeats', 1)} processes; value = p50 per window"})
    return rows


# Variants in onnx_parity_<run>.json (scripts/export_onnx.py), trt_parity_<run>.json (scripts/build_trt.py) and
# precision_parity_<run>.json (scripts/precision_parity.py: the torch autocast paths the service runs).
PARITY_VARIANTS = {"fp32": "onnx-fp32", "int8": "onnx-int8", "trt_fp16": "trt-fp16", "torch_bf16": "torch-bf16",
                   "torch_fp16": "torch-fp16"}


def parity_rows(report: dict, run: str, commit: str) -> list[dict]:
    """Per-utterance export parity against torch fp32: max/mean |score diff| and EER of the export, subset
    ``export_parity``. The gate (|diff| < 0.05 on every utterance and EER equal to 2 dp) goes in ``notes``."""
    data = report.get("parity_data") or {}
    n, n_bona = int(data.get("n", 0)), int(data.get("n_bona", 0))
    eval_set = f"{data.get('dataset', '?')}_{data.get('split', '?')}"
    condition = f"{n} utterances ({n_bona} bona fide), seed 0"
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    rows = []
    for key, model in PARITY_VARIANTS.items():
        r = report.get(key)
        if not isinstance(r, dict):
            continue
        base = {"run": run, "model": model, "eval_set": eval_set, "subset": "export_parity", "condition": condition,
                "n_bona": n_bona, "n_spoof": n - n_bona, "commit": commit, "timestamp": stamp}
        gate = f"gate {'pass' if r.get('pass') else 'fail'}"
        if "eer_onnx" in r:
            rows.append({**base, "metric": "eer", "value": r["eer_onnx"],
                         "notes": f"torch EER {r.get('eer_torch')}; {gate}"})
        rows.append({**base, "metric": "max_abs_score_diff", "value": r["max_abs_diff"], "notes": gate})
        rows.append({**base, "metric": "mean_abs_score_diff", "value": r["mean_abs_diff"], "notes": gate})
    return rows


def gpu_name_from_nvml() -> str:
    try:
        from . import gpu_state

        snap = gpu_state.snapshot() if hasattr(gpu_state, "snapshot") else {}
        return str(snap.get("name", "")) if isinstance(snap, dict) else ""
    except Exception:
        return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--raw", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--results", default=str(ROOT / "results" / "results.csv"))
    ap.add_argument("--gpu-samples", help="nvidia-smi -l 1 log; default results/raw/gpu_samples_<run>.csv if present")
    ap.add_argument("--dry-run", action="store_true", help="print the rows instead of appending them")
    args = ap.parse_args(argv)

    raw = Path(args.raw)
    commit = git_sha()
    gpu_name = gpu_name_from_nvml()
    samples_path = Path(args.gpu_samples) if args.gpu_samples else raw / f"gpu_samples_{args.run}.csv"
    samples = parse_gpu_samples(samples_path.read_text()) if samples_path.exists() else []

    rows: list[dict] = []
    offline = raw / f"latency_offline_{args.run}.json"
    if offline.exists():
        rows += offline_rows(json.loads(offline.read_text()), args.run, commit, gpu_name)
    for name in (f"onnx_parity_{args.run}.json", f"trt_parity_{args.run}.json", f"precision_parity_{args.run}.json"):
        if (raw / name).exists():
            rows += parity_rows(json.loads((raw / name).read_text()), args.run, commit)
    for path in sorted(raw.glob(f"replay_{args.run}_c*.json"), key=lambda p: int(p.stem.rsplit("_c", 1)[1])):
        summary = json.loads(path.read_text())
        gpu = gpu_window(samples, path.stat().st_mtime, float(summary.get("wall_s") or 0.0)) if samples else None
        rows += replay_rows(summary, args.run, commit, gpu, gpu_name)
    if not rows:
        print(f"no benchmark JSON for {args.run} under {raw}")
        return 1
    if args.dry_run:
        for r in rows:
            print({k: v for k, v in r.items() if k not in ("notes", "commit", "clocks_locked")})
        return 0
    append_rows(args.results, rows)
    print(f"appended {len(rows)} rows for {args.run} to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
