"""L1: pure model latency of ``runner.score`` per (batch size, window length), outside the server.

CUDA events bracket each call when the runner lives on a GPU (``score`` ends with a device->host copy, so
the event pair covers the whole call); ``perf_counter`` otherwise. ``--repeats N`` runs the measurement in
N fresh interpreter processes and reports the median of their p50s, so one lucky or unlucky process does
not become the headline number.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from callerid.serve.model_runner import DummyRunner, ModelRunner

from . import gpu_state


def time_config(runner: ModelRunner, batch: int, samples: int, warmup: int, timed: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    waves = (rng.standard_normal((batch, samples), dtype=np.float32) * 0.1)
    cuda = False
    try:
        import torch

        device = getattr(runner, "device", None)
        cuda = device is not None and device.type == "cuda" and torch.cuda.is_available()
    except ImportError:
        pass

    for _ in range(warmup):
        runner.score(waves)
    times_ms = np.empty(timed, dtype=np.float64)
    if cuda:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for i in range(timed):
            start.record()
            runner.score(waves)
            end.record()
            end.synchronize()
            times_ms[i] = start.elapsed_time(end)
    else:
        for i in range(timed):
            t0 = time.perf_counter()
            runner.score(waves)
            times_ms[i] = (time.perf_counter() - t0) * 1000.0
    p50, p95, p99 = (float(np.percentile(times_ms, q)) for q in (50, 95, 99))
    return {"batch": batch, "samples": samples, "timer": "cuda_events" if cuda else "perf_counter",
            "warmup": warmup, "timed": timed, "p50_ms": round(p50, 3), "p95_ms": round(p95, 3),
            "p99_ms": round(p99, 3), "mean_ms": round(float(times_ms.mean()), 3),
            "per_window_p50_ms": round(p50 / batch, 3)}


def build_runner(args: argparse.Namespace) -> ModelRunner:
    if args.dummy:
        return DummyRunner()
    if getattr(args, "onnx", None):
        from callerid.serve.onnx_runner import OnnxRunner

        return OnnxRunner(args.onnx, threads=args.threads, max_batch=max(args.batch))
    if getattr(args, "trt", None):
        from callerid.serve.trt_runner import TrtRunner

        return TrtRunner(args.trt, max_batch=max(args.batch))
    if not args.checkpoint:
        raise SystemExit("one of --checkpoint, --onnx, --trt or --dummy is required")
    from callerid.serve.model_runner import TorchRunner

    return TorchRunner(args.checkpoint, device=args.device, dtype=args.dtype, max_batch=max(args.batch))


def run_once(args: argparse.Namespace) -> dict:
    runner = build_runner(args)
    configs = [time_config(runner, b, s, args.warmup, args.timed) for b in args.batch for s in args.samples]
    cpu = args.dummy or getattr(args, "onnx", None)
    dtype = "onnx" if getattr(args, "onnx", None) else "trt-fp16" if getattr(args, "trt", None) else args.dtype
    return {"model": runner.name, "device": "cpu" if cpu else args.device, "dtype": dtype, "configs": configs}


def _without(argv: list[str], flags_with_value: set[str]) -> list[str]:
    out: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
        elif a in flags_with_value:
            skip = True
        else:
            out.append(a)
    return out


def run_repeats(args: argparse.Namespace, argv: list[str]) -> dict:
    child_args = _without(argv, {"--repeats", "--out"})
    runs = []
    for r in range(args.repeats):
        proc = subprocess.run([sys.executable, "-m", "callerid.bench.latency_offline", *child_args, "--repeats", "1",
                               "--quiet"], check=True, capture_output=True, text=True)
        runs.append(json.loads(proc.stdout))
        print(f"repeat {r + 1}/{args.repeats}: " + ", ".join(
            f"B{c['batch']}x{c['samples']}={c['p50_ms']}ms" for c in runs[-1]["configs"]), file=sys.stderr)
    configs = []
    for k, cfg in enumerate(runs[0]["configs"]):
        per_run = [run["configs"][k] for run in runs]
        configs.append({"batch": cfg["batch"], "samples": cfg["samples"], "timer": cfg["timer"],
                        "p50_ms": round(statistics.median(c["p50_ms"] for c in per_run), 3),
                        "p95_ms": round(statistics.median(c["p95_ms"] for c in per_run), 3),
                        "p99_ms": round(statistics.median(c["p99_ms"] for c in per_run), 3),
                        "per_window_p50_ms": round(statistics.median(c["per_window_p50_ms"] for c in per_run), 3),
                        "runs_p50_ms": [c["p50_ms"] for c in per_run]})
    return {"model": runs[0]["model"], "device": runs[0]["device"], "dtype": runs[0]["dtype"],
            "repeats": args.repeats, "configs": configs}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description="offline model latency (L1)")
    p.add_argument("--checkpoint")
    p.add_argument("--dummy", action="store_true")
    p.add_argument("--onnx", help="ONNX file from scripts/export_onnx.py, timed on CPU with ONNX Runtime")
    p.add_argument("--trt", help="TensorRT FP16 engine, or an fp32 ONNX file to build one from (cached); "
                                 "the window is fixed, so pass --samples with the export's window")
    p.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op threads for --onnx")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--batch", type=int, nargs="+", default=[1, 16])
    p.add_argument("--samples", type=int, nargs="+", default=[64_000, 32_000])
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--timed", type=int, default=2000)
    p.add_argument("--repeats", type=int, default=3, help="fresh processes; the report is the median of their p50s")
    p.add_argument("--out", help="write JSON here as well as to stdout")
    p.add_argument("--quiet", action="store_true", help="JSON only on stdout (used for child processes)")
    args = p.parse_args(argv)

    report = run_once(args) if args.repeats <= 1 else run_repeats(args, argv)
    report["gpu"] = gpu_state.snapshot()
    report["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    text = json.dumps(report, indent=None if args.quiet else 2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    main()
