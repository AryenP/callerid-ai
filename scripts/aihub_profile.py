"""Compile and profile the detector on Snapdragon phones through Qualcomm AI Hub, and turn the profiles into rows.

    python scripts/aihub_profile.py --checkpoint checkpoints/r4_wavlm_asv5_tel/best.pt            # dry run
    python scripts/aihub_profile.py --checkpoint checkpoints/r4_wavlm_asv5_tel/best.pt --submit
    python scripts/aihub_profile.py --checkpoint checkpoints/r4_wavlm_asv5_tel/best.pt --submit --frontend-only
    python scripts/aihub_profile.py --from-json results/raw/aihub_r4_wavlm_asv5_tel_*.json --no-results

The checkpoint is exported to ONNX with a fixed ``(1, window)`` input (the window is the checkpoint's
``crop_samples``, the service's window), uploaded once, compiled for each device x target runtime and profiled on a
hosted phone. One ``results/raw/aihub_<run>[_frontend]_<device-slug>.json`` per device records the job ids and
URLs, the estimated inference time, peak memory, layers per compute unit, the ops that ran off the NPU and any
failure; the successful profiles are then appended to results/results.csv with scope ``L1-device``.

ONNX rather than a TorchScript trace: it is the graph ``scripts/export_onnx.py`` already checks for torch parity,
and the AI Hub client deprecates TorchScript submissions. ``--frontend-only`` exports just WavLM plus the layer
pooling, the fallback when an AASIST graph op (top-k graph pooling, attention) will not compile.

Without ``--submit`` (and always without an API token) this is a dry run: it exports, checks the graph once in ONNX
Runtime and prints the jobs it would submit. Submitting is opt-in even with a token configured, so running the
script never spends the account's device time by accident. The token is read only by the qai-hub client itself,
from ``~/.qai_hub/client.ini`` (written by ``qai-hub configure --api_token ...``) or the file named by
``QAIHUB_CLIENT_INI``; this script only checks that one is present and never prints it.
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
import re
import subprocess
import sys
import warnings
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from callerid.export import export_onnx, model_from_checkpoint, sidecar_from_checkpoint  # noqa: E402
from callerid.models.ssl_cm import SSLAASIST  # noqa: E402
from callerid.report.results import append_rows  # noqa: E402

# Device names as AI Hub lists them (``qai-hub list-devices``); both are Snapdragon 8 Elite / 8 Gen 3 phones on which
# AI Hub Models publishes WavLM-Base-Plus results, so a compile failure here is ours, not the device's.
DEFAULT_DEVICES = ("Samsung Galaxy S25 (Family)", "Samsung Galaxy S24 (Family)")
# tflite and qnn_dlc are the runtimes AI Hub Models' WavLM-Base-Plus compiles to; qnn_context_binary and onnx are
# accepted for completeness.
DEFAULT_RUNTIMES = ("tflite", "qnn_dlc")
RUNTIMES = ("tflite", "qnn_dlc", "qnn_context_binary", "onnx", "precompiled_qnn_onnx")
COMPUTE_UNITS = ("NPU", "GPU", "CPU")
SCOPE = "L1-device"
INPUT_NAME = "wave"
CLIENT_INI_ENV = "QAIHUB_CLIENT_INI"  # the client's own override of ~/.qai_hub/client.ini


def token_configured(environ: Mapping[str, str] = os.environ) -> bool:
    """True when the qai-hub client config the client itself would read has a non-empty ``[api] api_token``."""
    path = Path(environ.get(CLIENT_INI_ENV, "~/.qai_hub/client.ini")).expanduser()
    config = configparser.ConfigParser()
    try:
        config.read(path)
    except configparser.Error:
        return False
    return bool(config.get("api", "api_token", fallback="").strip())


def device_slug(device: str) -> str:
    """``"Samsung Galaxy S25 (Family)"`` -> ``"samsung-galaxy-s25-family"``."""
    return re.sub(r"[^a-z0-9]+", "-", device.lower()).strip("-")


def report_path(raw_dir: str | Path, run: str, device: str, frontend_only: bool = False) -> Path:
    tag = f"{run}_frontend" if frontend_only else run
    return Path(raw_dir) / f"aihub_{tag}_{device_slug(device)}.json"


class FrontEnd(nn.Module):
    """SSLAASIST up to the AASIST back end: ``wave (B, T) -> pooled SSL features (B, frames, hidden)``.

    Mirrors ``SSLAASIST.forward`` minus ``self.backend``; ``tests/test_aihub.py`` checks it against the back end's
    actual input so the two cannot drift.
    """

    def __init__(self, model: SSLAASIST):
        super().__init__()
        self.model = model

    def forward(self, wave: Tensor) -> Tensor:
        m = self.model
        if m.normalize:
            mean = wave.mean(dim=1, keepdim=True)
            var = wave.var(dim=1, keepdim=True, unbiased=False)
            wave = (wave - mean) / torch.sqrt(var + 1e-7)
        out = m.ssl(wave, output_hidden_states=m.layer_logits is not None)
        return m._pool_layers(out, dtype=torch.float32)


def export_frontend(model: SSLAASIST, path: str | Path, window_samples: int, opset: int = 17) -> Path:
    """Fixed-shape ``wave (1, window) -> features`` ONNX of the front end only (no sidecar: nothing serves it)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    module = FrontEnd(model.eval()).eval()
    example = torch.zeros(1, window_samples, dtype=torch.float32)
    with torch.inference_mode(), warnings.catch_warnings():
        # Same notices export_onnx silences: exporter deprecation, and WavLM's shape-derived trace constants, which
        # are constants indeed at a fixed shape.
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        torch.onnx.export(module, (example,), str(path), dynamo=False, input_names=[INPUT_NAME],
                          output_names=["features"], opset_version=opset, do_constant_folding=True)
    return path


def export_for_aihub(model: SSLAASIST, meta: dict[str, Any], out: str | Path, window_samples: int,
                     frontend_only: bool = False, opset: int = 17) -> Path:
    """The graph to upload. The full model goes through ``export_onnx`` (the parity-checked graph, dynamic batch
    axis that ``input_specs`` pins to 1); the front end is exported at a fixed ``(1, window)``."""
    if frontend_only:
        return export_frontend(model, out, window_samples, opset)
    return export_onnx(model, out, window_samples=window_samples, opset=opset, meta=meta)


def ort_output_shape(onnx_path: str | Path, window_samples: int) -> list[int]:
    """One zero window through ONNX Runtime: catches a broken export before anything is uploaded."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {INPUT_NAME: np.zeros((1, window_samples), dtype=np.float32)})[0]
    return list(out.shape)


def job_plan(devices: list[str], runtimes: list[str], window_samples: int, name: str) -> list[dict[str, Any]]:
    """One compile + profile pair per device x runtime, in submission order."""
    return [{"device": d, "runtime": r, "name": f"{name} {r}", "options": f"--target_runtime {r}",
             "input_specs": {INPUT_NAME: [1, window_samples]}} for d in devices for r in runtimes]


def _number(value: Any) -> float | None:
    """AI Hub marks a metric it did not measure with None; zero is equally meaningless for time and memory."""
    return float(value) if isinstance(value, int | float) and value > 0 else None


def summarize_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """``ProfileJob.download_profile()`` -> the fields we keep. AI Hub reports times in microseconds and memory in
    bytes; ``execution_detail`` has one entry per compiled layer with its ``compute_unit``."""
    summary = profile.get("execution_summary") or {}
    detail = profile.get("execution_detail") or []
    time_us = _number(summary.get("estimated_inference_time"))
    peak_bytes = _number(summary.get("estimated_inference_peak_memory"))
    units = Counter(str(layer.get("compute_unit", "UNSPECIFIED")) for layer in detail)
    off_npu = [{"name": layer.get("name"), "type": layer.get("type"), "compute_unit": layer.get("compute_unit")}
               for layer in detail if layer.get("compute_unit") != "NPU"]
    all_us = [t for t in (summary.get("all_inference_times") or []) if _number(t) is not None]
    return {
        "inference_ms": None if time_us is None else round(time_us / 1000, 3),
        "inference_ms_all": [round(t / 1000, 3) for t in all_us],
        "peak_memory_mb": None if peak_bytes is None else round(peak_bytes / 2**20, 1),
        "compute_units": {**{u: units.get(u, 0) for u in COMPUTE_UNITS},
                          **{u: n for u, n in units.items() if u not in COMPUTE_UNITS}},
        "n_layers": len(detail),
        "off_npu_ops": off_npu,
        "off_npu_op_types": dict(Counter(str(op["type"]) for op in off_npu).most_common()),
    }


def _empty_entry(job: Mapping[str, Any]) -> dict[str, Any]:
    return {"device": job["device"], "runtime": job["runtime"], "compile_job_id": None, "compile_url": None,
            "profile_job_id": None, "profile_url": None, "inference_ms": None, "inference_ms_all": [],
            "peak_memory_mb": None, "compute_units": {}, "n_layers": 0, "off_npu_ops": [], "off_npu_op_types": {},
            "failure": None}


def _failure(stage: str, exc: BaseException) -> str:
    first_line = str(exc).splitlines()[0][:300] if str(exc) else ""
    return f"{stage}: {type(exc).__name__}" + (f": {first_line}" if first_line else "")


def run_jobs(hub: Any, onnx_path: str | Path, plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Upload once, submit every compile job, then a profile job per successful compile, then collect profiles.

    Submitting all compiles before waiting on any lets AI Hub run them in parallel. A failure (bad device name,
    unsupported op, device error) is recorded on its own entry and never stops the others.
    """
    model = hub.upload_model(str(onnx_path))
    entries = [_empty_entry(job) for job in plan]
    compiles: list[Any] = []
    for job, entry in zip(plan, entries, strict=True):
        try:
            cjob = hub.submit_compile_job(model=model, device=hub.Device(job["device"]), name=job["name"],
                                          input_specs={k: tuple(v) for k, v in job["input_specs"].items()},
                                          options=job["options"])
            entry.update(compile_job_id=cjob.job_id, compile_url=cjob.url)
        except Exception as exc:
            entry["failure"] = _failure("compile submit", exc)
            cjob = None
        compiles.append(cjob)

    profiles: list[Any] = []
    for job, entry, cjob in zip(plan, entries, compiles, strict=True):
        pjob = None
        if cjob is not None:
            try:
                status = cjob.wait()
                target = cjob.get_target_model() if status.success else None
                if target is None:
                    entry["failure"] = f"compile: {status.message or status.code}"
                else:
                    pjob = hub.submit_profile_job(model=target, device=hub.Device(job["device"]), name=job["name"])
                    entry.update(profile_job_id=pjob.job_id, profile_url=pjob.url)
            except Exception as exc:
                entry["failure"] = _failure("profile submit", exc)
        profiles.append(pjob)

    for entry, pjob in zip(entries, profiles, strict=True):
        if pjob is None:
            continue
        try:
            status = pjob.wait()
            if not status.success:
                entry["failure"] = f"profile: {status.message or status.code}"
                continue
            entry.update(summarize_profile(pjob.download_profile()))
        except Exception as exc:
            entry["failure"] = _failure("profile", exc)
    return entries


def device_reports(entries: list[dict[str, Any]], header: dict[str, Any]) -> list[dict[str, Any]]:
    """One report per device: ``header`` (run, model, variant, window, onnx, ...) plus that device's entries."""
    devices = dict.fromkeys(e["device"] for e in entries)
    return [{**header, "device": d, "entries": [e for e in entries if e["device"] == d]} for d in devices]


def write_report(report: dict[str, Any], raw_dir: str | Path) -> Path:
    path = report_path(raw_dir, report["run"], report["device"], report.get("variant") == "frontend")
    path.parent.mkdir(parents=True, exist_ok=True)
    # default=str: client objects such as qai_hub's Version must never cost a finished set of device jobs.
    path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    return path


def aihub_rows(report: Mapping[str, Any], commit: str) -> list[dict[str, Any]]:
    """results.csv rows for one AI Hub report: latency, peak memory and off-NPU layer count per successful runtime.

    ``value`` of the latency row is AI Hub's ``estimated_inference_time``; p50/p95/p99 are filled only when the
    profile carries the individual inference times. Failed entries give no rows; their reason stays in the JSON.
    """
    window = int(report["window_samples"])
    frontend = report.get("variant") == "frontend"
    rows = []
    for e in report["entries"]:
        if e.get("inference_ms") is None:
            continue
        units = e.get("compute_units") or {}
        base = {"run": report["run"], "model": f"{report.get('model') or report['run']}+aihub-{e['runtime']}",
                "front_end": report.get("front_end", ""), "eval_set": "synthetic_windows",
                "subset": "frontend" if frontend else "model",
                "condition": f"B1 x {window} samples, {e['runtime']} fp32, {report['device']}",
                "scope": SCOPE, "commit": commit,
                "notes": f"Qualcomm AI Hub profile {e.get('profile_job_id')}; layers "
                         + "/".join(f"{u} {units.get(u, 0)}" for u in COMPUTE_UNITS)
                         + ("; WavLM front end only, no AASIST back end" if frontend else "")}
        latency = {**base, "metric": "latency", "value": e["inference_ms"]}
        times = e.get("inference_ms_all") or []
        if times:
            p50, p95, p99 = np.percentile(np.asarray(times, dtype=np.float64), [50, 95, 99])
            latency.update(p50_ms=round(float(p50), 3), p95_ms=round(float(p95), 3), p99_ms=round(float(p99), 3))
        latency["notes"] += f"; value = estimated_inference_time, {len(times)} timed runs"
        rows.append(latency)
        if e.get("peak_memory_mb") is not None:
            rows.append({**base, "metric": "peak_memory_mb", "value": e["peak_memory_mb"]})
        rows.append({**base, "metric": "layers_off_npu", "value": len(e.get("off_npu_ops") or [])})
    return rows


def aihub_rows_for_run(raw_dir: str | Path, run: str, commit: str) -> list[dict[str, Any]]:
    """Rows from every ``aihub_<run>*.json`` whose ``run`` is exactly ``run`` (a prefix glob alone would also match
    ``<run>_suffix`` runs): the hook for ``callerid.bench.to_results``."""
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(raw_dir).glob(f"aihub_{run}_*.json")):
        report = json.loads(path.read_text())
        if report.get("run") == run:
            rows += aihub_rows(report, commit)
    return rows


def git_sha(root: Path = ROOT) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _emit_rows(rows: list[dict[str, Any]], results: str, no_results: bool) -> None:
    if not rows:
        print("no successful profiles, so no rows")
        return
    if no_results:
        for r in rows:
            print({k: v for k, v in r.items() if k not in ("notes", "commit")})
        return
    append_rows(results, rows)
    print(f"appended {len(rows)} rows to {results}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", help="SSLAASIST checkpoint (DESIGN.md layout)")
    p.add_argument("--device", action="append", help=f"AI Hub device name, repeatable; default {DEFAULT_DEVICES}")
    p.add_argument("--runtime", action="append", choices=RUNTIMES, help=f"repeatable; default {DEFAULT_RUNTIMES}")
    p.add_argument("--frontend-only", action="store_true", help="export WavLM + layer pooling only")
    p.add_argument("--window", type=int, help="input samples; default the checkpoint's crop_samples")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--export-dir", help="where the ONNX goes; default next to the checkpoint")
    p.add_argument("--raw", default=str(ROOT / "results" / "raw"))
    p.add_argument("--results", default=str(ROOT / "results" / "results.csv"))
    p.add_argument("--no-results", action="store_true", help="print the rows instead of appending them")
    p.add_argument("--submit", action="store_true",
                   help="upload and run the jobs on AI Hub; without it (or without a token) this is a dry run")
    p.add_argument("--from-json", nargs="+", metavar="JSON", help="only convert existing reports to rows")
    args = p.parse_args(argv)

    if args.from_json:
        rows = [r for path in args.from_json for r in aihub_rows(json.loads(Path(path).read_text()), git_sha())]
        _emit_rows(rows, args.results, args.no_results)
        return 0 if rows else 1
    if not args.checkpoint:
        p.error("--checkpoint is required unless --from-json is given")
    has_token = token_configured()
    qai_hub = None
    if args.submit:
        # Checked before the export, which takes a minute on the real model.
        if not has_token:
            p.error(f"--submit needs an AI Hub token: run qai-hub configure --api_token ... (or set {CLIENT_INI_ENV})")
        try:
            import qai_hub
        except ImportError:
            p.error("--submit needs the AI Hub client: pip install qai-hub")

    checkpoint = Path(args.checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    meta = sidecar_from_checkpoint(state, checkpoint)
    window = int(args.window or meta["window_samples"])
    model = model_from_checkpoint(state)
    variant = "frontend" if args.frontend_only else "full"
    export_dir = Path(args.export_dir) if args.export_dir else checkpoint.parent
    onnx_path = export_for_aihub(model, meta, export_dir / f"aihub_{variant}_b1_{window}.onnx", window,
                                 args.frontend_only, args.opset)
    out_shape = ort_output_shape(onnx_path, window)

    run = meta["run"]
    plan = job_plan(args.device or list(DEFAULT_DEVICES), args.runtime or list(DEFAULT_RUNTIMES), window,
                    f"callerid {run} {variant} 1x{window}")
    if qai_hub is None:
        print(json.dumps({"dry_run": True, "token_configured": has_token, "onnx": str(onnx_path),
                          "onnx_mb": round(onnx_path.stat().st_size / 2**20, 1), "ort_output_shape": out_shape,
                          "reports": [str(report_path(args.raw, run, d, args.frontend_only))
                                      for d in dict.fromkeys(j["device"] for j in plan)],
                          "jobs": plan}, indent=2))
        print("dry run, nothing submitted; add --submit to run these jobs on AI Hub"
              + ("" if has_token else " (needs qai-hub configure --api_token ... first)"))
        return 0

    header = {"run": run, "model": f"{run}@{meta['git_sha']}", "front_end": meta["front_end"], "variant": variant,
              "window_samples": window, "onnx": str(onnx_path), "ort_output_shape": out_shape,
              "qai_hub_version": str(getattr(qai_hub, "__version__", "unknown")),
              "created": datetime.now(UTC).isoformat(timespec="seconds")}
    entries = run_jobs(qai_hub, onnx_path, plan)
    rows: list[dict[str, Any]] = []
    commit = git_sha()
    for report in device_reports(entries, header):
        print(f"wrote {write_report(report, args.raw)}")
        rows += aihub_rows(report, commit)
    for e in entries:
        print(f"{e['device']} / {e['runtime']}: "
              + (f"FAILED ({e['failure']})" if e["failure"] else
                 f"{e['inference_ms']} ms, {e['peak_memory_mb']} MB, units {e['compute_units']}, "
                 f"{len(e['off_npu_ops'])} layers off NPU"))
    _emit_rows(rows, args.results, args.no_results)
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
