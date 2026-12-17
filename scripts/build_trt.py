"""Build a TensorRT FP16 engine from an fp32 ONNX export and gate it against the torch checkpoint.

    python scripts/build_trt.py --onnx export/r1.onnx --checkpoint checkpoints/r1_wavlm_la19/best.pt \
        --parity 800 --parity-data la19:eval

The engine lands in the TrtRunner cache (``<onnx dir>/trt_cache/`` unless ``--cache-dir``), so ``--trt export/r1.onnx``
in the service and the latency bench reuse it. Parity follows ``scripts/export_onnx.py``: the same windows go through
the checkpoint in fp32 torch and through the engine, and ``callerid.export.parity`` applies the gate (every
|score diff| < 0.05 and, with ``--parity-data``, the same EER to 2 dp). Writes ``results/raw/trt_parity_<run>.json``
and exits 1 when the gate fails, 2 when TensorRT is unavailable. Needs a CUDA GPU (run through scripts/dk.sh).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_onnx import labelled_windows, random_windows  # noqa: E402

from callerid.export import model_from_checkpoint, parity  # noqa: E402
from callerid.serve.trt_runner import TrtRunner, ensure_engine, read_meta  # noqa: E402


def default_out(run: str) -> Path:
    return Path("results/raw") / f"trt_parity_{run}.json"


def score_torch(model, waves: np.ndarray, device: str, batch: int = 16) -> np.ndarray:
    """fp32 reference scores (no autocast): the gate compares the engine against the model's own precision."""
    import torch

    from callerid.models.ssl_cm import score_from_logits

    model = model.to(device)
    out = []
    with torch.inference_mode():
        for i in range(0, len(waves), batch):
            out.append(score_from_logits(model(torch.from_numpy(waves[i:i + batch]).to(device))).float().cpu().numpy())
    return np.concatenate(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--onnx", required=True, help="fp32 ONNX file from scripts/export_onnx.py, with its sidecar")
    p.add_argument("--checkpoint", help="torch checkpoint the ONNX was exported from; required when --parity > 0")
    p.add_argument("--max-batch", type=int, default=16, help="engine batch profile 1..N (default 16, as served)")
    p.add_argument("--cache-dir", help="engine cache directory (default <onnx dir>/trt_cache)")
    p.add_argument("--parity", type=int, default=64, metavar="N",
                   help="score N windows through torch and TensorRT; 0 only builds (default 64)")
    p.add_argument("--parity-data", metavar="DATASET:SPLIT",
                   help="N labelled utterances (half bona fide) from this protocol instead of random windows, with "
                        "EERs, e.g. la19:eval")
    p.add_argument("--device", default="cuda", help="device for the torch reference")
    p.add_argument("--out", help="report path (default results/raw/trt_parity_<run>.json)")
    args = p.parse_args(argv)
    if args.parity > 0 and not args.checkpoint:
        p.error("--checkpoint is required for parity (or pass --parity 0)")

    try:
        engine = ensure_engine(args.onnx, max_batch=args.max_batch, cache_dir=args.cache_dir)
    except ImportError as exc:
        print(f"build_trt: {exc}", file=sys.stderr)
        return 2
    meta = read_meta(engine) or {}
    run = meta.get("run", Path(args.onnx).name.split(".")[0])
    report: dict = {
        "run": run,
        "paths": {"onnx": str(args.onnx), "engine": str(engine), "checkpoint": args.checkpoint},
        "engine": {k: meta.get(k) for k in ("precision", "trt_version", "gpu", "max_batch", "window_samples",
                                            "onnx_sha256", "build_s")},
    }

    ok = True
    if args.parity > 0:
        import torch

        runner = TrtRunner(engine, max_batch=args.max_batch, warmup_batches=2)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        ckpt_run = state.get("config", {}).get("run")
        if ckpt_run and ckpt_run != run:
            print(f"build_trt: warning: checkpoint run {ckpt_run!r} != ONNX run {run!r}", file=sys.stderr)
        labels = None
        if args.parity_data:
            dataset, split = args.parity_data.split(":", 1)
            waves, labels = labelled_windows(dataset, split, args.parity, runner.window_samples)
            report["parity_data"] = {"dataset": dataset, "split": split, "n": len(labels),
                                     "n_bona": int(labels.sum())}
        else:
            waves = random_windows(args.parity, runner.window_samples)
        ref = score_torch(model_from_checkpoint(state), waves, args.device)
        report["reference"] = f"torch fp32 on {args.device}"
        report["trt_fp16"] = parity(ref, runner.score(waves), labels)
        ok = report["trt_fp16"]["pass"]

    out = Path(args.out) if args.out else default_out(run)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
