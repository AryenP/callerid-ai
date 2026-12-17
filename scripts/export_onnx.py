"""Export an SSLAASIST checkpoint to ONNX (fp32, optionally int8) and check torch/ONNX parity on random windows.

    python scripts/export_onnx.py --checkpoint checkpoints/r1_wavlm_la19/best.pt --out export/r1.onnx --int8 --parity 64

Prints one JSON object: ``{"fp32": <parity>, "int8": <parity>?, "paths": {...}}``. Exit status 1 when fp32 parity
fails the gate (|score diff| < 0.05 on every window); int8 parity is reported, not gated, because dynamic
quantisation moves scores by design and its acceptance is an EER question on labelled data
(``callerid.export.parity(..., labels=...)``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from callerid.export import export_checkpoint, model_from_checkpoint, parity, quantize_int8  # noqa: E402
from callerid.serve.onnx_runner import OnnxRunner  # noqa: E402


def random_windows(n: int, window_samples: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, window_samples), dtype=np.float32) * 0.1


def labelled_windows(dataset: str, split: str, n: int, window_samples: int, seed: int = 0
                     ) -> tuple[np.ndarray, np.ndarray]:
    """``n`` utterances (half bona fide, half spoof, seeded) as first-``window_samples`` windows, repeat-padded like
    scoring; labels 1 = bona fide. Needs the dataset under ``CALLERID_DATA``."""
    from callerid.data.dataset import read_wave, repeat_pad
    from callerid.data.protocols import load_protocol

    df = load_protocol(dataset, split)
    half = n // 2
    picked = [df[df["key"] == "bonafide"].sample(half, random_state=seed),
              df[df["key"] == "spoof"].sample(n - half, random_state=seed)]
    rows = [r for part in picked for r in part.itertuples(index=False)]
    waves = np.stack([repeat_pad(read_wave(r.path), window_samples)[:window_samples] for r in rows]).astype(np.float32)
    labels = np.array([1 if r.key == "bonafide" else 0 for r in rows])
    return waves, labels


def score_torch(model, waves: np.ndarray, batch: int = 8) -> np.ndarray:
    import torch

    from callerid.models.ssl_cm import score_from_logits

    out = []
    with torch.inference_mode():
        for i in range(0, len(waves), batch):
            out.append(score_from_logits(model(torch.from_numpy(waves[i:i + batch]))).numpy())
    return np.concatenate(out)


def score_onnx(onnx_path: str | Path, waves: np.ndarray, threads: int = 4) -> np.ndarray:
    return OnnxRunner(onnx_path, threads=threads, warmup_batches=0).score(waves)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", help="fp32 ONNX path; default <checkpoint stem>.onnx next to the checkpoint")
    p.add_argument("--int8", action="store_true", help="also write <out stem>.int8.onnx by ORT dynamic quantisation")
    p.add_argument("--parity", type=int, default=64, metavar="N",
                   help="score N random windows (seed 0) through torch and ONNX; 0 skips (default 64)")
    p.add_argument("--parity-data", metavar="DATASET:SPLIT",
                   help="use N labelled utterances (half bona fide) from this protocol instead of random windows, "
                        "and report EER for torch and each ONNX file, e.g. la19:eval")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--dynamo", action="store_true", help="try the torch.export-based exporter first")
    p.add_argument("--dynamic-time", action="store_true", help="dynamic time axis (ORT only; AI Hub wants fixed)")
    p.add_argument("--threads", type=int, default=4, help="torch and ORT CPU threads")
    args = p.parse_args(argv)

    import torch

    torch.set_num_threads(args.threads)
    checkpoint = Path(args.checkpoint)
    out = Path(args.out) if args.out else checkpoint.with_suffix(".onnx")
    fp32 = export_checkpoint(checkpoint, out, opset=args.opset, dynamo=args.dynamo, dynamic_time=args.dynamic_time)
    report: dict = {"paths": {"fp32": str(fp32)}}
    if args.int8:
        report["paths"]["int8"] = str(quantize_int8(fp32))

    ok = True
    if args.parity > 0:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = model_from_checkpoint(state)
        window = int(state.get("config", {}).get("crop_samples", 64_000))
        labels = None
        if args.parity_data:
            dataset, split = args.parity_data.split(":", 1)
            waves, labels = labelled_windows(dataset, split, args.parity, window)
            report["parity_data"] = {"dataset": dataset, "split": split, "n": len(labels),
                                     "n_bona": int(labels.sum())}
        else:
            waves = random_windows(args.parity, window)
        ref = score_torch(model, waves)
        report["fp32"] = parity(ref, score_onnx(fp32, waves, args.threads), labels)
        ok = report["fp32"]["pass"]
        if args.int8:
            report["int8"] = parity(ref, score_onnx(report["paths"]["int8"], waves, args.threads), labels)
        # Kept next to build_trt.py's trt_parity_<run>.json; callerid.bench.to_results turns both into rows.
        out = Path("results/raw") / f"onnx_parity_{Path(args.checkpoint).parent.name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
