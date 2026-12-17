"""How far the reduced-precision torch paths are from fp32, on the same windows as the export parity gate.

The ONNX and TensorRT exports are gated against torch fp32, but the service itself runs torch under bf16 autocast.
This scores the same labelled windows with TorchRunner in fp32 (the reference) and in each requested autocast dtype
and reports them with ``callerid.export.onnx_export.parity``, so an export's score difference can be read next to the
one already being served. Writes ``results/raw/precision_parity_<run>.json``; ``callerid.bench.to_results`` turns it
into ``export_parity`` rows (models ``torch-bf16``, ``torch-fp16``).

    python scripts/precision_parity.py --checkpoint checkpoints/<run>/best.pt --parity 800 --parity-data asv5:dev
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_onnx import labelled_windows  # noqa: E402  (sibling script)

from callerid.export.onnx_export import parity  # noqa: E402
from callerid.serve.model_runner import TorchRunner  # noqa: E402


def score(runner: TorchRunner, waves: np.ndarray, batch: int = 16) -> np.ndarray:
    return np.concatenate([runner.score(waves[i : i + batch]) for i in range(0, len(waves), batch)])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--parity", type=int, default=800, metavar="N", help="labelled utterances, half bona fide")
    p.add_argument("--parity-data", required=True, metavar="DATASET:SPLIT")
    p.add_argument("--dtypes", nargs="+", default=["bf16", "fp16"], choices=["bf16", "fp16"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", help="default results/raw/precision_parity_<run>.json")
    args = p.parse_args(argv)

    run = Path(args.checkpoint).parent.name
    reference = TorchRunner(args.checkpoint, device=args.device, dtype="fp32")
    dataset, split = args.parity_data.split(":", 1)
    waves, labels = labelled_windows(dataset, split, args.parity, reference.window_samples)
    ref = score(reference, waves)
    report: dict = {
        "checkpoint": args.checkpoint,
        "reference": f"torch fp32 on {args.device}",
        "parity_data": {"dataset": dataset, "split": split, "n": len(labels), "n_bona": int(labels.sum())},
    }
    del reference
    for dtype in args.dtypes:
        report[f"torch_{dtype}"] = parity(ref, score(TorchRunner(args.checkpoint, device=args.device, dtype=dtype),
                                                     waves), labels)
    out = Path(args.out) if args.out else Path("results/raw") / f"precision_parity_{run}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
