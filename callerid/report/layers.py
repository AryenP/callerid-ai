"""Learned SSL layer weights per run: results/raw/layer_weights_<run>.json and results/plots/layer_weights.png.

``SSLAASIST`` pools the front end's hidden states (the CNN output plus one per transformer layer) with
``softmax(layer_logits)``. This reads only that vector from each run's ``best.pt`` on CPU, so it runs
next to a training job without touching the GPU and without building the model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from callerid.report.tables import RUN_LABELS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "checkpoints"
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "plots"
KEY = "layer_logits"


def checkpoint_layers(path: Path) -> dict | None:
    """Layer weights and provenance from one checkpoint; None when the run pooled the last layer only.

    ``mmap=True`` keeps the ~380 MB file out of memory: only the small tensors that are read get paged in.
    """
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    logits = state["model"].get(KEY)
    if logits is None:
        return None
    logits = logits.detach().float()
    weights = torch.softmax(logits, dim=0)
    cfg = state.get("config") or {}
    order = torch.argsort(weights, descending=True).tolist()
    return {
        "run": cfg.get("run", path.parent.name),
        "checkpoint": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name,
        "front_end": cfg.get("front_end"),
        "epoch": state.get("epoch"),
        "dev_metrics": state.get("dev_metrics"),
        "git_sha": state.get("git_sha"),
        "n_states": len(weights),
        "uniform": 1.0 / len(weights),
        "layer_logits": logits.tolist(),
        "layer_weights": weights.tolist(),
        "top_layers": order[:3],
        "max_over_uniform": float(weights.max() * len(weights)),
    }


def find_checkpoints(ckpt_dir: Path, runs: list[str] | None = None) -> list[Path]:
    paths = sorted(ckpt_dir.glob("*/best.pt"))
    return [p for p in paths if runs is None or p.parent.name in runs]


def plot_layer_weights(reports: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for r in reports:
        x = range(r["n_states"])
        ax.plot(
            x, r["layer_weights"], marker="o", ms=3, label=f"{RUN_LABELS.get(r['run'], r['run'])} (ep {r['epoch']})"
        )
    for u in sorted({r["uniform"] for r in reports}):
        ax.axhline(u, color="#7a7a7a", ls="--", lw=1, label=f"uniform 1/{round(1 / u)}")
    n = max(r["n_states"] for r in reports)
    ax.set_xticks(range(n))
    ax.set_xlabel("hidden state (0 = CNN features, k = transformer layer k)")
    ax.set_ylabel("softmax weight")
    # The y axis is zoomed to the data; the title states the spread so small wiggles are not over-read.
    dev = max(abs(w * r["n_states"] - 1) for r in reports for w in r["layer_weights"])
    ax.set_title(f"Learned SSL layer weights (best.pt); every weight within {100 * dev:.1f}% of uniform", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="*", help="run names (default: every checkpoints/<run>/best.pt)")
    ap.add_argument("--checkpoints", type=Path, default=CKPT_DIR)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--plot", type=Path, default=OUT / "layer_weights.png")
    args = ap.parse_args(argv)

    reports = []
    for path in find_checkpoints(args.checkpoints, args.runs):
        rep = checkpoint_layers(path)
        if rep is None:
            print(f"{path.parent.name}: no {KEY} (last-layer pooling); skipped")
            continue
        args.raw.mkdir(parents=True, exist_ok=True)
        (args.raw / f"layer_weights_{path.parent.name}.json").write_text(json.dumps(rep, indent=2) + "\n")
        w = rep["layer_weights"]
        print(
            f"{path.parent.name} (epoch {rep['epoch']}): top layers {rep['top_layers']}, "
            f"max {max(w):.4f} min {min(w):.4f} vs uniform {rep['uniform']:.4f}; " + " ".join(f"{v:.4f}" for v in w)
        )
        reports.append(rep)
    if reports:
        plot_layer_weights(reports, args.plot)
        print(f"wrote {args.plot}")
    else:
        print("no checkpoint with learned layer weights")
    return reports


if __name__ == "__main__":
    main()
