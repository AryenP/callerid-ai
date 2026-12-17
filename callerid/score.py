"""Score a dataset split with a run's best checkpoint.

Writes scores/<run>/<dataset>_<split>[_n<samples>][_<subset>].tsv.

Resumable: utterances already in the file are skipped. Scoring crops the first `score_samples` samples
(repeat-padded), the AASIST / SSL_Anti-spoofing convention, so numbers compare with the literature.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from callerid.config import load_config, run_dirs
from callerid.data.protocols import load_protocol, load_split_list
from callerid.models.ssl_cm import SSLAASIST, score_from_logits
from callerid.train import make_score_loader


def score_path(cfg: dict, dataset: str, split: str, n_samples: int, subset: str | None) -> Path:
    name = (
        f"{dataset}_{split}"
        + (f"_n{n_samples}" if n_samples != cfg["score_samples"] else "")
        + (f"_{subset}" if subset else "")
    )
    return run_dirs(cfg)["scores"] / f"{name}.tsv"


def load_model(cfg: dict, device: torch.device, ckpt: str = "best.pt") -> torch.nn.Module:
    if cfg.get("model") == "aasist_original":
        from callerid.models.aasist_orig import load_aasist_original

        model = load_aasist_original(cfg["weights"], cfg.get("aasist_config"))
    else:
        path = run_dirs(cfg)["checkpoints"] / ckpt
        state = torch.load(path, map_location="cpu", weights_only=False)
        model = SSLAASIST(
            cfg["front_end"],
            layer_weighting=cfg["layer_weighting"],
            freeze_feature_encoder=cfg["freeze_feature_encoder"],
            autocast_backend=cfg.get("autocast_backend", False),
        )
        model.load_state_dict(state["model"])
        print(f"loaded {path} (epoch {state['epoch']}, dev {state['dev_metrics']})")
    return model.to(device).eval()


def read_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return set(pd.read_csv(path, sep="\t", usecols=["utt_id"]).utt_id)


@torch.inference_mode()
def score_split(
    model, cfg, dataset: str, split: str, n_samples: int, subset: str | None, batch_size: int, workers: int, device
) -> Path:
    df = load_protocol(dataset, split)
    if subset:
        df = df[df.utt_id.isin(set(load_split_list(subset)))].reset_index(drop=True)
    out = score_path(cfg, dataset, split, n_samples, subset)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(out)
    todo = df[~df.utt_id.isin(done)].reset_index(drop=True)
    print(f"{dataset}/{split}: {len(df)} utts, {len(done)} already scored, {len(todo)} to go -> {out}")
    if todo.empty:
        return out
    loader = make_score_loader(todo, n_samples, batch_size, workers)
    new = not out.exists()
    t0, n = time.perf_counter(), 0
    with open(out, "a") as f:
        if new:
            f.write("utt_id\tscore\n")
        for i, batch in enumerate(loader):
            wave = batch["wave"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(wave)
            s = score_from_logits(logits.float()).cpu().tolist()
            f.writelines(f"{u}\t{v:.6f}\n" for u, v in zip(batch["utt_id"], s, strict=True))
            n += len(s)
            if i % 100 == 0:
                f.flush()
                print(f"  {n}/{len(todo)}  {n / (time.perf_counter() - t0):.0f} utt/s", flush=True)
    print(f"done {out} in {(time.perf_counter() - t0) / 60:.1f} min")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", default="all", help="dev | eval | all (every set in dev_set/eval_sets)")
    ap.add_argument("--n-samples", type=int, default=None)
    ap.add_argument("--subset", default=None, help="name of a list in data/splits/")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--ckpt", default="best.pt")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_samples = args.n_samples or cfg["score_samples"]
    workers = args.workers if args.workers is not None else cfg["loader"]["num_workers"]
    sets = []
    if args.set in ("dev", "all") and cfg.get("dev_set"):
        sets.append(cfg["dev_set"])
    if args.set in ("eval", "all"):
        sets += cfg.get("eval_sets", [])
    model = load_model(cfg, device, args.ckpt)
    for s in sets:
        score_split(model, cfg, s["dataset"], s["split"], n_samples, args.subset, args.batch, workers, device)


if __name__ == "__main__":
    main()
