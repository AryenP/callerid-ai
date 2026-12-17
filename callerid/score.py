"""Score a dataset split with a run's best checkpoint.

Writes scores/<run>/<dataset>_<split>[_n<samples>][_<subset>][_mc<crops>].tsv.

Resumable: utterances already in the file are skipped. Scoring crops the first `score_samples` samples
(repeat-padded), the AASIST / SSL_Anti-spoofing convention, so numbers compare with the literature.

``--crops N`` (N > 1) is test-time multi-crop: N crops of `score_samples` at evenly spaced offsets (first,
middle and last for N = 3) are scored and their scores averaged, so evidence late in a long utterance is
not thrown away. It writes to its own ``_mc<N>`` file and never mixes with the single-crop convention above.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from callerid.config import load_config, run_dirs
from callerid.data.dataset import CMDataset, read_wave, repeat_pad
from callerid.data.protocols import load_protocol, load_split_list
from callerid.models.ssl_cm import SSLAASIST, score_from_logits
from callerid.train import make_score_loader


def score_path(cfg: dict, dataset: str, split: str, n_samples: int, subset: str | None, crops: int = 1) -> Path:
    name = (
        f"{dataset}_{split}"
        + (f"_n{n_samples}" if n_samples != cfg["score_samples"] else "")
        + (f"_{subset}" if subset else "")
        + (f"_mc{crops}" if crops > 1 else "")
    )
    return run_dirs(cfg)["scores"] / f"{name}.tsv"


def crop_starts(length: int, n_samples: int, n_crops: int) -> list[int]:
    """Start offsets of ``n_crops`` windows of ``n_samples`` spread evenly from the first to the last sample.

    An utterance no longer than one window has a single possible crop (its repeat-padded self), so every
    offset is 0.
    """
    if n_crops < 1:
        raise ValueError("n_crops must be at least 1")
    if length <= n_samples:
        return [0] * n_crops
    return [int(v) for v in np.linspace(0, length - n_samples, n_crops).round()]


def multi_crop(wave: np.ndarray, n_samples: int, n_crops: int) -> np.ndarray:
    """``(n_crops, n_samples)`` crops; short utterances are repeat-padded exactly as the single-crop loader does."""
    if len(wave) <= n_samples:
        return np.repeat(repeat_pad(wave, n_samples)[None], n_crops, axis=0)
    return np.stack([wave[s : s + n_samples] for s in crop_starts(len(wave), n_samples, n_crops)])


class MultiCropDataset(Dataset):
    """Score-mode ``CMDataset`` whose items carry ``wave`` of shape ``(n_crops, n_samples)``.

    Wrapping rather than editing the data package keeps the single-crop path, and so every published
    number, untouched.
    """

    def __init__(self, df: pd.DataFrame, n_samples: int, n_crops: int) -> None:
        self.base = CMDataset(df, "score", n_samples)
        self.n_crops = n_crops

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> dict:
        crops = multi_crop(read_wave(self.base.paths[i]), self.base.n_samples, self.n_crops)
        return {
            "wave": torch.from_numpy(np.ascontiguousarray(crops, dtype=np.float32)),
            "label": int(self.base.labels[i]),
            "utt_id": str(self.base.utt_ids[i]),
        }


def make_loader(df: pd.DataFrame, n_samples: int, crops: int, batch_size: int, workers: int) -> DataLoader:
    """The training code's score loader for one crop; for several, the same settings over ``MultiCropDataset``.

    ``batch_size`` counts windows per forward pass in both cases, so multi-crop needs no more memory.
    """
    if crops == 1:
        return make_score_loader(df, n_samples, batch_size, workers)
    return DataLoader(
        MultiCropDataset(df, n_samples, crops),
        batch_size=max(1, batch_size // crops),
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=4 if workers else None,
    )


def batch_scores(model: torch.nn.Module, wave: torch.Tensor, device: torch.device) -> list[float]:
    """Scores for a ``(B, T)`` batch, or for a ``(B, C, T)`` multi-crop batch the mean over its C crop scores."""
    flat = wave.reshape(-1, wave.shape[-1]).to(device, non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(flat)
    s = score_from_logits(logits.float())
    if wave.dim() == 3:
        s = s.view(wave.shape[0], wave.shape[1]).mean(dim=1)
    return s.cpu().tolist()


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
    model,
    cfg,
    dataset: str,
    split: str,
    n_samples: int,
    subset: str | None,
    batch_size: int,
    workers: int,
    device,
    crops: int = 1,
) -> Path:
    df = load_protocol(dataset, split)
    if subset:
        df = df[df.utt_id.isin(set(load_split_list(subset)))].reset_index(drop=True)
    out = score_path(cfg, dataset, split, n_samples, subset, crops)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(out)
    todo = df[~df.utt_id.isin(done)].reset_index(drop=True)
    print(f"{dataset}/{split}: {len(df)} utts, {len(done)} already scored, {len(todo)} to go -> {out}")
    if todo.empty:
        return out
    loader = make_loader(todo, n_samples, crops, batch_size, workers)
    new = not out.exists()
    t0, n = time.perf_counter(), 0
    with open(out, "a") as f:
        if new:
            f.write("utt_id\tscore\n")
        for i, batch in enumerate(loader):
            s = batch_scores(model, batch["wave"], device)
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
    ap.add_argument("--crops", type=int, default=1, help="test-time crops averaged per utterance (>1 writes _mc<N>)")
    ap.add_argument("--dataset", default=None, help="score only this dataset's sets, e.g. la19")
    args = ap.parse_args()
    if args.crops < 1:
        ap.error("--crops must be at least 1")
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
    if args.dataset:
        sets = [s for s in sets if s["dataset"] == args.dataset]
    for s in sets:
        score_split(
            model, cfg, s["dataset"], s["split"], n_samples, args.subset, args.batch, workers, device, args.crops
        )


if __name__ == "__main__":
    main()
