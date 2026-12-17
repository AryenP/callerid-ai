"""Fine-tune an SSL + AASIST countermeasure. One recipe for every run; only the config differs.

Selection uses dev only (dev_sel minDCF, EER as tiebreak). Eval is never read here.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

from callerid.adversarial import pgd_augment
from callerid.aug.telephony import build_augment
from callerid.config import load_config, run_dirs
from callerid.data.dataset import BalancedEpochSampler, CMDataset
from callerid.data.mix import DatasetMixSampler, load_train_sets, set_weights, train_set_specs
from callerid.data.protocols import load_protocol, load_split_list
from callerid.eval.metrics import eer, min_dcf
from callerid.models.ssl_cm import SSLAASIST, score_from_logits

LOG_EVERY = 50
THROUGHPUT_WINDOW = (20, 200)


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def build_train_df(cfg: dict) -> pd.DataFrame:
    return load_train_sets(train_set_specs(cfg))


def build_select_df(cfg: dict) -> pd.DataFrame:
    sel = cfg["select"]
    df = load_protocol(sel["dataset"], sel["split"])
    if sel.get("split_list"):
        keep = set(load_split_list(sel["split_list"]))
        df = df[df.utt_id.isin(keep)].reset_index(drop=True)
    return df


def make_train_loader(
    cfg: dict, df: pd.DataFrame
) -> tuple[DataLoader, BalancedEpochSampler | DatasetMixSampler | None]:
    """The second value is the sampler to call ``set_epoch`` on, or None for the plain random sampler."""
    opt, ld = cfg["optim"], cfg["loader"]
    ds = CMDataset(df, "train", cfg["crop_samples"], augment=build_augment(cfg.get("aug")), seed=cfg["seed"])
    weights = set_weights(train_set_specs(cfg))
    if weights is not None:
        sampler = DatasetMixSampler(df, weights, opt["n_per_epoch"], cfg["seed"], balanced=opt["balanced"])
    elif opt["balanced"]:
        sampler = BalancedEpochSampler(df, opt["n_per_epoch"], cfg["seed"])
    else:
        sampler = None
    if sampler is None:
        gen = torch.Generator().manual_seed(cfg["seed"])
        sampler = RandomSampler(ds, replacement=False, num_samples=min(opt["n_per_epoch"], len(ds)), generator=gen)
        balanced = None
    else:
        balanced = sampler
    loader = DataLoader(
        ds,
        batch_size=opt["batch_size"],
        sampler=sampler,
        num_workers=ld["num_workers"],
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=ld["prefetch_factor"] if ld["num_workers"] else None,
        drop_last=True,
    )
    return loader, balanced


def make_score_loader(df: pd.DataFrame, n_samples: int, batch_size: int, num_workers: int) -> DataLoader:
    ds = CMDataset(df, "score", n_samples)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=4 if num_workers else None,
    )


@torch.inference_mode()
def score_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[str], np.ndarray]:
    model.eval()
    ids, out = [], []
    for batch in loader:
        wave = batch["wave"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(wave)
        out.append(score_from_logits(logits.float()).cpu().numpy())
        ids += list(batch["utt_id"])
    return ids, np.concatenate(out) if out else np.zeros(0)


def dev_metrics(model, loader, df, device) -> dict:
    ids, scores = score_loader(model, loader, device)
    s = pd.Series(scores, index=ids).reindex(df.utt_id).to_numpy()
    bona, spoof = s[df.label.to_numpy() == 1], s[df.label.to_numpy() == 0]
    e, _ = eer(bona, spoof)
    d, _ = min_dcf(bona, spoof)
    return {"dev_eer": float(e), "dev_mindcf": float(d), "n_bona": int(len(bona)), "n_spoof": int(len(spoof))}


def lr_schedule(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))

    return f


def save_ckpt(path: Path, model, cfg, epoch, metrics, opt=None, sched=None, step=None) -> None:
    state = {"model": model.state_dict(), "config": cfg, "epoch": epoch, "dev_metrics": metrics, "git_sha": git_sha()}
    if opt is not None:
        state |= {"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many optimiser steps")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dirs = run_dirs(cfg)
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    opt_cfg = cfg["optim"]

    train_df = build_train_df(cfg)
    sel_df = build_select_df(cfg)
    train_loader, sampler = make_train_loader(cfg, train_df)
    sel_loader = make_score_loader(sel_df, cfg["score_samples"], 64, cfg["loader"]["num_workers"])
    for name, part in train_df.groupby(train_df.dataset + "/" + train_df.split, sort=True):
        print(f"train set {name}: {len(part)} utts ({int(part.label.sum())} bona fide)")
    print(
        f"train: {len(train_df)} utts ({int(train_df.label.sum())} bona fide); select: {len(sel_df)} utts; "
        f"{len(train_loader)} steps/epoch at batch {opt_cfg['batch_size']}"
    )

    model = SSLAASIST(
        cfg["front_end"],
        layer_weighting=cfg["layer_weighting"],
        freeze_feature_encoder=cfg["freeze_feature_encoder"],
        autocast_backend=cfg.get("autocast_backend", False),
    ).to(device)
    if cfg.get("gradient_checkpointing"):
        model.gradient_checkpointing = True
    if cfg.get("init_from"):
        # Fine-tuning: weights only; optimizer, schedule and epoch count start fresh (resume from last.pt still wins).
        model.load_state_dict(torch.load(cfg["init_from"], map_location=device, weights_only=False)["model"])
        print(f"initialised from {cfg['init_from']}")
    adv = cfg.get("adv")
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"model: {cfg['front_end']} + AASIST, {n_params / 1e6:.1f}M params, "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M trainable"
    )

    optimizer = torch.optim.AdamW(
        model.param_groups(opt_cfg["lr_ssl"], opt_cfg["lr_backend"]), weight_decay=opt_cfg["weight_decay"]
    )
    steps_per_epoch = len(train_loader) // opt_cfg["grad_accum"]
    total_steps = steps_per_epoch * opt_cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule(opt_cfg["warmup_steps"], total_steps))
    class_w = torch.tensor(opt_cfg["class_weights"], device=device) if opt_cfg.get("class_weights") else None

    start_epoch, step, best = 0, 0, {"dev_mindcf": float("inf"), "dev_eer": float("inf"), "epoch": -1}
    last = dirs["checkpoints"] / "last.pt"
    if last.exists():
        st = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_epoch, step = st["epoch"] + 1, st["step"]
        best = st["dev_metrics"].get("best", best)
        print(f"resumed from epoch {st['epoch']} (step {step})")

    log_path = dirs["logs"] / "train_log.csv"
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(
            [
                "epoch",
                "step",
                "train_loss",
                "dev_eer",
                "dev_mindcf",
                "samples_per_s",
                "epoch_wall_s",
                "gpu_mem_peak_mb",
                "lr_ssl",
                "lr_backend",
                "nan_steps",
            ]
        )
    try:
        from torch.utils.tensorboard import SummaryWriter

        tb = SummaryWriter(str(dirs["logs"]))
    except Exception:
        tb = None

    bad_epochs = 0
    for epoch in range(start_epoch, opt_cfg["epochs"]):
        if sampler is not None:
            sampler.set_epoch(epoch)
        train_loader.dataset.set_epoch(epoch)
        model.train()
        torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
        t_epoch, loss_sum, n_loss, nan_steps, seen = time.perf_counter(), 0.0, 0, 0, 0
        t_win, n_win = None, 0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_loader):
            wave = batch["wave"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            if adv:
                # Spoof rows only, towards bona fide; eval mode and frozen weights inside, so no gradient leaks.
                wave = pgd_augment(model, wave, label, adv["eps"], adv.get("steps", 3))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(wave)
            loss = F.cross_entropy(logits.float(), label, weight=class_w) / opt_cfg["grad_accum"]
            if not torch.isfinite(loss):
                nan_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if nan_steps > 20:
                    raise RuntimeError("more than 20 non-finite losses; see failure mode F10")
                continue
            loss.backward()
            loss_sum += loss.item() * opt_cfg["grad_accum"]
            n_loss += 1
            seen += wave.shape[0]
            if (i + 1) % opt_cfg["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), opt_cfg["grad_clip"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if i + 1 == THROUGHPUT_WINDOW[0] * opt_cfg["grad_accum"]:
                    torch.cuda.synchronize() if device.type == "cuda" else None
                    t_win, n_win = time.perf_counter(), seen
                if step % LOG_EVERY == 0:
                    lrs = [g["lr"] for g in optimizer.param_groups]
                    print(
                        f"ep {epoch} step {step} loss {loss_sum / max(1, n_loss):.4f} lr {lrs[0]:.2e}/{lrs[1]:.2e}",
                        flush=True,
                    )
                    if tb:
                        tb.add_scalar("train/loss", loss_sum / max(1, n_loss), step)
                        tb.add_scalar("train/lr_ssl", lrs[0], step)
                if args.max_steps and step >= args.max_steps:
                    break
        if device.type == "cuda":
            torch.cuda.synchronize()
        sps = (seen - n_win) / (time.perf_counter() - t_win) if t_win else seen / (time.perf_counter() - t_epoch)
        metrics = dev_metrics(model, sel_loader, sel_df, device)
        wall = time.perf_counter() - t_epoch
        mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
        lrs = [g["lr"] for g in optimizer.param_groups]
        log.writerow(
            [
                epoch,
                step,
                f"{loss_sum / max(1, n_loss):.5f}",
                f"{metrics['dev_eer']:.5f}",
                f"{metrics['dev_mindcf']:.5f}",
                f"{sps:.1f}",
                f"{wall:.0f}",
                f"{mem:.0f}",
                f"{lrs[0]:.3e}",
                f"{lrs[1]:.3e}",
                nan_steps,
            ]
        )
        log_f.flush()
        print(
            f"== epoch {epoch}: loss {loss_sum / max(1, n_loss):.4f} "
            f"dev EER {100 * metrics['dev_eer']:.2f}% minDCF {metrics['dev_mindcf']:.4f} "
            f"| {sps:.0f} samples/s, {wall / 60:.1f} min, peak {mem:.0f} MB, {nan_steps} nan steps",
            flush=True,
        )
        if tb:
            tb.add_scalar("dev/eer", metrics["dev_eer"], epoch)
            tb.add_scalar("dev/mindcf", metrics["dev_mindcf"], epoch)
            if model.layer_weights is not None:
                for k, w in enumerate(model.layer_weights.detach().cpu().tolist()):
                    tb.add_scalar(f"layer_weight/{k}", w, epoch)
        if (
            epoch == 0
            and cfg.get("gate_g3_epoch1_dev_eer_max")
            and metrics["dev_eer"] > cfg["gate_g3_epoch1_dev_eer_max"]
        ):
            print(
                f"GATE G3 FAILED: epoch-1 dev EER {100 * metrics['dev_eer']:.1f}% "
                f"> {100 * cfg['gate_g3_epoch1_dev_eer_max']:.0f}% (see brief 5.3)",
                flush=True,
            )
        improved = (metrics["dev_mindcf"], metrics["dev_eer"]) < (best["dev_mindcf"], best["dev_eer"])
        if improved:
            best = {**metrics, "epoch": epoch}
            save_ckpt(dirs["checkpoints"] / "best.pt", model, cfg, epoch, metrics)
            bad_epochs = 0
        else:
            bad_epochs += 1
        save_ckpt(last, model, cfg, epoch, {**metrics, "best": best}, optimizer, scheduler, step)
        if args.max_steps and step >= args.max_steps:
            break
        if bad_epochs >= opt_cfg["patience"]:
            print(f"early stop: no dev improvement for {bad_epochs} epochs")
            break
    print(f"best epoch {best['epoch']}: dev EER {100 * best['dev_eer']:.2f}% minDCF {best['dev_mindcf']:.4f}")
    log_f.close()


if __name__ == "__main__":
    main()
