"""White-box PGD robustness of a run: how many eval spoofs an L-inf waveform attack pushes past the dev threshold.

    python scripts/pgd_eval.py --config configs/r1_wavlm_la19.yaml --ckpt best.pt --n 1000 \
        --eps 0.001 0.003 0.01 --steps 10 --out results/raw/pgd_r1_wavlm_la19.json

N spoof utterances are drawn (seeded) from the run's first eval set and cropped exactly as in scoring. The
operating threshold is the dev 1% bona fide FAR threshold, derived from the dev score file the way
callerid/evaluate.py derives it, so the clean miss rate here matches its spoof_miss_at_dev_thr on the same
utterances. Per eps the JSON reports clean and adversarial miss rate, the fraction flipped by the attack, the
mean / median score shift, the perturbation SNR and the attack wall time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from callerid.adversarial import attack_summary, bona_score, pgd_attack, snr_db  # noqa: E402
from callerid.config import load_config, run_dirs  # noqa: E402
from callerid.data.protocols import load_protocol  # noqa: E402
from callerid.eval import metrics  # noqa: E402
from callerid.evaluate import git_sha, load_scores, split_scores  # noqa: E402
from callerid.score import load_model, score_path  # noqa: E402
from callerid.train import make_score_loader  # noqa: E402

DEV_BONA_FAR = 0.01  # the "synthetic" operating point of callerid/evaluate.py


def pick_spoofs(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """``n`` spoof rows (all of them when fewer), the same ones for a given protocol and seed, in protocol order."""
    spoof = df[df["label"] == 0]
    return spoof.sample(min(n, len(spoof)), random_state=seed).sort_index().reset_index(drop=True)


def dev_threshold(cfg: dict) -> tuple[float, str]:
    """(threshold, source): recomputed from the dev scores as evaluate.py does, else read from its calib JSON."""
    dev = cfg["dev_set"]
    if score_path(cfg, dev["dataset"], dev["split"], cfg["score_samples"], None).exists():
        bona, _ = split_scores(load_scores(cfg, dev["dataset"], dev["split"]))
        return float(metrics.threshold_at_bona_far(bona, DEV_BONA_FAR)), f"{dev['dataset']}_{dev['split']} scores"
    calib = Path(str(run_dirs(cfg)["checkpoints"] / "best.pt") + ".calib.json")
    if calib.exists():
        return float(json.loads(calib.read_text())["thresholds"]["synthetic"]), str(calib.name)
    raise SystemExit(f"no dev scores or {calib}; run: make score RUN={cfg['run']} SET=dev")


@torch.no_grad()
def scores_of(model: torch.nn.Module, wave: torch.Tensor) -> np.ndarray:
    return bona_score(model, wave).cpu().numpy()


def run_attack(model, loader, eps_list: list[float], steps: int, seed: int, device) -> dict[float, dict]:
    """Clean and adversarial scores, SNRs and attack seconds per eps over every batch of ``loader``."""
    gens = {e: torch.Generator().manual_seed(seed) for e in eps_list}
    acc = {e: {"adv": [], "snr": [], "seconds": 0.0} for e in eps_list}
    clean_scores = []
    for batch in loader:
        wave = batch["wave"].to(device, non_blocking=True)
        clean_scores.append(scores_of(model, wave))
        for e in eps_list:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            adv = pgd_attack(model, wave, e, steps=steps, generator=gens[e])
            if device.type == "cuda":
                torch.cuda.synchronize()
            acc[e]["seconds"] += time.perf_counter() - t0
            acc[e]["adv"].append(scores_of(model, adv))
            acc[e]["snr"].append(snr_db(wave, adv))
    clean = np.concatenate(clean_scores)
    return {
        e: {"clean": clean, "adv": np.concatenate(a["adv"]), "snr": np.concatenate(a["snr"]), "seconds": a["seconds"]}
        for e, a in acc.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.001, 0.003, 0.01])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dataset", help="eval set to attack (default: the config's first eval set)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    threshold, source = dev_threshold(cfg)
    sets = [e for e in cfg["eval_sets"] if not args.dataset or e["dataset"] == args.dataset]
    es = sets[0] if sets else None
    if es is None:
        raise SystemExit(f"{args.dataset} is not among the eval sets of {args.config}")
    picked = pick_spoofs(load_protocol(es["dataset"], es["split"]), args.n, args.seed)
    if args.ckpt != "best.pt":
        print(f"warning: the dev threshold comes from best.pt's dev scores, the attack uses {args.ckpt}")
    print(f"{cfg['run']}: {len(picked)} spoofs from {es['dataset']}/{es['split']}, dev threshold {threshold:.4f}")

    model = load_model(cfg, device, args.ckpt)
    loader = make_score_loader(picked, cfg["score_samples"], args.batch, args.workers)
    per_eps = run_attack(model, loader, args.eps, args.steps, args.seed, device)

    results = []
    for e, r in per_eps.items():
        row = {"eps": e, "alpha": 2.5 * e / args.steps, **attack_summary(r["clean"], r["adv"], threshold, r["snr"])}
        row["seconds"] = r["seconds"]
        row["ms_per_utt"] = 1000.0 * r["seconds"] / len(picked)
        results.append(row)
        snr = "n/a" if row["snr_db_median"] is None else f"{row['snr_db_median']:.1f}"
        print(
            f"eps {e:g}: spoof miss {100 * row['clean_miss']:.2f}% -> {100 * row['adv_miss']:.2f}% "
            f"(flipped {100 * row['flipped']:.2f}%), shift mean {row['shift_mean']:.3f} "
            f"median {row['shift_median']:.3f}, SNR median {snr} dB, {row['seconds']:.1f} s"
        )
    out = {
        "run": cfg["run"],
        "commit": git_sha(),
        "ckpt": args.ckpt,
        "eval_set": f"{es['dataset']}_{es['split']}",
        "n": len(picked),
        "seed": args.seed,
        "eps": args.eps,
        "steps": args.steps,
        "alpha_rule": "2.5 * eps / steps",
        "score_samples": cfg["score_samples"],
        "threshold": threshold,
        "threshold_rule": f"dev bona fide FAR {DEV_BONA_FAR}",
        "threshold_source": source,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dtype": "bf16 autocast" if device.type == "cuda" else "fp32",
        "results": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
