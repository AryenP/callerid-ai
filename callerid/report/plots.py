"""Figures for the README and write-up, from score files, results.csv and the bench JSON. Skips what is missing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from callerid.config import load_config  # noqa: E402
from callerid.eval.breakdown import PHONE_CODECS  # noqa: E402
from callerid.eval.metrics import det_curve  # noqa: E402
from callerid.evaluate import load_scores, split_scores  # noqa: E402
from callerid.report.results import read_results  # noqa: E402
from callerid.report.tables import CODECS, HEADLINE, RUN_LABELS, latest  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "plots"
COLORS = {
    "r3_wavlm_asv5_clean": "#7a7a7a",
    "r4_wavlm_asv5_tel": "#1f77b4",
    "r5_wavlm_asv5_tel_norb": "#ff7f0e",
    HEADLINE: "#2ca02c",
}


def try_scores(run: str, dataset: str = "asv5", split: str = "eval") -> pd.DataFrame | None:
    cfg_path = ROOT / "configs" / f"{run}.yaml"
    if not cfg_path.exists():
        return None
    try:
        return load_scores(load_config(cfg_path), dataset, split)
    except SystemExit:
        return None


def det_axes(ax) -> None:
    ticks = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    for f in (ax.set_xticks, ax.set_yticks):
        f(norm.ppf(ticks))
    labels = [f"{100 * t:g}" for t in ticks]
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlim(norm.ppf(0.001), norm.ppf(0.5))
    ax.set_ylim(norm.ppf(0.001), norm.ppf(0.5))
    ax.set_xlabel("spoof false alarm rate (%)")
    ax.set_ylabel("bona fide miss rate (%)")
    ax.grid(alpha=0.3)


def plot_det(scores: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (title, sel) in zip(
        axes, (("ASVspoof 5 eval, all codecs", None), ("Phone group C08–C11", PHONE_CODECS)), strict=True
    ):
        for run, df in scores.items():
            d = df if sel is None else df[df.codec.isin(sel)]
            bona, spoof = split_scores(d)
            miss, far, _ = det_curve(bona, spoof)
            keep = (far > 0) & (miss > 0) & (far < 1) & (miss < 1)
            ax.plot(norm.ppf(far[keep]), norm.ppf(miss[keep]), label=RUN_LABELS.get(run, run), color=COLORS.get(run))
        det_axes(ax)
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "det_curves.png", dpi=150)
    plt.close(fig)


def plot_codec_bars(res: pd.DataFrame) -> None:
    sub = res[
        (res.eval_set == "asv5_eval")
        & (res.subset == "codec")
        & (res.metric == "eer")
        & res.condition.isin(CODECS)
        & res.run.isin(COLORS)
    ]
    if sub.empty:
        return
    runs = [r for r in COLORS if r in set(sub.run)]
    x = np.arange(len(CODECS))
    w = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(13, 4.4))
    for k, run in enumerate(runs):
        r = sub[sub.run == run].set_index("condition").reindex(list(CODECS))
        v = 100 * r.value.to_numpy(dtype=float)
        lo = 100 * r.ci_low.to_numpy(dtype=float)
        hi = 100 * r.ci_high.to_numpy(dtype=float)
        err = np.vstack([np.nan_to_num(v - lo), np.nan_to_num(hi - v)])
        ax.bar(
            x + (k - (len(runs) - 1) / 2) * w,
            v,
            w,
            yerr=err,
            capsize=2,
            label=RUN_LABELS.get(run, run),
            color=COLORS[run],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n" + CODECS[c].replace(" ", "\n", 1) for c in CODECS], fontsize=7)
    ax.axvspan(7.5, 11.5, color="#f0e6c8", alpha=0.5, zorder=0)
    ax.text(9.5, ax.get_ylim()[1] * 0.95, "narrowband phone codecs", ha="center", fontsize=9)
    ax.set_ylabel("EER (%)")
    ax.set_title("Per-codec EER on ASVspoof 5 eval (every codec unseen in training; 95% bootstrap CIs)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "codec_eer.png", dpi=150)
    plt.close(fig)


def plot_attack_bars(res: pd.DataFrame, run: str = HEADLINE) -> None:
    sub = res[(res.run == run) & (res.eval_set == "asv5_eval") & (res.metric == "eer") & (res.subset == "attack")]
    if sub.empty:
        return
    sub = sub.sort_values("attack")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    colors = [
        "#d62728" if a in {"A18", "A20", "A23"} else "#9467bd" if a in {"A27", "A30", "A31", "A32"} else "#1f77b4"
        for a in sub.attack
    ]
    ax.bar(sub.attack, 100 * sub.value.astype(float), color=colors)
    ax.set_ylabel("EER (%)")
    ax.set_title(f"{RUN_LABELS.get(run, run)}: per-attack EER (red: Malafide, purple: Malacopula)")
    fig.tight_layout()
    fig.savefig(OUT / "attack_eer.png", dpi=150)
    plt.close(fig)


def plot_histograms(scores: dict[str, pd.DataFrame]) -> None:
    runs = [r for r in ("r3_wavlm_asv5_clean", HEADLINE) if r in scores]
    if not runs:
        return
    fig, axes = plt.subplots(len(runs), 2, figsize=(10, 3.2 * len(runs)), squeeze=False)
    for i, run in enumerate(runs):
        for j, codec in enumerate(("C00", "C09")):
            d = scores[run][scores[run].codec == codec]
            bona, spoof = split_scores(d)
            ax = axes[i, j]
            bins = np.linspace(min(bona.min(), spoof.min()), max(bona.max(), spoof.max()), 80)
            ax.hist(spoof, bins, alpha=0.6, density=True, label="spoof", color="#d62728")
            ax.hist(bona, bins, alpha=0.6, density=True, label="bona fide", color="#2ca02c")
            ax.set_title(f"{RUN_LABELS.get(run, run)}, {codec} {CODECS[codec]}", fontsize=9)
            ax.set_xlabel("score (higher = more bona fide)")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "score_histograms.png", dpi=150)
    plt.close(fig)


def plot_latency_cdf(raw_dir: Path) -> None:
    files = sorted(raw_dir.glob("replay_*_c*.json"))
    if not files:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for f in files:
        d = json.loads(f.read_text())
        calls = d.get("calls", f.stem.rsplit("_c", 1)[-1])
        for ax, key, title in zip(axes, ("l2_ms", "l3_ms"), ("L2 server", "L3 end to end"), strict=True):
            v = np.sort(np.asarray(d.get("samples", {}).get(key, []), dtype=float))
            if v.size:
                ax.plot(v, np.arange(1, v.size + 1) / v.size, label=f"{calls} calls")
            ax.set_title(title)
            ax.set_xlabel("latency per 4 s window (ms)")
            ax.grid(alpha=0.3)
    axes[0].set_ylabel("fraction of windows")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "latency_cdf.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "results.csv"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res_path = Path(args.results)
    res = (
        latest(read_results(res_path))
        if res_path.exists()
        else pd.DataFrame(columns=["run", "eval_set", "metric", "condition", "attack"])
    )
    scores = {r: s for r in COLORS if (s := try_scores(r)) is not None}
    if scores:
        plot_det(scores)
        plot_histograms(scores)
    plot_codec_bars(res)
    plot_attack_bars(res)
    plot_latency_cdf(ROOT / "results" / "raw")
    print("plots:", ", ".join(p.name for p in sorted(OUT.glob("*.png"))) or "none yet")


if __name__ == "__main__":
    main()
