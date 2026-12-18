"""Turn a run's score files into results.csv rows.

Dev is used once per run: it fits the LLR calibration and fixes the operating-point thresholds.
Eval is read only after that, and nothing in it feeds back into any choice.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from callerid.config import load_config, run_dirs
from callerid.data.mix import train_set_label
from callerid.data.protocols import load_protocol, load_split_list
from callerid.eval import bootstrap, calibrate, metrics
from callerid.eval.breakdown import CODEC_GROUPS, PHONE_CODECS, breakdown
from callerid.report.results import append_rows
from callerid.score import score_path

# asv5's narrowband phone group; datasets with entries in CODEC_GROUPS (la21) use their own groups.
DEFAULT_GROUPS = {f"{PHONE_CODECS[0]}-{PHONE_CODECS[-1]}": PHONE_CODECS}


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def aug_label(cfg: dict) -> str:
    aug = cfg.get("aug") or {}
    parts = [k for k in ("telephony", "rawboost") if aug.get(k)]
    return "+".join(parts) if parts else "none"


def run_meta(cfg: dict) -> dict:
    return {
        "run": cfg["run"],
        "model": cfg.get("model", "ssl_aasist"),
        "front_end": "sinc" if cfg.get("model") == "aasist_original" else cfg.get("front_end", "sinc"),
        "train_set": train_set_label(cfg) if ("train" in cfg or "train_sets" in cfg) else "released_weights",
        "aug": aug_label(cfg),
        "gpu": "RTX 4070",
        "clocks_locked": "no",
        "commit": git_sha(),
    }


def tag_crops(rows: list[dict], crops: int) -> list[dict]:
    """Mark every row from an N-crop evaluation as such: breakdown() names its own subsets (codec, phone_group,
    attack), and without the tag those rows would read as the single-window numbers the service produces."""
    if crops == 1:
        return rows
    return [
        {**r, "subset": f"{r['subset']}_mc{crops}"} if not str(r["subset"]).endswith(f"_mc{crops}") else r for r in rows
    ]


def load_scores(
    cfg: dict,
    dataset: str,
    split: str,
    n_samples: int | None = None,
    subset: str | None = None,
    crops: int = 1,
) -> pd.DataFrame:
    """Protocol rows joined with scores; rows without a score are dropped with a warning."""
    path = score_path(cfg, dataset, split, n_samples or cfg["score_samples"], subset, crops)
    if not path.exists():
        raise SystemExit(f"missing {path}; run: make score RUN={cfg['run']} SET={split}")
    proto = load_protocol(dataset, split)
    if subset:
        proto = proto[proto.utt_id.isin(set(load_split_list(subset)))]
    scores = pd.read_csv(path, sep="\t")
    df = proto.merge(scores, on="utt_id", how="inner")
    if len(df) < len(proto):
        print(f"warning: {len(proto) - len(df)} of {len(proto)} {dataset}/{split} utterances have no score")
    return df.reset_index(drop=True)


def split_scores(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    s = df.score.to_numpy(dtype=np.float64)
    lab = df.label.to_numpy()
    return s[lab == 1], s[lab == 0]


def operating_point_rows(
    df: pd.DataFrame, threshold: float, base: dict, codec_groups: dict[str, tuple[str, ...]] | None = None
) -> list[dict]:
    """Bona fide false-alarm and spoof miss at the fixed dev threshold, per codec and per codec group."""
    groups = (
        [("overall", df)] + [(c, g) for c, g in df.groupby("codec", sort=True)]
        if df.codec.nunique() > 1
        else [("overall", df)]
    )
    if df.codec.nunique() > 1:
        for label, codecs in (codec_groups or DEFAULT_GROUPS).items():
            groups.append((label, df[df.codec.isin(codecs)]))
    rows = []
    for cond, g in groups:
        bona, spoof = split_scores(g)
        if not len(bona) or not len(spoof):
            continue
        far, miss = metrics.rates_at(threshold, bona, spoof)
        for m, v in (("bona_far_at_dev_thr", far), ("spoof_miss_at_dev_thr", miss)):
            rows.append(
                {**base, "condition": cond, "metric": m, "value": v, "n_bona": len(bona), "n_spoof": len(spoof)}
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-ci", action="store_true")
    ap.add_argument("--crops", type=int, default=1, help="read the *_mc<N> scores from score.py --crops N")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dirs = run_dirs(cfg)
    meta = run_meta(cfg)
    n_boot = 0 if args.no_ci else args.n_boot

    dev_cfg = cfg["dev_set"]
    dev = load_scores(cfg, dev_cfg["dataset"], dev_cfg["split"], crops=args.crops)
    subset_name = "full" if args.crops == 1 else f"full_mc{args.crops}"
    bona_d, spoof_d = split_scores(dev)
    a, b = calibrate.fit_llr_calibration(bona_d, spoof_d)
    thr_syn = float(metrics.threshold_at_bona_far(bona_d, 0.01))
    thr_unc = float(metrics.threshold_at_bona_far(bona_d, 0.05))
    dev_eer, _ = metrics.eer(bona_d, spoof_d)
    dev_dcf, _ = metrics.min_dcf(bona_d, spoof_d)
    dev_name = f"{dev_cfg['dataset']}_{dev_cfg['split']}"
    dev_base = {
        **meta,
        "eval_set": dev_name,
        "subset": subset_name,
        "condition": "overall",
        "n_bona": len(bona_d),
        "n_spoof": len(spoof_d),
        "notes": "dev: used for calibration and thresholds",
    }
    rows = [
        {**dev_base, "metric": m, "value": v}
        for m, v in (
            ("eer", dev_eer),
            ("min_dcf", dev_dcf),
            ("thr_bona_far1", thr_syn),
            ("thr_bona_far5", thr_unc),
            ("calib_a", a),
            ("calib_b", b),
        )
    ]
    print(
        f"dev {dev_name}: EER {100 * dev_eer:.2f}% minDCF {dev_dcf:.4f}; "
        f"thresholds {thr_syn:.3f} (1% FAR) / {thr_unc:.3f} (5% FAR); "
        f"calibration a={a:.3f} b={b:.3f}"
    )

    p_at = lambda t: float(calibrate.p_synthetic(calibrate.apply(a, b, np.array([t])))[0])  # noqa: E731
    calib = {
        "a": float(a),
        "b": float(b),
        "thresholds": {"synthetic": thr_syn, "uncertain": thr_unc},
        "p_thresholds": {"synthetic": p_at(thr_syn), "uncertain": p_at(thr_unc)},
        "dev_set": dev_name,
        "dev_eer": float(dev_eer),
        "dev_mindcf": float(dev_dcf),
        "run": cfg["run"],
        "commit": meta["commit"],
    }
    dirs["checkpoints"].mkdir(parents=True, exist_ok=True)
    if args.crops == 1:
        # The service scores single 4 s windows, so only single-crop calibration may become its sidecar.
        Path(str(dirs["checkpoints"] / "best.pt") + ".calib.json").write_text(json.dumps(calib, indent=1))

    for es in cfg.get("eval_sets", []):
        name = f"{es['dataset']}_{es['split']}"
        if not score_path(cfg, es["dataset"], es["split"], cfg["score_samples"], None, args.crops).exists():
            print(f"skipping {name}: not scored yet")
            continue
        ev = load_scores(cfg, es["dataset"], es["split"], crops=args.crops)
        base = {**meta, "eval_set": name, "subset": subset_name}
        groups = CODEC_GROUPS.get(es["dataset"], DEFAULT_GROUPS)
        bona, spoof = split_scores(ev)
        llr_b, llr_s = calibrate.apply(a, b, bona), calibrate.apply(a, b, spoof)
        e, _ = metrics.eer(bona, spoof)
        d, _ = metrics.min_dcf(bona, spoof)
        overall = {
            "eer": e,
            "min_dcf": d,
            "act_dcf_raw": metrics.act_dcf(bona, spoof),
            "act_dcf_cal": metrics.act_dcf(llr_b, llr_s),
            "cllr_cal": metrics.cllr(llr_b, llr_s),
        }
        ci: dict[str, tuple] = {}
        if n_boot:
            ci["eer"] = bootstrap.bootstrap_ci(bona, spoof, metrics.eer, n=n_boot)
            ci["min_dcf"] = bootstrap.bootstrap_ci(bona, spoof, metrics.min_dcf, n=n_boot)
        for m, v in overall.items():
            lo, hi = ci.get(m, ("", ""))
            rows.append(
                {
                    **base,
                    "condition": "overall",
                    "metric": m,
                    "value": v,
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_bona": len(bona),
                    "n_spoof": len(spoof),
                }
            )
        rows += operating_point_rows(ev, thr_syn, base, groups)
        far, miss = metrics.rates_at(thr_syn, bona, spoof)
        print(
            f"eval {name}: EER {100 * e:.2f}% minDCF {d:.4f} "
            f"actDCF {overall['act_dcf_raw']:.4f}->{overall['act_dcf_cal']:.4f} "
            f"Cllr {overall['cllr_cal']:.3f} | at the dev 1%-FAR threshold: "
            f"bona FAR {100 * far:.2f}%, spoof miss {100 * miss:.2f}%"
        )
        scores_df, proto_df = ev[["utt_id", "score"]], ev.drop(columns="score")
        if ev.codec.nunique() > 1:
            for by in ("codec", "phone_group"):
                rows += breakdown(
                    scores_df, proto_df, by=by, ci=bool(n_boot), n_boot=n_boot, base=base, codec_groups=groups
                )
            for label, codecs in groups.items():
                pb, ps = split_scores(ev[ev.codec.isin(codecs)])
                if not len(pb) or not len(ps):
                    continue
                pf, pm = metrics.rates_at(thr_syn, pb, ps)
                print(
                    f"  {label}: EER {100 * metrics.eer(pb, ps)[0]:.2f}% "
                    f"minDCF {metrics.min_dcf(pb, ps)[0]:.4f} | "
                    f"bona FAR {100 * pf:.2f}% spoof miss {100 * pm:.2f}%"
                )
        if (ev.attack != "-").any():
            rows += breakdown(scores_df, proto_df, by="attack", ci=False, base=base)
    rows = tag_crops(rows, args.crops)
    append_rows(dirs["results"] / "results.csv", rows)
    print(f"appended {len(rows)} rows to {dirs['results'] / 'results.csv'}")


if __name__ == "__main__":
    main()
