"""Render the README and docs tables from results/results.csv. Nothing here is typed by hand."""

from __future__ import annotations

import argparse
import re
from functools import partial
from pathlib import Path

import pandas as pd

from callerid.report.results import read_results

ROOT = Path(__file__).resolve().parents[2]
CODECS = {
    "C00": "none 16k",
    "C01": "Opus 16k",
    "C02": "AMR-WB 16k",
    "C03": "Speex 16k",
    "C04": "Encodec 16k",
    "C05": "MP3 16k",
    "C06": "M4A 16k",
    "C07": "MP3+Encodec 16k",
    "C08": "Opus-NB 8k",
    "C09": "AMR-NB 8k",
    "C10": "Speex-NB 8k",
    "C11": "PSTN 8k",
}
PHONE_LABEL = "C08-C11"
MALAFIDE = {"A18", "A20", "A23"}
MALACOPULA = {"A27", "A30", "A31", "A32"}
PUBLISHED_ASV5 = [
    ("Official baseline B02, AASIST", "closed (published)", 0.7106, 29.12, "0.9298", "4.0014"),
    ("Official baseline B01, RawNet2", "closed (published)", 0.8266, 36.04, "0.9922", "4.0935"),
    ("Best closed submission", "closed (published)", 0.2436, 8.61, "—", "—"),
    ("Best open submission (fused)", "open (published)", 0.0750, 2.59, "—", "—"),
]
RUN_LABELS = {
    "r0_aasist_orig": "R0 AASIST (released weights)",
    "r1_wavlm_la19": "R1 WavLM-base + AASIST",
    "r2_w2v2_la19": "R2 wav2vec2-base + AASIST",
    "r3_wavlm_asv5_clean": "R3 WavLM-base + AASIST, no aug",
    "r4_wavlm_asv5_tel": "R4 + telephony aug + RawBoost",
    "r5_wavlm_asv5_tel_norb": "R5 telephony aug, no RawBoost",
    "r4d_wavlm_asv5la19_tel": "R4d = R4 + 2019 LA train",
    "r4_wavlm_asv5_tel_s1": "R4, seed 1",
    "r4_wavlm_asv5_tel_s2": "R4, seed 2",
    "r4d_adv_wavlm_asv5la19_tel": "R4d + 1 epoch PGD fine-tune",
}
# Chosen on dev by the rule in docs/METHOD.md (lowest full-dev minDCF among R4, R5, R4d), before any eval score.
HEADLINE = "r4d_wavlm_asv5la19_tel"
ASV5_RUNS = ("r3_wavlm_asv5_clean", "r4_wavlm_asv5_tel", "r5_wavlm_asv5_tel_norb", HEADLINE)
R4_SEEDS = ("r4_wavlm_asv5_tel", "r4_wavlm_asv5_tel_s1", "r4_wavlm_asv5_tel_s2")
# Serving benchmarks are keyed by run name plus a backend tag (scripts/bench_serve.sh BACKEND=...).
SERVE_BACKENDS = ((HEADLINE, "PyTorch bf16"), (f"{HEADLINE}_trt_fp16", "TensorRT FP16"))


def latest(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the newest row per (run, eval_set, subset, condition, attack, metric, scope, concurrency)."""
    keys = ["run", "eval_set", "subset", "condition", "attack", "metric", "scope", "concurrency"]
    return df.sort_values("timestamp").drop_duplicates(keys, keep="last")


def cell(
    df: pd.DataFrame,
    run: str,
    eval_set: str,
    condition: str,
    metric: str,
    pct: bool,
    ci: bool = True,
    attack: str = "",
    subset: str = "full",
) -> str:
    r = df[
        (df.run == run)
        & (df.subset.fillna("") == subset)
        & (df.eval_set == eval_set)
        & (df.condition == condition)
        & (df.metric == metric)
        # breakdown.py marks codec and phone-group rows attack="pooled"; overall rows leave it empty.
        & df.attack.fillna("").isin((attack, "pooled") if attack == "" else (attack,))
    ]
    if r.empty:
        return "—"
    v = float(r.value.iloc[0])
    lo, hi = r.ci_low.iloc[0], r.ci_high.iloc[0]
    f = (lambda x: f"{100 * x:.2f}") if pct else (lambda x: f"{x:.4f}")
    s = f(v)
    if ci and pd.notna(lo) and str(lo) != "" and pd.notna(hi) and str(hi) != "":
        s += f" ({f(float(lo))}–{f(float(hi))})"
    return s


def table1(df: pd.DataFrame) -> str:
    rows = ["| Run | EER % (95% CI) | minDCF | Published reference |", "|---|---|---|---|"]
    refs = {
        "r0_aasist_orig": "0.83% EER (AASIST paper)",
        "r2_w2v2_la19": "—",
    }
    for run in ("r0_aasist_orig", "r1_wavlm_la19", "r2_w2v2_la19"):
        if run in set(df.run):
            rows.append(
                f"| {RUN_LABELS[run]} | {cell(df, run, 'la19_eval', 'overall', 'eer', True)} | "
                f"{cell(df, run, 'la19_eval', 'overall', 'min_dcf', False)} | {refs.get(run, "—")} |"
            )
    return "\n".join(rows)


def table2(df: pd.DataFrame) -> str:
    rows = [
        "| System | Condition | minDCF | EER % | actDCF (raw → calibrated) | Cllr "
        "| Spoof miss @ dev 1% bona fide FAR |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, cond, dcf, e, act, cllr in PUBLISHED_ASV5:
        rows.append(f"| {name} | {cond} | {dcf:.4f} | {e:.2f} | {act} | {cllr} | — |")
    runs = [(r, "full", RUN_LABELS[r]) for r in ASV5_RUNS]
    runs.insert(4, (HEADLINE, "full_mc3", f"{RUN_LABELS[HEADLINE]}, 3-crop test-time average"))
    runs.append(("r4d_adv_wavlm_asv5la19_tel", "full", RUN_LABELS["r4d_adv_wavlm_asv5la19_tel"]))
    for run, subset, label in runs:
        if not ((df.run == run) & (df.eval_set == "asv5_eval") & (df.subset == subset)).any():
            continue
        c = partial(cell, df, run, "asv5_eval", "overall", subset=subset)
        name = f"**{label} (headline)**" if (run, subset) == (HEADLINE, "full") else label
        rows.append(
            f"| {name} | open (ours) | {c('min_dcf', False)} | {c('eer', True)} | "
            f"{c('act_dcf_raw', False, False)} → {c('act_dcf_cal', False, False)} | {c('cllr_cal', False, False)} | "
            f"{c('spoof_miss_at_dev_thr', True, False)} |"
        )
    n = df[(df.eval_set == "asv5_eval") & (df.condition == "overall") & (df.metric == "eer")]
    note = ""
    if not n.empty:
        note = (
            f"\n\nOurs: {int(n.n_bona.iloc[0]):,} bona fide / {int(n.n_spoof.iloc[0]):,} spoof eval trials. "
            "Published rows from the ASVspoof 5 paper; the baselines are closed-condition and are not the comparison."
        )
    seeds = df[df.run.isin(R4_SEEDS) & (df.eval_set == "asv5_eval") & (df.subset == "full")
               & (df.condition == "overall") & (df.metric == "eer")]
    if seeds.run.nunique() == len(R4_SEEDS):
        lo, hi = 100 * seeds.value.astype(float).min(), 100 * seeds.value.astype(float).max()
        note += f" R4 over seeds 0-2: EER {lo:.2f}-{hi:.2f}%."
    return "\n".join(rows) + note


def table3(df: pd.DataFrame, phone_only: bool = False) -> str:
    runs = [
        r
        for r in ASV5_RUNS
        if ((df.run == r) & (df.eval_set == "asv5_eval")).any()
    ]
    if not runs:
        return "—"
    head = "| Codec | " + " | ".join(f"{RUN_LABELS[r]} EER % / minDCF" for r in runs) + " |"
    rows = [head, "|" + "---|" * (len(runs) + 1)]
    conds = [PHONE_LABEL] if phone_only else [*CODECS.keys(), PHONE_LABEL]
    for c in conds:
        label = "**Phone group C08–C11 pooled**" if c == PHONE_LABEL else f"{c} {CODECS[c]}"
        sub = "phone_group" if c == PHONE_LABEL else "codec"  # breakdown.py's subset names
        cells = [
            f"{cell(df, r, 'asv5_eval', c, 'eer', True, subset=sub)} / "
            f"{cell(df, r, 'asv5_eval', c, 'min_dcf', False, ci=False, subset=sub)}"
            for r in runs
        ]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def table4(df: pd.DataFrame, run: str = HEADLINE) -> str:
    sub = df[(df.run == run) & (df.eval_set == "asv5_eval") & (df.subset == "attack")]
    if sub.empty:
        return "—"
    rows = ["| Attack | Type | EER % | minDCF |", "|---|---|---|---|"]
    for a in sorted(sub.attack.unique()):
        kind = (
            "Malafide (adversarial vs AASIST)"
            if a in MALAFIDE
            else "Malacopula (adversarial vs ASV)"
            if a in MALACOPULA
            else "TTS / VC"
        )
        c = partial(cell, df, run, "asv5_eval", "pooled", ci=False, attack=a, subset="attack")
        rows.append(f"| {a} | {kind} | {c('eer', True)} | {c('min_dcf', False)} |")
    return "\n".join(rows)


def _lat(s: pd.DataFrame, scope: str) -> str:
    r = s[(s.scope == scope) & (s.metric == "latency")]
    return "—" if r.empty else f"{float(r.p50_ms.iloc[0]):.1f} / {float(r.p95_ms.iloc[0]):.1f}"


def _val(s: pd.DataFrame, metric: str) -> str:
    r = s[s.metric == metric]
    return "—" if r.empty else f"{float(r.value.iloc[0]):.0f}"


def table5(df: pd.DataFrame, backends: tuple = SERVE_BACKENDS) -> str:
    """One block per serving backend of the headline; each run's rows only (offline rows have no concurrency)."""
    rows = [
        "| Backend | Concurrent calls | L1 inference p50 / p95 ms | L2 server p50 / p95 ms "
        "| L3 end-to-end p50 / p95 ms | Windows dropped | GPU util % | Peak GPU MB |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run, backend in backends:
        sub = df[(df.run == run) & (df.scope.fillna("") != "")]
        for conc in sorted(sub.concurrency.dropna().unique(), key=lambda x: float(x)):
            s = sub[sub.concurrency == conc]
            rows.append(
                f"| {backend} | {int(float(conc))} | {_lat(s, 'L1')} | {_lat(s, 'L2')} | {_lat(s, 'L3')} | "
                f"{_val(s, 'windows_dropped')} | {_val(s, 'gpu_util')} | {_val(s, 'gpu_mem_peak_mb')} |"
            )
    return "\n".join(rows) if len(rows) > 2 else "—"


def replace_block(text: str, name: str, body: str) -> str:
    pat = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(<!-- END:{name} -->)", re.S)
    if not pat.search(text):
        return text
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "results.csv"))
    ap.add_argument("--readme", default=str(ROOT / "README.md"))
    args = ap.parse_args()
    df = latest(read_results(Path(args.results)))
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "table1_la19": table1(df),
        "table2_asv5": table2(df),
        "table3_codecs": table3(df),
        "table4_attacks": table4(df),
        "table5_service": table5(df),
    }
    for name, body in tables.items():
        (out / f"{name}.md").write_text(body + "\n")
    readme = Path(args.readme)
    text = readme.read_text()
    text = replace_block(text, "table2", tables["table2_asv5"])
    text = replace_block(text, "table3_phone", table3(df, phone_only=True))
    text = replace_block(text, "table5", tables["table5_service"])
    readme.write_text(text)
    print("\n\n".join(f"## {k}\n{v}" for k, v in tables.items()))


if __name__ == "__main__":
    main()
