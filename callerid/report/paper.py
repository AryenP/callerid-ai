"""Generate the preprint's numbers and tables from results/results.csv and results/raw/*.json.

paper/main.tex never contains a hand-typed result: every number is a macro defined in
paper/generated/macros.tex and every results table is \\input from paper/generated/table_*.tex.
Re-running this module after new rows land refreshes the whole paper. A value that has not been
measured yet is written as \\pending (main.tex renders it as a bold PENDING), so a half-filled
results file still yields a complete draft that cannot be mistaken for a finished one.

Row selection reuses callerid.report.tables (latest row per key, run labels, codec names).
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from callerid.report.results import COLUMNS, read_results
from callerid.report.tables import (
    CODECS,
    HEADLINE,
    MALACOPULA,
    MALAFIDE,
    PHONE_LABEL,
    PUBLISHED_ASV5,
    RUN_LABELS,
    latest,
)

ROOT = Path(__file__).resolve().parents[2]
PENDING = r"\pending{}"
MIDRULE = r"\midrule"
WORDS = ("zero", "one", "two", "three", "four", "five")
# Macro stem per run: r4_wavlm_asv5_tel -> Rfour (LaTeX macro names are letters only).
# Only the base runs r0-r5 get a digit stem; R4d (the headline) is Rfourd. Seed and fine-tune variants have no
# macros of their own, otherwise they would overwrite the stem of the run they derive from.
RUNS = {f"R{WORDS[int(run[1])]}": run for run in RUN_LABELS if run[2] == "_" and not run.endswith(("_s1", "_s2"))}
RUNS["Rfourd"] = HEADLINE
ASV5_RUNS = ("r3_wavlm_asv5_clean", "r4_wavlm_asv5_tel", "r5_wavlm_asv5_tel_norb")
LA, ASV5 = "la19_eval", "asv5_eval"
ASV5_ATTACKS = tuple(f"A{i}" for i in range(17, 33))
FRESH_PREFIX = "fresh"  # callerid.freshtts scores as dataset "freshtts"
FRESH_CLEAN, FRESH_TEL = "C00", "G711U"  # codec conditions of callerid.freshtts.protocol
# Order in which a run's serving benchmark is preferred when several runs have one.
SERVE_PREFERENCE = (*ASV5_RUNS[1:], ASV5_RUNS[0], "r1_wavlm_la19", "r2_w2v2_la19")
PUBLISHED_AASIST_LA19_EER_PCT = 0.83  # Jung et al., ICASSP 2022, Table 2 (AASIST, 2019 LA eval)
PUBLISHED_STEMS = ("Btwo", "Bone", "BestClosed", "BestOpen")  # aligned with tables.PUBLISHED_ASV5
GENERATED_PREFIXES = (*RUNS, "Pub", "Serve", "Offline", "Onnx", "Fresh", "LaEval", "AsvEval", "AsvPhone", "Results")


def pct(v: float) -> str:
    return f"{100 * v:.2f}"


def dcf(v: float) -> str:
    return f"{v:.4f}"


def cllr(v: float) -> str:
    return f"{v:.3f}"


def ms(v: float) -> str:
    return f"{v:.1f}"


def count(v: float) -> str:
    return f"{int(v):,}"


def signed_pct(v: float) -> str:
    return f"${100 * v:+.2f}$"


def signed_dcf(v: float) -> str:
    return f"${v:+.4f}$"


def sci(v: float) -> str:
    if v == 0 or 1e-3 <= abs(v) < 1e4:
        return f"{v:.3g}"
    mant, exp = f"{v:.1e}".split("e")
    return rf"${mant}\times10^{{{int(exp)}}}$"


def tex_escape(s: str) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", str(s)).replace("~", r"\textasciitilde{}")


# Overall metric macros: suffix -> (results.csv metric, formatter, column).
OVERALL: dict[str, tuple[str, Callable[[float], str], str]] = {
    "EER": ("eer", pct, "value"),
    "EERlo": ("eer", pct, "ci_low"),
    "EERhi": ("eer", pct, "ci_high"),
    "MinDCF": ("min_dcf", dcf, "value"),
    "MinDCFlo": ("min_dcf", dcf, "ci_low"),
    "MinDCFhi": ("min_dcf", dcf, "ci_high"),
    "ActDCFraw": ("act_dcf_raw", dcf, "value"),
    "ActDCFcal": ("act_dcf_cal", dcf, "value"),
    "Cllr": ("cllr_cal", cllr, "value"),
    "Miss": ("spoof_miss_at_dev_thr", pct, "value"),
    "FAR": ("bona_far_at_dev_thr", pct, "value"),
}
CONDITION_SUFFIXES = ("EER", "EERlo", "EERhi", "MinDCF", "Miss", "FAR")
# Macro infix -> (eval_set, condition, suffixes).
SCOPES = {
    "La": (LA, "overall", tuple(OVERALL)),
    "Eval": (ASV5, "overall", tuple(OVERALL)),
    "Phone": (ASV5, PHONE_LABEL, CONDITION_SUFFIXES),
    "Clean": (ASV5, "C00", CONDITION_SUFFIXES),
    "Real": ("la21_eval", "overall", tuple(OVERALL)),  # ASVspoof 2021 LA: audio sent over real telephone channels
}


def load(results: Path) -> pd.DataFrame:
    """Newest row per key, as the README tables use; an absent file is an empty table, not an error."""
    if not results.is_file() or results.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)
    return latest(read_results(results))


def lookup(
    df: pd.DataFrame, run: str, eval_set: str, condition: str, metric: str, attack: str | None = None
) -> pd.Series | None:
    """One row or None. attack=None matches pooled rows: evaluate.py writes "" there, breakdown.py "pooled"."""
    if df.empty:
        return None
    att = df.attack.fillna("")
    hit = (df.run == run) & (df.eval_set == eval_set) & (df.condition == condition) & (df.metric == metric)
    # Single-window, full-set rows only: N-crop rows (full_mc<N>, codec_mc<N>, ...), dev_sel and export-parity
    # rows share run, set, condition and metric names with them and must not stand in for the service's numbers.
    hit &= ~df.subset.fillna("").str.match(r".*_mc\d+$|dev_sel$|export_parity$|paired$")
    hit &= att.isin(("", "pooled")) if attack is None else att == attack
    r = df[hit]
    return None if r.empty else r.iloc[-1]


def value(df: pd.DataFrame, run: str, eval_set: str, condition: str, metric: str, field: str = "value",
          attack: str | None = None) -> float | None:
    r = lookup(df, run, eval_set, condition, metric, attack)
    if r is None or pd.isna(r[field]):
        return None
    return float(r[field])


def show(v: float | None, f: Callable[[float], str]) -> str:
    return PENDING if v is None else f(v)


def fresh_set(df: pd.DataFrame) -> str | None:
    sets = sorted(s for s in df.eval_set.unique() if str(s).startswith(FRESH_PREFIX)) if not df.empty else []
    return sets[0] if sets else None


def attack_rows(df: pd.DataFrame, run: str, eval_set: str) -> pd.DataFrame:
    if df.empty:
        return df
    a = df.attack.fillna("")
    return df[(df.run == run) & (df.eval_set == eval_set) & (df.metric == "eer") & ~a.isin(("", "pooled"))]


def mean_attack_eer(df: pd.DataFrame, run: str, attacks: set[str] | tuple[str, ...]) -> float | None:
    """Mean of per-attack EERs, only once every listed attack has a row (a partial mean would mislead)."""
    vals = [value(df, run, ASV5, "pooled", "eer", attack=a) for a in sorted(attacks)]
    return None if not vals or any(v is None for v in vals) else sum(vals) / len(vals)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def serve_run(df: pd.DataFrame) -> str | None:
    if df.empty:
        return None
    have = set(df[df.subset == "serve"].run)
    return next((r for r in SERVE_PREFERENCE if r in have), sorted(have)[0] if have else None)


def first_config(summary: dict | None, batch: int = 1, samples: int = 64000) -> dict | None:
    for c in (summary or {}).get("configs", []):
        if c.get("batch") == batch and c.get("samples") == samples:
            return c
    return None


def run_macros(df: pd.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    for stem, run in RUNS.items():
        for infix, (eval_set, cond, suffixes) in SCOPES.items():
            for suffix in suffixes:
                metric, f, field = OVERALL[suffix]
                out[f"{stem}{infix}{suffix}"] = show(value(df, run, eval_set, cond, metric, field), f)
        dev = next((v for es in ("asv5_dev", "la19_dev") if (v := value(df, run, es, "overall", "eer")) is not None),
                   None)
        out[f"{stem}DevEER"] = show(dev, pct)
    for stem, run in RUNS.items():
        if run not in ASV5_RUNS:
            continue
        rows = attack_rows(df, run, ASV5)
        worst = rows.loc[rows.value.idxmax()] if not rows.empty else None
        out[f"{stem}WorstAttack"] = PENDING if worst is None else tex_escape(worst.attack)
        out[f"{stem}WorstAttackEER"] = PENDING if worst is None else pct(float(worst.value))
        out[f"{stem}MalafideEER"] = show(mean_attack_eer(df, run, MALAFIDE), pct)
        out[f"{stem}MalacopulaEER"] = show(mean_attack_eer(df, run, MALACOPULA), pct)
        plain = tuple(a for a in ASV5_ATTACKS if a not in MALAFIDE | MALACOPULA)
        out[f"{stem}TtsVcEER"] = show(mean_attack_eer(df, run, plain), pct)
    return out


def delta_macros(df: pd.DataFrame) -> dict[str, str]:
    """Point differences between runs (percentage points for EER); a paired-bootstrap CI belongs in results.csv."""
    out: dict[str, str] = {}
    for a, b in (("Rfour", "Rthree"), ("Rfive", "Rfour"), ("Rfive", "Rthree")):
        for infix in ("Eval", "Phone", "Clean"):
            eval_set, cond, _ = SCOPES[infix]
            for suffix, metric, f in (("EER", "eer", signed_pct), ("MinDCF", "min_dcf", signed_dcf)):
                va, vb = value(df, RUNS[a], eval_set, cond, metric), value(df, RUNS[b], eval_set, cond, metric)
                out[f"{a}Vs{b}{infix}{suffix}"] = PENDING if va is None or vb is None else f(va - vb)
    return out


def count_macros(df: pd.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    scopes = (("LaEval", LA, "overall"), ("AsvEval", ASV5, "overall"), ("AsvPhone", ASV5, PHONE_LABEL))
    for name, eval_set, cond in scopes:
        out.update(trial_counts(df, eval_set, cond, name))
    return out


def trial_counts(df: pd.DataFrame, eval_set: str | None, condition: str, stem: str) -> dict[str, str]:
    """Trial counts from the newest pooled EER row that records them (every run scores the same trials)."""
    rows = df.iloc[0:0]
    if eval_set and not df.empty:
        rows = df[(df.eval_set == eval_set) & (df.condition == condition) & (df.metric == "eer")
                  & df.attack.fillna("").isin(("", "pooled")) & df.n_bona.notna() & df.n_spoof.notna()]
    r = rows.iloc[-1] if not rows.empty else None
    return {f"{stem}NBona": PENDING if r is None else count(r.n_bona),
            f"{stem}NSpoof": PENDING if r is None else count(r.n_spoof)}


def published_macros() -> dict[str, str]:
    assert len(PUBLISHED_STEMS) == len(PUBLISHED_ASV5)
    out = {"PubAasistLaEER": f"{PUBLISHED_AASIST_LA19_EER_PCT:.2f}"}
    for stem, (_, _, mindcf, eer_pct, _, _) in zip(PUBLISHED_STEMS, PUBLISHED_ASV5, strict=True):
        out[f"Pub{stem}MinDCF"] = f"{mindcf:.4f}"
        out[f"Pub{stem}EER"] = f"{eer_pct:.2f}"
    return out


def fresh_macros(df: pd.DataFrame) -> dict[str, str]:
    fs = fresh_set(df)
    out: dict[str, str] = {}
    for stem in ("Rthree", "Rfour", "Rfive"):
        for suffix in ("EER", "MinDCF", "Miss"):
            metric, f, field = OVERALL[suffix]
            v = value(df, RUNS[stem], fs, "overall", metric, field) if fs else None
            out[f"{stem}Fresh{suffix}"] = show(v, f)
        for infix, codec in (("Clean", FRESH_CLEAN), ("Tel", FRESH_TEL)):
            out[f"{stem}Fresh{infix}EER"] = show(value(df, RUNS[stem], fs, codec, "eer") if fs else None, pct)
    out.update(trial_counts(df, fs, "overall", "Fresh"))
    systems = set(df[(df.eval_set == fs)].attack.fillna("")) - {"", "pooled"} if fs else set()
    out["FreshNSystems"] = str(len(systems)) if systems else PENDING
    return out


def serve_macros(df: pd.DataFrame, raw: Path) -> dict[str, str]:
    run = serve_run(df)
    sub = df[(df.run == run) & (df.subset == "serve")] if run else df.iloc[0:0]
    concs = sorted({int(c) for c in sub.concurrency.dropna()}) if not sub.empty else []
    top = concs[-1] if concs else None

    def lat(conc: int | None, scope: str, col: str) -> str:
        r = sub[(sub.concurrency == conc) & (sub.scope == scope) & (sub.metric == "latency")] if conc else sub.iloc[0:0]
        return PENDING if r.empty or pd.isna(r[col].iloc[0]) else ms(float(r[col].iloc[0]))

    dropped = sub[sub.metric == "windows_dropped"].value
    replay = read_json(raw / f"replay_{run}_c{top}.json") if run and top else None
    out = {
        "ServeRun": PENDING if run is None else f"R{run[1]}",
        "ServeGpu": PENDING if sub.empty or not sub.gpu.iloc[0] else tex_escape(sub.gpu.iloc[0]),
        "ServeMaxCalls": PENDING if top is None else str(top),
        "ServeDroppedTotal": PENDING if dropped.empty else str(int(dropped.sum())),
        "ServeCallSeconds": PENDING if not replay else f"{float(replay['duration_s']):.0f}",
        "ServeMaxCallsWindows": PENDING if not replay else count(replay["windows_measured"]),
    }
    for name, conc in (("OneCall", 1 if 1 in concs else None), ("MaxCalls", top)):
        for scope, word in (("L1", "Lone"), ("L2", "Ltwo"), ("L3", "Lthree")):
            out[f"Serve{name}{word}Pfifty"] = lat(conc, scope, "p50_ms")
            out[f"Serve{name}{word}Pninetyfive"] = lat(conc, scope, "p95_ms")
    off = df[(df.run == run) & (df.scope == "L1-offline") & (df.metric == "latency")] if run else df.iloc[0:0]
    for stem, cond, col in (("OfflineGpuPfifty", "B1 x 64000 samples", "p50_ms"),
                            ("OfflineGpuPninetyfive", "B1 x 64000 samples", "p95_ms"),
                            ("OfflineGpuBsixteenPerWindow", "B16 x 64000 samples", "value")):
        r = off[off.condition == cond] if not off.empty else off
        out[stem] = PENDING if r.empty or pd.isna(r[col].iloc[0]) else ms(float(r[col].iloc[0]))
    for stem, kind in (("OnnxFp", "fp32"), ("OnnxInt", "int8")):
        c = first_config(read_json(raw / f"latency_offline_{run}_onnx_{kind}.json")) if run else None
        out[f"{stem}CpuPfifty"] = PENDING if c is None else ms(float(c["p50_ms"]))
        parity = (read_json(raw / f"onnx_parity_{run}.json") or {}).get(kind, {}) if run else {}
        out[f"{stem}MaxDiff"] = PENDING if "max_abs_diff" not in parity else sci(float(parity["max_abs_diff"]))
        out[f"{stem}ParityN"] = PENDING if "n" not in parity else count(parity["n"])
    return out


def macros(df: pd.DataFrame, raw: Path) -> dict[str, str]:
    """The complete macro catalogue. Every name is always present; unmeasured values are PENDING."""
    out: dict[str, str] = {}
    for part in (run_macros(df), delta_macros(df), count_macros(df), published_macros(), fresh_macros(df),
                 serve_macros(df, raw)):
        clash = out.keys() & part.keys()
        assert not clash, f"duplicate macros {sorted(clash)}"
        out.update(part)
    stamps = df.timestamp[df.timestamp.fillna("") != ""] if not df.empty else df.get("timestamp", pd.Series())
    out["ResultsAsOf"] = PENDING if stamps.empty else tex_escape(max(stamps)[:10])
    out["ResultsRows"] = str(len(df))
    bad = [k for k in out if not k.isalpha()]
    assert not bad, f"macro names must be letters only: {bad}"
    return out


def tabular(spec: str, header: list[str], body: list[list[str] | str]) -> str:
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(header) + r" \\", MIDRULE]
    lines += [b if isinstance(b, str) else " & ".join(b) + r" \\" for b in body]
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def ci_cell(df: pd.DataFrame, run: str, eval_set: str, cond: str, metric: str, f: Callable[[float], str]) -> str:
    v = value(df, run, eval_set, cond, metric)
    lo, hi = (value(df, run, eval_set, cond, metric, field) for field in ("ci_low", "ci_high"))
    if v is None:
        return PENDING
    return f(v) if lo is None or hi is None else rf"{f(v)} {{\scriptsize({f(lo)}--{f(hi)})}}"


def short(run: str) -> str:
    return f"R{run[1]}"


def table_la19(df: pd.DataFrame) -> str:
    body: list[list[str] | str] = [
        [r"AASIST, published~\cite{jung2022aasist}", r"\PubAasistLaEER", "--", "--"],
        MIDRULE,
    ]
    for run in RUN_LABELS:
        body.append([short(run), ci_cell(df, run, LA, "overall", "eer", pct),
                     show(value(df, run, LA, "overall", "min_dcf"), dcf),
                     show(value(df, run, LA, "overall", "cllr_cal"), cllr)])
    return tabular("lccc", ["System", r"EER (\%)", "minDCF", r"$C_\mathrm{llr}$"], body)


def table_asv5(df: pd.DataFrame) -> str:
    body: list[list[str] | str] = []
    for name, cond, mindcf, eer_pct, act, cl in PUBLISHED_ASV5:
        body.append([tex_escape(name), tex_escape(cond), f"{mindcf:.4f}", f"{eer_pct:.2f}",
                     "--" if act == "—" else act, "--" if cl == "—" else cl, "--"])
    body.append(MIDRULE)
    for run in ASV5_RUNS:

        def v(m: str, f: Callable[[float], str], run: str = run) -> str:
            return show(value(df, run, ASV5, "overall", m), f)

        body.append([short(run), "open (ours)", v("min_dcf", dcf), ci_cell(df, run, ASV5, "overall", "eer", pct),
                     rf"{v('act_dcf_raw', dcf)} $\rightarrow$ {v('act_dcf_cal', dcf)}", v("cllr_cal", cllr),
                     v("spoof_miss_at_dev_thr", pct)])
    head = ["System", "Condition", "minDCF", r"EER (\%)", r"actDCF raw $\rightarrow$ cal.", r"$C_\mathrm{llr}$",
            r"Miss (\%) @ dev 1\% FAR"]
    return tabular("llccccc", head, body)


def table_codecs(df: pd.DataFrame) -> str:
    body: list[list[str] | str] = []
    for c in (*CODECS, PHONE_LABEL):
        if c == PHONE_LABEL:
            body.append(MIDRULE)
            label = r"\textbf{Phone group C08--C11}"
        else:
            label = f"{c} {tex_escape(CODECS[c])}"
        cells = [f"{show(value(df, r, ASV5, c, 'eer'), pct)} / {show(value(df, r, ASV5, c, 'min_dcf'), dcf)}"
                 for r in ASV5_RUNS]
        body.append([label, *cells])
    head = ["Codec", *(rf"{short(r)} EER (\%) / minDCF" for r in ASV5_RUNS)]
    return tabular("l" + "c" * len(ASV5_RUNS), head, body)


def attack_type(a: str) -> str:
    return "Malafide" if a in MALAFIDE else "Malacopula" if a in MALACOPULA else "TTS/VC"


def table_attacks(df: pd.DataFrame) -> str:
    body: list[list[str] | str] = [
        [a, attack_type(a), *(show(value(df, r, ASV5, "pooled", "eer", attack=a), pct) for r in ASV5_RUNS)]
        for a in ASV5_ATTACKS
    ]
    return tabular("ll" + "c" * len(ASV5_RUNS), ["Attack", "Type", *(short(r) for r in ASV5_RUNS)], body)


def table_fresh(df: pd.DataFrame) -> str:
    fs = fresh_set(df)
    systems = sorted(set(df[df.eval_set == fs].attack.fillna("")) - {"", "pooled"}) if fs else []
    body: list[list[str] | str] = [
        [tex_escape(s), *(show(value(df, r, fs, "pooled", "eer", attack=s), pct) for r in ASV5_RUNS)]
        for s in systems
    ] or [[PENDING, *(PENDING for _ in ASV5_RUNS)]]
    body += [MIDRULE, ["Pooled", *(show(value(df, r, fs, "overall", "eer"), pct) if fs else PENDING
                                   for r in ASV5_RUNS)]]
    return tabular("l" + "c" * len(ASV5_RUNS), ["Cloning system", *(rf"{short(r)} EER (\%)" for r in ASV5_RUNS)], body)


def table_serving(df: pd.DataFrame) -> str:
    run = serve_run(df)
    sub = df[(df.run == run) & (df.subset == "serve")] if run else df.iloc[0:0]
    concs = sorted({int(c) for c in sub.concurrency.dropna()}) if not sub.empty else []

    def lat(conc: int, scope: str) -> str:
        r = sub[(sub.concurrency == conc) & (sub.scope == scope) & (sub.metric == "latency")]
        return PENDING if r.empty else f"{ms(float(r.p50_ms.iloc[0]))} / {ms(float(r.p95_ms.iloc[0]))}"

    def dropped(conc: int) -> str:
        r = sub[(sub.concurrency == conc) & (sub.metric == "windows_dropped")]
        return PENDING if r.empty else str(int(r.value.iloc[0]))

    body: list[list[str] | str] = [[str(c), lat(c, "L1"), lat(c, "L2"), lat(c, "L3"), dropped(c)] for c in concs]
    body = body or [[PENDING] * 5]
    return tabular("ccccc", ["Calls", "L1 p50/p95", "L2 p50/p95", "L3 p50/p95", "Dropped"], body)


TABLES: dict[str, Callable[[pd.DataFrame], str]] = {
    "la19": table_la19,
    "asv5": table_asv5,
    "codecs": table_codecs,
    "attacks": table_attacks,
    "fresh": table_fresh,
    "serving": table_serving,
}


def render_macros(m: dict[str, str]) -> str:
    head = "% Generated by `python -m callerid.report.paper` from results/results.csv and results/raw; do not edit.\n"
    return head + "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in m.items())


def generate(results: Path, raw: Path, out: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Writes out/macros.tex and out/table_<name>.tex; returns (macros, tables)."""
    df = load(results)
    m = macros(df, raw)
    tables = {name: fn(df) for name, fn in TABLES.items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "macros.tex").write_text(render_macros(m))
    for name, body in tables.items():
        (out / f"table_{name}.tex").write_text("% Generated by callerid.report.paper; do not edit.\n" + body)
    return m, tables


def check(paper: Path, m: dict[str, str]) -> list[str]:
    """Static checks that stand in for a TeX run where none is installed: every generated-looking macro in
    main.tex is defined, every \\input exists, every \\cite key is in refs.bib, environments are balanced."""
    tex = re.sub(r"(?<!\\)%.*", "", (paper / "main.tex").read_text())
    problems = [f"undefined generated macro \\{n}" for n in sorted(set(re.findall(r"\\([A-Za-z]+)", tex)))
                if n.startswith(GENERATED_PREFIXES) and n not in m]
    for name in re.findall(r"\\input\{([^}]+)\}", tex):
        if not (paper / (name if name.endswith(".tex") else f"{name}.tex")).is_file():
            problems.append(f"missing \\input file {name}")
    bib = (paper / "refs.bib").read_text()
    keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    for group in re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex + "".join(
            p.read_text() for p in sorted((paper / "generated").glob("table_*.tex")))):
        problems += [f"unknown cite key {k.strip()}" for k in group.split(",") if k.strip() not in keys]
    begins, ends = re.findall(r"\\begin\{([^}]+)\}", tex), re.findall(r"\\end\{([^}]+)\}", tex)
    if sorted(begins) != sorted(ends):
        problems.append(f"unbalanced environments: {sorted(begins)} vs {sorted(ends)}")
    if tex.count("{") != tex.count("}"):
        problems.append(f"unbalanced braces: {tex.count('{')} open, {tex.count('}')} close")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "results.csv")
    ap.add_argument("--raw", type=Path, default=ROOT / "results" / "raw")
    ap.add_argument("--paper", type=Path, default=ROOT / "paper")
    ap.add_argument("--check", action="store_true", help="also run the static checks on paper/main.tex")
    args = ap.parse_args()
    m, tables = generate(args.results, args.raw, args.paper / "generated")
    pending = sum(v == PENDING for v in m.values())
    print(f"wrote {len(m)} macros ({pending} pending) and {len(tables)} tables to {args.paper / 'generated'}")
    if args.check:
        problems = check(args.paper, m)
        for p in problems:
            print("check:", p)
        if problems:
            raise SystemExit(1)
        print("check: main.tex ok")


if __name__ == "__main__":
    main()
