"""Time to detection at scale: spliced phone calls streamed offline through the service's own scoring path.

``replay_client --spoof-dir`` measures time to detection over a live WebSocket, paced in real time, so a few
hundred calls take hours. This module builds the calls from an evaluation protocol and pushes them through
``callerid.serve.app.InferenceService`` in process: the same ``StreamWindower`` (4 s window, 1 s hop, silence
gate, 8 -> 16 kHz), the same calibration, EMA and ``alert_windows``-consecutive-window alert rule, with the
asyncio inference loop replaced by a synchronous drain. Only the clock differs, and nothing in the alert rule
reads the clock, so the alerts are the ones the service would send.

Calls:

* spoof calls: ``bona_s`` seconds of bona fide speech from one speaker (protocol speaker ids where given,
  otherwise any bona fide utterances), then ``spoof_s`` seconds of one spoofing attack that is absent from the
  training protocol, from the same (target) speaker when the protocol has such utterances;
* bona fide calls: ``bona_s + spoof_s`` seconds of one speaker's bona fide speech.

Everything is resampled to 8 kHz and passed through G.711 mu-law (the service's own decoder) before
streaming. Reported: median and p90 seconds of spoofed speech before the first alert (over detected calls,
counted from the onset to the end of the alerting window), the fraction of spoof calls never alerted, and
the fraction of bona fide calls with any alert, each with a percentile-bootstrap CI over calls
(``callerid.eval.bootstrap``, spoof and bona fide calls resampled as separate strata). A spoof call that was
already alerting on its bona fide part still counts from the onset; how many did so is reported alongside
(``spoof_calls_alerted_before_onset``), so a detector that alerts on everything cannot look fast unnoticed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from callerid.eval.bootstrap import bootstrap_ci
from callerid.serve.app import InferenceService, ServeConfig, build_runner
from callerid.serve.model_runner import ModelRunner
from callerid.serve.stream import mulaw_to_float

from .audio import PHONE_RATE, mulaw_encode, to_phone_rate
from .replay_client import splice_call, time_to_detection

POOL_CAP = 64  # utterances kept per call plan; far more than 40 s of ASVspoof speech needs
NO_SPEAKER = {"", "-", "nan", "None"}

Loader = Callable[[str], np.ndarray]


@dataclass(frozen=True)
class CallPlan:
    """What one call is made of. ``*_pool`` are shuffled candidate paths, used in order and cycled if short."""

    call_id: str
    kind: str  # "spoof" or "bonafide"
    speaker: str
    attack: str | None
    bona_pool: tuple[str, ...]
    spoof_pool: tuple[str, ...] = ()


def unseen_attacks(eval_df: pd.DataFrame, train_dfs: Sequence[pd.DataFrame]) -> list[str]:
    """Spoof attack labels of ``eval_df`` that no training protocol of the same dataset contains.

    Attack ids are only comparable within a dataset (ASVspoof 2019 A01 and ASVspoof 5 A01 are different
    systems), so training protocols of another dataset rule nothing out.
    """
    datasets = set(eval_df["dataset"]) if "dataset" in eval_df else set()
    seen: set[str] = set()
    for t in train_dfs:
        if "dataset" not in t or not datasets or set(t["dataset"]) & datasets:
            seen |= set(t.loc[t["label"] == 0, "attack"])
    return sorted(set(eval_df.loc[eval_df["label"] == 0, "attack"]) - seen)


def _speakers(df: pd.DataFrame) -> pd.Series:
    """Speaker id per row, or one shared id when the protocol carries none."""
    spk = df["speaker"].astype(str) if "speaker" in df else pd.Series("-", index=df.index)
    return spk if not spk.isin(NO_SPEAKER).all() else pd.Series("-", index=df.index)


def _pool(paths: Sequence[str], rng: np.random.Generator) -> tuple[str, ...]:
    order = rng.permutation(len(paths))[:POOL_CAP]
    return tuple(paths[i] for i in order)


def plan_calls(df: pd.DataFrame, attacks: Sequence[str], n_spoof: int, n_bona: int, seed: int = 0) -> list[CallPlan]:
    """``n_spoof`` spliced calls cycling through ``attacks`` in order, then ``n_bona`` all-bona-fide calls."""
    rng = np.random.default_rng(seed)
    spk = _speakers(df)
    bona = df[df["label"] == 1]
    bona_by_spk = {s: list(g["path"]) for s, g in bona.groupby(spk[bona.index], sort=True)}
    if not bona_by_spk:
        raise ValueError("no bona fide utterances to build calls from")
    speakers = sorted(bona_by_spk)
    plans = []
    if n_spoof and not attacks:
        raise ValueError("no unseen attacks to build spoof calls from")
    for i in range(n_spoof):
        attack = attacks[i % len(attacks)]
        rows = df[(df["label"] == 0) & (df["attack"] == attack)]
        own = [s for s in sorted(set(spk[rows.index])) if s in bona_by_spk and s != "-"]
        speaker = str(rng.choice(own)) if own else str(rng.choice(speakers))
        spoof_paths = list(rows.loc[spk[rows.index] == speaker, "path"]) if own else list(rows["path"])
        plans.append(
            CallPlan(
                f"spoof{i:04d}", "spoof", speaker, attack, _pool(bona_by_spk[speaker], rng), _pool(spoof_paths, rng)
            )
        )
    for i in range(n_bona):
        speaker = str(rng.choice(speakers))
        plans.append(CallPlan(f"bona{i:04d}", "bonafide", speaker, None, _pool(bona_by_spk[speaker], rng)))
    return plans


def concat_to(paths: Sequence[str], duration_s: float, load: Loader) -> tuple[np.ndarray, list[str]]:
    """8 kHz audio of ``paths`` back to back (cycling) cut to ``duration_s``, and the paths actually used."""
    target = round(duration_s * PHONE_RATE)
    parts, used, total = [], [], 0
    while total < target:
        path = paths[len(used) % len(paths)]
        x = load(path)
        if len(x) == 0:
            raise ValueError(f"{path}: empty audio")
        parts.append(x)
        used.append(path)
        total += len(x)
    return np.concatenate(parts)[:target].astype(np.float32), used


def phone_channel(x8k: np.ndarray) -> np.ndarray:
    """G.711 mu-law encode, then the service's decoder: exactly what a Twilio media stream delivers."""
    return mulaw_to_float(mulaw_encode(x8k))


def load_phone_rate(path: str) -> np.ndarray:
    from callerid.data.dataset import SAMPLE_RATE, read_wave

    return to_phone_rate(read_wave(path), SAMPLE_RATE)


def render_call(
    plan: CallPlan, bona_s: float, spoof_s: float, load: Loader = load_phone_rate
) -> tuple[np.ndarray, dict]:
    """The call's 8 kHz audio after the phone channel, and which utterances went into it."""
    if plan.kind == "spoof":
        bona, used_bona = concat_to(plan.bona_pool, bona_s, load)
        spoof, used_spoof = concat_to(plan.spoof_pool, spoof_s, load)
        x = splice_call(bona, spoof, bona_s, duration_s=bona_s + spoof_s)
    else:
        x, used_bona = concat_to(plan.bona_pool, bona_s + spoof_s, load)
        used_spoof = []
    return phone_channel(x), {
        "bona_utts": [Path(p).stem for p in used_bona],
        "spoof_utts": [Path(p).stem for p in used_spoof],
    }


def offline_service(runner: ModelRunner, cfg: ServeConfig | None = None) -> InferenceService:
    """The service with an unbounded queue: whole calls are queued before scoring, and none may be evicted."""
    return InferenceService(runner, replace(cfg or ServeConfig(), queue_bound=sys.maxsize, webhook_url=None))


def _drain(service: InferenceService) -> None:
    """Synchronous twin of ``InferenceService._run``: micro-batches of ``max_batch``, delivered in queue order."""
    while not service.queue.empty():
        items = service._take_batch(service.queue.get_nowait())
        if not items:
            continue
        scores = service.runner.score(np.stack([item.window.wave for item in items]))
        for item, score in zip(items, scores, strict=True):
            service._deliver(item, float(score), 0.0)


def stream_calls(
    service: InferenceService, calls: Sequence[np.ndarray], sample_rate: int = PHONE_RATE, prefix: str = "ttd"
) -> list[list[dict]]:
    """Result messages per call, in window order, exactly as the service would emit them."""
    streams = [service.open_stream(f"{prefix}-{i}", sample_rate) for i in range(len(calls))]
    for stream, x in zip(streams, calls, strict=True):
        service.ingest(stream, x, time.perf_counter())
    _drain(service)
    out = []
    for stream in streams:
        service.close_stream(stream)
        results = []
        while not stream.outbox.empty():
            results.append(stream.outbox.get_nowait()[1])
        out.append(results)
    return out


def call_record(plan: CallPlan, results: list[dict], onset_s: float) -> dict:
    """Per-call outcome. Spoof calls: ``ttd_s`` from the onset (None if never alerted). Bona fide: any alert."""
    rec = {
        "call_id": plan.call_id,
        "kind": plan.kind,
        "speaker": plan.speaker,
        "attack": plan.attack,
        "windows": len(results),
        "alert_windows": sum(1 for r in results if r["alert"]),
    }
    if plan.kind == "spoof":
        d = time_to_detection(results, onset_s * 1000.0)
        rec["ttd_s"] = None if d["first_alert_ms"] is None else d["first_alert_ms"] / 1000.0
        rec["alerts_before_onset"] = d["false_alerts_before_onset"]
    else:
        first = next((r["window_end_ms"] for r in results if r["alert"]), None)
        rec["false_alert"] = first is not None
        rec["first_alert_s"] = None if first is None else first / 1000.0
    return rec


def _detected_quantile(q: float) -> Callable[[np.ndarray, np.ndarray], float]:
    def metric(ttd: np.ndarray, _fa: np.ndarray) -> float:
        hit = ttd[np.isfinite(ttd)]
        return float(np.percentile(hit, q)) if hit.size else float("nan")

    return metric


def _never_detected(ttd: np.ndarray, _fa: np.ndarray) -> float:
    return float(np.mean(~np.isfinite(ttd)))


def _false_alert_rate(_ttd: np.ndarray, fa: np.ndarray) -> float:
    return float(np.mean(fa))


def _num(v: float) -> float | None:
    return None if not np.isfinite(v) else round(float(v), 4)


def summarise(records: Sequence[dict], n_boot: int = 1000, seed: int = 0) -> dict:
    """Headline numbers with bootstrap CIs; spoof and bona fide calls are the two resampling strata."""
    spoof = [r for r in records if r["kind"] == "spoof"]
    bona = [r for r in records if r["kind"] == "bonafide"]
    if not spoof or not bona:
        raise ValueError("need at least one spoof call and one bona fide call")
    ttd = np.array([np.inf if r["ttd_s"] is None else r["ttd_s"] for r in spoof], dtype=np.float64)
    fa = np.array([float(r["false_alert"]) for r in bona])
    metrics = {
        "median": _detected_quantile(50),
        "p90": _detected_quantile(90),
        "never_detected": _never_detected,
        "false_alert_rate": _false_alert_rate,
    }
    out = {}
    for name, fn in metrics.items():
        ci = bootstrap_ci(ttd, fa, fn, n=n_boot, seed=seed) if n_boot else (float("nan"), float("nan"))
        out[name] = {"value": _num(fn(ttd, fa)), "ci": [_num(ci[0]), _num(ci[1])]}
    by_attack = {}
    for attack in sorted({r["attack"] for r in spoof}):
        t = np.array([np.inf if r["ttd_s"] is None else r["ttd_s"] for r in spoof if r["attack"] == attack])
        hit = t[np.isfinite(t)]
        by_attack[attack] = {
            "calls": int(t.size),
            "never_detected": _num(float(np.mean(~np.isfinite(t)))),
            "median_s": _num(float(np.median(hit))) if hit.size else None,
        }
    return {
        "time_to_alert_s": {
            "over": "detected spoof calls",
            "n_detected": int(np.isfinite(ttd).sum()),
            "median": out["median"],
            "p90": out["p90"],
        },
        "never_detected": out["never_detected"],
        "false_alert_rate": {**out["false_alert_rate"], "over": "bona fide calls with any alert"},
        "spoof_calls_alerted_before_onset": sum(1 for r in spoof if r["alerts_before_onset"]),
        "n_spoof_calls": len(spoof),
        "n_bona_calls": len(bona),
        "n_boot": n_boot,
        "by_attack": by_attack,
    }


def run_ttd(
    plans: Sequence[CallPlan],
    runner: ModelRunner,
    bona_s: float,
    spoof_s: float,
    load: Loader = load_phone_rate,
    serve_cfg: ServeConfig | None = None,
    chunk: int = 16,
    progress: bool = False,
) -> list[dict]:
    """Render and stream ``chunk`` calls at a time (bounded memory; windows batch across those calls)."""
    service = offline_service(runner, serve_cfg)
    records = []
    t0 = time.perf_counter()
    for start in range(0, len(plans), chunk):
        group = plans[start : start + chunk]
        rendered = [render_call(p, bona_s, spoof_s, load) for p in group]
        results = stream_calls(service, [x for x, _ in rendered], prefix=f"ttd{start}")
        for plan, (_, used), res in zip(group, rendered, results, strict=True):
            records.append({**call_record(plan, res, bona_s), **used})
        if progress:
            print(f"  {len(records)}/{len(plans)} calls, {time.perf_counter() - t0:.0f} s", flush=True)
    return records


def main(argv: list[str] | None = None) -> None:
    from callerid.config import load_config, run_dirs
    from callerid.data.mix import train_set_specs
    from callerid.data.protocols import load_protocol

    p = argparse.ArgumentParser(description="offline time-to-detection over spliced eval calls")
    p.add_argument("--config", required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", help="torch checkpoint (default checkpoints/<run>/best.pt)")
    source.add_argument("--onnx", help="ONNX file from scripts/export_onnx.py")
    source.add_argument("--dummy", action="store_true", help="spectral-flatness stand-in runner (pipeline check)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-batch", type=int, default=ServeConfig.max_batch)
    p.add_argument("--dataset", help="eval protocol (default: the config's first eval set)")
    p.add_argument("--split", default="eval")
    p.add_argument("--spoof-calls", type=int, default=200)
    p.add_argument("--bona-calls", type=int, default=200)
    p.add_argument("--bona-s", type=float, default=20.0, help="bona fide seconds before the spoof onset")
    p.add_argument("--spoof-s", type=float, default=20.0, help="spoof seconds after the onset")
    p.add_argument("--chunk", type=int, default=16, help="calls rendered and streamed together")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="default results/raw/ttd_<run>.json (ttd_<run>_dummy.json with --dummy)")
    args = p.parse_args(argv)
    if args.spoof_calls < 1 or args.bona_calls < 1:
        raise SystemExit("--spoof-calls and --bona-calls must both be positive")

    cfg = load_config(args.config)
    dirs = run_dirs(cfg)
    if not (args.dummy or args.onnx or args.checkpoint):
        args.checkpoint = str(dirs["checkpoints"] / "best.pt")
    dataset = args.dataset or cfg["eval_sets"][0]["dataset"]
    df = load_protocol(dataset, args.split)
    # Attack ids are only comparable within one corpus (both number theirs from A01).
    specs = train_set_specs(cfg) if ("train" in cfg or "train_sets" in cfg) else []
    attacks = unseen_attacks(df, [load_protocol(s.dataset, s.split) for s in specs if s.dataset == dataset])
    print(f"{dataset}/{args.split}: unseen attacks {', '.join(attacks) or 'none'}")
    plans = plan_calls(df, attacks, args.spoof_calls, args.bona_calls, args.seed)

    runner = build_runner(args)
    serve_cfg = ServeConfig(max_batch=args.max_batch)
    t0 = time.perf_counter()
    records = run_ttd(plans, runner, args.bona_s, args.spoof_s, serve_cfg=serve_cfg, chunk=args.chunk, progress=True)
    report = {
        "run": cfg["run"],
        "model": runner.name,
        "eval_set": f"{dataset}_{args.split}",
        "unseen_attacks": attacks,
        "speaker_ids": bool((_speakers(df) != "-").any()),
        "bona_s": args.bona_s,
        "spoof_s": args.spoof_s,
        "channel": "8 kHz G.711 mu-law",
        "serve": {
            **{
                k: v
                for k, v in asdict(serve_cfg).items()
                if k in ("window_s", "hop_s", "silence_rms", "ema_alpha", "alert_windows", "max_batch")
            },
            "calibration": list(runner.calibration),
            "thresholds": dict(runner.thresholds),
        },
        "seed": args.seed,
        **summarise(records, args.n_boot, args.seed),
        "wall_s": round(time.perf_counter() - t0, 1),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "calls": records,
    }
    default = f"ttd_{cfg['run']}{'_dummy' if args.dummy else ''}.json"
    out = Path(args.out) if args.out else dirs["results"] / "raw" / default
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    head = {k: report[k] for k in ("model", "time_to_alert_s", "never_detected", "false_alert_rate")}
    print(json.dumps(head, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
