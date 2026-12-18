"""Per-call results.csv rows from a live Twilio test recorded off the service's ``/ws/results`` side channel.

The recorder appends every result message (one per scored 4 s window) and every ``{"event": "summary"}`` message to a
JSONL file; nothing but scores is kept. Calls are grouped by ``stream_id`` and labelled from the ``call_id`` custom
parameter the TwiML sets: ``live-*`` is the owner's own voice (bona fide), ``synth-<voice>`` is a stock text-to-speech
voice played into the call (spoof, attack = ``<voice>``); anything else is kept but marked unlabelled. No voice is
cloned: the synthetic calls use the providers' stock voices.

Rows: ``eval_set=live_twilio``, ``subset=call``, ``condition=<call_id>``, one row per metric (windows scored, max EMA,
whether and when the two-window alert fired, median and max per-window p(synthetic), fraction of windows decided
``likely_synthetic``, median inference latency).

    python -m callerid.bench.live_calls results/raw/live_twilio_<stamp>.jsonl --run <run>_onnx_int8 [--dry-run]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from callerid.bench.to_results import git_sha
from callerid.report.results import append_rows

ROOT = Path(__file__).resolve().parents[2]


def label(call_id: str) -> tuple[str, str]:
    """``(key, attack)`` for a call id: bona fide own voice, a named stock TTS voice, or unlabelled."""
    if call_id.startswith("live-"):
        return "bonafide", "-"
    if call_id.startswith("synth-"):
        return "spoof", call_id.removeprefix("synth-")
    return "unlabelled", "-"


def read_calls(lines: list[str]) -> dict[str, dict]:
    """Results grouped by stream, in window order, with the call id and the summary if the call ended."""
    calls: dict[str, dict] = defaultdict(lambda: {"results": [], "summary": None, "call_id": ""})
    for line in lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        call = calls[rec["stream_id"]]
        call["call_id"] = call["call_id"] or (rec.get("custom") or {}).get("call_id", "")
        if rec.get("event") == "summary":
            call["summary"] = rec
        elif "p_synthetic" in rec:
            call["results"].append(rec)
    for call in calls.values():
        call["results"].sort(key=lambda r: r["window_end_ms"])
    return dict(calls)


def call_metrics(call: dict) -> dict[str, float]:
    res = call["results"]
    if not res:
        return {}
    p = [r["p_synthetic"] for r in res]
    first = next((r["window_end_ms"] for r in res if r["alert"]), None)
    return {
        "windows": float(len(res)),
        "max_p_ema": max(r["p_ema"] for r in res),
        "alert_fired": float(first is not None),
        "first_alert_s": first / 1000.0 if first is not None else float("nan"),
        "median_p_synthetic": median(p),
        "max_p_synthetic": max(p),
        "frac_likely_synthetic": sum(r["decision"] == "likely_synthetic" for r in res) / len(res),
        "inference_ms_p50": median(r["latency_ms"]["inference"] for r in res),
    }


def live_rows(calls: dict[str, dict], run: str, commit: str) -> list[dict]:
    rows = []
    for stream_id, call in calls.items():
        metrics = call_metrics(call)
        if not metrics:
            continue
        key, attack = label(call["call_id"])
        model = call["results"][0].get("model", "")
        base = {
            "run": run,
            "model": model,
            "eval_set": "live_twilio",
            "subset": "call",
            "condition": call["call_id"] or stream_id,
            "attack": attack,
            "commit": commit,
            "n_bona": int(key == "bonafide"),
            "n_spoof": int(key == "spoof"),
            "notes": f"{key}; stream {stream_id}; real carrier call into the service over a public tunnel",
        }
        for metric, value in metrics.items():
            if value == value:  # first_alert_s is NaN when no alert fired; leave the row out
                rows.append({**base, "metric": metric, "value": value})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", type=Path)
    ap.add_argument("--run", required=True, help="run name for the rows, e.g. <run>_onnx_int8 for the CPU service")
    ap.add_argument("--results", default=str(ROOT / "results" / "results.csv"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    calls = read_calls(args.jsonl.read_text().splitlines())
    rows = live_rows(calls, args.run, git_sha())
    for cid in sorted({c["call_id"] for c in calls.values()}):
        m = [call_metrics(c) for c in calls.values() if c["call_id"] == cid]
        print(cid, label(cid)[0], [{k: round(v, 3) for k, v in x.items()} for x in m])
    if not args.dry_run:
        append_rows(args.results, rows)
        print(f"appended {len(rows)} rows from {len(calls)} calls to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
