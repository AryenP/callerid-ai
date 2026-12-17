"""Replay N concurrent phone calls against /ws/twilio and measure end-to-end latency.

Each call sends Twilio-format media messages of 20 ms mu-law frames, paced on an absolute schedule
(frame k goes out at ``t0 + k * 0.020`` on ``loop.time()``, so lateness never accumulates). Per scored
window the client records

* L3: time from sending the frame that completes the window to receiving its result,
* L2: the server's ``latency_ms.server`` (frame arrival -> result sent),
* L1: the server's ``latency_ms.inference`` (runner time for the batch the window rode in).

Windows ending inside the first ``--warmup`` seconds are discarded from the statistics.
"""
from __future__ import annotations

import argparse
import asyncio
import bisect
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np

from callerid.serve import twilio

from . import audio

FRAME_S = audio.FRAME_MS / 1000.0


@dataclass
class CallStats:
    call: int
    stream_sid: str
    frames_sent: int = 0
    late_ms: list[float] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)


def percentiles(values: list[float] | np.ndarray) -> dict[str, float | None]:
    if len(values) == 0:
        return {"p50": None, "p95": None, "p99": None, "max": None, "n": 0}
    v = np.asarray(values, dtype=np.float64)
    return {"p50": round(float(np.percentile(v, 50)), 2), "p95": round(float(np.percentile(v, 95)), 2),
            "p99": round(float(np.percentile(v, 99)), 2), "max": round(float(v.max()), 2), "n": int(v.size)}


async def run_call(url: str, call: int, wave8k: np.ndarray, t_start: float, warmup_s: float,
                   live: bool) -> CallStats:
    from websockets.asyncio.client import connect

    loop = asyncio.get_running_loop()
    stream_sid = f"MZ{call:032x}"
    call_sid = f"CA{call:032x}"
    stats = CallStats(call, stream_sid)
    frames = list(audio.mulaw_frames(wave8k))
    sent_ms: list[int] = []
    sent_t: list[float] = []

    async def receive(ws) -> None:
        async for raw in ws:
            t_recv = loop.time()
            result = json.loads(raw)
            end_ms = result["window_end_ms"]
            k = bisect.bisect_left(sent_ms, end_ms)
            l3 = (t_recv - sent_t[k]) * 1000.0 if k < len(sent_t) else None
            row = {"window_end_ms": end_ms, "l3_ms": None if l3 is None else round(l3, 2),
                   "server_ms": result["latency_ms"]["server"], "inference_ms": result["latency_ms"]["inference"],
                   "p_synthetic": result["p_synthetic"], "decision": result["decision"], "alert": result["alert"],
                   "measured": end_ms > warmup_s * 1000.0}
            stats.results.append(row)
            if live:
                print(f"call {call:3d} t={end_ms / 1000:6.1f}s p_syn={result['p_synthetic']:.3f} "
                      f"{result['decision']:<16} alert={str(result['alert']):<5} L3={row['l3_ms']} ms "
                      f"server={row['server_ms']} ms inference={row['inference_ms']} ms", flush=True)

    async with connect(url, max_queue=None, ping_interval=None) as ws:
        seq = 1
        await ws.send(json.dumps(twilio.connected_message()))
        await ws.send(json.dumps(twilio.start_message(stream_sid, call_sid, seq)))
        receiver = asyncio.create_task(receive(ws))
        for k, payload in enumerate(frames):
            target = t_start + k * FRAME_S
            delay = target - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            now = loop.time()
            stats.late_ms.append((now - target) * 1000.0)
            seq += 1
            sent_ms.append((k + 1) * audio.FRAME_MS)
            sent_t.append(now)
            await ws.send(json.dumps(twilio.media_message(stream_sid, seq, k + 1, k * audio.FRAME_MS, payload)))
            stats.frames_sent += 1
        await asyncio.sleep(1.0)
        seq += 1
        await ws.send(json.dumps(twilio.stop_message(stream_sid, call_sid, seq)))
        try:
            await asyncio.wait_for(receiver, timeout=5.0)
        except TimeoutError:
            print(f"call {call}: server did not close within 5 s of stop", file=sys.stderr)
        except Exception as exc:
            print(f"call {call}: receive loop ended with {exc!r}", file=sys.stderr)
    return stats


def healthz_url(ws_url: str) -> str:
    parts = urlsplit(ws_url)
    scheme = {"ws": "http", "wss": "https"}.get(parts.scheme, parts.scheme)
    return urlunsplit((scheme, parts.netloc, "/healthz", "", ""))


async def fetch_health(ws_url: str) -> dict | None:
    try:
        import httpx

        async with httpx.AsyncClient(timeout=2.0) as client:
            return (await client.get(healthz_url(ws_url))).json()
    except Exception:
        return None


def build_calls(args: argparse.Namespace) -> list[np.ndarray]:
    if args.file:
        import soundfile as sf

        x, sr = sf.read(args.file, dtype="float32", always_2d=True)
        return [audio.to_phone_rate(x.mean(axis=1), sr)]
    if args.synthetic or not args.audio_dir:
        return [audio.synthetic_call(args.duration, seed=args.seed + i) for i in range(args.calls)]
    files = audio.list_audio_files(Path(args.audio_dir))
    if not files:
        raise SystemExit(f"no audio files under {args.audio_dir}")
    rng = np.random.default_rng(args.seed)
    return [audio.load_call_audio(files, args.duration, rng) for _ in range(args.calls)]


def summarise(args: argparse.Namespace, calls: list[CallStats], health_before: dict | None, health_after: dict | None,
              wall_s: float) -> dict:
    measured = [r for c in calls for r in c.results if r["measured"]]
    dropped = None
    if health_before and health_after:
        dropped = health_after["windows"]["dropped"] - health_before["windows"]["dropped"]
    late = np.concatenate([c.late_ms for c in calls]) if calls else np.zeros(0)
    return {
        "url": args.url,
        "calls": len(calls),
        "duration_s": args.duration if not args.file else None,
        "warmup_s": args.warmup,
        "wall_s": round(wall_s, 2),
        "model": health_after["model"] if health_after else None,
        "frames_sent": sum(c.frames_sent for c in calls),
        "windows_received": sum(len(c.results) for c in calls),
        "windows_measured": len(measured),
        "windows_dropped_server": dropped,
        "l3_ms": percentiles([r["l3_ms"] for r in measured if r["l3_ms"] is not None]),
        "l2_server_ms": percentiles([r["server_ms"] for r in measured]),
        "l1_inference_ms": percentiles([r["inference_ms"] for r in measured]),
        "pacing_late_ms": percentiles(late),
        "alerts": sum(1 for c in calls for r in c.results if r["alert"]),
        "health_after": health_after,
    }


async def main_async(args: argparse.Namespace) -> dict:
    waves = build_calls(args)
    loop = asyncio.get_running_loop()
    health_before = await fetch_health(args.url)
    t_wall = time.perf_counter()
    t0 = loop.time() + 0.5
    tasks = [run_call(args.url, i, w, t0 + i * args.stagger / max(1, len(waves)), args.warmup, args.print)
             for i, w in enumerate(waves)]
    calls = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t_wall
    health_after = await fetch_health(args.url)
    return summarise(args, list(calls), health_before, health_after, wall_s)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="replay phone calls against the callerid-ai service")
    p.add_argument("--url", default="ws://127.0.0.1:8000/ws/twilio")
    p.add_argument("--calls", type=int, default=1)
    p.add_argument("--duration", type=float, default=60.0, help="seconds of audio per call")
    p.add_argument("--warmup", type=float, default=10.0, help="discard windows ending before this many seconds")
    p.add_argument("--stagger", type=float, default=0.5, help="spread call starts over this many seconds")
    p.add_argument("--audio-dir", help="directory of wav/flac files concatenated into calls")
    p.add_argument("--synthetic", action="store_true", help="deterministic speech-like audio instead of files")
    p.add_argument("--file", help="single-call demo: stream this file once, print live scores, no warm-up discard")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--print", action="store_true", help="print every result as it arrives")
    p.add_argument("--out", help="write the JSON summary here (always printed to stdout)")
    args = p.parse_args(argv)
    if args.file:
        args.calls, args.warmup, args.print = 1, 0.0, True

    summary = asyncio.run(main_async(args))
    text = json.dumps(summary, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    print(text)
    if summary["windows_received"] == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
