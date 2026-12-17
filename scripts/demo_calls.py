"""Drive the live dashboard: N paced calls against a running service, some staying genuine, the rest switching to
spoof audio mid-call so an alert fires on screen.

Two audio sources:

* Files (``--spoof-dir``, plus ``--audio-dir`` for the bona fide part): spliced by
  ``callerid.bench.replay_client.build_calls`` and sent as Twilio media over ``/ws/twilio`` by its ``run_call``,
  i.e. the real 8 kHz phone path. Use this with a real model (``--checkpoint`` or ``--onnx``).
* Stand-in (the default, no ``--spoof-dir``): for the ``--dummy`` runner, whose spectral-flatness heuristic finds any
  8 kHz telephone audio spoof-like (nothing lives above 4 kHz). Bona fide is amplitude-modulated broadband noise and
  spoof is ``synthetic_call``'s harmonic speech-like signal, both 16 kHz over ``/ws/pcm``. It exercises the
  service and the dashboard, not a detector.

Every spoofed call starts its spoof ``--onset-step`` seconds later than the previous one, and call starts are
``--stagger`` seconds apart, so alerts fire one at a time.

Usage::

    python -m callerid.serve.app --dummy --port 8765
    python scripts/demo_calls.py --server http://127.0.0.1:8765 --calls 3 --genuine 1
    # then open http://127.0.0.1:8765/dashboard
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from callerid.bench import audio  # noqa: E402
from callerid.bench.replay_client import build_calls, fetch_health, run_call, splice_call, time_to_detection  # noqa: E402

PCM_RATE = 16_000
CHUNK_S = 0.1


@dataclass(frozen=True)
class DemoCall:
    name: str
    wave: np.ndarray
    rate: int
    spoof_at_s: float | None


def standin_call(duration_s: float, spoof_at_s: float | None, seed: int) -> np.ndarray:
    """16 kHz stand-in for the dummy runner: modulated broadband noise, then harmonic audio from ``spoof_at_s``."""
    rng = np.random.default_rng(seed)
    n = round(duration_s * PCM_RATE)
    t = np.arange(n) / PCM_RATE
    bona = rng.standard_normal(n) * 0.1 * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2.5, 4.0) * t) ** 2)
    if spoof_at_s is None:
        return bona.astype(np.float32)
    spoof = audio.synthetic_call(duration_s - spoof_at_s, seed=seed, sample_rate=PCM_RATE)
    return splice_call(bona, spoof, spoof_at_s, sample_rate=PCM_RATE, duration_s=duration_s)


def onsets(args: argparse.Namespace) -> list[float | None]:
    """Spoof onset per call (None = genuine throughout): spoofed calls first, genuine ones after."""
    n_spoof = args.calls - args.genuine
    return [args.spoof_at + k * args.onset_step for k in range(n_spoof)] + [None] * args.genuine


def file_call(args: argparse.Namespace, i: int, onset: float | None) -> np.ndarray:
    """8 kHz call from files through replay_client, one call at a time so each gets its own onset."""
    if onset is not None:
        one = argparse.Namespace(spoof_dir=args.spoof_dir, audio_dir=args.audio_dir, calls=1, spoof_at=onset,
                                 duration=args.duration, seed=args.seed + i)
        return build_calls(one)[0]
    if not args.audio_dir:
        return audio.synthetic_call(args.duration, seed=args.seed + i)
    rng = np.random.default_rng(args.seed + i)
    return audio.load_call_audio(audio.list_audio_files(Path(args.audio_dir)), args.duration, rng)


def plan(args: argparse.Namespace, transport: str) -> list[DemoCall]:
    calls = []
    for i, onset in enumerate(onsets(args)):
        if args.spoof_dir:
            wave, rate = file_call(args, i, onset), audio.PHONE_RATE
            if transport == "pcm":
                wave, rate = resample_poly(wave, PCM_RATE // rate, 1).astype(np.float32), PCM_RATE
        else:
            wave, rate = standin_call(args.duration, onset, args.seed + i), PCM_RATE
        calls.append(DemoCall(f"demo-call-{i + 1}", wave, rate, onset))
    return calls


def ws_base(server: str) -> str:
    parts = urlsplit(server)
    scheme = {"http": "ws", "https": "wss"}.get(parts.scheme, parts.scheme)
    return urlunsplit((scheme, parts.netloc, "", "", ""))


def _show(name: str, result: dict) -> None:
    print(f"{name:<14} t={result['window_end_ms'] / 1000:6.1f}s p_syn={result['p_synthetic']:.3f} "
          f"ema={result['p_ema']:.3f} {result['decision']:<16} alert={result['alert']}", flush=True)


async def run_pcm_call(base: str, call: DemoCall, t_start: float, live: bool) -> list[dict]:
    """Stream ``call`` to /ws/pcm as s16le in 100 ms chunks on an absolute schedule; return the results."""
    from websockets.asyncio.client import connect

    loop = asyncio.get_running_loop()
    pcm = (np.clip(call.wave, -1.0, 1.0) * 32767).astype("<i2")
    chunk = round(CHUNK_S * PCM_RATE)
    results: list[dict] = []

    async def receive(ws) -> None:
        async for raw in ws:
            results.append(json.loads(raw))
            if live:
                _show(call.name, results[-1])

    async with connect(f"{base}/ws/pcm?stream_id={quote(call.name)}", max_queue=None, ping_interval=None) as ws:
        receiver = asyncio.create_task(receive(ws))
        for k, i in enumerate(range(0, len(pcm), chunk)):
            delay = t_start + k * CHUNK_S - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            await ws.send(pcm[i:i + chunk].tobytes())
        await ws.send("stop")
        try:
            await asyncio.wait_for(receiver, timeout=5.0)
        except TimeoutError:
            print(f"{call.name}: server did not close within 5 s of stop", file=sys.stderr)
    return results


async def run_twilio_call(base: str, index: int, call: DemoCall, t_start: float, live: bool) -> list[dict]:
    stats = await run_call(f"{base}/ws/twilio", index, call.wave, t_start, warmup_s=0.0, live=live)
    return stats.results


def report(calls: list[DemoCall], results: list[list[dict]]) -> list[dict]:
    rows = []
    for call, res in zip(calls, results, strict=True):
        onset_ms = None if call.spoof_at_s is None else call.spoof_at_s * 1000.0
        first = next((r["window_end_ms"] for r in sorted(res, key=lambda r: r["window_end_ms"]) if r["alert"]), None)
        row = {"call": call.name, "spoof_at_s": call.spoof_at_s, "windows": len(res),
               "first_alert_s": None if first is None else first / 1000.0}
        if onset_ms is not None:
            ttd = time_to_detection(res, onset_ms)
            row["alert_after_onset_ms"] = ttd["first_alert_ms"]
            row["false_alerts_before_onset"] = ttd["false_alerts_before_onset"]
        rows.append(row)
    return rows


async def main_async(args: argparse.Namespace) -> list[dict]:
    base = ws_base(args.server)
    health = await fetch_health(base)
    if health is None:
        raise SystemExit(f"no service answering {args.server}/healthz; start it with: "
                         f"python -m callerid.serve.app --dummy --port {urlsplit(args.server).port or 8000}")
    transport = args.transport if args.transport != "auto" else ("twilio" if args.spoof_dir else "pcm")
    if transport == "twilio" and str(health.get("model", "")).startswith("dummy@"):
        print("warning: the dummy runner scores every 8 kHz call spoof-like; drop --spoof-dir or use --transport pcm",
              file=sys.stderr)
    calls = plan(args, transport)
    print(f"{len(calls)} calls to {args.server} ({health['model']}) over /ws/{transport}; "
          f"dashboard: {args.server.rstrip('/')}/dashboard", flush=True)
    loop = asyncio.get_running_loop()
    t0 = loop.time() + 0.5
    if transport == "pcm":
        jobs = [run_pcm_call(base, c, t0 + i * args.stagger, args.print) for i, c in enumerate(calls)]
    else:
        jobs = [run_twilio_call(base, i, c, t0 + i * args.stagger, args.print) for i, c in enumerate(calls)]
    return report(calls, list(await asyncio.gather(*jobs)))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="replay demo calls so the /dashboard shows alerts firing")
    p.add_argument("--server", default="http://127.0.0.1:8765", help="service base URL")
    p.add_argument("--calls", type=int, default=3)
    p.add_argument("--genuine", type=int, default=1, help="how many of the calls stay bona fide throughout")
    p.add_argument("--duration", type=float, default=40.0, help="seconds of audio per call")
    p.add_argument("--spoof-at", type=float, default=12.0, help="spoof onset of the first spoofed call, seconds")
    p.add_argument("--onset-step", type=float, default=6.0, help="each further spoofed call switches this much later")
    p.add_argument("--stagger", type=float, default=3.0, help="seconds between call starts")
    p.add_argument("--audio-dir", help="bona fide wav/flac files (file mode)")
    p.add_argument("--spoof-dir", help="spoof wav/flac files; selects file mode")
    p.add_argument("--transport", choices=["auto", "twilio", "pcm"], default="auto",
                   help="auto: twilio in file mode, pcm for the stand-in audio")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--print", action="store_true", help="print every result as it arrives")
    args = p.parse_args(argv)
    if not 0 <= args.genuine <= args.calls:
        raise SystemExit("--genuine must lie between 0 and --calls")
    last_onset = args.spoof_at + max(0, args.calls - args.genuine - 1) * args.onset_step
    if args.calls > args.genuine and not 0.0 < args.spoof_at <= last_onset < args.duration:
        raise SystemExit("every spoof onset (--spoof-at + k * --onset-step) must lie inside --duration")
    print(json.dumps(asyncio.run(main_async(args)), indent=2))


if __name__ == "__main__":
    main()
