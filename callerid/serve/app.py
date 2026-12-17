"""FastAPI streaming service: Twilio Media Streams or raw PCM in, one JSON result per 4 s window out.

Every connection feeds a StreamWindower; ready windows go through a single bounded queue to one inference
task that micro-batches up to ``max_batch`` windows per runner call. When the queue is full the newest
window evicts the oldest *queued* window of the same stream (never another stream's), so a slow consumer
only degrades its own temporal resolution.

Result JSON (DESIGN.md plus two documented extras)::

    {"stream_id", "window_end_ms", "score", "p_synthetic", "decision", "model",
     "latency_ms": {"inference", "server"}, "p_ema", "alert"}

``p_ema`` is an exponential moving average of ``p_synthetic`` over the stream's windows and ``alert`` is
the product recommendation: true once ``p_ema`` has been at or above the synthetic threshold for
``alert_windows`` (default 2) consecutive scored windows, which suppresses single-window flickers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from . import twilio
from .model_runner import DummyRunner, ModelRunner, calibrated_llr, decide, p_synthetic
from .stream import StreamWindower, Window, mulaw_to_float, pcm16_to_float

log = logging.getLogger("callerid.serve")


@dataclass(frozen=True)
class ServeConfig:
    window_s: float = 4.0
    hop_s: float = 1.0
    silence_rms: float = 1e-3
    queue_bound: int = 64
    max_batch: int = 16
    ema_alpha: float = 0.5
    alert_windows: int = 2
    drain_timeout_s: float = 2.0


@dataclass(eq=False)
class _Pending:
    stream: _Stream
    window: Window
    t_arrival: float
    dropped: bool = False


class _Stream:
    def __init__(self, stream_id: str, sample_rate: int, cfg: ServeConfig):
        self.id = stream_id
        self.windower = StreamWindower(sample_rate, cfg.window_s, cfg.hop_s, cfg.silence_rms)
        self.pending: deque[_Pending] = deque()
        self.outbox: asyncio.Queue[tuple[float, dict]] = asyncio.Queue()
        self.inflight = 0
        self.idle = asyncio.Event()
        self.idle.set()
        self.closed = False
        self.p_ema: float | None = None
        self.hot_windows = 0

    def track(self, delta: int) -> None:
        self.inflight += delta
        if self.inflight <= 0:
            self.idle.set()
        else:
            self.idle.clear()


class InferenceService:
    def __init__(self, runner: ModelRunner, cfg: ServeConfig):
        self.runner = runner
        self.cfg = cfg
        self.queue: asyncio.Queue[_Pending] = asyncio.Queue()
        self.queued = 0
        self.streams: dict[str, _Stream] = {}
        self.scored = self.dropped = self.silent = self.batches = 0
        self.started = time.time()
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="callerid-inference")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    def open_stream(self, stream_id: str, sample_rate: int) -> _Stream:
        stream = _Stream(stream_id, sample_rate, self.cfg)
        self.streams[stream_id] = stream
        return stream

    def close_stream(self, stream: _Stream) -> None:
        stream.closed = True
        self.streams.pop(stream.id, None)
        for item in stream.pending:
            if not item.dropped:
                item.dropped = True
                self.queued -= 1
        stream.pending.clear()
        stream.track(-stream.inflight)

    def ingest(self, stream: _Stream, audio: np.ndarray, t_arrival: float) -> None:
        silent_before = stream.windower.silent
        for window in stream.windower.push(audio):
            self._enqueue(_Pending(stream, window, t_arrival))
        self.silent += stream.windower.silent - silent_before

    def _enqueue(self, item: _Pending) -> None:
        if self.queued >= self.cfg.queue_bound:
            self.dropped += 1
            if not item.stream.pending:
                return
            victim = item.stream.pending.popleft()
            victim.dropped = True
            self.queued -= 1
            victim.stream.track(-1)
        item.stream.pending.append(item)
        item.stream.track(+1)
        self.queued += 1
        self.queue.put_nowait(item)

    def _take_batch(self, first: _Pending) -> list[_Pending]:
        batch = [first]
        while len(batch) < self.cfg.max_batch:
            try:
                batch.append(self.queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        live = []
        for item in batch:
            if item.dropped:
                continue
            self.queued -= 1
            if item.stream.pending and item.stream.pending[0] is item:
                item.stream.pending.popleft()
            else:
                item.stream.pending.remove(item)
            live.append(item)
        return live

    async def _run(self) -> None:
        while True:
            items = self._take_batch(await self.queue.get())
            if not items:
                continue
            waves = np.stack([item.window.wave for item in items])
            t0 = time.perf_counter()
            try:
                scores = await asyncio.to_thread(self.runner.score, waves)
            except Exception:
                log.exception("runner failed on a batch of %d; windows dropped", len(items))
                for item in items:
                    item.stream.track(-1)
                continue
            inference_ms = (time.perf_counter() - t0) * 1000.0
            self.batches += 1
            self.scored += len(items)
            for item, score in zip(items, scores, strict=True):
                self._deliver(item, float(score), inference_ms)

    def _deliver(self, item: _Pending, score: float, inference_ms: float) -> None:
        stream, cfg = item.stream, self.cfg
        p = float(p_synthetic(calibrated_llr(score, self.runner.calibration)))
        stream.p_ema = p if stream.p_ema is None else cfg.ema_alpha * p + (1.0 - cfg.ema_alpha) * stream.p_ema
        stream.hot_windows = stream.hot_windows + 1 if stream.p_ema >= self.runner.thresholds["synthetic"] else 0
        result = {
            "stream_id": stream.id,
            "window_end_ms": item.window.end_ms,
            "score": round(score, 4),
            "p_synthetic": round(p, 4),
            "decision": decide(p, self.runner.thresholds),
            "model": self.runner.name,
            "latency_ms": {"inference": round(inference_ms, 2), "server": None},
            "p_ema": round(stream.p_ema, 4),
            "alert": stream.hot_windows >= cfg.alert_windows,
        }
        stream.outbox.put_nowait((item.t_arrival, result))

    def health(self) -> dict:
        return {
            "status": "ok",
            "model": self.runner.name,
            "uptime_s": round(time.time() - self.started, 1),
            "streams": len(self.streams),
            "queue_depth": self.queued,
            "queue_bound": self.cfg.queue_bound,
            "batches": self.batches,
            "windows": {"scored": self.scored, "dropped": self.dropped, "silent": self.silent},
        }


async def _pump(ws: WebSocket, stream: _Stream) -> None:
    try:
        while True:
            t_arrival, result = await stream.outbox.get()
            result["latency_ms"]["server"] = round((time.perf_counter() - t_arrival) * 1000.0, 2)
            await ws.send_text(json.dumps(result))
            stream.track(-1)
    except Exception:
        stream.closed = True


async def _finish(service: InferenceService, stream: _Stream | None, pump: asyncio.Task | None,
                  ws: WebSocket | None = None) -> None:
    """Tear a stream down; with ``ws`` given the peer ended the call, so wait for its last results and close."""
    if ws is not None and stream is not None and not stream.closed:
        try:
            await asyncio.wait_for(stream.idle.wait(), service.cfg.drain_timeout_s)
        except TimeoutError:
            log.warning("stream %s: %d results still pending at close", stream.id, stream.inflight)
    if stream is not None:
        service.close_stream(stream)
    if pump is not None:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    if ws is not None:
        try:
            await ws.close()
        except Exception:
            pass


def create_app(runner: ModelRunner, cfg: ServeConfig | None = None) -> FastAPI:
    cfg = cfg or ServeConfig()
    service = InferenceService(runner, cfg)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await service.start()
        try:
            yield
        finally:
            await service.stop()

    app = FastAPI(title="callerid-ai", lifespan=lifespan)
    app.state.service = service

    @app.get("/healthz")
    async def healthz() -> dict:
        return service.health()

    @app.websocket("/ws/twilio")
    async def ws_twilio(ws: WebSocket) -> None:
        await ws.accept()
        stream: _Stream | None = None
        pump: asyncio.Task | None = None
        drain = False
        try:
            while True:
                message = await ws.receive()
                t_arrival = time.perf_counter()
                if message["type"] == "websocket.disconnect":
                    break
                text = message.get("text")
                if text is None:
                    continue
                try:
                    event = twilio.parse_message(text)
                except twilio.UnsupportedMediaFormat as exc:
                    log.warning("twilio stream rejected: %s", exc)
                    await ws.close(code=1003, reason=str(exc)[:120])
                    break
                except twilio.TwilioParseError as exc:
                    log.warning("twilio message ignored: %s", exc)
                    continue
                match event:
                    case twilio.Start():
                        if stream is not None:
                            await _finish(service, stream, pump)
                        stream = service.open_stream(event.stream_sid, event.media_format.sample_rate)
                        pump = asyncio.create_task(_pump(ws, stream))
                    case twilio.Media() if event.scored and stream is not None:
                        service.ingest(stream, mulaw_to_float(event.payload), t_arrival)
                    case twilio.Stop():
                        drain = True
                        break
                    case _:
                        pass
        except WebSocketDisconnect:
            pass
        finally:
            await _finish(service, stream, pump, ws if drain else None)

    @app.websocket("/ws/pcm")
    async def ws_pcm(ws: WebSocket) -> None:
        """Binary frames of s16le mono 16 kHz PCM, any frame size; a text frame ends the stream."""
        await ws.accept()
        stream = service.open_stream(ws.query_params.get("stream_id") or f"pcm-{uuid.uuid4().hex[:12]}", 16_000)
        pump = asyncio.create_task(_pump(ws, stream))
        drain = False
        try:
            while True:
                message = await ws.receive()
                t_arrival = time.perf_counter()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    service.ingest(stream, pcm16_to_float(message["bytes"]), t_arrival)
                elif message.get("text") is not None:
                    drain = True
                    break
        except WebSocketDisconnect:
            pass
        finally:
            await _finish(service, stream, pump, ws if drain else None)

    return app


def build_runner(args: argparse.Namespace) -> ModelRunner:
    if args.dummy:
        return DummyRunner()
    if not args.checkpoint:
        raise SystemExit("--checkpoint is required unless --dummy is given")
    from .model_runner import TorchRunner

    return TorchRunner(args.checkpoint, device=args.device, dtype=args.dtype, max_batch=args.max_batch)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="callerid-ai streaming scorer")
    p.add_argument("--checkpoint")
    p.add_argument("--dummy", action="store_true", help="spectral-flatness stand-in runner; no checkpoint needed")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--queue-bound", type=int, default=ServeConfig.queue_bound)
    p.add_argument("--max-batch", type=int, default=ServeConfig.max_batch)
    p.add_argument("--window-s", type=float, default=ServeConfig.window_s)
    p.add_argument("--hop-s", type=float, default=ServeConfig.hop_s)
    p.add_argument("--silence-rms", type=float, default=ServeConfig.silence_rms)
    p.add_argument("--log-level", default="info")
    args = p.parse_args(argv)

    import uvicorn

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = ServeConfig(window_s=args.window_s, hop_s=args.hop_s, silence_rms=args.silence_rms,
                      queue_bound=args.queue_bound, max_batch=args.max_batch)
    runner = build_runner(args)
    log.info("serving %s on %s:%d (window %.1fs, hop %.1fs, queue bound %d, batch <= %d)", runner.name, args.host,
             args.port, cfg.window_s, cfg.hop_s, cfg.queue_bound, cfg.max_batch)
    uvicorn.run(create_app(runner, cfg), host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
