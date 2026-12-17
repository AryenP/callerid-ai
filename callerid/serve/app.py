"""FastAPI streaming service: Twilio Media Streams or raw PCM in, one JSON result per 4 s window out.

Every connection feeds a StreamWindower; ready windows go through a single bounded queue to one inference
task that micro-batches up to ``max_batch`` windows per runner call. When the queue is full the newest
window evicts the oldest *queued* window of the same stream (never another stream's), so a slow consumer
only degrades its own temporal resolution.

Result JSON (DESIGN.md plus three documented extras)::

    {"stream_id", "window_end_ms", "score", "p_synthetic", "decision", "model",
     "latency_ms": {"inference", "server"}, "p_ema", "alert", "custom"?}

``p_ema`` is an exponential moving average of ``p_synthetic`` over the stream's windows and ``alert`` is
the product recommendation: true once ``p_ema`` has been at or above the synthetic threshold for
``alert_windows`` (default 2) consecutive scored windows, which suppresses single-window flickers.
``custom`` is present when a Twilio start message carried ``customParameters``, so a product can correlate
results by its own call id.

Results also leave by a side channel, for callers whose audio socket cannot carry them (a Twilio
``<Start><Stream>`` is one-way): ``GET /results/{stream_id}`` returns the latest result and the last
``history_len`` results, kept for ``retain_s`` after the stream closes; ``WS /ws/results`` fans every result,
plus a ``{"event": "summary", ...}`` message when a stream closes, out to subscribers through bounded
drop-oldest queues; and ``webhook_url``, when set, is POSTed each result whose ``alert`` rises from false to
true plus the same summary at close. Nothing on the side channel
can block or fail the scoring path.

``GET /dashboard`` serves a self-contained live monitor (``static/dashboard.html``) built on that side channel;
``GET /dashboard/config`` gives it the thresholds and alert rule, which results do not carry.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib import resources

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from . import twilio
from .model_runner import DummyRunner, ModelRunner, calibrated_llr, decide, p_synthetic
from .stream import StreamWindower, Window, mulaw_to_float, pcm16_to_float

log = logging.getLogger("callerid.serve")
DASHBOARD = resources.files("callerid.serve") / "static" / "dashboard.html"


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
    history_len: int = 32
    retain_s: float = 300.0
    retain_max: int = 1024
    subscriber_bound: int = 64
    webhook_url: str | None = None
    webhook_timeout_s: float = 2.0


@dataclass(eq=False)
class _Pending:
    stream: _Stream
    window: Window
    t_arrival: float
    dropped: bool = False


@dataclass(eq=False)
class _Record:
    """What the side channel keeps for a stream; outlives its socket by ``retain_s``."""

    stream_id: str
    custom: dict[str, str]
    history: deque[dict]
    opened: float
    closed_at: float | None = None
    scored: int = 0
    max_p_ema: float | None = None
    alert_last: bool = False
    alert_fired: bool = False

    def snapshot(self) -> dict:
        out = {"stream_id": self.stream_id, "active": self.closed_at is None,
               "latest": self.history[-1] if self.history else None, "history": list(self.history)}
        if self.custom:
            out["custom"] = self.custom
        return out

    def summary(self, now: float) -> dict:
        out = {"event": "summary", "stream_id": self.stream_id, "windows_scored": self.scored,
               "max_p_ema": self.max_p_ema, "alert_fired": self.alert_fired,
               "duration_ms": round((now - self.opened) * 1000.0)}
        if self.custom:
            out["custom"] = self.custom
        return out


class _Stream:
    def __init__(self, stream_id: str, sample_rate: int, cfg: ServeConfig, custom: dict[str, str] | None = None):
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
        self.record = _Record(stream_id, dict(custom or {}), deque(maxlen=cfg.history_len), time.monotonic())

    def track(self, delta: int) -> None:
        self.inflight += delta
        if self.inflight <= 0:
            self.idle.set()
        else:
            self.idle.clear()


class _Subscriber:
    """One ``/ws/results`` client: a bounded queue of serialised results, oldest evicted when full."""

    def __init__(self, stream_id: str | None, bound: int):
        self.stream_id = stream_id
        self.queue: asyncio.Queue[str] = asyncio.Queue(bound)
        self.dropped = 0

    def wants(self, stream_id: str) -> bool:
        return self.stream_id is None or self.stream_id == stream_id

    def offer(self, text: str) -> bool:
        """Queue ``text``; when the queue is full the oldest entry goes first. Returns whether one was evicted."""
        evicted = self.queue.full()
        if evicted:
            self.queue.get_nowait()
            self.dropped += 1
        self.queue.put_nowait(text)
        return evicted


class _Webhook:
    """Fire-and-forget JSON POSTs; a failure is logged and counted and never reaches the scoring path."""

    def __init__(self, url: str, timeout_s: float, transport: httpx.AsyncBaseTransport | None = None):
        self.url = url
        self.client = httpx.AsyncClient(timeout=timeout_s, transport=transport)
        self.sent = self.failed = 0
        self._tasks: set[asyncio.Task] = set()

    def post(self, payload: dict) -> None:
        task = asyncio.create_task(self._send(payload), name="callerid-webhook")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _send(self, payload: dict) -> None:
        try:
            response = await self.client.post(self.url, json=payload)
            response.raise_for_status()
        except Exception as exc:
            self.failed += 1
            log.warning("webhook %s for stream %s failed: %r", payload.get("event"), payload.get("stream_id"), exc)
        else:
            self.sent += 1

    async def close(self, timeout_s: float) -> None:
        """Give in-flight posts ``timeout_s`` to finish, cancel the rest, release the client."""
        if self._tasks:
            _, pending = await asyncio.wait(set(self._tasks), timeout=timeout_s)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        await self.client.aclose()


class InferenceService:
    def __init__(self, runner: ModelRunner, cfg: ServeConfig, webhook: _Webhook | None = None):
        self.runner = runner
        self.cfg = cfg
        self.webhook = webhook
        self.queue: asyncio.Queue[_Pending] = asyncio.Queue()
        self.queued = 0
        self.streams: dict[str, _Stream] = {}
        self.retained: OrderedDict[str, _Record] = OrderedDict()
        self.subscribers: set[_Subscriber] = set()
        self.subscriber_dropped = 0
        self.scored = self.dropped = self.silent = self.batches = 0
        self.started = time.time()
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="callerid-inference")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        if self.webhook is not None:
            await self.webhook.close(self.cfg.drain_timeout_s)

    def open_stream(self, stream_id: str, sample_rate: int, custom: dict[str, str] | None = None) -> _Stream:
        self.retained.pop(stream_id, None)
        stream = _Stream(stream_id, sample_rate, self.cfg, custom)
        self.streams[stream_id] = stream
        return stream

    def close_stream(self, stream: _Stream) -> None:
        stream.closed = True
        if self.streams.get(stream.id) is stream:
            del self.streams[stream.id]
        for item in stream.pending:
            if not item.dropped:
                item.dropped = True
                self.queued -= 1
        stream.pending.clear()
        stream.track(-stream.inflight)
        now = time.monotonic()
        stream.record.closed_at = now
        self.retained.pop(stream.id, None)
        self.retained[stream.id] = stream.record
        self._purge(now)
        summary = stream.record.summary(now)
        self.publish(summary)
        if self.webhook is not None:
            self.webhook.post(summary)

    def lookup(self, stream_id: str) -> _Record | None:
        self._purge(time.monotonic())
        stream = self.streams.get(stream_id)
        return stream.record if stream is not None else self.retained.get(stream_id)

    def _purge(self, now: float) -> None:
        while self.retained:
            oldest = next(iter(self.retained.values()))
            if len(self.retained) <= self.cfg.retain_max and now - oldest.closed_at < self.cfg.retain_s:
                break
            self.retained.popitem(last=False)

    def subscribe(self, stream_id: str | None) -> _Subscriber:
        sub = _Subscriber(stream_id, self.cfg.subscriber_bound)
        self.subscribers.add(sub)
        return sub

    def unsubscribe(self, sub: _Subscriber) -> None:
        self.subscribers.discard(sub)

    def publish(self, result: dict) -> None:
        if not self.subscribers:
            return
        text = json.dumps(result)
        for sub in self.subscribers:
            if sub.wants(result["stream_id"]):
                self.subscriber_dropped += sub.offer(text)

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
        if stream.record.custom:
            result["custom"] = stream.record.custom
        self._record(stream.record, result, item.t_arrival)
        stream.outbox.put_nowait((item.t_arrival, result))

    def _record(self, record: _Record, result: dict, t_arrival: float) -> None:
        """Side channel: history, subscribers, webhook. ``server`` latency here is to publication; the audio
        socket's pump overwrites it with the time to send."""
        result["latency_ms"]["server"] = round((time.perf_counter() - t_arrival) * 1000.0, 2)
        record.scored += 1
        record.max_p_ema = result["p_ema"] if record.max_p_ema is None else max(record.max_p_ema, result["p_ema"])
        record.history.append(result)
        self.publish(result)
        if result["alert"] and not record.alert_last:
            record.alert_fired = True
            if self.webhook is not None:
                self.webhook.post({"event": "alert", **result, "latency_ms": dict(result["latency_ms"])})
        record.alert_last = result["alert"]

    def health(self) -> dict:
        hook = {"sent": 0, "failed": 0} if self.webhook is None else {"sent": self.webhook.sent,
                                                                        "failed": self.webhook.failed}
        return {
            "status": "ok",
            "model": self.runner.name,
            "uptime_s": round(time.time() - self.started, 1),
            "streams": len(self.streams),
            "retained": len(self.retained),
            "queue_depth": self.queued,
            "queue_bound": self.cfg.queue_bound,
            "batches": self.batches,
            "windows": {"scored": self.scored, "dropped": self.dropped, "silent": self.silent},
            "subscribers": {"count": len(self.subscribers), "dropped": self.subscriber_dropped},
            "webhook": hook,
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


async def _forward(service: InferenceService, ws: WebSocket, sub: _Subscriber) -> None:
    try:
        while True:
            await ws.send_text(await sub.queue.get())
    except Exception:
        pass
    finally:
        service.unsubscribe(sub)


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


def create_app(runner: ModelRunner, cfg: ServeConfig | None = None,
               webhook_transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    """``webhook_transport`` lets tests stand in for the network (``httpx.MockTransport``); leave it None in service."""
    cfg = cfg or ServeConfig()
    webhook = _Webhook(cfg.webhook_url, cfg.webhook_timeout_s, webhook_transport) if cfg.webhook_url else None
    service = InferenceService(runner, cfg, webhook)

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

    @app.get("/results/{stream_id}")
    async def results(stream_id: str) -> dict:
        """Latest result, the last ``history_len`` results and ``active``; 404 once a closed stream has aged out."""
        record = service.lookup(stream_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"unknown stream {stream_id}")
        return record.snapshot()

    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard() -> HTMLResponse:
        """Read per request (through importlib.resources, so it also works from a wheel) to keep edits live."""
        return HTMLResponse(DASHBOARD.read_text(encoding="utf-8"), headers={"Cache-Control": "no-cache"})

    @app.get("/dashboard/config")
    async def dashboard_config() -> dict:
        """What the monitor needs to draw a result but results do not carry: thresholds and the alert rule."""
        return {"model": runner.name, "thresholds": runner.thresholds, "alert_windows": cfg.alert_windows,
                "ema_alpha": cfg.ema_alpha, "window_s": cfg.window_s, "hop_s": cfg.hop_s}

    @app.websocket("/ws/results")
    async def ws_results(ws: WebSocket) -> None:
        """Subscriber socket: every result, and a summary at each stream close, as JSON text; ``?stream_id=`` narrows
        it to one stream; inbound text is ignored."""
        await ws.accept()
        sub = service.subscribe(ws.query_params.get("stream_id") or None)
        forward = asyncio.create_task(_forward(service, ws, sub))
        try:
            while True:
                if (await ws.receive())["type"] == "websocket.disconnect":
                    break
        except WebSocketDisconnect:
            pass
        finally:
            forward.cancel()
            await asyncio.gather(forward, return_exceptions=True)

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
                        stream = service.open_stream(event.stream_sid, event.media_format.sample_rate,
                                                     event.custom_parameters)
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
    if getattr(args, "onnx", None):
        from .onnx_runner import OnnxRunner

        return OnnxRunner(args.onnx, threads=getattr(args, "threads", 4), max_batch=args.max_batch)
    if getattr(args, "trt", None):
        from .trt_runner import TrtRunner

        return TrtRunner(args.trt, max_batch=args.max_batch)
    if not args.checkpoint:
        raise SystemExit("one of --checkpoint, --onnx, --trt or --dummy is required")
    from .model_runner import TorchRunner

    return TorchRunner(args.checkpoint, device=args.device, dtype=args.dtype, max_batch=args.max_batch)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="callerid-ai streaming scorer")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", help="SSLAASIST torch checkpoint (GPU, bf16 autocast)")
    source.add_argument("--onnx", help="ONNX file from scripts/export_onnx.py (fp32 or int8), run on CPU with ORT")
    source.add_argument("--trt", help="TensorRT FP16 engine, or an fp32 ONNX file to build one from (cached), on GPU")
    source.add_argument("--dummy", action="store_true", help="spectral-flatness stand-in runner; no checkpoint needed")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--threads", type=int, default=4, help="ORT intra-op threads for --onnx")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--queue-bound", type=int, default=ServeConfig.queue_bound)
    p.add_argument("--max-batch", type=int, default=ServeConfig.max_batch)
    p.add_argument("--window-s", type=float, default=ServeConfig.window_s)
    p.add_argument("--hop-s", type=float, default=ServeConfig.hop_s)
    p.add_argument("--silence-rms", type=float, default=ServeConfig.silence_rms)
    p.add_argument("--webhook-url", help="POST each alert rising edge and a per-stream summary at close to this URL")
    p.add_argument("--log-level", default="info")
    args = p.parse_args(argv)

    import uvicorn

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = ServeConfig(window_s=args.window_s, hop_s=args.hop_s, silence_rms=args.silence_rms,
                      queue_bound=args.queue_bound, max_batch=args.max_batch, webhook_url=args.webhook_url)
    runner = build_runner(args)
    log.info("serving %s on %s:%d (window %.1fs, hop %.1fs, queue bound %d, batch <= %d, webhook %s)", runner.name,
             args.host, args.port, cfg.window_s, cfg.hop_s, cfg.queue_bound, cfg.max_batch, cfg.webhook_url or "off")
    uvicorn.run(create_app(runner, cfg), host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
