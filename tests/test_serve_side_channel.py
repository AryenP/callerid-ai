"""Side channel of ``callerid.serve.app``: GET /results, WS /ws/results, the webhook and ``custom``."""
import json
import time
from collections.abc import Callable

import httpx
import numpy as np
import pytest
from starlette.testclient import TestClient

from callerid.bench.audio import mulaw_frames, synthetic_call
from callerid.serve import twilio
from callerid.serve.app import InferenceService, ServeConfig, create_app
from callerid.serve.model_runner import DummyRunner

RESULT_KEYS = {"stream_id", "window_end_ms", "score", "p_synthetic", "decision", "model", "latency_ms", "p_ema",
               "alert"}
SID = "MZ" + "c" * 32
CALL = "CA" + "d" * 32
HOOK = "http://hook.test/callerid"


@pytest.fixture
def client():
    with TestClient(create_app(DummyRunner(), ServeConfig())) as c:
        yield c


def _pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def _noise(seconds: float, seed: int) -> bytes:
    return _pcm16(np.random.default_rng(seed).standard_normal(int(16000 * seconds)).astype(np.float32) * 0.1)


def _tone(seconds: float) -> bytes:
    t = np.arange(int(16000 * seconds)) / 16000
    return _pcm16((0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))


def _stream(client: TestClient, stream_id: str, pcm: bytes, n_results: int) -> list[dict]:
    """Run one /ws/pcm stream to completion and return the results its own socket received."""
    with client.websocket_connect(f"/ws/pcm?stream_id={stream_id}") as ws:
        ws.send_bytes(pcm)
        results = [ws.receive_json() for _ in range(n_results)]
        ws.send_text("stop")
    return results


def _wait_until(pred: Callable[[], bool], timeout_s: float = 2.0) -> None:
    deadline = time.time() + timeout_s
    while not pred():
        assert time.time() < deadline, "condition not met in time"
        time.sleep(0.01)


def _hook(status: int, calls: list[dict]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(status)

    return httpx.MockTransport(handler)


def test_results_endpoint_during_and_after_a_stream(client):
    with client.websocket_connect("/ws/pcm?stream_id=side-pcm") as ws:
        ws.send_bytes(_noise(5.0, 1))
        socket_results = [ws.receive_json(), ws.receive_json()]
        live = client.get("/results/side-pcm")
        ws.send_text("stop")
    assert live.status_code == 200
    body = live.json()
    assert body["active"] is True and "custom" not in body
    assert [r["window_end_ms"] for r in body["history"]] == [4000, 5000]
    assert body["latest"]["window_end_ms"] == 5000 and set(body["latest"]) == RESULT_KEYS
    assert body["latest"]["latency_ms"]["server"] >= 0
    for side, sock in zip(body["history"], socket_results, strict=True):
        assert {k: v for k, v in side.items() if k != "latency_ms"} == {k: v for k, v in sock.items()
                                                                          if k != "latency_ms"}
    after = client.get("/results/side-pcm").json()
    assert after["active"] is False and len(after["history"]) == 2
    h = client.get("/healthz").json()
    assert h["streams"] == 0 and h["retained"] == 1


def test_results_404_for_unknown_stream(client):
    r = client.get("/results/never-opened")
    assert r.status_code == 404 and "never-opened" in r.json()["detail"]


def test_results_history_is_bounded_and_open_stream_has_no_latest():
    with TestClient(create_app(DummyRunner(), ServeConfig(history_len=1))) as client:
        with client.websocket_connect("/ws/pcm?stream_id=short"):
            empty = client.get("/results/short").json()
        assert empty == {"stream_id": "short", "active": True, "latest": None, "history": []}
        _stream(client, "short", _noise(6.0, 2), 3)
        body = client.get("/results/short").json()
    assert [r["window_end_ms"] for r in body["history"]] == [6000] and body["latest"]["window_end_ms"] == 6000


def test_results_retention_expires_by_time_and_by_count():
    with TestClient(create_app(DummyRunner(), ServeConfig(retain_s=0.0))) as client:
        _stream(client, "gone", _noise(4.0, 3), 1)
        assert client.get("/results/gone").status_code == 404
        assert client.get("/healthz").json()["retained"] == 0
    with TestClient(create_app(DummyRunner(), ServeConfig(retain_max=1))) as client:
        _stream(client, "first", _noise(4.0, 4), 1)
        _stream(client, "second", _noise(4.0, 5), 1)
        assert client.get("/results/first").status_code == 404
        assert client.get("/results/second").status_code == 200
        _stream(client, "second", _noise(4.0, 6), 1)
        assert client.get("/results/second").json()["history"][0]["window_end_ms"] == 4000


def test_subscribers_receive_all_or_one_stream(client):
    with client.websocket_connect("/ws/results") as every, client.websocket_connect("/ws/results?stream_id=s1") as one:
        _stream(client, "s2", _noise(4.0, 7), 1)
        _stream(client, "s1", _noise(4.0, 8), 1)
        seen = [every.receive_json() for _ in range(4)]
        assert [(m["stream_id"], m.get("event")) for m in seen] == [("s2", None), ("s2", "summary"),
                                                                     ("s1", None), ("s1", "summary")]
        assert seen[1]["windows_scored"] == 1 and seen[1]["alert_fired"] is False
        first = one.receive_json()
        assert first["stream_id"] == "s1" and set(first) == RESULT_KEYS and first["latency_ms"]["server"] >= 0
        assert client.get("/healthz").json()["subscribers"] == {"count": 2, "dropped": 0}
    _wait_until(lambda: client.get("/healthz").json()["subscribers"]["count"] == 0)


def test_slow_subscriber_drops_oldest_without_touching_others():
    service = InferenceService(DummyRunner(), ServeConfig(subscriber_bound=2))
    slow, fast = service.subscribe(None), service.subscribe("s")
    for k in range(5):
        service.publish({"stream_id": "s", "window_end_ms": (k + 4) * 1000})
        if k < 3:
            fast.queue.get_nowait()
    assert [json.loads(slow.queue.get_nowait())["window_end_ms"] for _ in range(2)] == [7000, 8000]
    assert slow.dropped == 3 and fast.dropped == 0 and fast.queue.qsize() == 2
    assert service.health()["subscribers"] == {"count": 2, "dropped": 3}
    service.unsubscribe(slow)
    service.publish({"stream_id": "other"})
    assert service.health()["subscribers"] == {"count": 1, "dropped": 3} and fast.queue.qsize() == 2


def test_webhook_posts_alert_rising_edge_and_close_summary():
    calls: list[dict] = []
    app = create_app(DummyRunner(), ServeConfig(webhook_url=HOOK), webhook_transport=_hook(204, calls))
    with TestClient(app) as client:
        results = _stream(client, "hooked", _tone(6.0), 3)
        assert [r["alert"] for r in results] == [False, True, True]
        _wait_until(lambda: client.get("/healthz").json()["webhook"]["sent"] == 2)
        assert client.get("/healthz").json()["webhook"] == {"sent": 2, "failed": 0}
    alert, summary = calls
    assert alert["event"] == "alert" and alert["stream_id"] == "hooked" and alert["window_end_ms"] == 5000
    assert set(alert) == RESULT_KEYS | {"event"}
    assert summary == {"event": "summary", "stream_id": "hooked", "windows_scored": 3,
                       "max_p_ema": max(r["p_ema"] for r in results), "alert_fired": True,
                       "duration_ms": summary["duration_ms"]}
    assert summary["duration_ms"] >= 0


def test_webhook_failure_is_counted_and_scoring_continues():
    calls: list[dict] = []
    app = create_app(DummyRunner(), ServeConfig(webhook_url=HOOK), webhook_transport=_hook(500, calls))
    with TestClient(app) as client:
        assert len(_stream(client, "unhooked", _tone(5.0), 2)) == 2
        _wait_until(lambda: client.get("/healthz").json()["webhook"]["failed"] == 2)
        assert client.get("/healthz").json()["webhook"] == {"sent": 0, "failed": 2}
        quiet = _stream(client, "quiet", _noise(4.0, 9), 1)
        assert quiet[0]["alert"] is False
        _wait_until(lambda: client.get("/healthz").json()["webhook"]["failed"] == 3)
    assert [c["event"] for c in calls] == ["alert", "summary", "summary"]
    assert calls[-1]["alert_fired"] is False and calls[-1]["max_p_ema"] == quiet[0]["p_ema"]


def test_twilio_custom_parameters_are_echoed(client):
    wave = synthetic_call(4.0, seed=10)
    custom = {"call_id": "crm-42", "tenant": "family-7"}
    with client.websocket_connect("/ws/results?stream_id=" + SID) as sub, client.websocket_connect("/ws/twilio") as ws:
        ws.send_text(json.dumps(twilio.start_message(SID, CALL, 1, custom_parameters=custom)))
        for k, payload in enumerate(mulaw_frames(wave)):
            ws.send_text(json.dumps(twilio.media_message(SID, k + 2, k + 1, k * 20, payload)))
        result = ws.receive_json()
        ws.send_text(json.dumps(twilio.stop_message(SID, CALL, 999)))
        forwarded = sub.receive_json()
    assert result["custom"] == custom and set(result) == RESULT_KEYS | {"custom"}
    assert forwarded["custom"] == custom
    body = client.get(f"/results/{SID}").json()
    assert body["custom"] == custom and body["latest"]["custom"] == custom and body["active"] is False
