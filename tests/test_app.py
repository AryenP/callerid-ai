import json
import time

import numpy as np
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from callerid.bench.audio import mulaw_frames, synthetic_call
from callerid.serve import twilio
from callerid.serve.app import ServeConfig, create_app
from callerid.serve.model_runner import DummyRunner

RESULT_KEYS = {"stream_id", "window_end_ms", "score", "p_synthetic", "decision", "model", "latency_ms", "p_ema",
               "alert"}
SID = "MZ" + "a" * 32
CALL = "CA" + "b" * 32


class SlowRunner(DummyRunner):
    def __init__(self, delay_s: float):
        super().__init__()
        self.delay_s = delay_s

    def score(self, waves):
        time.sleep(self.delay_s)
        return super().score(waves)


@pytest.fixture
def client():
    with TestClient(create_app(DummyRunner(), ServeConfig())) as c:
        yield c


def _pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def _check_result(r: dict, stream_id: str):
    assert set(r) == RESULT_KEYS
    assert r["stream_id"] == stream_id
    assert r["decision"] in {"likely_real", "uncertain", "likely_synthetic"}
    assert 0.0 <= r["p_synthetic"] <= 1.0 and 0.0 <= r["p_ema"] <= 1.0
    assert isinstance(r["alert"], bool)
    assert "@" in r["model"]
    assert r["latency_ms"]["inference"] >= 0 and r["latency_ms"]["server"] >= 0


def test_healthz_reports_model_and_counters(client):
    h = client.get("/healthz").json()
    assert h["status"] == "ok" and h["model"] == "dummy@0000000"
    assert h["windows"] == {"scored": 0, "dropped": 0, "silent": 0}
    assert h["queue_depth"] == 0 and h["uptime_s"] >= 0


def test_twilio_stream_scores_two_windows(client):
    wave = synthetic_call(5.0, seed=3)
    with client.websocket_connect("/ws/twilio") as ws:
        ws.send_text(json.dumps(twilio.connected_message()))
        ws.send_text(json.dumps(twilio.start_message(SID, CALL, 1)))
        seq = 1
        for k, payload in enumerate(mulaw_frames(wave)):
            seq += 1
            ws.send_text(json.dumps(twilio.media_message(SID, seq, k + 1, k * 20, payload)))
            if k % 10 == 0:
                ws.send_text(json.dumps(twilio.media_message(SID, seq, k + 1, k * 20, payload, track="outbound")))
        results = [ws.receive_json(), ws.receive_json()]
        ws.send_text(json.dumps(twilio.stop_message(SID, CALL, seq + 1)))
    for r in results:
        _check_result(r, SID)
    assert [r["window_end_ms"] for r in results] == [4000, 5000]
    h = client.get("/healthz").json()
    assert h["windows"]["scored"] == 2 and h["windows"]["dropped"] == 0 and h["streams"] == 0


def test_twilio_rejects_unsupported_media_format(client):
    msg = twilio.start_message(SID, CALL, 1)
    msg["start"]["mediaFormat"]["encoding"] = "audio/l16"
    with client.websocket_connect("/ws/twilio") as ws:
        ws.send_text(json.dumps(msg))
        with pytest.raises(WebSocketDisconnect) as info:
            ws.receive_json()
    assert info.value.code == 1003


def test_twilio_outbound_only_is_not_scored(client):
    wave = synthetic_call(5.0, seed=4)
    with client.websocket_connect("/ws/twilio") as ws:
        ws.send_text(json.dumps(twilio.start_message(SID, CALL, 1, tracks=("outbound",))))
        for k, payload in enumerate(mulaw_frames(wave)):
            ws.send_text(json.dumps(twilio.media_message(SID, k + 2, k + 1, k * 20, payload, track="outbound")))
        ws.send_text(json.dumps(twilio.stop_message(SID, CALL, 999)))
    assert client.get("/healthz").json()["windows"]["scored"] == 0


def test_pcm_endpoint_scores_16k_audio_and_echoes_stream_id(client):
    rng = np.random.default_rng(5)
    wave = rng.standard_normal(16000 * 5).astype(np.float32) * 0.1
    with client.websocket_connect("/ws/pcm?stream_id=unit-pcm") as ws:
        for i in range(0, len(wave), 320):
            ws.send_bytes(_pcm16(wave[i:i + 320]))
        results = [ws.receive_json(), ws.receive_json()]
        ws.send_text("stop")
    for r in results:
        _check_result(r, "unit-pcm")
    assert [r["window_end_ms"] for r in results] == [4000, 5000]
    assert all(r["decision"] == "likely_real" for r in results)


def test_tonal_audio_trips_the_two_window_alert_rule(client):
    t = np.arange(16000 * 6) / 16000
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    with client.websocket_connect("/ws/pcm") as ws:
        ws.send_bytes(_pcm16(tone))
        results = [ws.receive_json() for _ in range(3)]
        ws.send_text("stop")
    assert [r["decision"] for r in results] == ["likely_synthetic"] * 3
    assert [r["alert"] for r in results] == [False, True, True]
    assert results[0]["stream_id"].startswith("pcm-")


def test_silent_audio_is_counted_not_scored(client):
    with client.websocket_connect("/ws/pcm") as ws:
        ws.send_bytes(_pcm16(np.zeros(16000 * 5, dtype=np.float32)))
        ws.send_text("stop")
    h = client.get("/healthz").json()
    assert h["windows"]["silent"] == 2 and h["windows"]["scored"] == 0


def test_drop_oldest_per_stream_under_a_tiny_queue_bound():
    app = create_app(SlowRunner(0.3), ServeConfig(queue_bound=1))
    rng = np.random.default_rng(6)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/pcm?stream_id=burst") as ws:
            ws.send_bytes(_pcm16(rng.standard_normal(16000 * 4).astype(np.float32) * 0.1))
            ws.send_bytes(_pcm16(rng.standard_normal(16000 * 6).astype(np.float32) * 0.1))
            ws.send_text("stop")
            results = []
            try:
                while True:
                    results.append(ws.receive_json())
            except Exception:
                pass
        h = client.get("/healthz").json()
    ends = [r["window_end_ms"] for r in results]
    assert ends == sorted(ends) and ends[-1] == 10000
    assert h["windows"]["dropped"] >= 5
    assert h["windows"]["dropped"] + h["windows"]["scored"] == 7
    assert h["queue_depth"] == 0
