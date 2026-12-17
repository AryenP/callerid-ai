"""The /dashboard page, its config route, and the event contract its JavaScript relies on.

The page declares the fields it reads as ``*_FIELDS`` constants; these tests read them out of the HTML and check
them against what the server actually sends, so renaming a result field fails here instead of in a browser.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient

from callerid.serve.app import DASHBOARD, ServeConfig, create_app
from callerid.serve.model_runner import DummyRunner, p_synthetic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from demo_calls import PCM_RATE, onsets, standin_call  # noqa: E402

STREAM = "dash-1"


@pytest.fixture
def client():
    with TestClient(create_app(DummyRunner(), ServeConfig())) as c:
        yield c


def _contract(name: str) -> set[str]:
    match = re.search(rf"const {name} = (\[[^\]]*\]);", DASHBOARD.read_text(encoding="utf-8"))
    assert match, f"{name} not declared in dashboard.html"
    return set(json.loads(match.group(1)))


def _tone(seconds: float) -> bytes:
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2").tobytes()


def test_dashboard_is_served_self_contained(client):
    r = client.get("/dashboard")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert r.headers["cache-control"] == "no-cache"
    html = r.text
    assert html.lstrip().lower().startswith("<!doctype html>") and "/ws/results" in html and "/healthz" in html
    # No CDN, fonts or other network fetch: every URL the page loads is same-origin.
    assert not re.search(r"""(src|href)\s*=\s*["']?(https?:)?//""", html)
    assert "@import" not in html and "url(" not in html


def test_dashboard_config_carries_thresholds_and_alert_rule(client):
    body = client.get("/dashboard/config").json()
    assert _contract("CONFIG_FIELDS") <= set(body)
    assert body["model"] == DummyRunner.name and body["thresholds"] == DummyRunner().thresholds
    assert body["alert_windows"] == ServeConfig.alert_windows and body["hop_s"] == ServeConfig.hop_s


def test_health_carries_what_the_header_reads(client):
    body = client.get("/healthz").json()
    assert _contract("HEALTH_FIELDS") <= set(body)
    assert {"scored", "dropped", "silent"} <= set(body["windows"]) and "dropped" in body["subscribers"]


def test_events_match_the_dashboard_contract_end_to_end(client):
    """A tone stream through /ws/pcm alerts on its second window; the monitor socket sees exactly what the page
    needs, in order, and /results backfill has the same shape."""
    with client.websocket_connect("/ws/results") as monitor:
        with client.websocket_connect(f"/ws/pcm?stream_id={STREAM}") as ws:
            ws.send_bytes(_tone(6.0))
            for _ in range(3):
                ws.receive_json()
            snapshot = client.get(f"/results/{STREAM}").json()
            ws.send_text("stop")
        events = [monitor.receive_json() for _ in range(4)]

    results, summary = events[:3], events[3]
    for r in results:
        assert "event" not in r and _contract("RESULT_FIELDS") <= set(r)
        assert r["stream_id"] == STREAM and r["decision"] in {"likely_real", "uncertain", "likely_synthetic"}
        assert 0.0 <= r["p_synthetic"] <= 1.0 and 0.0 <= r["p_ema"] <= 1.0 and "server" in r["latency_ms"]
    assert [r["window_end_ms"] for r in results] == [4000, 5000, 6000]
    assert [r["alert"] for r in results] == [False, True, True]
    assert summary["event"] == "summary" and _contract("SUMMARY_FIELDS") <= set(summary)
    assert summary["stream_id"] == STREAM and summary["alert_fired"] is True and summary["windows_scored"] == 3

    assert _contract("SNAPSHOT_FIELDS") <= set(snapshot) and snapshot["active"] is True
    assert all(_contract("RESULT_FIELDS") <= set(r) for r in snapshot["history"])


def test_standin_demo_audio_reads_genuine_then_spoof_to_the_dummy_runner():
    runner = DummyRunner()
    wave = standin_call(16.0, spoof_at_s=8.0, seed=3)
    assert wave.dtype == np.float32 and len(wave) == 16 * PCM_RATE
    first, last = wave[None, : 4 * PCM_RATE], wave[None, -4 * PCM_RATE:]
    p_first, p_last = (float(p_synthetic(runner.score(w))[0]) for w in (first, last))
    assert p_first < runner.thresholds["uncertain"] and p_last >= runner.thresholds["synthetic"]
    genuine = standin_call(8.0, spoof_at_s=None, seed=4)
    assert float(p_synthetic(runner.score(genuine[None, -4 * PCM_RATE:]))[0]) < runner.thresholds["uncertain"]


def test_demo_onsets_stagger_spoofed_calls_and_keep_genuine_ones_clean():
    class Args:
        calls, genuine, spoof_at, onset_step = 4, 1, 10.0, 5.0

    assert onsets(Args()) == [10.0, 15.0, 20.0, None]
