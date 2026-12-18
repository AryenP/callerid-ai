import json

from callerid.bench.live_calls import call_metrics, label, live_rows, read_calls


def _result(sid, call_id, t_ms, p, alert=False, decision="likely_real"):
    return json.dumps(
        {
            "stream_id": sid,
            "window_end_ms": t_ms,
            "p_synthetic": p,
            "p_ema": p,
            "alert": alert,
            "decision": decision,
            "model": "m@abc+onnx-int8",
            "latency_ms": {"inference": 120.0},
            "custom": {"call_id": call_id},
        }
    )


def test_labels_follow_the_call_id_convention():
    assert label("live-1") == ("bonafide", "-")
    assert label("synth-polly-ruth-generative") == ("spoof", "polly-ruth-generative")
    assert label("wiring-check") == ("unlabelled", "-")


def test_calls_are_grouped_by_stream_and_metrics_computed():
    lines = [
        _result("S1", "synth-v", 5000, 0.9, alert=True, decision="likely_synthetic"),
        _result("S1", "synth-v", 4000, 0.8, decision="likely_synthetic"),
        _result("S2", "live-1", 4000, 0.01),
        _result("S2", "live-1", 5000, 0.03),
        json.dumps({"event": "summary", "stream_id": "S2", "custom": {"call_id": "live-1"}}),
        "",
    ]
    calls = read_calls(lines)
    assert set(calls) == {"S1", "S2"} and calls["S2"]["summary"] is not None
    m1, m2 = call_metrics(calls["S1"]), call_metrics(calls["S2"])
    assert m1["windows"] == 2 and m1["alert_fired"] == 1.0 and m1["first_alert_s"] == 5.0
    assert m1["frac_likely_synthetic"] == 1.0 and m2["alert_fired"] == 0.0 and m2["median_p_synthetic"] == 0.02

    rows = live_rows(calls, "r4d_onnx_int8", "abc1234")
    live = [r for r in rows if r["condition"] == "live-1"]
    assert {r["metric"] for r in live} >= {"windows", "alert_fired", "max_p_ema"}
    assert "first_alert_s" not in {r["metric"] for r in live}  # no alert, so no NaN row
    assert all(r["n_bona"] == 1 and r["eval_set"] == "live_twilio" for r in live)
    assert next(r for r in rows if r["condition"] == "synth-v")["attack"] == "v"
