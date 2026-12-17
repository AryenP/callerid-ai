import numpy as np
import pytest

from callerid.bench.replay_client import detection_summary, percentiles, splice_call, time_to_detection


def _result(end_ms: int, alert: bool = False, decision: str = "bonafide") -> dict:
    return {"window_end_ms": end_ms, "alert": alert, "decision": decision}


def test_splice_call_switches_at_the_onset_and_cuts_to_duration():
    bona = np.full(8000 * 10, 0.25, dtype=np.float32)
    spoof = np.full(8000 * 10, -0.5, dtype=np.float32)
    x = splice_call(bona, spoof, onset_s=3.0, duration_s=8.0)
    assert x.dtype == np.float32 and len(x) == 8000 * 8
    assert np.all(x[: 8000 * 3] == 0.25) and np.all(x[8000 * 3 :] == -0.5)
    # Short bona fide audio just moves the onset earlier instead of failing.
    y = splice_call(bona[:8000], spoof, onset_s=3.0)
    assert len(y) == 8000 + len(spoof) and y[8000] == -0.5


def test_time_to_detection_counts_from_the_onset_only():
    results = [
        _result(4000, alert=True),  # before the onset: a false alarm, not a detection
        _result(5000),
        _result(6000, decision="likely_synthetic"),
        _result(7000, alert=True, decision="likely_synthetic"),
        _result(8000, alert=True, decision="likely_synthetic"),
    ]
    d = time_to_detection(results, onset_ms=4500)
    assert d == {"first_alert_ms": 2500.0, "first_synthetic_ms": 1500.0, "false_alerts_before_onset": 1}
    assert time_to_detection([_result(5000)], onset_ms=4500) == {
        "first_alert_ms": None, "first_synthetic_ms": None, "false_alerts_before_onset": 0}
    # Order of arrival does not matter.
    assert time_to_detection(list(reversed(results)), onset_ms=4500)["first_alert_ms"] == 2500.0


def test_detection_summary_aggregates_calls():
    class Call:
        def __init__(self, results):
            self.results = results

    calls = [
        Call([_result(31000, alert=True, decision="likely_synthetic")]),
        Call([_result(33000, alert=True, decision="likely_synthetic")]),
        Call([_result(31000)]),
    ]
    s = detection_summary(calls, spoof_at_s=30.0)
    assert s["calls"] == 3 and s["calls_alerted"] == 2 and s["false_alerts_before_onset"] == 0
    assert s["time_to_alert_ms"]["n"] == 2 and s["time_to_alert_ms"]["p50"] == pytest.approx(2000.0)
    assert s["time_to_alert_ms"]["max"] == pytest.approx(3000.0)
    assert s["time_to_synthetic_ms"] == s["time_to_alert_ms"]


def test_percentiles_of_empty_input():
    assert percentiles([]) == {"p50": None, "p95": None, "p99": None, "max": None, "n": 0}
