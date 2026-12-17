import numpy as np
import pandas as pd
import pytest

from callerid.bench.ttd_batch import (
    CallPlan,
    concat_to,
    offline_service,
    phone_channel,
    plan_calls,
    run_ttd,
    stream_calls,
    summarise,
    unseen_attacks,
)
from callerid.serve.app import ServeConfig

RATE = 8000


def _tone(amplitude: float, seconds: float = 3.0) -> np.ndarray:
    t = np.arange(round(seconds * RATE)) / RATE
    return (amplitude * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)


AUDIO = {"bona": _tone(0.1), "spoof": _tone(0.4)}


class JumpRunner:
    """Bona fide (+5) until a window holds any sample of the loud spoof tone, spoof (-5) from then on.

    The score therefore jumps in the first window ending after the onset sample, which pins the expected
    detection time to the service's EMA and alert rule alone.
    """

    name = "jump@test"
    window_samples = 64_000
    calibration = (1.0, 0.0)
    thresholds = {"synthetic": 0.7, "uncertain": 0.3}

    def score(self, waves: np.ndarray) -> np.ndarray:
        return np.where(np.abs(waves).max(axis=1) < 0.25, 5.0, -5.0).astype(np.float32)


class BonaRunner(JumpRunner):
    name = "bona@test"

    def score(self, waves: np.ndarray) -> np.ndarray:
        return np.full(len(waves), 5.0, dtype=np.float32)


def _spoof_plan(i: int = 0) -> CallPlan:
    return CallPlan(f"spoof{i}", "spoof", "s1", "A10", ("bona",), ("spoof",))


def _bona_plan(i: int = 0) -> CallPlan:
    return CallPlan(f"bona{i}", "bonafide", "s1", None, ("bona",))


@pytest.mark.parametrize(
    ("bona_s", "cfg", "expected_s"),
    [
        # p_synthetic is 0.0067 before the jump and 0.9933 after. With EMA alpha 0.5, p_ema is 0.500, 0.747,
        # 0.870 over the first three spoof windows (ending 21, 22, 23 s); 0.747 is the first >= 0.7, and the
        # alert needs two such windows in a row, so it fires on the window ending at 23 s.
        (20.0, None, 3.0),
        (20.5, None, 2.5),  # same windows; the onset is half a second later
        (20.0, ServeConfig(alert_windows=1), 2.0),  # the rule comes from the service config
    ],
)
def test_detection_time_matches_the_service_rule_exactly(bona_s, cfg, expected_s):
    (rec,) = run_ttd([_spoof_plan()], JumpRunner(), bona_s, 40.0 - bona_s, load=AUDIO.__getitem__, serve_cfg=cfg)
    assert rec["ttd_s"] == pytest.approx(expected_s)
    assert rec["windows"] == 37  # 4 s .. 40 s at a 1 s hop: no window dropped or gated
    assert rec["alerts_before_onset"] == 0
    assert rec["bona_utts"] == ["bona"] * 7 and rec["spoof_utts"] == ["spoof"] * 7


def test_constant_bona_fide_never_alerts():
    records = run_ttd(
        [_spoof_plan(), _bona_plan(0), _bona_plan(1)], BonaRunner(), 20.0, 20.0, load=AUDIO.__getitem__, chunk=2
    )
    assert [r["alert_windows"] for r in records] == [0, 0, 0]
    assert records[0]["ttd_s"] is None
    assert [r["false_alert"] for r in records[1:]] == [False, False]
    s = summarise(records, n_boot=50)
    assert s["never_detected"]["value"] == 1.0 and s["false_alert_rate"]["value"] == 0.0
    assert s["time_to_alert_s"]["median"]["value"] is None and s["time_to_alert_s"]["n_detected"] == 0


def test_bona_fide_call_alerting_counts_as_false_alert():
    (rec,) = run_ttd(
        [CallPlan("b", "bonafide", "s1", None, ("spoof",))], JumpRunner(), 20.0, 20.0, load=AUDIO.__getitem__
    )
    # The EMA starts at the first window's p (0.993), so windows 4 s and 5 s are both hot: alert at 5 s.
    assert rec["false_alert"] is True and rec["first_alert_s"] == pytest.approx(5.0)


def test_streaming_is_independent_of_how_calls_are_grouped():
    calls = [
        phone_channel(concat_to(("bona",), 12.0, AUDIO.__getitem__)[0]),
        phone_channel(concat_to(("spoof",), 9.0, AUDIO.__getitem__)[0]),
    ]
    together = stream_calls(offline_service(JumpRunner(), ServeConfig(max_batch=3)), calls)
    alone = [stream_calls(offline_service(JumpRunner()), [c])[0] for c in calls]
    strip = lambda rs: [(r["window_end_ms"], r["p_ema"], r["alert"]) for r in rs]  # noqa: E731
    assert [strip(r) for r in together] == [strip(r) for r in alone]
    assert len(together[0]) == 9 and len(together[1]) == 6


def test_unseen_attacks_only_compare_within_a_dataset():
    ev = pd.DataFrame({"label": [1, 0, 0, 0], "attack": ["-", "A01", "A10", "A11"], "dataset": "la19"})
    train_same = pd.DataFrame({"label": [0, 0, 1], "attack": ["A01", "A11", "-"], "dataset": "la19"})
    train_other = pd.DataFrame({"label": [0], "attack": ["A10"], "dataset": "asv5"})
    assert unseen_attacks(ev, [train_same]) == ["A10"]
    assert unseen_attacks(ev, [train_other]) == ["A01", "A10", "A11"]


def _protocol(speakers: bool) -> pd.DataFrame:
    rows = [
        ("b1", "S1", 1, "-"),
        ("b2", "S1", 1, "-"),
        ("b3", "S2", 1, "-"),
        ("s1", "S2", 0, "A10"),
        ("s2", "S3", 0, "A10"),
        ("s3", "S1", 0, "A11"),
        ("s4", "S1", 0, "A01"),
    ]
    df = pd.DataFrame(rows, columns=["path", "speaker", "label", "attack"])
    if not speakers:
        df["speaker"] = "-"
    return df


def test_plan_calls_keeps_speakers_and_cycles_unseen_attacks():
    plans = plan_calls(_protocol(True), ["A10", "A11"], n_spoof=4, n_bona=3, seed=1)
    spoof, bona = plans[:4], plans[4:]
    assert [p.attack for p in spoof] == ["A10", "A11", "A10", "A11"]
    for p in spoof:
        # The target speaker with both bona fide speech and this attack: S2 for A10, S1 for A11.
        assert p.speaker == {"A10": "S2", "A11": "S1"}[p.attack]
        assert set(p.spoof_pool) == {"A10": {"s1"}, "A11": {"s3"}}[p.attack]
        assert set(p.bona_pool) == {"S1": {"b1", "b2"}, "S2": {"b3"}}[p.speaker]
    assert all(p.kind == "bonafide" and p.attack is None and not p.spoof_pool for p in bona)
    assert plans == plan_calls(_protocol(True), ["A10", "A11"], n_spoof=4, n_bona=3, seed=1)


def test_plan_calls_without_speaker_ids_pools_everything():
    plans = plan_calls(_protocol(False), ["A10"], n_spoof=1, n_bona=1)
    assert set(plans[0].bona_pool) == {"b1", "b2", "b3"} and set(plans[0].spoof_pool) == {"s1", "s2"}
    with pytest.raises(ValueError):
        plan_calls(_protocol(True), [], n_spoof=1, n_bona=0)


def test_summarise_known_records():
    spoof = [{"kind": "spoof", "attack": "A10", "ttd_s": t, "alerts_before_onset": 0} for t in (2.0, 3.0, 4.0, None)]
    bona = [{"kind": "bonafide", "false_alert": fa} for fa in (True, False, False, False, False)]
    s = summarise(spoof + bona, n_boot=200)
    assert s["time_to_alert_s"]["median"]["value"] == 3.0 and s["time_to_alert_s"]["n_detected"] == 3
    assert s["time_to_alert_s"]["p90"]["value"] == pytest.approx(3.8)
    assert s["never_detected"]["value"] == 0.25 and s["false_alert_rate"]["value"] == 0.2
    for key in ("never_detected", "false_alert_rate"):
        lo, hi = s[key]["ci"]
        assert lo <= s[key]["value"] <= hi
    assert s["by_attack"] == {"A10": {"calls": 4, "never_detected": 0.25, "median_s": 3.0}}
    with pytest.raises(ValueError):
        summarise(spoof, n_boot=0)
