import functools
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from callerid.eval import metrics as M
from callerid.eval import official_check, tdcf19
from callerid.eval.bootstrap import bootstrap_ci, bootstrap_replicates, paired_bootstrap_diff
from callerid.eval.breakdown import PHONE_CODECS, breakdown, full_breakdown
from callerid.eval.calibrate import apply, fit_llr_calibration, p_synthetic
from callerid.report import results


def gaussian(n_bona: int, n_spoof: int, sep: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.normal(sep / 2, 1.0, n_bona), rng.normal(-sep / 2, 1.0, n_spoof)


def brute_force_min_dcf(bona, spoof, w_miss, w_fa) -> float:
    best = w_fa
    for t in np.concatenate([bona, spoof]):
        best = min(best, w_miss * np.mean(bona <= t) + w_fa * np.mean(spoof > t))
    return best


def official_pkg() -> Path | None:
    try:
        return official_check.package_dir()
    except FileNotFoundError:
        return None


class TestEER:
    def test_perfectly_separated_is_zero(self):
        bona, spoof = gaussian(500, 500, 0.0)
        value, threshold = M.eer(bona + 10, spoof)
        assert value == 0.0
        # DET thresholds are inclusive on the reject side: the point rejects score <= threshold
        assert spoof.max() <= threshold < (bona + 10).min()

    def test_identical_distributions_is_half(self):
        bona, spoof = gaussian(20000, 20000, 0.0)
        assert abs(M.eer(bona, spoof)[0] - 0.5) < 0.02

    def test_matches_gaussian_closed_form(self):
        sep = 2.0
        bona, spoof = gaussian(50000, 50000, sep)
        assert abs(M.eer(bona, spoof)[0] - norm.cdf(-sep / 2)) < 0.01

    def test_threshold_balances_rates(self):
        bona, spoof = gaussian(5000, 5000, 2.0)
        value, threshold = M.eer(bona, spoof)
        far, miss = M.rates_at(threshold, bona, spoof)
        assert abs(far - value) < 2e-3 and abs(miss - value) < 2e-3

    def test_det_curve_shape_and_endpoints(self):
        bona, spoof = gaussian(30, 70, 1.0)
        p_miss, p_fa, thr = M.det_curve(bona, spoof)
        assert p_miss.shape == p_fa.shape == thr.shape == (101,)
        assert (p_miss[0], p_fa[0], p_miss[-1], p_fa[-1]) == (0.0, 1.0, 1.0, 0.0)
        assert np.all(np.diff(thr) >= 0)


class TestDCF:
    def test_default_weights(self):
        assert M.dcf_weights(1.0, 10.0, 0.05) == pytest.approx((1.9, 1.0))

    def test_min_dcf_bounded_and_matches_brute_force(self):
        bona, spoof = gaussian(300, 700, 1.5)
        value, _ = M.min_dcf(bona, spoof)
        w_miss, w_fa = M.dcf_weights(1.0, 10.0, 0.05)
        assert value <= 1.0
        assert value == pytest.approx(brute_force_min_dcf(bona, spoof, w_miss, w_fa), abs=1e-12)

    def test_min_dcf_threshold_reproduces_value(self):
        bona, spoof = gaussian(2000, 2000, 2.0)
        value, threshold = M.min_dcf(bona, spoof)
        # the DET point rejects scores <= threshold; exclusive comparison on bona reproduces it exactly
        w_miss, w_fa = M.dcf_weights(1.0, 10.0, 0.05)
        assert value == pytest.approx(w_miss * np.mean(bona <= threshold) + w_fa * np.mean(spoof > threshold))

    def test_act_dcf_at_least_min_dcf(self):
        bona, spoof = gaussian(4000, 4000, 2.0)
        for scale in (0.3, 1.0, 2.0, 5.0):
            assert M.act_dcf(scale * bona, scale * spoof) >= M.min_dcf(scale * bona, scale * spoof)[0] - 1e-12

    def test_other_cost_model_normalisation(self):
        bona, spoof = gaussian(1000, 1000, 1.0)
        trivial = min(M.dcf_weights(1.0, 1.0, 0.5))
        assert M.min_dcf(bona, spoof, c_miss=1.0, c_fa=1.0, p_spoof=0.5)[0] <= trivial


class TestCllrAndCalibration:
    def test_uninformative_is_one_bit(self):
        assert M.cllr(np.zeros(10), np.zeros(10)) == pytest.approx(1.0)

    def test_true_llr_beats_miscalibrated(self):
        sep = 2.0
        bona, spoof = gaussian(20000, 20000, sep)
        true_llr = M.cllr(sep * bona, sep * spoof)
        assert true_llr < M.cllr(3 * sep * bona, 3 * sep * spoof)
        assert true_llr < M.cllr(0.3 * sep * bona, 0.3 * sep * spoof)
        assert true_llr < 1.0

    def test_cllr_is_numerically_stable(self):
        assert np.isfinite(M.cllr(np.array([-2000.0, 2000.0]), np.array([-2000.0, 2000.0])))

    def test_calibration_recovers_gaussian_llr(self):
        sep = 2.0
        bona, spoof = gaussian(20000, 20000, sep, seed=1)
        a, b = fit_llr_calibration(bona, spoof)
        assert a == pytest.approx(sep, rel=0.05)
        assert abs(b) < 0.1
        raw = M.cllr(bona, spoof)
        calibrated = M.cllr(apply(a, b, bona), apply(a, b, spoof))
        assert calibrated <= raw
        assert calibrated == pytest.approx(M.cllr(sep * bona, sep * spoof), abs=1e-3)

    def test_calibration_stays_finite_when_separable(self):
        bona, spoof = gaussian(200, 200, 0.0)
        a, b = fit_llr_calibration(bona + 10, spoof)
        assert np.isfinite(a) and np.isfinite(b) and a > 0

    def test_calibration_fixes_scale_and_offset(self):
        bona, spoof = gaussian(10000, 10000, 2.0)
        a, b = fit_llr_calibration(0.1 * bona + 7, 0.1 * spoof + 7)
        assert a == pytest.approx(20.0, rel=0.05)
        assert b == pytest.approx(-140.0, rel=0.05)

    def test_p_synthetic(self):
        assert p_synthetic(np.array([0.0]))[0] == pytest.approx(0.5)
        p = p_synthetic(np.linspace(-5, 5, 11))
        assert np.all(np.diff(p) < 0)
        assert p_synthetic(np.array([0.0]), prior_spoof=0.05)[0] == pytest.approx(0.05)


class TestThresholds:
    def test_threshold_at_bona_far_gives_exact_far(self):
        bona, spoof = gaussian(10000, 10000, 2.0)
        t = M.threshold_at_bona_far(bona, 0.01)
        far, miss = M.rates_at(t, bona, spoof)
        assert far == pytest.approx(0.01)
        assert 0.0 < miss < 1.0

    def test_threshold_at_zero_far_flags_nothing(self):
        bona = np.array([3.0, 1.0, 2.0])
        assert M.rates_at(M.threshold_at_bona_far(bona, 0.0), bona, bona)[0] == 0.0

    def test_rates_at_hand_values(self):
        bona = np.array([0.0, 1.0, 2.0, 3.0])
        spoof = np.array([-1.0, 0.5, 1.0, 1.5])
        assert M.rates_at(1.0, bona, spoof) == (0.25, 0.5)


class TestBootstrap:
    def test_ci_contains_point_estimate(self):
        bona, spoof = gaussian(3000, 3000, 2.0)
        for metric in (M.eer, M.min_dcf, M.act_dcf, M.cllr, functools.partial(M.min_dcf, c_fa=1.0, p_spoof=0.5)):
            lo, hi = bootstrap_ci(bona, spoof, metric, n=200)
            point = M.as_scalar(metric(bona, spoof))
            assert lo <= point <= hi
            assert hi - lo < 0.1

    def test_fast_path_equals_materialised_resamples(self):
        bona, spoof = gaussian(800, 1200, 1.5)
        bona[:5] = spoof[:5]  # ties across classes exercise the stable-sort convention
        for fast, slow in (
            (M.eer, lambda b, s: M.eer(b, s)[0]),
            (M.min_dcf, lambda b, s: M.min_dcf(b, s)[0]),
            (M.act_dcf, lambda b, s: M.act_dcf(b, s)),
            (M.cllr, lambda b, s: M.cllr(b, s)),
        ):
            np.testing.assert_allclose(
                bootstrap_replicates(bona, spoof, fast, n=50, seed=3),
                bootstrap_replicates(bona, spoof, slow, n=50, seed=3),
                rtol=0,
                atol=1e-12,
            )

    def test_is_deterministic(self):
        bona, spoof = gaussian(500, 500, 1.0)
        assert bootstrap_ci(bona, spoof, M.eer, n=50, seed=7) == bootstrap_ci(bona, spoof, M.eer, n=50, seed=7)

    def test_paired_diff_zero_for_identical_systems(self):
        bona, spoof = gaussian(2000, 2000, 1.5)
        assert paired_bootstrap_diff(bona, spoof, bona, spoof, M.eer, n=100) == (0.0, 0.0, 0.0)

    def test_paired_diff_detects_improvement(self):
        bona_a, spoof_a = gaussian(3000, 3000, 1.5)
        bona_b, spoof_b = bona_a + 0.3, spoof_a - 0.3
        diff, lo, hi = paired_bootstrap_diff(bona_a, spoof_a, bona_b, spoof_b, M.eer, n=200)
        assert diff > 0 and lo > 0 and lo <= diff <= hi

    def test_paired_diff_requires_aligned_sizes(self):
        bona, spoof = gaussian(100, 100, 1.0)
        with pytest.raises(ValueError):
            paired_bootstrap_diff(bona, spoof, bona[:-1], spoof, M.eer, n=10)


def synthetic_eval(n_codecs: int = 12, n_attacks: int = 16, per_cell: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_codecs):
        codec = f"C{c:02d}"
        for i in range(per_cell):
            rows.append((f"bona_{codec}_{i}", "bonafide", "-", codec))
        for a in range(17, 17 + n_attacks):
            for i in range(per_cell // 4):
                rows.append((f"spoof_A{a}_{codec}_{i}", "spoof", f"A{a}", codec))
    protocol = pd.DataFrame(rows, columns=["utt_id", "key", "attack", "codec"])
    protocol["label"] = (protocol["key"] == "bonafide").astype(int)
    score = np.where(protocol["label"] == 1, rng.normal(1.5, 1, len(protocol)), rng.normal(-1.5, 1, len(protocol)))
    scores = pd.DataFrame({"utt_id": protocol["utt_id"], "score": score})
    return scores, protocol


class TestBreakdown:
    def test_row_counts_per_subset(self):
        scores, protocol = synthetic_eval()
        assert len(breakdown(scores, protocol, "overall")) == 2
        assert len(breakdown(scores, protocol, "codec")) == 12 * 2
        assert len(breakdown(scores, protocol, "phone_group")) == 2
        assert len(breakdown(scores, protocol, "attack")) == 16 * 2
        assert len(full_breakdown(scores, protocol, metrics=("eer",))) == 1 + 12 + 1 + 16

    def test_attack_rows_use_all_bona_fide(self):
        scores, protocol = synthetic_eval()
        n_bona = int((protocol["key"] == "bonafide").sum())
        rows = breakdown(scores, protocol, "attack", metrics=("eer",))
        assert {r["n_bona"] for r in rows} == {n_bona}
        assert [r["attack"] for r in rows] == [f"A{a}" for a in range(17, 33)]
        assert all(r["condition"] == "pooled" for r in rows)

    def test_phone_group_pools_c08_to_c11(self):
        scores, protocol = synthetic_eval()
        row = breakdown(scores, protocol, "phone_group", metrics=("eer",))[0]
        in_group = protocol["codec"].isin(PHONE_CODECS)
        assert row["condition"] == "C08-C11"
        assert row["n_bona"] == int((in_group & (protocol["key"] == "bonafide")).sum())
        assert row["n_spoof"] == int((in_group & (protocol["key"] == "spoof")).sum())

    def test_values_ci_and_base_columns(self):
        scores, protocol = synthetic_eval()
        rows = breakdown(scores, protocol, "overall", ci=True, n_boot=50, base={"run": "r0", "eval_set": "asv5_eval"})
        bona = scores.loc[protocol["key"] == "bonafide", "score"].to_numpy()
        spoof = scores.loc[protocol["key"] == "spoof", "score"].to_numpy()
        by_metric = {r["metric"]: r for r in rows}
        assert by_metric["eer"]["value"] == M.eer(bona, spoof)[0]
        assert by_metric["min_dcf"]["value"] == M.min_dcf(bona, spoof)[0]
        for r in rows:
            assert r["ci_low"] <= r["value"] <= r["ci_high"]
            assert r["run"] == "r0" and r["eval_set"] == "asv5_eval"
            assert set(r) <= set(results.COLUMNS)

    def test_subset_of_protocol_is_allowed_but_unknown_ids_are_not(self):
        scores, protocol = synthetic_eval()
        partial = breakdown(scores.iloc[::2], protocol, "overall", metrics=("eer",))[0]
        assert partial["n_bona"] + partial["n_spoof"] == len(scores) // 2
        with pytest.raises(ValueError, match="not in the protocol"):
            breakdown(pd.concat([scores, pd.DataFrame({"utt_id": ["ghost"], "score": [0.0]})]), protocol, "overall")
        with pytest.raises(ValueError, match="duplicate"):
            breakdown(pd.concat([scores, scores.iloc[:1]]), protocol, "overall")
        with pytest.raises(ValueError, match="unknown metrics"):
            breakdown(scores, protocol, "overall", metrics=("auc",))


class TestResultsCsv:
    def test_round_trip_and_header(self, tmp_path):
        path = tmp_path / "results.csv"
        results.append_rows(path, [{"run": "r1", "metric": "eer", "value": 0.0123, "n_bona": 10}])
        results.append_rows(
            path,
            [
                {
                    "run": "r1",
                    "metric": "min_dcf",
                    "value": float("nan"),
                    "notes": "x",
                    "timestamp": "2026-01-01T00:00:00+00:00",
                }
            ],
        )
        text = path.read_text(encoding="utf-8")
        assert text.splitlines()[0] == ",".join(results.COLUMNS)
        assert text.count("\n") == 3 and "\r" not in text
        df = results.read_results(path)
        assert list(df.columns) == results.COLUMNS
        assert len(df) == 2
        assert df.loc[0, "value"] == 0.0123 and df.loc[0, "n_bona"] == 10
        assert df.loc[0, "model"] == "" and df.loc[0, "timestamp"] != ""
        assert np.isnan(df.loc[1, "value"]) and df.loc[1, "timestamp"] == "2026-01-01T00:00:00+00:00"

    def test_rejects_unknown_columns_and_foreign_header(self, tmp_path):
        with pytest.raises(ValueError, match="unknown results.csv columns"):
            results.append_rows(tmp_path / "r.csv", [{"run": "r", "accuracy": 1.0}])
        other = tmp_path / "other.csv"
        other.write_text("a,b\n1,2\n")
        with pytest.raises(ValueError, match="different header"):
            results.append_rows(other, [{"run": "r"}])
        assert not (tmp_path / "r.csv").exists()

    def test_empty_rows_is_a_no_op(self, tmp_path):
        results.append_rows(tmp_path / "r.csv", [])
        assert not (tmp_path / "r.csv").exists()


class TestTDCF2019:
    def test_perfect_cm_hits_zero_and_trivial_cm_hits_one(self):
        rng = np.random.default_rng(0)
        rates = tdcf19.asv_error_rates(rng.normal(2, 1, 2000), rng.normal(-2, 1, 2000), rng.normal(0, 1, 2000))
        bona, spoof = gaussian(1000, 1000, 0.0)
        assert tdcf19.min_tdcf(bona + 10, spoof, rates)[0] == pytest.approx(0.0)
        assert tdcf19.min_tdcf(bona, spoof, rates)[0] == pytest.approx(1.0, abs=0.05)


@pytest.mark.skipif(official_pkg() is None, reason="official ASVspoof 5 evaluation package not available")
class TestOfficialParity:
    def test_track1_metrics_agree(self):
        scores, keys = official_check.synthetic_pair(6000, seed=1)
        rows, ok = official_check.compare(scores, keys, decimals=3)
        assert ok, official_check.format_table(rows)
        for r in rows:
            assert r["abs_diff"] < 1e-6  # the printed file carries far more than 3 decimals

    def test_tdcf_2019_matches_official_legacy_formula(self):
        spec = importlib.util.spec_from_file_location("asv5_calculate_modules", official_pkg() / "calculate_modules.py")
        modules = importlib.util.module_from_spec(spec)
        sys.dont_write_bytecode, previous = True, sys.dont_write_bytecode  # keep the reference clone clean
        try:
            spec.loader.exec_module(modules)
        finally:
            sys.dont_write_bytecode = previous
        rng = np.random.default_rng(0)
        tar, non, spf = rng.normal(2, 1, 3000), rng.normal(-2, 1, 3000), rng.normal(0.5, 1, 3000)
        bona, spoof = gaussian(2000, 2000, 2.0)
        rates = tdcf19.asv_error_rates(tar, non, spf)
        cost = {
            "Ptar": 0.95 * 0.99,
            "Pnon": 0.95 * 0.01,
            "Pspoof": 0.05,
            "Cmiss_asv": 1,
            "Cfa_asv": 10,
            "Cmiss_cm": 1,
            "Cfa_cm": 10,
        }
        curve, _ = modules.compute_tDCF_legacy(bona, spoof, rates[0], rates[1], rates[2], cost, False)
        assert tdcf19.min_tdcf(bona, spoof, rates)[0] == pytest.approx(float(np.min(curve)), abs=1e-12)
