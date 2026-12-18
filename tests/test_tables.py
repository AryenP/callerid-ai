import pandas as pd

from callerid.report import tables


def _row(run, metric, value, subset="full", eval_set="asv5_eval", condition="overall", **kw):
    base = {
        "run": run,
        "eval_set": eval_set,
        "subset": subset,
        "condition": condition,
        "attack": "",
        "metric": metric,
        "value": value,
        "ci_low": "",
        "ci_high": "",
        "n_bona": 10,
        "n_spoof": 90,
        "scope": "",
        "concurrency": None,
        "p50_ms": None,
        "p95_ms": None,
        "timestamp": "2026-12-17T00:00:00",
    }
    return {**base, **kw}


def test_cell_reads_only_the_requested_subset():
    df = pd.DataFrame(
        [
            _row(tables.HEADLINE, "eer", 0.07),
            _row(tables.HEADLINE, "eer", 0.05, subset="full_mc3", timestamp="2026-12-18T00:00:00"),
        ]
    )
    assert tables.cell(df, tables.HEADLINE, "asv5_eval", "overall", "eer", True, ci=False) == "7.00"
    assert tables.cell(df, tables.HEADLINE, "asv5_eval", "overall", "eer", True, ci=False, subset="full_mc3") == "5.00"


def test_table2_marks_the_headline_and_adds_its_multicrop_row():
    df = pd.DataFrame(
        [
            _row(tables.HEADLINE, "eer", 0.07),
            _row(tables.HEADLINE, "eer", 0.05, subset="full_mc3"),
            _row("r3_wavlm_asv5_clean", "eer", 0.10),
        ]
    )
    out = tables.table2(df)
    assert "(headline)**" in out and "3-crop" in out and "R3 WavLM" in out
    assert out.index("R3 WavLM") < out.index("(headline)")


def test_table5_keeps_each_backend_to_its_own_rows():
    df = pd.DataFrame(
        [
            _row(
                tables.HEADLINE,
                "latency",
                0,
                concurrency=4,
                p50_ms=50.0,
                p95_ms=55.0,
                eval_set="synthetic_calls",
                scope="L3",
            ),
            _row(
                f"{tables.HEADLINE}_trt_fp16",
                "latency",
                0,
                concurrency=4,
                p50_ms=9.0,
                p95_ms=17.0,
                eval_set="synthetic_calls",
                scope="L3",
            ),
            _row(
                "r1_wavlm_la19",
                "latency",
                0,
                concurrency=4,
                p50_ms=999.0,
                p95_ms=999.0,
                eval_set="synthetic_calls",
                scope="L3",
            ),
        ]
    )
    out = tables.table5(df)
    assert "PyTorch bf16 | 4 |" in out and "TensorRT FP16 | 4 |" in out
    assert "999" not in out and "50.0 / 55.0" in out and "9.0 / 17.0" in out
    assert tables.table5(df.iloc[2:]) == "—"


def test_table3_reads_codec_and_phone_group_subsets():
    df = pd.DataFrame(
        [
            _row(tables.HEADLINE, "eer", 0.05, subset="codec", condition="C09", attack="pooled"),
            _row(tables.HEADLINE, "eer", 0.08, subset="phone_group", condition=tables.PHONE_LABEL, attack="pooled"),
        ]
    )
    out = tables.table3(df)
    assert "| C09 AMR-NB 8k | 5.00" in out and "pooled** | 8.00" in out

