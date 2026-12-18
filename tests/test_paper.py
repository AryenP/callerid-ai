import json
import re
import shutil
from pathlib import Path

import pytest

from callerid.report import paper
from callerid.report.results import append_rows

ROOT = Path(__file__).resolve().parents[1]
R3, R4, R1 = "r3_wavlm_asv5_clean", "r4_wavlm_asv5_tel", "r1_wavlm_la19"


def _rows() -> list[dict]:
    ev = {"eval_set": "asv5_eval", "timestamp": "2026-12-17T10:00:00+00:00"}
    rows = [
        {**ev, "run": R4, "subset": "full", "condition": "overall", "metric": "eer", "value": 0.1234,
         "ci_low": 0.12, "ci_high": 0.13, "n_bona": 1000, "n_spoof": 20000},
        {**ev, "run": R4, "subset": "full", "condition": "overall", "metric": "min_dcf", "value": 0.25},
        {**ev, "run": R4, "subset": "full", "condition": "overall", "metric": "spoof_miss_at_dev_thr", "value": 0.4},
        {**ev, "run": R4, "subset": "phone_group", "condition": "C08-C11", "attack": "pooled", "metric": "eer",
         "value": 0.15, "n_bona": 300, "n_spoof": 6000},
        {**ev, "run": R3, "subset": "phone_group", "condition": "C08-C11", "attack": "pooled", "metric": "eer",
         "value": 0.17},
        {**ev, "run": R4, "subset": "codec", "condition": "C00", "attack": "pooled", "metric": "eer", "value": 0.05},
        {**ev, "run": R4, "subset": "codec", "condition": "C09", "attack": "pooled", "metric": "min_dcf", "value": 0.5},
        {**ev, "run": R4, "subset": "attack", "condition": "pooled", "attack": "A18", "metric": "eer", "value": 0.3},
        {**ev, "run": R4, "subset": "attack", "condition": "pooled", "attack": "A17", "metric": "eer", "value": 0.1},
        {"run": R1, "eval_set": "synthetic_calls", "subset": "serve", "condition": "4 calls x 60.0s",
         "metric": "latency", "value": 51.0, "scope": "L3", "concurrency": 4, "p50_ms": 51.0, "p95_ms": 55.5,
         "gpu": "RTX_Test"},
        {"run": R1, "eval_set": "synthetic_calls", "subset": "serve", "condition": "4 calls x 60.0s",
         "metric": "windows_dropped", "value": 2, "scope": "server", "concurrency": 4},
        {"run": R1, "eval_set": "synthetic_windows", "subset": "model", "condition": "B1 x 64000 samples",
         "metric": "latency", "value": 16.7, "scope": "L1-offline", "p50_ms": 16.7, "p95_ms": 45.2},
        {"run": R4, "eval_set": "freshtts_eval", "subset": "attack", "condition": "pooled", "attack": "sys_a",
         "metric": "eer", "value": 0.2},
        {"run": R4, "eval_set": "freshtts_eval", "subset": "codec", "condition": "G711U", "attack": "pooled",
         "metric": "eer", "value": 0.25},
    ]
    # Every row carries the fixed stamp: append_rows fills a missing one with the current UTC time, which made
    # ResultsAsOf depend on the clock.
    return [{"timestamp": ev["timestamp"], **r} for r in rows]


@pytest.fixture()
def results(tmp_path: Path) -> tuple[Path, Path]:
    csv = tmp_path / "results.csv"
    append_rows(csv, _rows())
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / f"latency_offline_{R1}_onnx_int8.json").write_text(
        json.dumps({"configs": [{"batch": 1, "samples": 64000, "p50_ms": 107.5}]}))
    (raw / f"onnx_parity_{R1}.json").write_text(
        json.dumps({"fp32": {"n": 800, "max_abs_diff": 8.47e-05}, "int8": {"n": 800, "max_abs_diff": 7.59}}))
    (raw / f"replay_{R1}_c4.json").write_text(json.dumps({"duration_s": 60.0, "windows_measured": 200}))
    return csv, raw


def test_macros_from_synthetic_results(results, tmp_path):
    m, _ = paper.generate(*results, tmp_path / "gen")
    assert m["RfourEvalEER"] == "12.34"
    assert (m["RfourEvalEERlo"], m["RfourEvalEERhi"]) == ("12.00", "13.00")
    assert m["RfourEvalMinDCF"] == "0.2500"
    assert m["RfourEvalMiss"] == "40.00"
    assert m["RfourPhoneEER"] == "15.00"  # breakdown rows carry attack="pooled"
    assert m["RfourCleanEER"] == "5.00"
    assert m["RfourVsRthreePhoneEER"] == "$-2.00$"
    assert m["AsvEvalNBona"] == "1,000" and m["AsvPhoneNSpoof"] == "6,000"
    assert (m["RfourWorstAttack"], m["RfourWorstAttackEER"]) == ("A18", "30.00")
    assert m["ServeRun"] == "R1" and m["ServeMaxCalls"] == "4" and m["ServeDroppedTotal"] == "2"
    assert (m["ServeMaxCallsLthreePfifty"], m["ServeMaxCallsLthreePninetyfive"]) == ("51.0", "55.5")
    assert m["ServeGpu"] == r"RTX\_Test"
    assert m["ServeCallSeconds"] == "60" and m["ServeMaxCallsWindows"] == "200"
    assert m["OfflineGpuPfifty"] == "16.7"
    assert m["OnnxIntCpuPfifty"] == "107.5" and m["OnnxIntMaxDiff"] == "7.59"
    assert m["OnnxFpMaxDiff"] == r"$8.5\times10^{-5}$"
    assert m["FreshNSystems"] == "1" and m["RfourFreshTelEER"] == "25.00"
    assert m["ResultsAsOf"] == "2026-12-17"


def test_missing_runs_are_pending(results, tmp_path):
    m, tables = paper.generate(*results, tmp_path / "gen")
    for name in ("RfiveEvalEER", "RthreeEvalEER", "RfiveVsRfourPhoneEER", "RfourMalafideEER", "RzeroLaEER",
                 "ServeOneCallLthreePfifty", "OnnxFpCpuPfifty", "RfourFreshEER", "RfourFreshCleanEER"):
        assert m[name] == paper.PENDING, name
    assert paper.PENDING in tables["asv5"] and paper.PENDING in tables["codecs"]


def test_catalogue_is_independent_of_data(results, tmp_path):
    full, _ = paper.generate(*results, tmp_path / "a")
    empty, tables = paper.generate(tmp_path / "absent.csv", tmp_path / "no_raw", tmp_path / "b")
    assert full.keys() == empty.keys()
    measured = {k for k, v in empty.items() if v != paper.PENDING}
    assert measured == {k for k in empty if k.startswith("Pub")} | {"ResultsRows"}
    assert empty["ResultsRows"] == "0"
    assert paper.PENDING in tables["serving"] and paper.PENDING in tables["fresh"]


def test_macros_file_defines_each_name_once(results, tmp_path):
    m, _ = paper.generate(*results, tmp_path / "gen")
    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (tmp_path / "gen" / "macros.tex").read_text())
    assert sorted(names) == sorted(m) and len(names) == len(set(names))


def _columns(spec: str) -> int:
    return len(re.findall(r"[lcr]", spec))


@pytest.mark.parametrize("name", list(paper.TABLES))
def test_tables_are_booktabs_fragments(results, tmp_path, name):
    paper.generate(*results, tmp_path / "gen")
    text = (tmp_path / "gen" / f"table_{name}.tex").read_text()
    assert text.isascii() and "nan" not in text
    lines = [ln for ln in text.splitlines() if not ln.startswith("%")]
    spec = re.fullmatch(r"\\begin\{tabular\}\{([lcr]+)\}", lines[0]).group(1)
    assert lines[1] == r"\toprule" and lines[3] == r"\midrule"
    assert lines[-2:] == [r"\bottomrule", r"\end{tabular}"]
    for ln in lines[2:-2]:
        if ln == r"\midrule":
            continue
        assert ln.endswith(r" \\"), ln
        assert len(re.findall(r"(?<!\\)&", ln)) == _columns(spec) - 1, ln


def test_main_tex_passes_static_check(results, tmp_path):
    work = tmp_path / "paper"
    work.mkdir()
    for f in ("main.tex", "refs.bib"):
        shutil.copy(ROOT / "paper" / f, work / f)
    m, _ = paper.generate(*results, work / "generated")
    assert paper.check(work, m) == []


def test_check_reports_undefined_macro_and_bad_cite(results, tmp_path):
    work = tmp_path / "paper"
    work.mkdir()
    (work / "refs.bib").write_text("@article{known,\n title={x}\n}\n")
    (work / "main.tex").write_text("\\RfourNoSuchMacro \\cite{known,unknown} \\input{generated/missing}\n")
    m, _ = paper.generate(*results, work / "generated")
    problems = paper.check(work, m)
    assert any("RfourNoSuchMacro" in p for p in problems)
    assert any("unknown cite key unknown" in p for p in problems)
    assert any("generated/missing" in p for p in problems)


def test_multicrop_rows_do_not_replace_single_window_numbers(tmp_path):
    rows = [
        {"run": R4, "eval_set": "asv5_eval", "subset": "full", "condition": "overall", "metric": "eer",
         "value": 0.0724, "timestamp": "2026-12-17T10:00:00+00:00"},
        {"run": R4, "eval_set": "asv5_eval", "subset": "full_mc3", "condition": "overall", "metric": "eer",
         "value": 0.0600, "timestamp": "2026-12-18T10:00:00+00:00"},
    ]
    csv = tmp_path / "results.csv"
    append_rows(csv, rows)
    m = paper.macros(paper.load(csv), tmp_path)
    assert m["RfourEvalEER"] == "7.24"

