"""ASVspoof 2021 LA eval (la21): keys parsing, audio paths, per-condition breakdown, opt-in download."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from callerid.data import check
from callerid.data.protocols import COLUMNS, LA21_CONDITIONS, LAYOUT, load_protocol
from callerid.eval.breakdown import (
    CODEC_GROUPS,
    LA21_CODEC_NAMES,
    LA21_SEEN,
    LA21_SEEN_LABEL,
    LA21_UNSEEN,
    LA21_UNSEEN_LABEL,
    breakdown,
    condition_name,
    full_breakdown,
)

REPO = Path(__file__).resolve().parents[1]
# (codec, transmission) pairs exactly as they occur in keys/LA/CM/trial_metadata.txt.
CHANNELS = [
    ("none", "-"),
    ("alaw", "ita_tx"),
    ("pstn", "mad_tx"),
    ("g722", "loc_tx"),
    ("ulaw", "sin_tx"),
    ("gsm", "loc_tx"),
    ("opus", "ita_tx"),
]
ATTACKS = ["A07", "A16", "A19"]


def keys_lines(n_bona: int = 4, per_attack: int = 2) -> list[str]:
    """Every channel gets bona fide and spoof trials in the eval phase, plus a few progress and
    hidden-track rows that the loader must drop."""
    lines, k = [], 0
    for codec, tx in CHANNELS:
        for i in range(n_bona):
            lines.append(f"LA_{i % 3:04d} LA_E_{k:07d} {codec} {tx} bonafide bonafide notrim eval")
            k += 1
        for attack in ATTACKS:
            for _ in range(per_attack):
                lines.append(f"LA_{k % 3:04d} LA_E_{k:07d} {codec} {tx} {attack} spoof notrim eval")
                k += 1
        lines.append(f"LA_0001 LA_E_{k:07d} {codec} {tx} A07 spoof notrim progress")
        lines.append(f"LA_0001 LA_E_{k + 1:07d} {codec} {tx} bonafide bonafide only_speech hidden")
        k += 2
    return lines


def write_keys(root: Path, lines: list[str]) -> Path:
    layout = LAYOUT["la21"]
    path = root / layout.protocol_dirs[0] / layout.protocol_files["eval"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def root(tmp_path) -> Path:
    write_keys(tmp_path, keys_lines())
    return tmp_path


def test_la21_schema_and_eval_phase_only(root):
    df = load_protocol("la21", "eval", root)
    assert list(df.columns) == COLUMNS
    n_per_channel = 4 + len(ATTACKS) * 2
    assert len(df) == len(CHANNELS) * n_per_channel
    assert df["key"].value_counts().to_dict() == {"spoof": 7 * 6, "bonafide": 7 * 4}
    assert (df["label"] == (df["key"] == "bonafide").astype(int)).all()
    assert (df["dataset"] == "la21").all() and (df["split"] == "eval").all()
    assert df["utt_id"].is_unique


def test_la21_condition_attack_and_transmission_columns(root):
    df = load_protocol("la21", "eval", root)
    assert sorted(df["codec"].unique()) == [f"LA-C{i}" for i in range(1, 8)]
    for codec, tx in CHANNELS:
        rows = df[df["codec"] == LA21_CONDITIONS[codec]]
        assert set(rows["codec_q"]) == {tx}
    assert df.loc[df.label == 1, "attack"].eq("-").all()
    assert sorted(df.loc[df.label == 0, "attack"].unique()) == ATTACKS
    assert (df["gender"] == "-").all()
    assert set(df["speaker"]) <= {"LA_0000", "LA_0001", "LA_0002"}


def test_la21_audio_paths_resolve(root):
    df = load_protocol("la21", "eval", root)
    first = Path(df["path"].iloc[0])
    assert first.is_absolute()
    assert df["path"].iloc[0].endswith("2021/ASVspoof2021_LA_eval/flac/LA_E_0000000.flac")
    first.parent.mkdir(parents=True)
    first.write_bytes(b"")
    assert first.is_file()


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ("LA_0001 LA_E_0000001 alaw ita_tx A07 spoof notrim", "expected 8 fields"),
        ("LA_0001 LA_E_0000001 amr ita_tx A07 spoof notrim eval", "unknown codec 'amr'"),
        ("LA_0001 LA_E_0000001 alaw ita_tx A07 fake notrim eval", "key 'fake'"),
        # Rows of the dropped phases are validated too, so a corrupt keys file never loads quietly.
        ("LA_0001 LA_E_0000001 amr ita_tx A07 spoof notrim progress", "unknown codec"),
    ],
)
def test_la21_rejects_malformed_rows(tmp_path, line, match):
    write_keys(tmp_path, [*keys_lines(1, 1), line])
    with pytest.raises(ValueError, match=match):
        load_protocol("la21", "eval", tmp_path)


def test_la21_is_eval_only_and_reported_missing(tmp_path):
    with pytest.raises(ValueError, match="unknown split 'train'"):
        load_protocol("la21", "train", tmp_path)
    with pytest.raises(FileNotFoundError, match="la21/eval"):
        load_protocol("la21", "eval", tmp_path)
    report = check.check_all(tmp_path, n_files=1)
    assert report["datasets"]["la21"]["eval"]["status"] == "missing"


def test_la21_in_data_check(root):
    r = check.check_split("la21", "eval", root, n_files=5)
    assert r["status"] == "ok" and r["n"] == 7 * 10
    assert r["by_codec"] == {f"LA-C{i}": 10 for i in range(1, 8)}
    assert r["files_found"] == 0 and not r["audio_dir_exists"]


def scored(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    protocol = load_protocol("la21", "eval", root)
    rng = np.random.default_rng(0)
    score = np.where(protocol["label"] == 1, rng.normal(1.0, 1, len(protocol)), rng.normal(-1.0, 1, len(protocol)))
    return pd.DataFrame({"utt_id": protocol["utt_id"], "score": score}), protocol


def test_breakdown_per_condition_with_readable_notes(root):
    scores, protocol = scored(root)
    rows = breakdown(scores, protocol, "codec", metrics=("eer",), base={"eval_set": "la21_eval"})
    assert [r["condition"] for r in rows] == [f"LA-C{i}" for i in range(1, 8)]
    assert all(r["n_bona"] == 4 and r["n_spoof"] == 6 for r in rows)
    notes = {r["condition"]: r["notes"] for r in rows}
    assert notes["LA-C1"] == "none; no transmission channel"
    for c in LA21_SEEN:
        assert notes[c] == f"{LA21_CODEC_NAMES[c]}; codec type seen in telephony augmentation"
    for c in LA21_UNSEEN:
        assert notes[c] == f"{LA21_CODEC_NAMES[c]}; codec type not in telephony augmentation"
    assert [LA21_CODEC_NAMES[c] for c in LA21_SEEN] == ["a-law", "μ-law", "GSM"]
    assert [LA21_CODEC_NAMES[c] for c in LA21_UNSEEN] == ["PSTN", "G.722", "Opus"]


def test_breakdown_seen_and_unseen_groups(root):
    scores, protocol = scored(root)
    rows = breakdown(scores, protocol, "phone_group", metrics=("eer",), codec_groups=CODEC_GROUPS["la21"])
    assert [r["condition"] for r in rows] == [LA21_SEEN_LABEL, LA21_UNSEEN_LABEL]
    assert all(r["n_bona"] == 3 * 4 and r["n_spoof"] == 3 * 6 for r in rows)
    assert "seen in telephony augmentation" in rows[0]["notes"]
    assert "not in telephony augmentation" in rows[1]["notes"]
    # Base notes are kept in front of the condition note.
    row = breakdown(scores, protocol, "codec", metrics=("eer",), base={"notes": "reduced tier"})[0]
    assert row["notes"] == "reduced tier; none; no transmission channel"


def test_full_breakdown_passes_codec_groups(root):
    scores, protocol = scored(root)
    rows = full_breakdown(scores, protocol, metrics=("eer",), codec_groups=CODEC_GROUPS["la21"])
    assert [r["subset"] for r in rows].count("phone_group") == 2
    assert len(rows) == 1 + 7 + 2 + len(ATTACKS)


def test_asv5_phone_group_and_notes_unchanged():
    protocol = pd.DataFrame(
        {
            "utt_id": [f"u{i}" for i in range(8)],
            "key": ["bonafide", "spoof"] * 4,
            "attack": ["-", "A17"] * 4,
            "codec": ["C08", "C08", "C11", "C11", "C00", "C00", "C01", "C01"],
        }
    )
    scores = pd.DataFrame({"utt_id": protocol["utt_id"], "score": np.arange(8.0)})
    default = breakdown(scores, protocol, "phone_group", metrics=("eer",))
    named = breakdown(scores, protocol, "phone_group", metrics=("eer",), codec_groups=CODEC_GROUPS["asv5"])
    assert default == named
    assert default[0]["condition"] == "C08-C11" and default[0]["n_bona"] == 2
    assert all("notes" not in r for r in breakdown(scores, protocol, "codec", metrics=("eer",)))


def test_condition_name():
    assert condition_name("LA-C4") == "LA-C4 G.722"
    assert condition_name("LA-C5") == "LA-C5 μ-law"
    assert condition_name("C08") == "C08"


# --- scripts/fetch_data.sh -------------------------------------------------------------------------

FETCH = REPO / "scripts" / "fetch_data.sh"
needs_bash = pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="needs bash")


def run_fetch(data: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "DATA": str(data), "HOST_DRIVE": str(data), "MARGIN_GB": "0"}
    return subprocess.run(["bash", str(FETCH), *args], env=env, capture_output=True, text=True, timeout=60)


def archive_names() -> tuple[list[str], list[str]]:
    """(default archives, la21 archives) from the script's `fetch NAME ...` lines."""
    text = FETCH.read_text()
    la21_block = text[text.index('if [ "$TARGET" = la21 ]') :]
    la21_block = la21_block[: la21_block.index("\nfi\n")]
    la21 = re.findall(r"^\s*fetch (\S+) ", la21_block, re.M)
    every = re.findall(r"^\s*fetch (\S+) ", text, re.M)
    return [n for n in every if n not in la21], la21


def test_fetch_script_la21_archives():
    default, la21 = archive_names()
    assert la21 == ["LA-keys-full.tar.gz", "ASVspoof2021_LA_eval.tar.gz"]
    assert "LA.zip" in default and not set(default) & set(la21)


@needs_bash
def test_fetch_la21_is_opt_in(tmp_path):
    """With every marker present nothing is downloaded, so this exercises only the target dispatch."""
    default, la21 = archive_names()
    (tmp_path / "done").mkdir()
    for name in default + la21:
        (tmp_path / "done" / f"{name}.ok").touch()

    out = run_fetch(tmp_path)
    assert out.returncode == 0, out.stderr
    log = (tmp_path / "fetch.log").read_text()
    assert "skip LA.zip (done)" in log and "all archives processed" in log
    assert not any(name in log for name in la21)

    (tmp_path / "fetch.log").unlink()
    out = run_fetch(tmp_path, "la21")
    assert out.returncode == 0, out.stderr
    log = (tmp_path / "fetch.log").read_text()
    assert [f"skip {n} (done)" in log for n in la21] == [True, True]
    assert "la21 archives processed" in log and "LA.zip" not in log

    bad = run_fetch(tmp_path, "la2021")
    assert bad.returncode == 2 and "usage" in bad.stderr
