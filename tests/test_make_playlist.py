import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from make_playlist import select_clips, to_phone_wav  # noqa: E402


def _protocol(n_bona: int = 50, attacks: tuple[str, ...] = ("A07", "A08", "A09"), per_attack: int = 20):
    rows = [(f"B{i:03d}", "bonafide", "-") for i in range(n_bona)]
    rows += [(f"{a}_{i:03d}", "spoof", a) for a in attacks for i in range(per_attack)]
    df = pd.DataFrame(rows, columns=["utt_id", "key", "attack"])
    df["path"] = "/nowhere/" + df["utt_id"] + ".flac"
    return df


def test_selection_is_stratified_blind_and_reproducible():
    df = _protocol()
    a = select_clips(df, n_bona=4, n_spoof=7, seed=3)
    b = select_clips(df, n_bona=4, n_spoof=7, seed=3)
    assert a.equals(b)
    assert list(a.columns) == ["clip", "utt_id", "key", "attack", "path"]
    assert list(a["clip"]) == [f"clip_{i:02d}.wav" for i in range(1, 12)]
    assert (a["key"] == "bonafide").sum() == 4 and (a["key"] == "spoof").sum() == 7
    counts = a.loc[a["key"] == "spoof", "attack"].value_counts()
    assert set(counts.index) == {"A07", "A08", "A09"} and counts.max() - counts.min() <= 1
    # Blind: the order does not reveal the key (bona fide clips are not all first).
    assert list(a["key"]) != sorted(a["key"]) and list(a["key"]) != sorted(a["key"], reverse=True)
    assert len(set(a["utt_id"])) == len(a)


def test_selection_respects_minimum_duration_and_errors_when_short():
    df = _protocol(n_bona=5, per_attack=3)
    dur = pd.Series(2.0, index=df.index)
    dur.iloc[:3] = 4.0  # only three bona fide clips are long enough
    with pytest.raises(ValueError, match="not enough clips"):
        select_clips(df, n_bona=4, n_spoof=2, seed=0, duration_s=dur)
    dur[df["key"] == "spoof"] = 5.0
    out = select_clips(df, n_bona=3, n_spoof=2, seed=0, duration_s=dur)
    assert set(out.loc[out["key"] == "bonafide", "utt_id"]) == {"B000", "B001", "B002"}


def test_to_phone_wav_resamples_normalises_and_reports_duration(tmp_path):
    sr = 16_000
    t = np.arange(2 * sr) / sr
    x = (0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    src, dst = tmp_path / "src.flac", tmp_path / "clip_01.wav"
    sf.write(src, x, sr)
    dur = to_phone_wav(src, dst, 8000)
    y, out_sr = sf.read(dst, dtype="float32")
    assert out_sr == 8000 and dur == pytest.approx(2.0)
    assert y.ndim == 1 and len(y) == 16_000
    assert np.max(np.abs(y)) == pytest.approx(0.5, abs=0.02)
    assert sf.info(dst).subtype == "PCM_16"
