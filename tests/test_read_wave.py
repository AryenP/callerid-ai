import numpy as np
import soundfile as sf

from callerid.data import dataset


def _flac(tmp_path, n=16000, seed=0):
    x = (np.random.default_rng(seed).standard_normal(n) * 3000).astype(np.int16)
    path = tmp_path / "x.flac"
    sf.write(path, x, 16000, subtype="PCM_16")
    return str(path)


def test_ffmpeg_decode_matches_libsndfile_exactly(tmp_path):
    path = _flac(tmp_path)
    ref, _ = sf.read(path, dtype="float32", always_2d=True)
    got, sr = dataset._read_ffmpeg(path)
    assert sr == 16000 and got.shape == ref.shape and np.array_equal(got, ref)


def test_read_wave_falls_back_to_ffmpeg_when_libsndfile_fails(tmp_path, monkeypatch):
    path = _flac(tmp_path)
    ref = dataset.read_wave(path)

    def broken(*args, **kwargs):
        raise RuntimeError("unknown error in flac decoder")

    monkeypatch.setattr(dataset.sf, "read", broken)
    assert np.array_equal(dataset.read_wave(path), ref)
