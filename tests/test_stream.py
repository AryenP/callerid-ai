import numpy as np
import pytest

from callerid.bench.audio import mulaw_encode, synthetic_call
from callerid.serve.stream import MULAW_LUT, StreamWindower, mulaw_to_float, pcm16_to_float


def itu_mulaw_expand(code: int) -> int:
    """G.711 table 2a written out by hand: segment e, step m -> (2m + 33) * 2**e - 33 on the 14-bit scale."""
    c = (~code) & 0xFF
    e, m = (c >> 4) & 0x07, c & 0x0F
    magnitude14 = (2 * m + 33) * 2**e - 33
    return -magnitude14 if c & 0x80 else magnitude14


def test_mulaw_lut_matches_itu_decode_for_all_256_codes():
    expected = np.array([itu_mulaw_expand(u) * 4 / 32768.0 for u in range(256)], dtype=np.float32)
    assert MULAW_LUT.dtype == np.float32 and MULAW_LUT.shape == (256,)
    np.testing.assert_array_equal(MULAW_LUT, expected)
    assert MULAW_LUT[0xFF] == 0.0 and MULAW_LUT[0x7F] == 0.0
    assert MULAW_LUT[0x80] == pytest.approx(32124 / 32768) and MULAW_LUT[0x00] == pytest.approx(-32124 / 32768)
    np.testing.assert_array_equal(MULAW_LUT[:128], -MULAW_LUT[128:])
    assert np.all(np.diff(MULAW_LUT[128:]) < 0) and np.all(np.diff(MULAW_LUT[:128]) > 0)


def test_mulaw_lut_tracks_the_continuous_mu_law_curve():
    mu = 255.0
    codes = np.arange(256)
    level = ((~codes & 0x7F) + 0.5) / 128.0
    continuous = np.sign(MULAW_LUT) * ((1 + mu) ** level - 1) / mu
    nonzero = np.abs(MULAW_LUT) > 0.01
    assert np.allclose(np.abs(MULAW_LUT[nonzero]), np.abs(continuous[nonzero]), rtol=0.08)


def test_encoder_inverts_lut_except_negative_zero():
    codes = np.arange(256, dtype=np.uint8)
    back = mulaw_encode(MULAW_LUT[codes])
    expected = codes.copy()
    expected[0x7F] = 0xFF
    np.testing.assert_array_equal(back, expected)


def test_round_trip_error_is_within_one_segment_step():
    x = np.linspace(-0.98, 0.98, 20001, dtype=np.float32)
    y = mulaw_to_float(mulaw_encode(x).tobytes())
    step = np.maximum(np.abs(x), 1 / 64) / 16
    assert np.all(np.abs(x - y) <= step + 1e-6)


def test_pcm16_decoding_scales_and_drops_a_dangling_byte():
    payload = np.array([0, 16384, -32768, 32767], dtype="<i2").tobytes() + b"\x01"
    np.testing.assert_allclose(pcm16_to_float(payload), [0.0, 0.5, -1.0, 32767 / 32768])


def _feed(windower: StreamWindower, x: np.ndarray, frame: int):
    out = []
    for i in range(0, len(x), frame):
        out.extend(windower.push(x[i:i + frame]))
    return out


@pytest.mark.parametrize("frame", [160, 133, 4096])
def test_windows_emit_on_hop_boundaries_with_16k_lengths(frame):
    rng = np.random.default_rng(1)
    x = rng.standard_normal(8000 * 6).astype(np.float32) * 0.1
    w = StreamWindower(sample_rate=8000, window_s=4.0, hop_s=1.0)
    windows = _feed(w, x, frame)
    assert [win.end_ms for win in windows] == [4000, 5000, 6000]
    assert all(win.wave.shape == (64000,) and win.wave.dtype == np.float32 for win in windows)
    assert w.emitted == 3 and w.silent == 0 and w.samples_received == 48000


def test_window_content_is_the_most_recent_four_seconds_in_order():
    x = np.arange(16000 * 7, dtype=np.float32) / 1e6
    w = StreamWindower(sample_rate=16000, window_s=4.0, hop_s=1.0, silence_rms=0.0)
    windows = _feed(w, x, 320)
    assert [win.end_ms for win in windows] == [4000, 5000, 6000, 7000]
    for win in windows:
        end = win.end_ms * 16
        np.testing.assert_array_equal(win.wave, x[end - 64000:end])


def test_silent_windows_are_skipped_and_counted():
    rng = np.random.default_rng(2)
    quiet = np.zeros(8000 * 4, dtype=np.float32)
    loud = rng.standard_normal(8000 * 2).astype(np.float32) * 0.1
    w = StreamWindower(sample_rate=8000, silence_rms=1e-3)
    windows = _feed(w, np.concatenate([quiet, loud]), 160)
    assert w.silent == 1
    assert [win.end_ms for win in windows] == [5000, 6000]
    assert all(win.rms > 1e-3 for win in windows)


def test_resampled_window_keeps_the_tone_and_its_level():
    t = np.arange(8000 * 4) / 8000
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    w = StreamWindower(sample_rate=8000)
    (win,) = w.push(x)
    spectrum = np.abs(np.fft.rfft(win.wave))
    assert np.argmax(spectrum) == 440 * 4
    rms_out = float(np.sqrt(np.mean(win.wave**2)))
    assert rms_out == pytest.approx(0.3 / np.sqrt(2), rel=0.02)


def test_configurable_window_and_hop():
    w = StreamWindower(sample_rate=8000, window_s=2.0, hop_s=0.5, silence_rms=0.0)
    windows = _feed(w, np.ones(8000 * 3, dtype=np.float32) * 0.1, 160)
    assert [win.end_ms for win in windows] == [2000, 2500, 3000]
    assert all(win.wave.shape == (32000,) for win in windows)
    with pytest.raises(ValueError):
        StreamWindower(sample_rate=8000, window_s=1.0, hop_s=2.0)
    with pytest.raises(ValueError):
        StreamWindower(sample_rate=11025)


def test_synthetic_call_is_deterministic_and_phone_band_limited():
    a, b = synthetic_call(3.0, seed=7), synthetic_call(3.0, seed=7)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (24000,) and np.max(np.abs(a)) <= 0.25 + 1e-6
    spectrum = np.abs(np.fft.rfft(a))
    freqs = np.fft.rfftfreq(len(a), 1 / 8000)
    assert spectrum[freqs > 3800].sum() < 0.05 * spectrum.sum()
