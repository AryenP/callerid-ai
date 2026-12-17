import shutil
import subprocess

import numpy as np
import pytest
from scipy.signal import chirp

from callerid.aug import g711
from callerid.aug.ffmpeg_codecs import available_encoders

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(
    FFMPEG is None or not {"pcm_mulaw", "pcm_alaw"} <= available_encoders(),
    reason="ffmpeg with pcm_mulaw/pcm_alaw encoders not available",
)

LAWS = {
    "mulaw": (g711.mulaw_encode, g711.mulaw_decode_int16, "mulaw"),
    "alaw": (g711.alaw_encode, g711.alaw_decode_int16, "alaw"),
}


def ffmpeg_encode(x16: np.ndarray, fmt: str) -> np.ndarray:
    args = [FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", "8000", "-ac", "1", "-i", "pipe:0",
            "-c:a", f"pcm_{fmt}", "-f", fmt, "pipe:1"]
    return np.frombuffer(subprocess.run(args, input=x16.tobytes(), capture_output=True, check=True).stdout, np.uint8)


def ffmpeg_decode(codes: np.ndarray, fmt: str) -> np.ndarray:
    args = [FFMPEG, "-hide_banner", "-loglevel", "error", "-f", fmt, "-ar", "8000", "-ac", "1", "-i", "pipe:0",
            "-f", "s16le", "-c:a", "pcm_s16le", "pipe:1"]
    return np.frombuffer(subprocess.run(args, input=codes.tobytes(), capture_output=True, check=True).stdout, np.int16)


def level(codes: np.ndarray, law: str) -> np.ndarray:
    """Signed quantiser level (monotonic in the input), undoing the sign/XOR coding."""
    if law == "mulaw":
        u = ~codes.astype(np.int32) & 0xFF
        positive = (u & 0x80) == 0
    else:
        u = codes.astype(np.int32) ^ 0x55
        positive = (u & 0x80) != 0
    mag = u & 0x7F
    return np.where(positive, mag, -mag - 1)


@pytest.fixture(scope="module")
def sweep_int16() -> np.ndarray:
    rng = np.random.default_rng(1234)
    t = np.arange(4 * 8000) / 8000.0
    x = 0.6 * chirp(t, f0=50.0, f1=3900.0, t1=t[-1], method="logarithmic") + 0.05 * rng.standard_normal(t.size)
    return np.clip(np.rint(x * 32768.0), -32768, 32767).astype(np.int16)


@needs_ffmpeg
@pytest.mark.parametrize("law", list(LAWS))
def test_encode_parity_with_ffmpeg_on_sweep(sweep_int16, law):
    encode, _, fmt = LAWS[law]
    diff = np.abs(level(encode(sweep_int16), law) - level(ffmpeg_encode(sweep_int16, fmt), law))
    assert diff.max() <= 1
    assert (diff == 0).mean() >= 0.97
    assert (diff <= 1).mean() >= 0.999


@needs_ffmpeg
@pytest.mark.parametrize("law", list(LAWS))
def test_encode_parity_with_ffmpeg_over_all_int16(law):
    """Every int16 value: ffmpeg's nearest-midpoint table differs from the
    ITU decision values by at most one code, and only in narrow bands."""
    encode, _, fmt = LAWS[law]
    allv = np.arange(-32768, 32768, dtype=np.int16)
    diff = np.abs(level(encode(allv), law) - level(ffmpeg_encode(allv, fmt), law))
    assert diff.max() <= 1
    assert (diff == 0).mean() >= 0.98


@needs_ffmpeg
@pytest.mark.parametrize("law", list(LAWS))
def test_decode_matches_ffmpeg_exactly(law):
    _, decode_int16, fmt = LAWS[law]
    codes = np.arange(256, dtype=np.uint8)
    assert np.array_equal(decode_int16(codes), ffmpeg_decode(codes, fmt))


@pytest.mark.parametrize("law", list(LAWS))
def test_roundtrip_quality_and_types(sweep_int16, law):
    encode, decode_int16, _ = LAWS[law]
    codes = encode(sweep_int16)
    assert codes.dtype == np.uint8 and codes.shape == sweep_int16.shape
    assert len(np.unique(codes)) > 200
    y = decode_int16(codes).astype(np.float64)
    x = sweep_int16.astype(np.float64)
    snr = 10 * np.log10(np.sum(x**2) / np.sum((x - y) ** 2))
    assert snr > 30.0


@pytest.mark.parametrize("law", list(LAWS))
def test_float_and_int16_inputs_agree(sweep_int16, law):
    encode, _, _ = LAWS[law]
    as_float = (sweep_int16.astype(np.float32) / 32768.0).astype(np.float32)
    assert np.array_equal(encode(as_float), encode(sweep_int16))
    dec = (g711.mulaw_decode if law == "mulaw" else g711.alaw_decode)(encode(as_float))
    assert dec.dtype == np.float32 and np.all(np.abs(dec) <= 1.0)


def test_mulaw_itu_segment_boundaries():
    """G.711 Table 2a: segment k of the 14-bit magnitude starts at these values."""
    starts = [0, 31, 95, 223, 479, 991, 2015, 4063]
    for seg, m in enumerate(starts):
        code = int(g711.mulaw_encode(np.array([4 * m], dtype=np.int16))[0]) ^ 0xFF
        assert (code >> 4, code & 0xF) == (seg, 0)
        if seg:
            prev = int(g711.mulaw_encode(np.array([4 * (m - 1)], dtype=np.int16))[0]) ^ 0xFF
            assert (prev >> 4, prev & 0xF) == (seg - 1, 15)
    assert g711.mulaw_encode(np.array([32767], dtype=np.int16))[0] == 0x80
    assert g711.mulaw_encode(np.array([-32768], dtype=np.int16))[0] == 0x00
    assert g711.mulaw_encode(np.array([0], dtype=np.int16))[0] == 0xFF


def test_alaw_itu_segment_boundaries():
    """G.711 Table 1a: segment k of the 13-bit magnitude starts at 0, 32, 64, ..., 2048."""
    starts = [0, 32, 64, 128, 256, 512, 1024, 2048]
    for seg, m in enumerate(starts):
        code = int(g711.alaw_encode(np.array([8 * m], dtype=np.int16))[0]) ^ 0xD5
        assert (code >> 4, code & 0xF) == (seg, 0)
        if seg:
            prev = int(g711.alaw_encode(np.array([8 * (m - 1)], dtype=np.int16))[0]) ^ 0xD5
            assert (prev >> 4, prev & 0xF) == (seg - 1, 15)
    neg = int(g711.alaw_encode(np.array([-8], dtype=np.int16))[0]) ^ 0x55
    assert (neg >> 4, neg & 0xF) == (0, 0)


def test_decode_tables_are_odd_symmetric():
    mu = g711.MULAW_TO_INT16.astype(np.int32)
    assert np.array_equal(mu[:128], -mu[128:])
    a = g711.ALAW_TO_INT16.astype(np.int32)
    assert np.array_equal(a[:128], -a[128:])
    assert mu.max() == 32124 and a.max() == 32256
