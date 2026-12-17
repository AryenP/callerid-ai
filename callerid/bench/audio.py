"""Call audio for the replay client: files or deterministic synthetic speech-like signals, plus G.711 mu-law encode."""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

PHONE_RATE = 8000
FRAME_MS = 20
FRAME_SAMPLES = PHONE_RATE * FRAME_MS // 1000
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg"}


def mulaw_encode(x: np.ndarray) -> np.ndarray:
    """ITU-T G.711 segment encoder on float input in [-1, 1]; inverse of callerid.serve.stream.MULAW_LUT."""
    pcm14 = np.clip(np.round(np.asarray(x, dtype=np.float64) * 32768.0), -32768, 32767).astype(np.int32) >> 2
    sign = np.where(pcm14 < 0, 0x80, 0x00)
    magnitude = np.minimum(np.abs(pcm14), 8158) + 33
    exponent = np.floor(np.log2(magnitude)).astype(np.int32) - 5
    mantissa = (magnitude >> (exponent + 1)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8)


def to_phone_rate(x: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == PHONE_RATE:
        return x.astype(np.float32)
    g = math.gcd(PHONE_RATE, sample_rate)
    return resample_poly(x, PHONE_RATE // g, sample_rate // g).astype(np.float32)


def list_audio_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_SUFFIXES)


def load_call_audio(paths: Sequence[Path], duration_s: float, rng: np.random.Generator) -> np.ndarray:
    """Concatenate files in a random order (resampled to 8 kHz, mono) until ``duration_s``, then truncate."""
    import soundfile as sf

    target = round(duration_s * PHONE_RATE)
    parts: list[np.ndarray] = []
    total = 0
    order = rng.permutation(len(paths))
    k = 0
    while total < target:
        x, sr = sf.read(paths[order[k % len(order)]], dtype="float32", always_2d=True)
        x8 = to_phone_rate(x.mean(axis=1), sr)
        parts.append(x8)
        total += len(x8)
        k += 1
    return np.concatenate(parts)[:target]


def synthetic_call(duration_s: float, seed: int, sample_rate: int = PHONE_RATE) -> np.ndarray:
    """Speech-like signal: voiced harmonic segments with a wandering f0, unvoiced noise bursts, short pauses.

    Band-limited to 300-3400 Hz like a narrowband phone channel. Deterministic for a given seed.
    """
    rng = np.random.default_rng(seed)
    n = round(duration_s * sample_rate)
    out = np.zeros(n, dtype=np.float64)
    f0_base = rng.uniform(95.0, 230.0)
    pos = 0
    while pos < n:
        seg = round(rng.uniform(0.15, 0.9) * sample_rate)
        seg = min(seg, n - pos)
        t = np.arange(seg) / sample_rate
        kind = rng.choice(("voiced", "unvoiced", "pause"), p=(0.6, 0.25, 0.15))
        if kind == "voiced":
            f0 = f0_base * (1.0 + 0.08 * np.sin(2 * np.pi * rng.uniform(1.5, 4.0) * t) + rng.uniform(-0.1, 0.1))
            phase = 2 * np.pi * np.cumsum(f0) / sample_rate
            y = sum(np.sin(h * phase + rng.uniform(0, 2 * np.pi)) / h for h in range(1, 9))
            y *= 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2.0, 6.0) * t) ** 2
        elif kind == "unvoiced":
            y = rng.standard_normal(seg) * 0.4
        else:
            y = rng.standard_normal(seg) * 0.002
        fade = np.minimum(1.0, np.minimum(np.arange(seg), seg - 1 - np.arange(seg)) / (0.01 * sample_rate))
        out[pos:pos + seg] = y * fade
        pos += seg
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=sample_rate, output="sos")
    out = sosfilt(sos, out)
    return (0.25 * out / (np.max(np.abs(out)) + 1e-9)).astype(np.float32)


def mulaw_frames(x8k: np.ndarray, frame_samples: int = FRAME_SAMPLES) -> Iterator[bytes]:
    """Consecutive mu-law frames; the last one is zero-padded (mu-law 0xFF) to a full frame."""
    codes = mulaw_encode(x8k)
    pad = (-len(codes)) % frame_samples
    if pad:
        codes = np.concatenate([codes, np.full(pad, 0xFF, dtype=np.uint8)])
    for i in range(0, len(codes), frame_samples):
        yield codes[i:i + frame_samples].tobytes()
