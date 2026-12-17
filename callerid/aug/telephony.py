"""Telephony-channel simulation and the training augmentation chain.

All callables share the signature ``(x: float32[N] at 16 kHz, rng) -> float32[N]``
and keep the length to the sample.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from . import ffmpeg_codecs, g711
from .packet_loss import FRAME_8K, apply_packet_loss, gilbert_elliott_mask
from .rawboost import RawBoostAugment

Augment = Callable[[np.ndarray, np.random.Generator], np.ndarray]

PHONE_BAND_HZ = (300.0, 3400.0)
PHONE_MAX_F = 4000.0

DEFAULT_TELEPHONY = {
    "p": 0.6,
    "bandpass_p": 0.5,
    "codec_weights": {"mulaw": 0.35, "alaw": 0.25, "g726": 0.2, "gsm": 0.2},
    "loss_p": 0.5,
    "loss_rate": [0.01, 0.10],
    "burst": [1.0, 3.0],
    "conceal_repeat_p": 0.7,
}
DEFAULT_AUG = {"telephony": DEFAULT_TELEPHONY, "rawboost": {"p": 0.5, "algo": 5}, "gain_db": 6.0}

_FFMPEG_CODECS = {"gsm", "g726"}


def _to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 32768.0), -32768, 32767).astype(np.int16)


def _from_int16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32) / 32768.0).astype(np.float32)


class TelephonyAugment:
    """Narrow-band phone channel: 16k -> 8k, optional 300-3400 Hz band-pass,
    one codec drawn by weight (mulaw, alaw, g726, gsm), optional bursty packet
    loss, 8k -> 16k.  Config keys and defaults are ``DEFAULT_TELEPHONY``;
    ``g726_bitrate`` (32000) and ``persistent`` (False, keep ffmpeg processes
    alive across calls) are optional extras.  Codecs whose ffmpeg encoder is
    missing are dropped from the draw with a warning.
    """

    def __init__(self, cfg: dict | None = None):
        c = {**DEFAULT_TELEPHONY, **(cfg or {})}
        self.p = float(c["p"])
        self.bandpass_p = float(c["bandpass_p"])
        self.loss_p = float(c["loss_p"])
        self.loss_rate = tuple(float(v) for v in c["loss_rate"])
        self.burst = tuple(float(v) for v in c["burst"])
        self.conceal_repeat_p = float(c["conceal_repeat_p"])
        self.g726_bitrate = int(c.get("g726_bitrate", 32000))
        self.persistent = bool(c.get("persistent", False))

        weights = {k: float(v) for k, v in c["codec_weights"].items() if float(v) > 0}
        unknown = set(weights) - {"mulaw", "alaw", "g726", "gsm"}
        if unknown:
            raise ValueError(f"unknown codecs in codec_weights: {sorted(unknown)}")
        missing = {k for k in weights if k in _FFMPEG_CODECS and not ffmpeg_codecs.codec_available(k)}
        if missing:
            warnings.warn(f"ffmpeg encoder missing for {sorted(missing)}; dropped from the codec draw", stacklevel=2)
            weights = {k: v for k, v in weights.items() if k not in missing}
        if not weights:
            raise ValueError("no usable codec in codec_weights")
        self.codecs = sorted(weights)
        total = sum(weights.values())
        self.codec_p = np.array([weights[k] / total for k in self.codecs])

        self._sos = butter(4, PHONE_BAND_HZ, btype="bandpass", fs=8000, output="sos")
        self._persistent: dict[str, ffmpeg_codecs.PersistentCodec] = {}
        self._one_shot: set[str] = set()

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return self.process(x, rng)[0]

    def process(self, x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
        """Like ``__call__`` but also reports whether the channel was applied."""
        x = np.asarray(x, dtype=np.float32)
        if self.p < 1.0 and rng.random() >= self.p:
            return x, False
        n = len(x)
        x8 = resample_poly(x, 1, 2)
        if rng.random() < self.bandpass_p:
            x8 = sosfiltfilt(self._sos, x8)
        x8 = np.clip(x8, -1.0, 1.0)

        codec = self.codecs[rng.choice(len(self.codecs), p=self.codec_p)]
        x8 = self._apply_codec(codec, x8)

        if rng.random() < self.loss_p:
            loss_rate = rng.uniform(*self.loss_rate)
            burst = rng.uniform(*self.burst)
            conceal = "repeat" if rng.random() < self.conceal_repeat_p else "zero"
            n_frames = -(-len(x8) // FRAME_8K)
            mask = gilbert_elliott_mask(n_frames, loss_rate, burst, rng)
            x8 = apply_packet_loss(x8, mask, conceal)

        y = resample_poly(x8, 2, 1)
        y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
        return np.clip(y, -1.0, 1.0).astype(np.float32), True

    def _apply_codec(self, codec: str, x8: np.ndarray) -> np.ndarray:
        if codec == "mulaw":
            return g711.mulaw_decode(g711.mulaw_encode(x8))
        if codec == "alaw":
            return g711.alaw_decode(g711.alaw_encode(x8))
        if self.persistent and codec not in self._one_shot:
            try:
                if codec not in self._persistent:
                    self._persistent[codec] = ffmpeg_codecs.PersistentCodec(codec, self.g726_bitrate)
                return _from_int16(self._persistent[codec](_to_int16(x8)))
            except ffmpeg_codecs.CodecError as e:
                # The codec closed its pipes; same output from one ffmpeg call per clip, only slower.
                self._persistent.pop(codec, None)
                self._one_shot.add(codec)
                warnings.warn(f"persistent {codec} failed, using one-shot ffmpeg calls: {e}", stacklevel=2)
        if codec == "gsm":
            return _from_int16(ffmpeg_codecs.gsm_roundtrip(_to_int16(x8)))
        return _from_int16(ffmpeg_codecs.g726_roundtrip(_to_int16(x8), self.g726_bitrate))

    def close(self):
        for p in self._persistent.values():
            p.close()
        self._persistent.clear()


class RandomGain:
    """Uniform gain in [-gain_db, +gain_db]; peak-normalised afterwards if it would clip."""

    def __init__(self, gain_db: float):
        self.gain_db = float(gain_db)

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        g = 10.0 ** (rng.uniform(-self.gain_db, self.gain_db) / 20.0)
        y = np.asarray(x, dtype=np.float32) * np.float32(g)
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 1.0:
            y = y / np.float32(peak)
        return y.astype(np.float32)


class TelephonyThenRawBoost:
    """Runs the phone channel, then RawBoost with its notch filters capped at
    4 kHz whenever the channel was actually applied."""

    def __init__(self, telephony: TelephonyAugment, rawboost: RawBoostAugment):
        self.telephony = telephony
        self.rawboost = rawboost

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x, phoned = self.telephony.process(x, rng)
        return self.rawboost(x, rng, max_f=PHONE_MAX_F if phoned else None)


class Compose:
    def __init__(self, transforms: Sequence[Augment]):
        self.transforms = list(transforms)

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        for t in self.transforms:
            x = t(x, rng)
        return x

    def __repr__(self) -> str:
        return f"Compose({', '.join(type(t).__name__ for t in self.transforms)})"


def build_augment(cfg: dict | None) -> Compose | None:
    """Build the training augmentation from a run config's ``aug:`` block."""
    if not cfg:
        return None
    telephony = TelephonyAugment(cfg["telephony"]) if cfg.get("telephony") else None
    rawboost = RawBoostAugment(cfg["rawboost"]) if cfg.get("rawboost") else None
    steps: list[Augment] = []
    if telephony and rawboost:
        steps.append(TelephonyThenRawBoost(telephony, rawboost))
    else:
        steps.extend(s for s in (telephony, rawboost) if s is not None)
    gain_db = float(cfg.get("gain_db") or 0.0)
    if gain_db > 0:
        steps.append(RandomGain(gain_db))
    return Compose(steps) if steps else None
