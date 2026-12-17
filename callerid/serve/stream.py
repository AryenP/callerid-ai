"""Per-stream audio path: mu-law decode, ring-buffered windowing, silence gate, 8 kHz -> 16 kHz at emit time."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

TARGET_RATE = 16_000


def _build_mulaw_lut() -> np.ndarray:
    """ITU-T G.711 mu-law expansion to 16-bit linear (segment (2m+33)*2^e-33 on the 14-bit scale, times 4), / 32768."""
    codes = np.arange(256, dtype=np.int32) ^ 0xFF
    sign = codes & 0x80
    exponent = (codes >> 4) & 0x07
    mantissa = codes & 0x0F
    pcm16 = (((mantissa << 3) + 0x84) << exponent) - 0x84
    return (np.where(sign, -pcm16, pcm16) / 32768.0).astype(np.float32)


MULAW_LUT = _build_mulaw_lut()


def mulaw_to_float(payload: bytes | np.ndarray) -> np.ndarray:
    return MULAW_LUT[np.frombuffer(payload, dtype=np.uint8)]


def pcm16_to_float(payload: bytes) -> np.ndarray:
    usable = len(payload) - len(payload) % 2
    return np.frombuffer(payload, dtype="<i2", count=usable // 2).astype(np.float32) / 32768.0


@dataclass(frozen=True, slots=True)
class Window:
    end_ms: int
    wave: np.ndarray
    rms: float


class StreamWindower:
    """Fixed-size ring buffer at the input rate; a window is resampled to 16 kHz when it is emitted.

    Resampling the whole window at emit time, rather than each frame through a stateful polyphase filter,
    keeps the per-frame path to a table lookup and a copy and costs one 32k-sample FIR per emitted window
    (well under a millisecond). The filter transient is confined to the first and last ~30 samples of each
    window, which is negligible against 64,000. Windows whose RMS (at the input rate) is below
    ``silence_rms`` are skipped and counted instead of scored.
    """

    def __init__(self, sample_rate: int = 8000, window_s: float = 4.0, hop_s: float = 1.0, silence_rms: float = 1e-3,
                 target_rate: int = TARGET_RATE):
        if target_rate % sample_rate:
            raise ValueError(f"target rate {target_rate} is not a multiple of {sample_rate}")
        self.sample_rate = sample_rate
        self.silence_rms = silence_rms
        self.window_in = round(window_s * sample_rate)
        self.hop_in = round(hop_s * sample_rate)
        if not 0 < self.hop_in <= self.window_in:
            raise ValueError("hop must be positive and no longer than the window")
        self.window_out = round(window_s * target_rate)
        self._up = target_rate // sample_rate
        self._buf = np.zeros(self.window_in, dtype=np.float32)
        self._pos = 0
        self._total = 0
        self._next_emit = self.window_in
        self.emitted = 0
        self.silent = 0

    @property
    def samples_received(self) -> int:
        return self._total

    def push(self, x: np.ndarray) -> list[Window]:
        x = np.asarray(x, dtype=np.float32)
        out: list[Window] = []
        i = 0
        while i < len(x):
            take = min(len(x) - i, self._next_emit - self._total)
            self._write(x[i:i + take])
            i += take
            self._total += take
            if self._total == self._next_emit:
                window = self._emit()
                if window is not None:
                    out.append(window)
                self._next_emit += self.hop_in
        return out

    def _write(self, chunk: np.ndarray) -> None:
        end = self._pos + len(chunk)
        if end <= self.window_in:
            self._buf[self._pos:end] = chunk
        else:
            head = self.window_in - self._pos
            self._buf[self._pos:] = chunk[:head]
            self._buf[:end - self.window_in] = chunk[head:]
        self._pos = end % self.window_in

    def _emit(self) -> Window | None:
        window = np.concatenate((self._buf[self._pos:], self._buf[:self._pos]))
        rms = float(np.sqrt(np.mean(window * window)))
        if rms < self.silence_rms:
            self.silent += 1
            return None
        if self._up > 1:
            window = resample_poly(window, self._up, 1).astype(np.float32)
        self.emitted += 1
        return Window(round(self._total * 1000 / self.sample_rate), window, rms)
