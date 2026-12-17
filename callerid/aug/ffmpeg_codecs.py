"""GSM 06.10 and G.726 ADPCM round trips through ffmpeg.

Audio goes in and out as mono int16 at 8 kHz over pipes (no temp files):
one ffmpeg process encodes to the raw codec stream, a second decodes it back.
Output length always equals input length; codec frame padding is trimmed.

``PersistentCodec`` keeps both processes alive and streams chunk after chunk
through them, which removes the ~30 ms process start-up per direction.  It is
exact for GSM; for G.726 the decoder's 1020-byte packetisation forces a small
filler after each chunk, so use it only where strict per-call independence is
not required (e.g. training-time augmentation).
"""

from __future__ import annotations

import functools
import math
import os
import select
import shutil
import subprocess
import threading
from typing import Literal

import numpy as np

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
_BASE = ["-hide_banner", "-loglevel", "error", "-nostdin"]
_PCM_IN = ["-f", "s16le", "-ar", "8000", "-ac", "1", "-i", "pipe:0"]
_PCM_OUT = ["-f", "s16le", "-c:a", "pcm_s16le", "pipe:1"]

GSM_FRAME_SAMPLES = 160
GSM_FRAME_BYTES = 33
G726_RATES = {16000: 2, 24000: 3, 32000: 4, 40000: 5}

Codec = Literal["gsm", "g726"]


class CodecError(RuntimeError):
    pass


def _run(args: list[str], data: bytes) -> bytes:
    try:
        proc = subprocess.run([FFMPEG, *_BASE, *args], input=data, capture_output=True)
    except FileNotFoundError as e:
        raise CodecError(f"{FFMPEG} not found") from e
    if proc.returncode != 0:
        raise CodecError(proc.stderr.decode(errors="replace").strip() or f"ffmpeg exited {proc.returncode}")
    return proc.stdout


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y)))


def _check_int16(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x)
    if x.dtype != np.int16 or x.ndim != 1:
        raise TypeError(f"expected 1-D int16, got {x.dtype} with shape {x.shape}")
    return x


def gsm_encode_args() -> list[str]:
    return [*_PCM_IN, "-c:a", "libgsm", "-f", "gsm", "pipe:1"]


def gsm_decode_args() -> list[str]:
    return ["-f", "gsm", "-ar", "8000", "-ac", "1", "-i", "pipe:0", *_PCM_OUT]


def g726_encode_args(bitrate: int) -> list[str]:
    return [*_PCM_IN, "-c:a", "g726", "-code_size", str(_code_size(bitrate)), "-f", "g726", "pipe:1"]


def g726_decode_args(bitrate: int) -> list[str]:
    return ["-f", "g726", "-code_size", str(_code_size(bitrate)), "-ar", "8000", "-ac", "1", "-i", "pipe:0", *_PCM_OUT]


def _code_size(bitrate: int) -> int:
    try:
        return G726_RATES[bitrate]
    except KeyError:
        raise ValueError(f"G.726 bitrate must be one of {sorted(G726_RATES)}, got {bitrate}") from None


def gsm_roundtrip(x8k: np.ndarray) -> np.ndarray:
    x8k = _check_int16(x8k)
    encoded = _run(gsm_encode_args(), x8k.tobytes())
    decoded = _run(gsm_decode_args(), encoded)
    return _fit(np.frombuffer(decoded, dtype=np.int16), len(x8k))


def g726_roundtrip(x8k: np.ndarray, bitrate: int = 32000) -> np.ndarray:
    x8k = _check_int16(x8k)
    encoded = _run(g726_encode_args(bitrate), x8k.tobytes())
    decoded = _run(g726_decode_args(bitrate), encoded)
    return _fit(np.frombuffer(decoded, dtype=np.int16), len(x8k))


@functools.cache
def available_encoders() -> set[str]:
    """Names of ffmpeg audio encoders on this machine (empty set if ffmpeg is missing)."""
    if shutil.which(FFMPEG) is None:
        return set()
    proc = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True)
    names = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("A") and len(parts[0]) == 6:
            names.add(parts[1])
    return names


def codec_available(codec: Codec) -> bool:
    enc = available_encoders()
    return {"gsm": "libgsm", "g726": "g726"}[codec] in enc


class _Pipe:
    """One long-lived ffmpeg process; write a chunk, read back an exact byte count."""

    def __init__(self, args: list[str]):
        self.proc = subprocess.Popen(
            [FFMPEG, *_BASE, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        self._stderr = bytearray()
        self._drain = threading.Thread(target=self._pump_stderr, daemon=True)
        self._drain.start()

    def _pump_stderr(self):
        for line in self.proc.stderr:
            self._stderr += line

    def exchange(self, data: bytes, n_out: int, timeout: float = 10.0) -> bytes:
        stdin, stdout = self.proc.stdin, self.proc.stdout
        out = bytearray()
        view = memoryview(data)
        sent = 0
        while sent < len(view) or len(out) < n_out:
            readers = [stdout] if len(out) < n_out else []
            writers = [stdin] if sent < len(view) else []
            r, w, _ = select.select(readers, writers, [], timeout)
            if not r and not w:
                self.close()
                raise CodecError(f"ffmpeg pipe stalled: {self.error()}")
            if w:
                sent += os.write(stdin.fileno(), view[sent : sent + 65536])
            if r:
                chunk = os.read(stdout.fileno(), min(65536, n_out - len(out)))
                if not chunk:
                    self.close()
                    raise CodecError(f"ffmpeg exited early: {self.error()}")
                out += chunk
        return bytes(out)

    def error(self) -> str:
        return self._stderr.decode(errors="replace").strip() or f"ffmpeg returncode {self.proc.poll()}"

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._drain.join(timeout=2)
        for f in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if not f.closed:
                f.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class PersistentCodec:
    """Streams chunks through long-lived encoder and decoder processes.

    Chunks are zero-padded to a multiple of ``block`` samples so ffmpeg's
    demuxer (1024-sample s16le packets) and the encoder's frame size always
    line up and nothing is held back inside the pipeline: GSM lcm(1024, 160)
    = 5120; G.726 frames are 2048 samples at 32 kbit/s and 4096 at 16 kbit/s
    (24 and 40 kbit/s frames do not divide 1024-sample packets and are
    refused).  For G.726 the raw demuxer reads 1020-byte packets, so the
    encoded chunk is topped up with codec silence and the few decoded filler
    samples are discarded.  Stream probing is disabled on both inputs,
    otherwise ffmpeg buffers the first ~3 s before emitting anything.  Codec
    state carries over between chunks (as on a real call), so results differ
    slightly from the one-shot path.
    """

    _PCM_PACKET = 1024
    _G726_FRAME = {2: 4096, 3: 2736, 4: 2048, 5: 1640}

    def __init__(self, codec: Codec, bitrate: int = 32000):
        self.codec = codec
        if codec == "gsm":
            self.block = math.lcm(self._PCM_PACKET, GSM_FRAME_SAMPLES)
            enc_args, dec_args = gsm_encode_args(), gsm_decode_args()
            self._bytes_per, self._samples_per = GSM_FRAME_BYTES, GSM_FRAME_SAMPLES
            self._dec_packet = 0
        elif codec == "g726":
            code_size = _code_size(bitrate)
            self.block = math.lcm(self._PCM_PACKET, self._G726_FRAME[code_size])
            if self.block > 8192:
                raise ValueError(f"persistent G.726 at {bitrate} bit/s would need {self.block}-sample chunks; "
                                 "use 16000 or 32000, or the one-shot g726_roundtrip")
            enc_args, dec_args = g726_encode_args(bitrate), g726_decode_args(bitrate)
            self._bytes_per, self._samples_per = code_size, 8
            self._dec_packet = 1020
        else:
            raise ValueError(f"unknown codec {codec!r}")
        no_probe = ["-analyzeduration", "0", "-probesize", "32"]
        stream = ["-flush_packets", "1", "pipe:1"]
        self._enc_args = [*no_probe, *enc_args[:-1], *stream]
        self._dec_args = [*no_probe, *dec_args[:-1], *stream]
        self._enc: _Pipe | None = None
        self._dec: _Pipe | None = None
        self._silence = b""
        self._pid = 0

    def _start(self):
        self._pid = os.getpid()
        self._enc = _Pipe(self._enc_args)
        self._dec = _Pipe(self._dec_args)
        if self._dec_packet:
            zeros = np.zeros(2 * self.block, dtype=np.int16).tobytes()
            try:
                self._silence = self._enc.exchange(zeros, self._bytes_for(2 * self.block), timeout=2.0)
            except CodecError as e:
                # ffmpeg 6.1 keeps the last G.726 frame until stdin closes; 8.0 does not.
                self.close()
                raise CodecError(f"this ffmpeg holds back G.726 output, so it cannot stream it ({e})") from e

    def _bytes_for(self, n_samples: int) -> int:
        return n_samples * self._bytes_per // self._samples_per

    def _samples_for(self, n_bytes: int) -> int:
        return n_bytes * self._samples_per // self._bytes_per

    def __call__(self, x8k: np.ndarray) -> np.ndarray:
        x8k = _check_int16(x8k)
        if self._enc is None or self._pid != os.getpid():
            # After a fork (DataLoader workers) the child must not share the parent's pipes.
            self._enc = self._dec = None
            self._start()
        n = len(x8k)
        n_pad = -n % self.block
        padded = np.pad(x8k, (0, n_pad)) if n_pad else x8k
        try:
            encoded = self._enc.exchange(padded.tobytes(), self._bytes_for(len(padded)))
            if self._dec_packet:
                encoded += self._silence[: -len(encoded) % self._dec_packet]
            decoded = self._dec.exchange(encoded, 2 * self._samples_for(len(encoded)))
        except CodecError:
            self.close()
            raise
        return np.frombuffer(decoded, dtype=np.int16)[:n].copy()

    def close(self):
        for p in (self._enc, self._dec):
            if p is not None:
                p.close()
        self._enc = self._dec = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
