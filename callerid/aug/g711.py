"""ITU-T G.711 mu-law and A-law, vectorised in NumPy.

Encoding follows the segmented (piecewise-linear) companding tables of G.711
(Tables 1a/2a): sign, 3-bit segment, 4-bit quantisation step.  The 16-bit to
14-bit (mu-law) / 13-bit (A-law) reduction and the handling of negative
samples use the convention of the Sun/BSD ``g711.c`` reference, which is also
what ffmpeg, sox and most telephony stacks implement; ffmpeg's encoder differs
from the ITU decision values by at most one code at segment transitions.
Decode tables are bit-exact with ffmpeg.

Float inputs are nominal [-1, 1] and are rounded to int16; int16 inputs are
used as-is.  Decoders return float32 in [-1, 1); the ``*_decode_int16``
variants and the 256-entry lookup tables are exposed for callers that stay
in the integer domain (e.g. the streaming server).
"""

from __future__ import annotations

import numpy as np

_MU_BIAS = 0x84
_MU_CLIP = 8159
_MU_SEG_END = np.array([0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF], dtype=np.int32)
_A_SEG_END = np.array([0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF], dtype=np.int32)


def _to_int16(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == np.int16:
        return x
    if np.issubdtype(x.dtype, np.integer):
        return np.clip(x, -32768, 32767).astype(np.int16)
    return np.clip(np.rint(x * 32768.0), -32768, 32767).astype(np.int16)


def mulaw_encode(x: np.ndarray) -> np.ndarray:
    v = _to_int16(x).astype(np.int32) >> 2
    sign_mask = np.where(v < 0, 0x7F, 0xFF)
    mag = np.minimum(np.abs(v), _MU_CLIP) + (_MU_BIAS >> 2)
    seg = np.searchsorted(_MU_SEG_END, mag)
    seg7 = np.minimum(seg, 7)
    code = (seg7 << 4) | ((mag >> (seg7 + 1)) & 0xF)
    code = np.where(seg >= 8, 0x7F, code)
    return (code ^ sign_mask).astype(np.uint8)


def _build_mulaw_table() -> np.ndarray:
    u = (~np.arange(256, dtype=np.int32)) & 0xFF
    t = (((u & 0xF) << 3) + _MU_BIAS) << ((u & 0x70) >> 4)
    return np.where(u & 0x80, _MU_BIAS - t, t - _MU_BIAS).astype(np.int16)


def alaw_encode(x: np.ndarray) -> np.ndarray:
    v = _to_int16(x).astype(np.int32) >> 3
    sign_mask = np.where(v >= 0, 0xD5, 0x55)
    mag = np.where(v >= 0, v, -v - 1)
    seg = np.searchsorted(_A_SEG_END, mag)
    seg7 = np.minimum(seg, 7)
    shift = np.where(seg7 < 2, 1, seg7)
    code = (seg7 << 4) | ((mag >> shift) & 0xF)
    code = np.where(seg >= 8, 0x7F, code)
    return (code ^ sign_mask).astype(np.uint8)


def _build_alaw_table() -> np.ndarray:
    a = np.arange(256, dtype=np.int32) ^ 0x55
    t = (a & 0xF) << 4
    seg = (a & 0x70) >> 4
    t = np.where(seg == 0, t + 8, (t + 0x108) << np.maximum(seg - 1, 0))
    return np.where(a & 0x80, t, -t).astype(np.int16)


MULAW_TO_INT16: np.ndarray = _build_mulaw_table()
ALAW_TO_INT16: np.ndarray = _build_alaw_table()
_MULAW_TO_F32 = (MULAW_TO_INT16 / 32768.0).astype(np.float32)
_ALAW_TO_F32 = (ALAW_TO_INT16 / 32768.0).astype(np.float32)


def mulaw_decode_int16(u: np.ndarray) -> np.ndarray:
    return MULAW_TO_INT16[np.asarray(u, dtype=np.uint8)]


def alaw_decode_int16(a: np.ndarray) -> np.ndarray:
    return ALAW_TO_INT16[np.asarray(a, dtype=np.uint8)]


def mulaw_decode(u: np.ndarray) -> np.ndarray:
    return _MULAW_TO_F32[np.asarray(u, dtype=np.uint8)]


def alaw_decode(a: np.ndarray) -> np.ndarray:
    return _ALAW_TO_F32[np.asarray(a, dtype=np.uint8)]


def mulaw_continuous(x: np.ndarray, mu: float = 255.0) -> np.ndarray:
    """Textbook continuous mu-law compressor, for reference only (not G.711)."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
