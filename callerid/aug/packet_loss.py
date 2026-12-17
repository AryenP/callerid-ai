"""Bursty frame loss (Gilbert-Elliott) with simple concealment, at 8 kHz."""

from __future__ import annotations

from typing import Literal

import numpy as np

FRAME_8K = 160
CROSSFADE_8K = 80


def gilbert_elliott_mask(n_frames: int, loss_rate: float, mean_burst: float, rng: np.random.Generator) -> np.ndarray:
    """Two-state Markov loss mask (True = frame lost).

    The bad state always loses, the good state never does, so the stationary
    loss probability is p/(p+r) and the mean burst length is 1/r, where
    p = P(good->bad) and r = P(bad->good).  Run lengths are drawn directly
    from the two geometric distributions, which is equivalent to stepping the
    chain and vectorises.
    """
    if n_frames <= 0:
        return np.zeros(0, dtype=bool)
    if not 0.0 <= loss_rate <= 1.0:
        raise ValueError(f"loss_rate must be in [0, 1], got {loss_rate}")
    if mean_burst < 1.0:
        raise ValueError(f"mean_burst must be >= 1 frame, got {mean_burst}")
    if loss_rate == 0.0:
        return np.zeros(n_frames, dtype=bool)
    if loss_rate == 1.0:
        return np.ones(n_frames, dtype=bool)

    r = 1.0 / mean_burst
    p = loss_rate * r / (1.0 - loss_rate)
    if p >= 1.0:
        raise ValueError(f"loss_rate {loss_rate} is unreachable with mean_burst {mean_burst}")

    mask = np.zeros(n_frames, dtype=bool)
    state_bad = rng.random() < loss_rate
    pos = 0
    while pos < n_frames:
        n_runs = max(8, int(2 * n_frames * (p + r)) + 8)
        good = rng.geometric(p, n_runs)
        bad = rng.geometric(r, n_runs)
        runs = np.empty(2 * n_runs, dtype=np.int64)
        if state_bad:
            runs[0::2], runs[1::2] = bad, good
        else:
            runs[0::2], runs[1::2] = good, bad
        ends = pos + np.cumsum(runs)
        starts = ends - runs
        lost = np.arange(2 * n_runs) % 2 == (0 if state_bad else 1)
        for s, e in zip(starts[lost], ends[lost], strict=True):
            if s >= n_frames:
                break
            mask[s:e] = True
        pos = int(ends[-1])
        state_bad = not lost[-1]
    return mask


def apply_packet_loss(
    x8k: np.ndarray,
    mask: np.ndarray,
    concealment: Literal["zero", "repeat"] = "repeat",
    frame: int = FRAME_8K,
) -> np.ndarray:
    """Drop the frames flagged in ``mask`` and conceal them.

    ``zero`` silences a lost frame.  ``repeat`` substitutes the most recent
    good frame; the first 10 ms after every good->lost and lost->good boundary
    are linearly cross-faded from the last emitted sample so the waveform
    stays continuous.  Losses before any good frame fall back to zero.
    Length is preserved; a trailing partial frame is treated as a frame.
    """
    x8k = np.asarray(x8k, dtype=np.float32)
    n = len(x8k)
    n_frames = -(-n // frame)
    mask = np.asarray(mask, dtype=bool)
    if len(mask) < n_frames:
        raise ValueError(f"mask has {len(mask)} frames, signal needs {n_frames}")
    if concealment not in ("zero", "repeat"):
        raise ValueError(f"unknown concealment {concealment!r}")

    y = x8k.copy()
    if not mask[:n_frames].any():
        return y
    if concealment == "zero":
        for k in np.flatnonzero(mask[:n_frames]):
            y[k * frame : (k + 1) * frame] = 0.0
        return y

    fade = min(CROSSFADE_8K, frame)
    ramp = np.linspace(1.0 / fade, 1.0, fade, dtype=np.float32)
    last_good: np.ndarray | None = None
    prev_lost = False
    for k in range(n_frames):
        lo, hi = k * frame, min((k + 1) * frame, n)
        if mask[k]:
            if last_good is None:
                y[lo:hi] = 0.0
            else:
                y[lo:hi] = last_good[: hi - lo]
        else:
            last_good = x8k[lo : lo + frame]
            if hi - lo < frame:
                last_good = np.pad(last_good, (0, frame - (hi - lo)))
        if lo > 0 and mask[k] != prev_lost:
            m = min(fade, hi - lo)
            held = y[lo - 1]
            y[lo : lo + m] = held + ramp[:m] * (y[lo : lo + m] - held)
        prev_lost = bool(mask[k])
    return y
