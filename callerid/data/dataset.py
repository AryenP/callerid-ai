from __future__ import annotations

import math
import subprocess
from collections.abc import Callable, Iterator
from typing import Literal

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

SAMPLE_RATE = 16000

Augment = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def _read_ffmpeg(path: str) -> tuple[np.ndarray, int]:
    """Decode with ffmpeg to 16-bit PCM, scaled exactly as libsndfile scales PCM_16 to float32 (x / 32768)."""
    sr = sf.info(path).samplerate
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "pipe:1"],
        capture_output=True,
        check=True,
    ).stdout
    return (np.frombuffer(out, dtype="<i2").astype(np.float32) / 32768.0)[:, None], sr


def read_wave(path: str) -> np.ndarray:
    try:
        wave, sr = sf.read(path, dtype="float32", always_2d=True)
    except RuntimeError:
        # libsndfile's FLAC decoder rejects about 44% of the ASVspoof 2021 LA eval files ("unknown error in flac
        # decoder") although their headers read and ffmpeg decodes them cleanly; fall back to ffmpeg for those.
        wave, sr = _read_ffmpeg(path)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {sr}")
    if wave.shape[0] == 0:
        raise ValueError(f"{path}: empty audio")
    return wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]


def repeat_pad(wave: np.ndarray, n_samples: int) -> np.ndarray:
    if len(wave) >= n_samples:
        return wave[:n_samples]
    return np.tile(wave, math.ceil(n_samples / len(wave)))[:n_samples]


def random_crop(wave: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    if len(wave) <= n_samples:
        return repeat_pad(wave, n_samples)
    start = int(rng.integers(0, len(wave) - n_samples + 1))
    return wave[start : start + n_samples]


class CMDataset(Dataset):
    """Utterance-level countermeasure dataset over a protocol DataFrame.

    train: random crop (repeat-padded when shorter) then ``augment(wave, rng)``. The rng is seeded
    from (seed, epoch, index), so an item is reproducible for a given epoch no matter which worker
    loads it, and no two items or epochs share a stream. Call ``set_epoch`` to advance.
    score: the first ``n_samples`` (repeat-padded), no augmentation.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        mode: Literal["train", "score"],
        n_samples: int,
        augment: Augment | None = None,
        seed: int = 0,
    ) -> None:
        if mode not in ("train", "score"):
            raise ValueError(f"mode must be 'train' or 'score', got {mode!r}")
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        self.utt_ids = df["utt_id"].to_numpy(dtype=object)
        self.paths = df["path"].to_numpy(dtype=object)
        self.labels = df["label"].to_numpy(dtype=np.int64)
        self.mode = mode
        self.n_samples = n_samples
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.utt_ids)

    def __getitem__(self, i: int) -> dict:
        wave = read_wave(self.paths[i])
        if self.mode == "train":
            rng = np.random.default_rng([self.seed, self.epoch, int(i)])
            wave = random_crop(wave, self.n_samples, rng)
            if self.augment is not None:
                wave = self.augment(wave, rng)
        else:
            wave = repeat_pad(wave, self.n_samples)
        wave = np.ascontiguousarray(wave, dtype=np.float32)
        return {"wave": torch.from_numpy(wave), "label": int(self.labels[i]), "utt_id": str(self.utt_ids[i])}


class BalancedEpochSampler(Sampler[int]):
    """Every bona fide row once per epoch plus as many spoof rows, spread evenly over attacks.

    ``n_per_epoch`` caps the epoch: at most ``n_per_epoch // 2`` bona fide rows are drawn (all of them
    when there are fewer), and exactly as many spoof rows. Spoof rows are shared equally among
    attacks, drawn without replacement where an attack has enough rows. ``set_epoch`` redraws.
    """

    def __init__(self, df: pd.DataFrame, n_per_epoch: int = 40000, seed: int = 0) -> None:
        labels = df["label"].to_numpy()
        attacks = df["attack"].to_numpy()
        self.bona = np.flatnonzero(labels == 1)
        spoof_attacks = sorted(set(attacks[labels == 0]))
        self.spoof_by_attack = [np.flatnonzero((labels == 0) & (attacks == a)) for a in spoof_attacks]
        if len(self.bona) == 0 or not self.spoof_by_attack:
            raise ValueError("sampler needs at least one bona fide and one spoof row")
        self.n_bona = min(len(self.bona), n_per_epoch // 2)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return 2 * self.n_bona

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng([self.seed, self.epoch])
        bona = rng.choice(self.bona, size=self.n_bona, replace=False)
        shares = np.full(len(self.spoof_by_attack), self.n_bona // len(self.spoof_by_attack))
        shares[: self.n_bona - shares.sum()] += 1
        rng.shuffle(shares)
        spoof = [
            rng.choice(idx, size=int(k), replace=k > len(idx))
            for idx, k in zip(self.spoof_by_attack, shares, strict=True)
        ]
        order = np.concatenate([bona, *spoof])
        rng.shuffle(order)
        return iter(order.tolist())
