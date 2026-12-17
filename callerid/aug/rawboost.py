"""RawBoost: linear/non-linear convolutive, impulsive and coloured additive noise.

The algorithm functions below are vendored from
https://github.com/TakHemlata/RawBoost-antispoofing (``RawBoost.py``),
Hemlata Tak et al., "RawBoost: A Raw Data Boosting and Augmentation Method
applied to Automatic Speaker Verification Anti-Spoofing", ICASSP 2022.

MIT License

Copyright (c) 2021 Hemlata

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Modifications to the vendored functions (everything else is verbatim):
  * every function takes an explicit ``rng: np.random.Generator`` instead of
    using the ``np.random`` global state (``np.random.rand`` -> ``rng.random``);
  * ``randRange`` returns a Python scalar rather than a shape-(1,) array and
    orders its bounds (the legacy ``np.random.uniform`` accepted high < low,
    which the gain-bias arithmetic in ``LnL_convolutive_noise`` relies on);
  * ``LnL_convolutive_noise`` accumulates into an ndarray instead of a list.
"""

from __future__ import annotations

import copy

import numpy as np
from scipy import signal


def randRange(x1, x2, integer, rng):
    y = rng.uniform(low=min(x1, x2), high=max(x1, x2))
    if integer:
        y = int(y)
    return y


def normWav(x, always):
    if always:
        x = x / np.amax(abs(x))
    elif np.amax(abs(x)) > 1:
        x = x / np.amax(abs(x))
    return x


def genNotchCoeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs, rng):
    b = 1
    for _ in range(nBands):
        fc = randRange(minF, maxF, 0, rng)
        bw = randRange(minBW, maxBW, 0, rng)
        c = randRange(minCoeff, maxCoeff, 1, rng)

        if c / 2 == int(c / 2):
            c = c + 1
        f1 = fc - bw / 2
        f2 = fc + bw / 2
        if f1 <= 0:
            f1 = 1 / 1000
        if f2 >= fs / 2:
            f2 = fs / 2 - 1 / 1000
        b = np.convolve(signal.firwin(c, [float(f1), float(f2)], window="hamming", fs=fs), b)

    G = randRange(minG, maxG, 0, rng)
    _, h = signal.freqz(b, 1, fs=fs)
    b = pow(10, G / 20) * b / np.amax(abs(h))
    return b


def filterFIR(x, b):
    N = b.shape[0] + 1
    xpad = np.pad(x, (0, N), "constant")
    y = signal.lfilter(b, 1, xpad)
    y = y[int(N / 2) : int(y.shape[0] - N / 2)]
    return y


# Linear and non-linear convolutive noise
def LnL_convolutive_noise(
    x, N_f, nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG,
    minBiasLinNonLin, maxBiasLinNonLin, fs, rng,
):
    y = np.zeros(x.shape[0])
    for i in range(0, N_f):
        if i == 1:
            minG = minG - minBiasLinNonLin
            maxG = maxG - maxBiasLinNonLin
        b = genNotchCoeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs, rng)
        y = y + filterFIR(np.power(x, (i + 1)), b)
    y = y - np.mean(y)
    y = normWav(y, 0)
    return y


# Impulsive signal dependent noise
def ISD_additive_noise(x, P, g_sd, rng):
    beta = randRange(0, P, 0, rng)

    y = copy.deepcopy(x)
    x_len = x.shape[0]
    n = int(x_len * (beta / 100))
    p = rng.permutation(x_len)[:n]
    f_r = np.multiply(((2 * rng.random(p.shape[0])) - 1), ((2 * rng.random(p.shape[0])) - 1))
    r = g_sd * x[p] * f_r
    y[p] = x[p] + r
    y = normWav(y, 0)
    return y


# Stationary signal independent noise
def SSI_additive_noise(x, SNRmin, SNRmax, nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs, rng):
    noise = rng.normal(0, 1, x.shape[0])
    b = genNotchCoeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs, rng)
    noise = filterFIR(noise, b)
    noise = normWav(noise, 1)
    SNR = randRange(SNRmin, SNRmax, 0, rng)
    noise = noise / np.linalg.norm(noise, 2) * np.linalg.norm(x, 2) / 10.0 ** (0.05 * SNR)
    x = x + noise
    return x


# ---------------------------------------------------------------------------
# Wrapper (not part of the vendored code)

DEFAULTS: dict = {
    "algo": 5,
    "nBands": 5,
    "minF": 20,
    "maxF": 8000,
    "minBW": 100,
    "maxBW": 1000,
    "minCoeff": 10,
    "maxCoeff": 100,
    "minG": 0,
    "maxG": 0,
    "minBiasLinNonLin": 5,
    "maxBiasLinNonLin": 20,
    "N_f": 5,
    "P": 10,
    "g_sd": 2,
    "SNRmin": 10,
    "SNRmax": 40,
}
"""argparse defaults from TakHemlata/SSL_Anti-spoofing ``main_SSL_LA.py`` (the
configuration behind the SSL+AASIST RawBoost results; algo 5 = LnL
convolutive noise followed by ISD impulsive noise)."""


class RawBoostAugment:
    """``cfg`` keys: ``p`` (apply probability, default 1), ``algo`` (0-8) and
    any of the RawBoost parameters in ``DEFAULTS``; ``fs`` defaults to 16000.
    ``max_f`` on call caps the notch-filter centre frequency for that call,
    used after a narrow-band phone channel where filters above 4 kHz would be
    meaningless.
    """

    def __init__(self, cfg: dict | None = None):
        cfg = dict(cfg or {})
        self.p = float(cfg.pop("p", 1.0))
        self.fs = float(cfg.pop("fs", 16000))
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown RawBoost parameters: {sorted(unknown)}")
        self.params = {**DEFAULTS, **cfg}
        if not 0 <= self.params["algo"] <= 8:
            raise ValueError(f"algo must be in 0..8, got {self.params['algo']}")

    def __call__(self, x: np.ndarray, rng: np.random.Generator, max_f: float | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.p < 1.0 and rng.random() >= self.p:
            return x
        if not np.any(x):
            return x
        a = dict(self.params)
        if max_f is not None:
            a["maxF"] = min(a["maxF"], max_f)
            a["minF"] = min(a["minF"], a["maxF"] - 1)
        y = process_rawboost(x.astype(np.float64), self.fs, a, rng)
        return np.clip(y, -1.0, 1.0).astype(np.float32)


def process_rawboost(x: np.ndarray, fs: float, a: dict, rng: np.random.Generator) -> np.ndarray:
    """Dispatch on ``algo`` exactly as ``process_Rawboost_feature`` in the reference repo."""
    algo = a["algo"]

    def lnl(v):
        return LnL_convolutive_noise(
            v, a["N_f"], a["nBands"], a["minF"], a["maxF"], a["minBW"], a["maxBW"], a["minCoeff"], a["maxCoeff"],
            a["minG"], a["maxG"], a["minBiasLinNonLin"], a["maxBiasLinNonLin"], fs, rng,
        )

    def isd(v):
        return ISD_additive_noise(v, a["P"], a["g_sd"], rng)

    def ssi(v):
        return SSI_additive_noise(
            v, a["SNRmin"], a["SNRmax"], a["nBands"], a["minF"], a["maxF"], a["minBW"], a["maxBW"], a["minCoeff"],
            a["maxCoeff"], a["minG"], a["maxG"], fs, rng,
        )

    if algo == 1:
        return lnl(x)
    if algo == 2:
        return isd(x)
    if algo == 3:
        return ssi(x)
    if algo == 4:
        return ssi(isd(lnl(x)))
    if algo == 5:
        return isd(lnl(x))
    if algo == 6:
        return ssi(lnl(x))
    if algo == 7:
        return ssi(isd(x))
    if algo == 8:
        return normWav(lnl(x) + isd(x), 0)
    return x
