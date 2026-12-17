"""CPU cost of each augmentation component, in ms per 4 s training sample.

    python -m callerid.aug.bench [--n 1000] [--csv results/tables/aug_bench.csv]

The DataLoader budget per worker is roughly (GPU step time x workers / batch),
so anything above ~15 ms/sample for a codec drawn 8% of the time is still
cheap, but a 60 ms one-shot ffmpeg round trip on every sample would not be.
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from collections.abc import Callable

import numpy as np

from . import ffmpeg_codecs, g711
from .packet_loss import apply_packet_loss, gilbert_elliott_mask
from .rawboost import RawBoostAugment
from .telephony import DEFAULT_AUG, TelephonyAugment, build_augment

SR = 16000
SECONDS = 4
N16 = SR * SECONDS
N8 = N16 // 2
N_SIGNALS = 16


def voice_like_bank(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(N16) / SR
    bank = []
    for _ in range(n):
        f0 = rng.uniform(90, 220) + 25 * np.sin(2 * np.pi * rng.uniform(0.3, 1.0) * t)
        phase = 2 * np.pi * np.cumsum(f0) / SR
        x = sum(np.sin(k * phase) / k for k in range(1, 40))
        x *= 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2, 5) * t) ** 2
        x += 0.03 * rng.standard_normal(N16)
        bank.append((0.5 * x / np.max(np.abs(x))).astype(np.float32))
    return bank


def timeit(fn: Callable[[int], object], n: int) -> dict:
    times = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter()
        fn(i)
        times[i] = time.perf_counter() - t0
    ms = 1e3 * times
    return {"mean_ms": ms.mean(), "p50_ms": np.percentile(ms, 50), "p95_ms": np.percentile(ms, 95), "n": n}


def components(bank16: list[np.ndarray], seed: int) -> list[tuple[str, Callable[[int], object]]]:
    bank8 = [b[::2] for b in bank16]
    bank8_i16 = [np.clip(np.rint(b * 32768), -32768, 32767).astype(np.int16) for b in bank8]
    rngs = [np.random.default_rng(seed + i) for i in range(N_SIGNALS)]
    pick = lambda bank, i: bank[i % N_SIGNALS]  # noqa: E731
    rawboost = RawBoostAugment({"algo": 5})
    chain = build_augment(DEFAULT_AUG)
    persistent_cfg = {**DEFAULT_AUG, "telephony": {**DEFAULT_AUG["telephony"], "persistent": True}}
    chain_persistent = build_augment(persistent_cfg)

    def loss(i):
        mask = gilbert_elliott_mask(N8 // 160, 0.05, 2.0, rngs[i % N_SIGNALS])
        return apply_packet_loss(pick(bank8, i), mask, "repeat")

    items: list[tuple[str, Callable[[int], object]]] = [
        ("mulaw encode+decode (8 kHz)", lambda i: g711.mulaw_decode(g711.mulaw_encode(pick(bank8, i)))),
        ("alaw encode+decode (8 kHz)", lambda i: g711.alaw_decode(g711.alaw_encode(pick(bank8, i)))),
    ]
    if ffmpeg_codecs.codec_available("g726"):
        g726_persistent = ffmpeg_codecs.PersistentCodec("g726")
        items += [
            ("G.726 32k round trip, one-shot ffmpeg", lambda i: ffmpeg_codecs.g726_roundtrip(pick(bank8_i16, i))),
            ("G.726 32k round trip, persistent ffmpeg", lambda i: g726_persistent(pick(bank8_i16, i))),
        ]
    if ffmpeg_codecs.codec_available("gsm"):
        gsm_persistent = ffmpeg_codecs.PersistentCodec("gsm")
        items += [
            ("GSM round trip, one-shot ffmpeg", lambda i: ffmpeg_codecs.gsm_roundtrip(pick(bank8_i16, i))),
            ("GSM round trip, persistent ffmpeg", lambda i: gsm_persistent(pick(bank8_i16, i))),
        ]
    phone_only = TelephonyAugment({**DEFAULT_AUG["telephony"], "p": 1.0})
    items += [
        ("packet loss 5% / burst 2, repeat (8 kHz)", loss),
        ("RawBoost algo 5 (16 kHz)", lambda i: rawboost(pick(bank16, i), rngs[i % N_SIGNALS])),
        ("full chain, default aug config", lambda i: chain(pick(bank16, i), rngs[i % N_SIGNALS])),
        ("full chain, persistent ffmpeg", lambda i: chain_persistent(pick(bank16, i), rngs[i % N_SIGNALS])),
        ("phone channel only, p=1 (default codec mix)", lambda i: phone_only(pick(bank16, i), rngs[i % N_SIGNALS])),
    ]
    return items


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000, help="samples per component")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", type=str, default=None, help="also append rows to this CSV")
    args = ap.parse_args(argv)

    bank = voice_like_bank(N_SIGNALS, args.seed)
    rows = []
    print(f"{SECONDS} s samples, n={args.n}, {platform.processor() or platform.machine()}, "
          f"numpy {np.__version__}, python {sys.version.split()[0]}")
    print(f"{'component':48s} {'mean ms':>9s} {'p50 ms':>9s} {'p95 ms':>9s}")
    for name, fn in components(bank, args.seed):
        fn(0)
        stats = timeit(fn, args.n)
        rows.append({"component": name, **stats})
        print(f"{name:48s} {stats['mean_ms']:9.2f} {stats['p50_ms']:9.2f} {stats['p95_ms']:9.2f}")

    if args.csv:
        with open(args.csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["component", "mean_ms", "p50_ms", "p95_ms", "n"])
            if f.tell() == 0:
                w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
