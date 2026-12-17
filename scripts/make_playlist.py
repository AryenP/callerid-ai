"""Build a blind listening playlist for live tests over a real phone line.

Picks bona fide and spoof utterances from an ASVspoof protocol (spoof stratified over attacks), converts each to
8 kHz 16-bit mono WAV so it plays like telephone audio, and names the clips blindly (``clip_01.wav`` ...). The
manifest says only clip and duration; ``answer_key.csv`` holds utt_id, key and attack so a tester can score a
blind run afterwards. Nothing here is written into the repository: the output directory is wherever ``--out``
points. ASVspoof data is ODC-By; keep the attribution in ``manifest.csv`` with any copy.

Usage:
    python scripts/make_playlist.py --out /mnt/c/Users/me/Downloads/callerid-playlist --n-bona 10 --n-spoof 10
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from callerid.data.protocols import load_protocol  # noqa: E402

ATTRIBUTION = (
    "Clips are from ASVspoof 2019 LA (Todisco et al., 2019; Wang et al., 2020), Open Data Commons Attribution "
    "License, https://doi.org/10.7488/ds/2555. Converted to 8 kHz mono WAV for telephone playback."
)


def select_clips(df: pd.DataFrame, n_bona: int, n_spoof: int, seed: int, min_s: float = 3.0,
                 duration_s: pd.Series | None = None) -> pd.DataFrame:
    """Random bona fide clips plus spoof clips spread as evenly as possible over attacks; shuffled, blind-numbered.

    ``duration_s``, when given (indexed like ``df``), excludes clips shorter than ``min_s`` so every clip yields at
    least one scored 4 s window once the service has buffered it.
    """
    rng = np.random.default_rng(seed)
    if duration_s is not None:
        df = df[duration_s.reindex(df.index).fillna(0.0) >= min_s]
    bona = df[df["key"] == "bonafide"]
    spoof = df[df["key"] == "spoof"]
    if len(bona) < n_bona or len(spoof) < n_spoof:
        raise ValueError(f"not enough clips: {len(bona)} bona fide / {len(spoof)} spoof after filtering")
    picked = [bona.sample(n_bona, random_state=int(rng.integers(2**31)))]
    attacks = sorted(spoof["attack"].unique())
    per_attack = np.full(len(attacks), n_spoof // len(attacks))
    per_attack[: n_spoof % len(attacks)] += 1
    rng.shuffle(per_attack)
    for attack, k in zip(attacks, per_attack, strict=True):
        pool = spoof[spoof["attack"] == attack]
        if k:
            picked.append(pool.sample(min(k, len(pool)), random_state=int(rng.integers(2**31))))
    out = pd.concat(picked).sample(frac=1.0, random_state=int(rng.integers(2**31))).reset_index(drop=True)
    out["clip"] = [f"clip_{i + 1:02d}.wav" for i in range(len(out))]
    return out[["clip", "utt_id", "key", "attack", "path"]]


def to_phone_wav(src: Path, dst: Path, rate: int = 8000) -> float:
    """Reads any soundfile-readable file, resamples to ``rate``, writes 16-bit mono WAV; returns the duration."""
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(src, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != rate:
        from math import gcd

        g = gcd(sr, rate)
        x = resample_poly(x, rate // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.0:
        x = x * (0.5 / peak)  # about -6 dBFS, so handset playback does not clip
    sf.write(dst, x, rate, subtype="PCM_16")
    return len(x) / rate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="la19", choices=["la19", "asv5"])
    ap.add_argument("--split", default="eval")
    ap.add_argument("--n-bona", type=int, default=10)
    ap.add_argument("--n-spoof", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rate", type=int, default=8000)
    ap.add_argument("--out", required=True, help="output directory (outside the repository)")
    args = ap.parse_args(argv)

    import soundfile as sf

    df = load_protocol(args.dataset, args.split)
    # Durations for a random pool only: reading headers of the whole eval set is slow and unnecessary.
    pool = df.sample(min(len(df), 40 * (args.n_bona + args.n_spoof)), random_state=args.seed)
    durations = pd.Series({i: sf.info(p).duration for i, p in pool["path"].items()})
    chosen = select_clips(pool, args.n_bona, args.n_spoof, args.seed, duration_s=durations)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in chosen.itertuples(index=False):
        dur = to_phone_wav(Path(r.path), out / r.clip, args.rate)
        rows.append((r.clip, f"{dur:.2f}"))
    with (out / "manifest.csv").open("w", newline="") as f:
        f.write(f"# {ATTRIBUTION}\n")
        w = csv.writer(f)
        w.writerow(["clip", "duration_s"])
        w.writerows(rows)
    chosen[["clip", "utt_id", "key", "attack"]].to_csv(out / "answer_key.csv", index=False)
    n_b = int((chosen["key"] == "bonafide").sum())
    print(f"wrote {len(chosen)} clips ({n_b} bona fide, {len(chosen) - n_b} spoof over "
          f"{chosen.loc[chosen.key == 'spoof', 'attack'].nunique()} attacks) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
