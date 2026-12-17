"""Fixed utterance subsets. ``python -m callerid.data.splits`` writes data/splits/dev_sel.txt."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from callerid.data.protocols import SPLITS_DIR, load_protocol


def make_dev_sel(df_dev: pd.DataFrame, n: int = 20000, seed: int = 0) -> list[str]:
    """Sample ``n`` utt_ids stratified by attack x key with proportional (largest-remainder) allocation.

    Deterministic in (df contents, n, seed): strata and members are sorted before drawing, so row
    order of ``df_dev`` does not matter. Returns sorted utt_ids.
    """
    if n >= len(df_dev):
        return sorted(df_dev["utt_id"])
    groups = df_dev.groupby(["attack", "key"], sort=True)["utt_id"]
    members = [np.sort(g.to_numpy()) for _, g in groups]
    quotas = allocate_proportional(np.array([len(m) for m in members]), n)
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for ids, k in zip(members, quotas, strict=True):
        chosen.extend(rng.choice(ids, size=int(k), replace=False))
    return sorted(chosen)


def allocate_proportional(sizes: np.ndarray, n: int) -> np.ndarray:
    """Split ``n`` across strata in proportion to ``sizes`` (Hamilton method), never exceeding a stratum's size.

    Ties on fractional remainder go to the earlier stratum, which keeps the result deterministic.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    alloc = np.zeros_like(sizes)
    open_ = sizes > 0
    while open_.any():
        remaining = n - alloc.sum()
        if remaining <= 0:
            break
        idx = np.flatnonzero(open_)
        quota = remaining * sizes[idx] / sizes[idx].sum()
        base = np.floor(quota).astype(np.int64)
        extra = remaining - base.sum()
        base[np.argsort(-(quota - base), kind="stable")[:extra]] += 1
        alloc[idx] += base
        over = alloc > sizes
        alloc[over] = sizes[over]
        open_ &= ~over
        if not over.any():
            break
    return alloc


def write_split(ids: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{u}\n" for u in ids), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the stratified ASVspoof 5 dev selection list.")
    parser.add_argument("--dataset", default="asv5")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=SPLITS_DIR / "dev_sel.txt")
    args = parser.parse_args(argv)

    df = load_protocol(args.dataset, args.split)
    ids = make_dev_sel(df, n=args.n, seed=args.seed)
    write_split(ids, args.out)
    sel = df.set_index("utt_id").loc[ids]
    counts = sel["key"].value_counts()
    print(f"wrote {len(ids)} utt_ids to {args.out}")
    print(f"bonafide {counts.get('bonafide', 0)}  spoof {counts.get('spoof', 0)}")
    print("per attack:", " ".join(f"{a}:{c}" for a, c in sel["attack"].value_counts().sort_index().items()))


if __name__ == "__main__":
    main()
