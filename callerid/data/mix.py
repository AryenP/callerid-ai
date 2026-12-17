"""Training on more than one protocol: config parsing, the union frame and a per-set mixing sampler.

A run names its training data either the original way, ``train: {dataset: asv5, extra: [...]}`` (always
the ``train`` split), or as a list::

    train_sets:
      - {dataset: asv5, split: train, weight: 0.8}
      - {dataset: la19, split: train, weight: 0.2}

``train_sets`` replaces ``train`` when present. ``weight`` is optional. Without weights the sets are
simply concatenated and the usual samplers run over the union, so a one-set config trains exactly as
before. With weights, ``DatasetMixSampler`` gives each set a fixed share of every epoch instead; that
matters when the sets differ in size or attack count, because the union sampler spreads spoof rows
evenly over *attacks*, which hands a small set with many attacks far more spoof rows than bona fide
rows and lets the model learn "this corpus means spoof".
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from torch.utils.data import Sampler

from callerid.data.protocols import load_protocol

SET_KEYS = frozenset({"dataset", "split", "weight"})


@dataclass(frozen=True)
class TrainSet:
    dataset: str
    split: str = "train"
    weight: float | None = None

    @property
    def name(self) -> str:
        """Group key in the union frame; also the prefix that keeps attack ids of different sets apart."""
        return f"{self.dataset}/{self.split}"


def train_set_specs(cfg: dict) -> list[TrainSet]:
    """The run's training sets, from ``train_sets`` if given, else from the legacy ``train`` block.

    When any set has a weight, the others default to 1.0, so ``weight`` can be added to one entry
    without silently switching the rest off.
    """
    raw = cfg.get("train_sets")
    if raw is None:
        train = cfg["train"]
        return [TrainSet(d) for d in [train["dataset"], *train.get("extra", [])]]
    if not isinstance(raw, list) or not raw:
        raise ValueError("train_sets must be a non-empty list of {dataset, split, weight} mappings")
    specs = []
    for entry in raw:
        if not isinstance(entry, dict) or "dataset" not in entry or set(entry) - SET_KEYS:
            raise ValueError(f"train_sets entry {entry!r}: expected keys dataset (required), split, weight")
        weight = entry.get("weight")
        numeric = isinstance(weight, int | float) and not isinstance(weight, bool)
        if weight is not None and not (numeric and math.isfinite(weight) and weight > 0):
            raise ValueError(f"train_sets entry {entry!r}: weight must be a positive number")
        specs.append(TrainSet(entry["dataset"], entry.get("split", "train"), None if weight is None else float(weight)))
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"train_sets lists a set twice: {names}")
    if any(s.weight is not None for s in specs):
        specs = [s if s.weight is not None else TrainSet(s.dataset, s.split, 1.0) for s in specs]
    return specs


def set_weights(specs: Sequence[TrainSet]) -> dict[str, float] | None:
    """``{set name: weight}`` when the run mixes by weight, else None (plain union)."""
    if all(s.weight is None for s in specs):
        return None
    return {s.name: float(s.weight) for s in specs}


def train_set_label(cfg: dict) -> str:
    """Short description for results tables, e.g. ``asv5+la19`` (non-train splits are spelled out)."""
    return "+".join(s.dataset if s.split == "train" else s.name for s in train_set_specs(cfg))


def load_train_sets(specs: Sequence[TrainSet], root=None) -> pd.DataFrame:
    """Concatenated protocol frames. With more than one set, spoof attack ids are prefixed with the set
    name: ASVspoof 2019 and ASVspoof 5 both number their attacks from A01 and the ids mean different
    systems, so without the prefix the balanced sampler would pool unrelated attacks.
    """
    parts = [load_protocol(s.dataset, s.split, root) for s in specs]
    if len(parts) > 1:
        for spec, df in zip(specs, parts, strict=True):
            spoof = df["label"] == 0
            df.loc[spoof, "attack"] = spec.name + ":" + df.loc[spoof, "attack"]
    return pd.concat(parts, ignore_index=True)


def set_groups(df: pd.DataFrame) -> np.ndarray:
    return (df["dataset"].astype(str) + "/" + df["split"].astype(str)).to_numpy()


def draw(rng: np.random.Generator, idx: np.ndarray, k: int) -> np.ndarray:
    """``k`` rows from ``idx``: without replacement when there are enough, otherwise every row
    ``k // len(idx)`` times plus a distinct remainder, so upsampling never leaves a row out."""
    reps, rest = divmod(k, len(idx))
    return np.concatenate([np.tile(idx, reps), rng.choice(idx, size=rest, replace=False)])


def shares(weights: np.ndarray, n: int) -> np.ndarray:
    """Split ``n`` in proportion to ``weights``; the remainder goes to the largest fractional parts."""
    quota = n * weights / weights.sum()
    out = np.floor(quota).astype(np.int64)
    out[np.argsort(-(quota - out), kind="stable")[: n - out.sum()]] += 1
    return out


class DatasetMixSampler(Sampler[int]):
    """Fixed per-set shares of every epoch: set ``g`` contributes ``n_per_epoch * w_g / sum(w)`` rows
    (largest-remainder rounding), so an epoch is always ``n_per_epoch`` rows long.

    ``balanced=True``: inside each set, half bona fide and half spoof, spoof shared equally among that
    set's attacks (as ``BalancedEpochSampler`` does for one set). ``balanced=False``: uniform rows of
    each set, left to the loss's class weights. A set smaller than its share is upsampled by ``draw``.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        weights: dict[str, float],
        n_per_epoch: int,
        seed: int = 0,
        balanced: bool = True,
    ) -> None:
        groups = set_groups(df)
        if set(weights) != set(groups):
            raise ValueError(f"weights cover {sorted(weights)} but the frame holds {sorted(set(groups))}")
        names = sorted(weights)
        quotas = shares(np.array([weights[g] for g in names]), n_per_epoch)
        labels, attacks = df["label"].to_numpy(), df["attack"].to_numpy()
        self.plan: list[tuple[int, list[np.ndarray]]] = []
        for g, n in zip(names, quotas, strict=True):
            rows = groups == g
            if not balanced:
                self.plan.append((int(n), [np.flatnonzero(rows)]))
                continue
            bona = np.flatnonzero(rows & (labels == 1))
            is_spoof = rows & (labels == 0)
            spoof = [np.flatnonzero(is_spoof & (attacks == a)) for a in sorted(set(attacks[is_spoof]))]
            if len(bona) == 0 or not spoof:
                raise ValueError(f"{g}: balanced sampling needs at least one bona fide and one spoof row")
            self.plan.append((int(n) // 2, [bona, *spoof]))
        self.balanced = balanced
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return sum(2 * k if self.balanced else k for k, _ in self.plan)

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng([self.seed, self.epoch])
        out = []
        for k, (first, *spoof) in self.plan:
            out.append(draw(rng, first, k))
            if spoof:
                shares = np.full(len(spoof), k // len(spoof))
                shares[: k - shares.sum()] += 1
                rng.shuffle(shares)
                out += [draw(rng, idx, int(s)) for idx, s in zip(spoof, shares, strict=True)]
        order = np.concatenate(out)
        rng.shuffle(order)
        return iter(order.tolist())
