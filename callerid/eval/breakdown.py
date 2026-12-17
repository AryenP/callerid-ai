"""results.csv rows from a score table joined with a protocol table.

Follows the official ASVspoof 5 per-condition evaluation: a codec condition compares the
bona fide and spoof trials of that codec; an attack condition compares that attack's spoofs
with every bona fide trial in the (sub)set.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd

from . import metrics as M
from .bootstrap import bootstrap_ci

PHONE_CODECS = ("C08", "C09", "C10", "C11")
POOLED = "pooled"
METRICS = {"eer": M.eer, "min_dcf": M.min_dcf, "act_dcf": M.act_dcf, "cllr": M.cllr}
SUBSETS = ("overall", "codec", "phone_group", "attack")

Subset = Literal["overall", "codec", "phone_group", "attack"]


def join_scores(scores: pd.DataFrame, protocol: pd.DataFrame) -> pd.DataFrame:
    """Inner join on utt_id. Scoring a subset of the protocol is allowed (reduced eval tiers);
    scoring something the protocol does not know, or scoring an utterance twice, is an error."""
    for df, name in ((scores, "scores"), (protocol, "protocol")):
        if df["utt_id"].duplicated().any():
            raise ValueError(f"duplicate utt_id in {name}")
    unknown = scores.loc[~scores["utt_id"].isin(protocol["utt_id"]), "utt_id"]
    if len(unknown):
        raise ValueError(f"{len(unknown)} scored utt_ids are not in the protocol, e.g. {unknown.iloc[0]!r}")
    df = scores[["utt_id", "score"]].merge(protocol[["utt_id", "key", "attack", "codec"]], on="utt_id", how="inner")
    bad_keys = set(df["key"].unique()) - {"bonafide", "spoof"}
    if bad_keys:
        raise ValueError(f"unexpected key values {sorted(bad_keys)}")
    return df


def _split(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    scores = df["score"].to_numpy(dtype=np.float64)
    is_bona = (df["key"] == "bonafide").to_numpy()
    return scores[is_bona], scores[~is_bona]


def _groups(df: pd.DataFrame, by: Subset, phone_codecs: Sequence[str]) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    if by == "overall":
        return [(POOLED, POOLED, *_split(df))]
    if by == "codec":
        return [(str(codec), POOLED, *_split(g)) for codec, g in df.groupby("codec", sort=True)]
    if by == "phone_group":
        label = f"{phone_codecs[0]}-{phone_codecs[-1]}" if len(phone_codecs) > 1 else str(phone_codecs[0])
        return [(label, POOLED, *_split(df[df["codec"].isin(phone_codecs)]))]
    if by == "attack":
        bona, _ = _split(df)
        spoof = df[df["key"] == "spoof"]
        return [
            (POOLED, str(attack), bona, g["score"].to_numpy(dtype=np.float64))
            for attack, g in spoof.groupby("attack", sort=True)
        ]
    raise ValueError(f"unknown subset {by!r}; expected one of {SUBSETS}")


def breakdown(
    scores: pd.DataFrame,
    protocol: pd.DataFrame,
    by: Subset,
    metrics: Sequence[str] = ("eer", "min_dcf"),
    ci: bool = False,
    n_boot: int = 1000,
    seed: int = 0,
    phone_codecs: Sequence[str] = PHONE_CODECS,
    base: dict | None = None,
) -> list[dict]:
    """One row per (condition, metric). `base` supplies the run-level columns (run, model, eval_set, ...).
    Conditions with no bona fide or no spoof trials are skipped."""
    unknown = set(metrics) - METRICS.keys()
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}; expected a subset of {sorted(METRICS)}")
    df = join_scores(scores, protocol)
    rows: list[dict] = []
    for condition, attack, bona, spoof in _groups(df, by, phone_codecs):
        if bona.size == 0 or spoof.size == 0:
            continue
        for name in metrics:
            fn = METRICS[name]
            row = dict(base or {})
            row.update(
                subset=by,
                condition=condition,
                attack=attack,
                metric=name,
                value=M.as_scalar(fn(bona, spoof)),
                n_bona=int(bona.size),
                n_spoof=int(spoof.size),
            )
            if ci:
                row["ci_low"], row["ci_high"] = bootstrap_ci(bona, spoof, fn, n=n_boot, seed=seed)
            rows.append(row)
    return rows


def full_breakdown(scores: pd.DataFrame, protocol: pd.DataFrame, **kwargs) -> list[dict]:
    """overall + per codec + phone group + per attack, in that order."""
    return [row for by in SUBSETS for row in breakdown(scores, protocol, by, **kwargs)]
