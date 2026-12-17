"""results.csv rows from a score table joined with a protocol table.

Follows the official ASVspoof 5 per-condition evaluation: a codec condition compares the
bona fide and spoof trials of that codec; an attack condition compares that attack's spoofs
with every bona fide trial in the (sub)set.

ASVspoof 2021 LA eval (``la21``) uses the same machinery: its ``codec`` column holds the transmission
condition LA-C1..LA-C7, and its codec groups pool the conditions whose codec type the telephony
augmentation trains on (a-law, mu-law, GSM) apart from those it never sees (PSTN, G.722, Opus).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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

# ASVspoof 2021 LA transmission conditions (Yamagishi et al., ASVspoof 2021 summary, Table 1; codecs of
# C5..C7 as revealed with the keys). LA-C3 went over a real PSTN line with an undisclosed codec and
# then VoIP. LA-C1, LA-C4 and LA-C7 keep 16 kHz audio; the other four are narrowband (8 kHz).
LA21_CODEC_NAMES = {
    "LA-C1": "none",
    "LA-C2": "a-law",
    "LA-C3": "PSTN",
    "LA-C4": "G.722",
    "LA-C5": "μ-law",
    "LA-C6": "GSM",
    "LA-C7": "Opus",
}
# Seen/unseen refers to codec type only: callerid.aug.telephony simulates G.711 a-law/mu-law and GSM
# (plus G.726, which LA 2021 does not use) with its own encoders, not the challenge's channels.
LA21_SEEN = ("LA-C2", "LA-C5", "LA-C6")
LA21_UNSEEN = ("LA-C3", "LA-C4", "LA-C7")
LA21_SEEN_LABEL = "LA-C2+C5+C6"
LA21_UNSEEN_LABEL = "LA-C3+C4+C7"

# Named codec groups per dataset for the "phone_group" subset; datasets without an entry fall back
# to the single ``phone_codecs`` group.
CODEC_GROUPS: dict[str, dict[str, tuple[str, ...]]] = {
    "asv5": {f"{PHONE_CODECS[0]}-{PHONE_CODECS[-1]}": PHONE_CODECS},
    "la21": {LA21_SEEN_LABEL: LA21_SEEN, LA21_UNSEEN_LABEL: LA21_UNSEEN},
}


def _la21_note(codec: str) -> str:
    if codec in LA21_SEEN:
        return f"{LA21_CODEC_NAMES[codec]}; codec type seen in telephony augmentation"
    if codec in LA21_UNSEEN:
        return f"{LA21_CODEC_NAMES[codec]}; codec type not in telephony augmentation"
    return f"{LA21_CODEC_NAMES[codec]}; no transmission channel"


# The notes cell of a results row, keyed by its condition; conditions absent here get no note.
CONDITION_NOTES: dict[str, str] = {
    **{codec: _la21_note(codec) for codec in LA21_CODEC_NAMES},
    LA21_SEEN_LABEL: "a-law, μ-law, GSM pooled; codec types seen in telephony augmentation",
    LA21_UNSEEN_LABEL: "PSTN, G.722, Opus pooled; codec types not in telephony augmentation",
}


def condition_name(condition: str) -> str:
    """Readable label for tables, e.g. "LA-C4 G.722"; conditions without a name are returned as is."""
    name = LA21_CODEC_NAMES.get(condition)
    return f"{condition} {name}" if name else condition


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


def _groups(
    df: pd.DataFrame, by: Subset, phone_codecs: Sequence[str], codec_groups: Mapping[str, Sequence[str]] | None
) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    if by == "overall":
        return [(POOLED, POOLED, *_split(df))]
    if by == "codec":
        return [(str(codec), POOLED, *_split(g)) for codec, g in df.groupby("codec", sort=True)]
    if by == "phone_group":
        if codec_groups is None:
            label = f"{phone_codecs[0]}-{phone_codecs[-1]}" if len(phone_codecs) > 1 else str(phone_codecs[0])
            codec_groups = {label: phone_codecs}
        return [(label, POOLED, *_split(df[df["codec"].isin(codecs)])) for label, codecs in codec_groups.items()]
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
    codec_groups: Mapping[str, Sequence[str]] | None = None,
) -> list[dict]:
    """One row per (condition, metric). `base` supplies the run-level columns (run, model, eval_set, ...).
    Conditions with no bona fide or no spoof trials are skipped.

    `codec_groups` (label -> codecs, e.g. ``CODEC_GROUPS["la21"]``) replaces the single `phone_codecs`
    group of the "phone_group" subset with one pooled row per named group. Conditions listed in
    ``CONDITION_NOTES`` get that text in the notes column, after any notes from `base`."""
    unknown = set(metrics) - METRICS.keys()
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}; expected a subset of {sorted(METRICS)}")
    df = join_scores(scores, protocol)
    rows: list[dict] = []
    for condition, attack, bona, spoof in _groups(df, by, phone_codecs, codec_groups):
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
            note = CONDITION_NOTES.get(condition)
            if note:
                row["notes"] = "; ".join(n for n in (row.get("notes"), note) if n)
            if ci:
                row["ci_low"], row["ci_high"] = bootstrap_ci(bona, spoof, fn, n=n_boot, seed=seed)
            rows.append(row)
    return rows


def full_breakdown(scores: pd.DataFrame, protocol: pd.DataFrame, **kwargs) -> list[dict]:
    """overall + per codec + phone group + per attack, in that order."""
    return [row for by in SUBSETS for row in breakdown(scores, protocol, by, **kwargs)]
