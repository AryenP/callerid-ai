"""results/results.csv is the single source of truth for every reported number."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

COLUMNS = [
    "run",
    "model",
    "front_end",
    "train_set",
    "aug",
    "eval_set",
    "subset",
    "condition",
    "attack",
    "metric",
    "value",
    "ci_low",
    "ci_high",
    "n_bona",
    "n_spoof",
    "scope",
    "concurrency",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "gpu",
    "clocks_locked",
    "commit",
    "timestamp",
    "notes",
]
NUMERIC = ["value", "ci_low", "ci_high", "n_bona", "n_spoof", "concurrency", "p50_ms", "p95_ms", "p99_ms"]


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else repr(value)
    return str(value)


def append_rows(path: Path | str, rows: Iterable[dict]) -> None:
    """Appends rows, creating the file with its header when absent. Missing columns become empty
    strings, an empty timestamp becomes now (UTC, ISO 8601), unknown columns raise."""
    rows = list(rows)
    if not rows:
        return
    unknown = set().union(*rows) - set(COLUMNS)
    if unknown:
        raise ValueError(f"unknown results.csv columns: {sorted(unknown)}")
    path = Path(path)
    exists = path.is_file() and path.stat().st_size > 0
    if exists:
        with path.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        if header != COLUMNS:
            raise ValueError(f"{path} has a different header than results.COLUMNS")
    now = datetime.now(UTC).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        if not exists:
            writer.writeheader()
        for row in rows:
            out = {c: _cell(row.get(c)) for c in COLUMNS}
            out["timestamp"] = out["timestamp"] or now
            writer.writerow(out)


def read_results(path: Path | str) -> pd.DataFrame:
    """Text columns stay strings (empty, not NaN); numeric columns are parsed, empty -> NaN."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df
