"""The fresh-TTS protocol file and its reader.

``build_set`` writes one ``protocol.tsv`` per system under ``<root>/<system>/``. Each has the columns ``COLUMNS``:
spoof rows are the generated utterances (``attack`` = system name, ``speaker`` = the cloned reference speaker) and
bona fide rows are the corpus utterances that served as references (``attack`` = "-"). ``codec`` is "C00" for the
clean 16 kHz file, matching the repo's no-codec code, and "G711U" for the mu-law telephone-channel copy.

``load_protocol`` maps every system's file onto the repo-wide schema in ``callerid.data.protocols.COLUMNS`` so the
scorer can treat the set like any other dataset.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from callerid.data.protocols import COLUMNS as REPO_COLUMNS
from callerid.data.protocols import LABEL

COLUMNS = ("utt_id", "path", "label", "attack", "speaker", "codec")
CLEAN, G711U = "C00", "G711U"
PROTOCOL_NAME = "protocol.tsv"
DATASET = "freshtts"
_KEY = {v: k for k, v in LABEL.items()}


def write_protocol(rows: Iterable[dict], path: Path) -> None:
    df = pd.DataFrame(list(rows), columns=list(COLUMNS))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def load_protocol(root: Path | str, systems: Iterable[str] | None = None, codec: str | None = None) -> pd.DataFrame:
    """Every system's protocol under ``root`` in the repo schema.

    Bona fide references shared by several systems appear once. ``codec`` keeps only "C00" or "G711U" rows, so the
    clean and telephone conditions can be scored as separate subsets.
    """
    root = Path(root)
    wanted = None if systems is None else set(systems)
    paths = sorted(p for p in root.glob(f"*/{PROTOCOL_NAME}") if wanted is None or p.parent.name in wanted)
    if not paths:
        which = f" for systems {sorted(wanted)}" if wanted else ""
        raise FileNotFoundError(f"no {PROTOCOL_NAME} under {root}{which}")
    df = pd.concat([pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False) for p in paths], ignore_index=True)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"fresh-TTS protocol missing columns {sorted(missing)}")
    df = df.drop_duplicates("utt_id", keep="first")
    if codec is not None:
        df = df[df.codec == codec]
    df["label"] = df["label"].astype("int64")
    df["key"] = df["label"].map(_KEY)
    df["codec_q"], df["gender"], df["split"], df["dataset"] = "-", "-", "eval", DATASET
    return df[REPO_COLUMNS].reset_index(drop=True)
