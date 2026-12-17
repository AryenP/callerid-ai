"""Protocol readers for ASVspoof 2019 LA, ASVspoof 2021 LA (eval only) and ASVspoof 5 Track 1.

All datasets are normalised to one DataFrame schema (``COLUMNS``) so the rest of the
code never looks at the raw protocol formats. Audio is addressed by absolute FLAC path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

Dataset = Literal["la19", "la21", "asv5", "freshtts"]
Split = Literal["train", "dev", "eval"]

COLUMNS = ["utt_id", "path", "key", "label", "attack", "codec", "codec_q", "speaker", "gender", "split", "dataset"]
KEYS = ("bonafide", "spoof")
LABEL = {"bonafide": 1, "spoof": 0}

DEFAULT_ROOT = Path("/data/asvspoof")
REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"


@dataclass(frozen=True)
class Layout:
    """Where a dataset keeps its protocol files and FLAC directories, relative to the data root.

    ``protocol_dirs`` are tried in order. The ASVspoof 5 protocol tar extracts flat into ``5/``; the
    subdirectory form is kept as a fallback for hand-arranged copies.
    """

    protocol_dirs: tuple[str, ...]
    protocol_files: dict[str, str]
    audio_dirs: dict[str, str]


LAYOUT: dict[str, Layout] = {
    "la19": Layout(
        protocol_dirs=("2019/LA/ASVspoof2019_LA_cm_protocols",),
        protocol_files={
            "train": "ASVspoof2019.LA.cm.train.trn.txt",
            "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
            "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
        },
        audio_dirs={
            "train": "2019/LA/ASVspoof2019_LA_train/flac",
            "dev": "2019/LA/ASVspoof2019_LA_dev/flac",
            "eval": "2019/LA/ASVspoof2019_LA_eval/flac",
        },
    ),
    "asv5": Layout(
        protocol_dirs=("5", "5/ASVspoof5_protocols"),
        protocol_files={
            "train": "ASVspoof5.train.tsv",
            "dev": "ASVspoof5.dev.track_1.tsv",
            "eval": "ASVspoof5.eval.track_1.tsv",
        },
        audio_dirs={"train": "5/flac_T", "dev": "5/flac_D", "eval": "5/flac_E_eval"},
    ),
    # Evaluation-only: the eval audio is on Zenodo, the keys come separately from asvspoof.org.
    # Both archives are extracted into 2021/ by `scripts/fetch_data.sh la21`.
    "la21": Layout(
        protocol_dirs=("2021/keys/LA/CM",),
        protocol_files={"eval": "trial_metadata.txt"},
        audio_dirs={"eval": "2021/ASVspoof2021_LA_eval/flac"},
    ),
}

# ASVspoof 5 metadata columns as observed in the Zenodo release (10 whitespace-separated fields):
#   speaker utt gender codec codec_q codec_seed attack_category attack key tmp
# e.g. `E_1607 E_0009538969 M C05 2 E_0009486171 AC1 A26 spoof -`. The README documents the
# seventh/eighth columns as ATTACK_TAG/ATTACK_LABEL; the attack id (A01..A32, or "bonafide") is the
# eighth. Rows are read positionally and only the first nine fields are required.
ASV5_FIELDS = (
    "SPEAKER_ID",
    "FLAC_FILE_NAME",
    "SPEAKER_GENDER",
    "CODEC",
    "CODEC_Q",
    "CODEC_SEED",
    "ATTACK_TAG",
    "ATTACK_LABEL",
    "KEY",
    "TMP",
)
ASV5_MIN_FIELDS = 9

# ASVspoof 2021 LA keys (keys/LA/CM/trial_metadata.txt in LA-keys-full.tar.gz), 8 fields:
#   speaker utt codec transmission attack key trim subset
# e.g. `LA_0009 LA_E_9332881 alaw ita_tx A07 spoof notrim eval`. This is the only set in the project
# whose audio went through real telephone channels, so its codec names are mapped to the challenge's
# transmission conditions LA-C1..LA-C7 and stored in ``codec``: the per-codec breakdown then works
# unchanged. The transmission site (ita_tx, loc_tx, mad_tx, sin_tx, or "-" for LA-C1) goes in
# ``codec_q``. The last field assigns each trial to a challenge phase: "eval" (the trials the official
# 2021 LA results are computed on), "progress" (the leaderboard phase) and "hidden" (the
# non-speech-trimmed hidden track). Only the "eval" phase is loaded.
LA21_CONDITIONS = {
    "none": "LA-C1",
    "alaw": "LA-C2",
    "pstn": "LA-C3",
    "g722": "LA-C4",
    "ulaw": "LA-C5",
    "gsm": "LA-C6",
    "opus": "LA-C7",
}
LA21_FIELDS = 8
LA21_PHASE = "eval"


def data_root(root: Path | str | None = None) -> Path:
    if root is None:
        root = os.environ.get("CALLERID_DATA", DEFAULT_ROOT)
    return Path(root).expanduser().absolute()


def protocol_path(dataset: Dataset, split: Split, root: Path | str | None = None) -> Path:
    """Locate the protocol file, raising FileNotFoundError listing every path that was tried."""
    layout = _layout(dataset, split)
    base = data_root(root)
    name = layout.protocol_files[split]
    candidates = [base / d / name for d in layout.protocol_dirs]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"{dataset}/{split} protocol not found; tried " + ", ".join(map(str, candidates)))


def audio_dir(dataset: Dataset, split: Split, root: Path | str | None = None) -> Path:
    return data_root(root) / _layout(dataset, split).audio_dirs[split]


def load_protocol(dataset: Dataset, split: Split, root: Path | str | None = None) -> pd.DataFrame:
    if dataset == "freshtts":
        # Generated locally by callerid.freshtts.build_set (eval only); its protocols are already in this schema.
        from callerid.freshtts.protocol import load_protocol as load_freshtts

        return load_freshtts(data_root(root) / "freshtts")
    path = protocol_path(dataset, split, root)
    lines = path.read_text(encoding="utf-8").splitlines()
    parse = {"la19": _parse_la19, "la21": _parse_la21, "asv5": _parse_asv5}[dataset]
    df = parse(lines)
    flac_dir = audio_dir(dataset, split, root)
    df["path"] = [str(flac_dir / f"{u}.flac") for u in df["utt_id"]]
    df["label"] = df["key"].map(LABEL).astype("int64")
    df["split"] = split
    df["dataset"] = dataset
    return df[COLUMNS].reset_index(drop=True)


def load_split_list(name: str, splits_dir: Path | str | None = None) -> list[str]:
    path = Path(splits_dir or SPLITS_DIR) / f"{name}.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _layout(dataset: str, split: str) -> Layout:
    if dataset not in LAYOUT:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {sorted(LAYOUT)}")
    if split not in LAYOUT[dataset].protocol_files:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(LAYOUT[dataset].protocol_files)}")
    return LAYOUT[dataset]


def _parse_la19(lines: list[str]) -> pd.DataFrame:
    # `speaker utt_id - attack key`; attack is "-" for bona fide rows.
    rows = []
    for lineno, line in enumerate(lines, 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"la19 protocol line {lineno}: expected 5 fields, got {len(fields)}: {line!r}")
        speaker, utt_id, _, attack, key = fields
        _check_key(key, lineno, line)
        rows.append((utt_id, key, attack, "C00", "-", speaker, "-"))
    return _frame(rows)


def _parse_asv5(lines: list[str]) -> pd.DataFrame:
    rows = []
    for lineno, line in enumerate(lines, 1):
        fields = line.split()
        if not fields or fields[0] == ASV5_FIELDS[0]:
            continue
        if len(fields) < ASV5_MIN_FIELDS:
            raise ValueError(
                f"asv5 protocol line {lineno}: expected at least {ASV5_MIN_FIELDS} fields, got {len(fields)}: {line!r}"
            )
        speaker, utt_id, gender, codec, codec_q, _seed, _category, attack, key = fields[:ASV5_MIN_FIELDS]
        _check_key(key, lineno, line)
        if attack in ("-", "bonafide", ""):
            attack = "-"
        if codec in ("-", ""):
            codec = "C00"
        rows.append((utt_id, key, attack, codec, codec_q or "-", speaker, gender or "-"))
    return _frame(rows)


def _parse_la21(lines: list[str]) -> pd.DataFrame:
    # Every row is validated, including the progress/hidden ones that are then dropped, so a truncated
    # or foreign keys file fails loudly instead of yielding a silently smaller eval set.
    rows = []
    for lineno, line in enumerate(lines, 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != LA21_FIELDS:
            raise ValueError(f"la21 protocol line {lineno}: expected {LA21_FIELDS} fields, got {len(fields)}: {line!r}")
        speaker, utt_id, codec, transmission, attack, key, _trim, phase = fields
        _check_key(key, lineno, line)
        if codec not in LA21_CONDITIONS:
            raise ValueError(f"la21 protocol line {lineno}: unknown codec {codec!r}: {line!r}")
        if phase != LA21_PHASE:
            continue
        if attack == "bonafide":
            attack = "-"
        rows.append((utt_id, key, attack, LA21_CONDITIONS[codec], transmission, speaker, "-"))
    return _frame(rows)


def _check_key(key: str, lineno: int, line: str) -> None:
    if key not in KEYS:
        raise ValueError(f"protocol line {lineno}: key {key!r} not in {KEYS}: {line!r}")


def _frame(rows: list[tuple[str, ...]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["utt_id", "key", "attack", "codec", "codec_q", "speaker", "gender"], dtype=str)
