"""Inventory of the protocols and audio present under the data root.

``python -m callerid.data.check`` prints counts per dataset/split/key/attack/codec, probes a sample
of FLAC files for existence and writes results/env/data.json. Absent datasets are reported as
"missing" rather than failing, so the same command documents a partial download.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from callerid.data.protocols import LAYOUT, REPO_ROOT, audio_dir, data_root, load_protocol, protocol_path

DEFAULT_OUT = REPO_ROOT / "results" / "env" / "data.json"


def check_split(dataset: str, split: str, root: Path, n_files: int = 200, seed: int = 0) -> dict:
    try:
        path = protocol_path(dataset, split, root)
        df = load_protocol(dataset, split, root)
    except FileNotFoundError as e:
        return {"status": "missing", "reason": str(e)}
    flac_dir = audio_dir(dataset, split, root)
    rng = np.random.default_rng(seed)
    sample = df["path"] if len(df) <= n_files else df["path"].iloc[rng.choice(len(df), n_files, replace=False)]
    found = int(sum(os.path.isfile(p) for p in sample))
    return {
        "status": "ok",
        "protocol": str(path),
        "audio_dir": str(flac_dir),
        "audio_dir_exists": flac_dir.is_dir(),
        "n": int(len(df)),
        "by_key": _counts(df["key"]),
        "by_attack": _counts(df["attack"]),
        "by_codec": _counts(df["codec"]),
        "by_gender": _counts(df["gender"]),
        "files_checked": int(len(sample)),
        "files_found": found,
    }


def check_all(root: Path, n_files: int = 200) -> dict:
    report = {"root": str(root), "generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "datasets": {}}
    for dataset, layout in LAYOUT.items():
        report["datasets"][dataset] = {
            split: check_split(dataset, split, root, n_files) for split in layout.protocol_files
        }
    return report


def format_report(report: dict) -> str:
    lines = [f"data root: {report['root']}"]
    for dataset, splits in report["datasets"].items():
        for split, r in splits.items():
            tag = f"{dataset}/{split}"
            if r["status"] != "ok":
                lines.append(f"{tag:<11} missing")
                continue
            lines.append(
                f"{tag:<11} {r['n']:>7} rows  bonafide {r['by_key'].get('bonafide', 0):>6}  "
                f"spoof {r['by_key'].get('spoof', 0):>6}  files {r['files_found']}/{r['files_checked']}"
            )
            lines.append(f"{'':<11} attacks " + _fmt(r["by_attack"]))
            lines.append(f"{'':<11} codecs  " + _fmt(r["by_codec"]))
    return "\n".join(lines)


def _counts(s: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}


def _fmt(counts: dict[str, int]) -> str:
    return " ".join(f"{k}:{v}" for k, v in counts.items())


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=None, help="data root (default: $CALLERID_DATA or /data/asvspoof)")
    parser.add_argument("--files", type=int, default=200, help="FLAC files to probe per split")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    report = check_all(data_root(args.root), args.files)
    print(format_report(report))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return report


if __name__ == "__main__":
    main()
